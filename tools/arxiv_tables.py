#!/usr/bin/env python3
"""Extract arXiv tables without running TeX.

JSON decimals are strings. Cell coordinates are one-based within each grid.
A span has one entry, at its source row and starting column.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal, DecimalException
from fractions import Fraction
import json
from pathlib import Path
import re
import sys


COMMAND = re.compile(r"\\(?:[a-zA-Z@]+|[^\n])")
COMMENT = re.compile(r"(\\.)|%[^\n]*\n?")
VERBATIM = re.compile(
    r"\\begin\{(verbatim\*?|Verbatim|lstlisting|minted)\}.*?\\end\{\1\}"
    r"|\\verb\*?(?P<delimiter>[^\w\s]).*?(?P=delimiter)", re.DOTALL
)
TABLES = {"table", "table*", "longtable", "longtable*"}
GRIDS = {"tabular", "tabular*", "tabularx", "longtable", "longtable*"}
RULES = {"hline", "colrule", "toprule", "midrule", "bottomrule", "cline", "cmidrule",
         "specialrule", "addlinespace", "noalign", "hhline"}
LONG_PARTS = {"endfirsthead", "endhead", "endfoot", "endlastfoot"}
SOURCE_LIMIT = 16 * 1024 * 1024


def skip_space(text, at):
    return re.compile(r"\s*").match(text, at).end()


def group(text, at, opening="{"):
    """Read a brace group or bracketed option with nested groups."""
    at = skip_space(text, at)
    if at == len(text) or text[at] != opening:
        return None, at
    stack = ["}" if opening == "{" else "]"]
    start = at + 1
    at = start
    while at < len(text):
        if text[at] == "\\" and (token := COMMAND.match(text, at)):
            at = token.end()
            continue
        char = text[at]
        if char == stack[-1]:
            stack.pop()
            if not stack:
                return text[start:at], at + 1
        elif char == "{":
            stack.append("}")
        elif char == "[" and stack[-1] == "]":
            stack.append("]")
        at += 1
    return None, start - 1


def groups(text, at, count):
    result = []
    for _ in range(count):
        argument, end = group(text, at)
        if argument is None:
            return None, at
        result.append(argument)
        at = end
    return result, at


def math_argument(text, at):
    value, end = group(text, at)
    if value is not None:
        return value, end
    if token := COMMAND.match(text, end):
        return token[0], token.end()
    if end < len(text) and text[end] not in "$&}":
        return text[end], end + 1
    return None, end


def source_text(path):
    with path.open("rb") as handle:
        data = handle.read(SOURCE_LIMIT + 1)
    if len(data) > SOURCE_LIMIT:
        raise ValueError(f"source file exceeds {SOURCE_LIMIT} bytes: {path.name}")
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    text = VERBATIM.sub(lambda match: "\n" * match[0].count("\n"), text)
    return COMMENT.sub(lambda match: match[1] or "", text)


def contained_file(root, path):
    try:
        path = path.resolve()
        return path if path.is_relative_to(root) and path.is_file() else None
    except (OSError, RuntimeError, ValueError):
        return None


def read_document(folder, main=None):
    root = Path(folder).resolve()
    if not root.is_dir():
        raise ValueError(f"source folder does not exist: {root}")
    if main:
        entry = contained_file(root, root / main)
        if entry is None:
            raise ValueError("--main must name a file within the source folder")
    else:
        candidates = sorted({safe for path in root.rglob("*.tex")
                             if (safe := contained_file(root, path))})
        entry = contained_file(root, root / "main.tex")
        documents = [path for path in candidates
                     if re.search(r"\\begin\s*\{document\}", source_text(path))]
        if entry not in documents:
            choices = documents or ([entry] if entry else candidates)
            if len(choices) != 1:
                raise ValueError("cannot choose a main TeX file; pass --main")
            entry = choices[0]

    remaining = SOURCE_LIMIT

    def expand(path, parents):
        nonlocal remaining
        if len(parents) >= 64:
            raise ValueError("TeX include nesting exceeds 64 files")
        text = source_text(path)
        remaining -= len(text)
        if remaining < 0:
            raise ValueError("expanded TeX exceeds the source size limit")
        parts = []
        at = 0
        for match in COMMAND.finditer(text):
            if match.start() < at:
                continue
            if match[0] == r"\end" and group(text, match.end())[0] == "document":
                return "".join(parts) + text[at:match.start()]
            if match[0] not in {r"\input", r"\include"}:
                continue
            name, end = group(text, match.end())
            if name is None:
                bare = re.compile(r'\s*([^\s{}\\]+)').match(text, match.end())
                if bare is None:
                    continue
                name, end = bare[1], bare.end()
            name = name.strip()
            if not Path(name).suffix:
                name += ".tex"
            target = contained_file(root, path.parent / name) or contained_file(root, root / name)
            parts.append(text[at:match.start()])
            if target is not None and target not in (*parents, path):
                parts.append(expand(target, (*parents, path)))
            at = end
        return "".join(parts) + text[at:]

    return expand(entry, ())


def roman(number):
    result = []
    for value, numeral in [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
                           (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
                           (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]:
        count, number = divmod(max(number, 0), value)
        result.append(numeral * count)
    return "".join(result)


def counter_text(style, number):
    if style == "arabic":
        return str(number)
    if style in {"Roman", "roman"}:
        text = roman(number)
        return text if style == "Roman" else text.lower()
    if 1 <= number <= 26:
        return chr((ord("A") if style == "Alph" else ord("a")) + number - 1)
    return ""


COUNTER_FORMAT = re.compile(r"\\(?P<style>arabic|Roman|roman|Alph|alph)\s*"
                            r"(?:\{(?P<name>table|chapter|section)\}|@?c@(?P<internal>table|chapter|section))")
COUNTER_REFERENCE = re.compile(r"\\the(table|chapter|section)\b")


class TableCounter:
    def __init__(self, document_class):
        self.revtex = document_class.startswith("revtex") or not document_class
        self.by_chapter = document_class in {"book", "report", "scrbook", "scrreprt"}
        self.number_format = None
        self.counts = dict(table=0, chapter=0, section=0)
        self.appendix = False

    def display(self, name):
        value = self.counts[name]
        if name != "table":
            style = "Alph" if self.appendix and (name == "chapter" or not self.by_chapter) else "arabic"
            return counter_text(style, value)
        if self.revtex:
            return roman(value)
        if self.by_chapter and self.counts["chapter"]:
            return f"{self.display('chapter')}.{value}"
        return str(value)

    def next_table(self):
        self.counts["table"] += 1
        if self.number_format is None:
            return self.display("table")
        display = COUNTER_FORMAT.sub(
            lambda m: counter_text(m["style"], self.counts[m["name"] or m["internal"]]),
            self.number_format,
        )
        return COUNTER_REFERENCE.sub(lambda m: self.display(m[1]), display).strip()


def definition(text, at):
    """Read a declarative newcommand, including a default argument."""
    at = skip_space(text, at)
    if text[at:at + 1] == "*":
        at = skip_space(text, at + 1)
    name, end = group(text, at)
    if name is None:
        command = COMMAND.match(text, at)
        if command is None:
            return None
        name, end = command[0], command.end()
    if not COMMAND.fullmatch(name.strip()):
        return None
    count, end = group(text, end, "[")
    default, end = group(text, end, "[")
    body, end = group(text, end)
    if body is None or (count is not None and not re.fullmatch(r"[0-9]", count.strip())):
        return None
    return name.strip()[1:], int(count or "0"), default, body, end


SYMBOLS = {
    "pm": "±", "mp": "∓", "times": "×", "cdot": "·", "ast": "∗",
    "leftarrow": "←", "rightarrow": "→", "leftrightarrow": "↔",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "sim": "∼",
    "approx": "≈", "infty": "∞", "ldots": "…", "cdots": "⋯", "dots": "…",
    "textemdash": "—", "textendash": "–", "dag": "†", "ddag": "‡",
    "langle": "⟨", "rangle": "⟩",
    "per": "/", "centi": "c", "meter": "m", "cm": "cm",
    "MHz": "MHz", "GHz": "GHz", "kHz": "kHz", "nm": "nm", "ms": "ms",
    "micro": "µ", "second": "s", "volt": "V", "kelvin": "K",
    ",": " ", ":": " ", ";": " ", " ": " ", "quad": " ", "qquad": " ",
    "enspace": " ", "thinspace": " ", "!": "", "/": "",
    "&": "&", "%": "%", "#": "#", "$": "$", "_": "_", "{": "{", "}": "}",
    "(": "", ")": "", "[": "", "]": "", "\\": " ",
    "left": "", "right": "", "big": "", "Big": "", "bigl": "", "bigr": "",
    "displaystyle": "", "scriptstyle": "", "bfseries": "", "itshape": "",
    "large": "", "small": "", "footnotesize": "", "centering": "", "relax": "",
}
for names, letters in [
    ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi pi rho sigma tau upsilon phi chi psi omega",
     "αβγδεζηθικλμνξπρστυφχψω"),
    ("Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega", "ΓΔΘΛΞΠΣΥΦΨΩ"),
    ("varepsilon vartheta varphi varrho varpi", "ϵϑϕϱϖ"),
]:
    SYMBOLS.update(zip(names.split(), letters))

WRAPPERS = set("""text textrm textnormal textit textbf textsf texttt emph mbox hbox
    mathrm mathit mathbf mathsf mathcal mathbb boldsymbol operatorname num si unit
    ensuremath underline mathnormal numlist""".split())
MARKUP = dict(label=1, phantom=1, vphantom=1, hphantom=1, strut=0,
              footnotemark=0, footnote=1, tablefootnote=1, tablenotemark=1,
              color=1, cellcolor=1, rowcolor=1, hspace=1, vspace=1, rule=2)


def unwrap(text):
    """Remove outer TeX groups for recognizing a whole-cell span."""
    text = text.strip()
    while text.startswith("{"):
        inner, end = group(text, 0)
        if end != len(text) or inner is None:
            break
        text = inner.strip()
    return text


class Text:
    def __init__(self):
        self.macros = {}
        self.references = {}

    def render(self, text):
        return self._render(text, 0, set(), [100_000]).strip()

    def _render(self, text, depth, active, budget):
        budget[0] -= len(text)
        if depth >= 24 or budget[0] < 0:
            return text

        def render_arg(arg, macros=active):
            return self._render(arg, depth + 1, macros, budget)

        parts = []
        at = 0
        while at < len(text):
            char = text[at]
            if char != "\\":
                parts.append("" if char in ("$", "{", "}") else " " if char == "~" else char)
                at += 1
                continue
            match = COMMAND.match(text, at)
            if match is None:
                break
            name = match[0][1:]
            at = match.end()
            if name in {"begin", "end"}:
                _, at = group(text, at)
            elif name in MARKUP:
                at += text[at:at + 1] == "*"
                _, at = group(text, at, "[")
                _, at = groups(text, at, MARKUP[name])
            elif name in self.macros and name not in active:
                count, default, body = self.macros[name]
                if default is not None and count:
                    optional, at = group(text, at, "[")
                    args, end = groups(text, at, count - 1)
                    if args is not None:
                        args.insert(0, default if optional is None else optional)
                else:
                    args, end = groups(text, at, count)
                if args is not None:
                    if len(body) * max((len(arg) for arg in args), default=1) <= 100_000:
                        expanded = re.sub(r"#([1-9])",
                                          lambda m: args[int(m[1]) - 1] if int(m[1]) <= len(args) else m[0],
                                          body)
                        parts.append(render_arg(expanded, active | {name}))
                    at = skip_space(text, end) if not count else end
                else:
                    parts.append(match[0])
            elif name in WRAPPERS:
                _, at = group(text, at, "[")
                arg, end = group(text, at)
                if arg is not None:
                    parts.append(render_arg(arg))
                    at = end
            elif name in {"SI", "qty", "numrange", "frac", "dfrac", "tfrac", "href", "textcolor"}:
                _, at = group(text, at, "[")
                args, end = groups(text, at, 2)
                if args:
                    a, b = map(render_arg, args)
                    sep = {"numrange": "–", "frac": "/", "dfrac": "/", "tfrac": "/"}.get(name, " ")
                    parts.append(b if name in {"href", "textcolor"} else a + sep + b)
                    at = end
            elif name in {"ref", "eqref", "autoref", "cref", "Cref", "cite", "citep", "citet"}:
                _, at = group(text, at, "[")
                _, at = group(text, at, "[")
                arg, end = group(text, at)
                if arg is not None:
                    refs = ", ".join(self.references.get(key.strip(), f"[{key.strip()}]")
                                     for key in arg.split(","))
                    parts.append(f"({refs})" if name == "eqref" else refs)
                    at = end
            elif name in {"ket", "bra", "textsuperscript", "textsubscript", "bar", "overline", "tilde", '"'}:
                arg, end = math_argument(text, at)
                if arg is not None:
                    inner = render_arg(arg)
                    head, tail = {"ket": ("|", "⟩"), "bra": ("⟨", "|"),
                                  "textsuperscript": ("^", ""), "textsubscript": ("_", ""),
                                  "bar": ("", "̄"), "overline": ("", "̄"), "tilde": ("", "̃"),
                                  '"': ("", "̈")}[name]
                    if inner:
                        parts.append(head + inner + tail)
                    at = end
            elif name == "sqrt":
                index, at = group(text, at, "[")
                arg, end = math_argument(text, at)
                if arg is not None:
                    parts.append((render_arg(index) if index else "") + f"√({render_arg(arg)})")
                    at = end
            elif name in SYMBOLS:
                parts.append(SYMBOLS[name])
                # A control word delimiter is TeX syntax. Retain a single
                # visible space around operator glyphs in the plain-text view.
                if name.isalpha() and name not in {"pm", "mp", "times", "cdot"}:
                    at = skip_space(text, at)
            else:
                # Unresolved commands stay visible for source review.
                parts.append(match[0])
        return re.sub(r"[ \t]*\n[ \t\n]*", " ", "".join(parts))


DIGITS = r"[0-9](?:[ \t\u00a0\u2009\u202f]*[0-9])*"
MANTISSA = rf"[+\-−]?(?:{DIGITS}(?:\.(?:{DIGITS})?)?|\.{DIGITS})"
EXPONENT = r"(?:\s*(?:[eE]|(?:×|[xX])\s*10\s*\^?)\s*(?P<exponent>[+\-−]?[0-9]+))?"
COMPONENT = r"\(\s*([0-9]+)\s*\)(?:\s*_?(sys(?:tematic)?|stat(?:istical)?))?"
SCALAR = re.compile(rf"(?P<mantissa>{MANTISSA})(?P<parts>(?:\s*{COMPONENT})*){EXPONENT}")
PLUS_MINUS = re.compile(r"\s*(?:±|\+\s*/?\s*[-−])\s*")
SHARED = re.compile(rf"\((?P<number>.*)\){EXPONENT}")


@dataclass(frozen=True)
class Number:
    value: Decimal
    uncertainty: Decimal | None
    components: tuple[tuple[Decimal, str | None], ...] = ()

    def key(self):
        return self.value, self.uncertainty, tuple(amount for amount, _ in self.components)


def exact_decimal(mantissa, exponent):
    sign, digits, places = Decimal(re.sub(r"\s", "", mantissa).replace("−", "-")).as_tuple()
    return Decimal((sign, digits, places + exponent))


def exponent_value(text):
    if text is None:
        return 0
    value = int(text.replace("−", "-"))
    if abs(value) > 10000:
        raise ValueError("exponent outside extraction range")
    return value


def number_token(text, allow_unit=False, allow_group=True):
    def consumed(match):
        tail = match.string[match.end():].strip()
        return not tail or (allow_unit and re.match(r"^[a-zA-Zµμ°/]", tail)
                            and not re.match(r"^(?:[eExX](?:[+−-]|\d)|sys\b|stat\b)", tail))

    try:
        shared = SHARED.match(text) if allow_group and text.startswith("(") else None
        if shared and consumed(shared):
            number = number_token(shared["number"], allow_group=False)
            if number is not None:
                exponent = exponent_value(shared["exponent"])
                sigma = number.uncertainty
                return Number(exact_decimal(str(number.value), exponent),
                              exact_decimal(str(sigma), exponent) if sigma is not None else None,
                              tuple((exact_decimal(str(amount), exponent), label)
                                    for amount, label in number.components))
        match = SCALAR.match(text)
        if not match:
            return None
        exponent = exponent_value(match["exponent"])
        value = exact_decimal(match["mantissa"], exponent)
        parts = tuple(
            (exact_decimal(digits, value.as_tuple().exponent), label or None)
            for digits, label in re.findall(COMPONENT, match["parts"])
        )
        if not parts and (sign := PLUS_MINUS.match(text, match.end())):
            sigma = SCALAR.match(text, sign.end())
            if sigma and not sigma["parts"] and consumed(sigma):
                uncertainty = exact_decimal(sigma["mantissa"], exponent_value(sigma["exponent"]))
                return Number(value, uncertainty) if uncertainty >= 0 else None
        if consumed(match):
            if len(parts) == 1:
                return Number(value, parts[0][0])
            return Number(value, None, parts)
    except (DecimalException, ValueError):
        return None
    return None


def numeric_cell(raw, printed):
    unit_macro = re.match(r"\\(?:SI|qty|num)\b", unwrap(raw).lstrip("$"))
    value_text = re.sub(r"\s*(?:\^[A-Za-z†‡]|\^?[†‡])$", "", printed)
    return number_token(value_text, allow_unit=bool(unit_macro))


def span(raw):
    raw = unwrap(raw)
    colspan, rowspan = 1, 1
    if raw.startswith(r"\multicolumn"):
        args, end = groups(raw, len(r"\multicolumn"), 3)
        if args and not raw[end:].strip() and re.fullmatch(r"\d{1,4}", args[0].strip()):
            colspan = int(args[0]) or 1
            raw = unwrap(args[2])
    if raw.startswith(r"\multirow"):
        _, at = group(raw, len(r"\multirow"), "[")
        rows, at = group(raw, at)
        _, at = group(raw, at, "[")
        width, at = group(raw, at)
        _, at = group(raw, at, "[")
        value, end = group(raw, at)
        if (rows and width is not None and value is not None and not raw[end:].strip()
                and re.fullmatch(r"-?\d{1,4}", rows.strip())):
            rowspan = int(rows) or 1
            raw = value
    return raw, colspan, rowspan


def grid_events(text, longtable):
    """Yield rows, rules and longtable section breaks at alignment depth zero."""
    cells = []
    at = start = 0
    braces = 0
    math = None
    environments = []
    while at < len(text):
        char = text[at]
        token = COMMAND.match(text, at) if char == "\\" else None
        if token:
            command = token[0][1:]
            end = token.end()
            if command in {"(", "["} and math is None:
                math = ")" if command == "(" else "]"
            elif command == math and math in {")", "]"}:
                math = None
            elif command in {"begin", "end"}:
                name, end = group(text, end)
                if name is not None:
                    if command == "begin":
                        environments.append(name)
                    elif environments and environments[-1] == name:
                        environments.pop()
            elif not braces and math is None and not environments:
                if command == "caption" and longtable and not cells and not text[start:at].strip():
                    end = start = skip_longtable_caption(text, end)
                elif command == "\\" or command in {"tabularnewline", "cr"}:
                    end += text[end:end + 1] == "*"
                    _, end = group(text, end, "[")
                    cells.append(text[start:at])
                    yield "row", cells
                    cells = []
                    start = end
                elif command in RULES or command in LONG_PARTS:
                    if command == "cmidrule":
                        trim = re.match(r"\s*\([^)]*\)", text[end:])
                        if trim:
                            end += trim.end()
                    if command in {"cline", "cmidrule", "hhline", "specialrule", "noalign"}:
                        _, end = groups(text, end, 3 if command == "specialrule" else 1)
                    else:
                        _, end = group(text, end, "[")
                    if cells or text[start:at].strip():
                        cells.append(text[start:at])
                        yield "row", cells
                        cells = []
                    yield command, None
                    start = end
            at = end
            continue
        if char == "$":
            delimiter = "$$" if text[at:at + 2] == "$$" else "$"
            if math == delimiter:
                math = None
            elif math is None:
                math = delimiter
            at += len(delimiter)
            continue
        if char == "{":
            braces += 1
        elif char == "}":
            braces = max(0, braces - 1)
        elif char == "&" and not braces and math is None and not environments:
            cells.append(text[start:at])
            start = at + 1
        at += 1
    if cells or text[start:].strip():
        yield "row", [*cells, text[start:]]


def build_row(cells, renderer, block, row):
    result = []
    column = 1
    for source in cells:
        # Longtable headings can start with a literal spacing option after
        # an empty row break and horizontal rules.
        source = re.sub(r"^\s*\[\s*[+-]?[0-9.]+\s*(?:pt|ex|em|mm)\s*\]", "", source)
        raw, colspan, rowspan = span(source)
        printed = renderer.render(raw)
        numeric = numeric_cell(raw, printed)
        cell = dict(printed=printed, value=None, uncertainty=None, block=block,
                    row=row, column=column, colspan=colspan, rowspan=rowspan)
        if numeric:
            cell["value"] = format(numeric.value, "f")
            if numeric.uncertainty is not None:
                cell["uncertainty"] = format(numeric.uncertainty, "f")
            if numeric.components:
                cell["uncertainty_components"] = [
                    dict(value=format(amount, "f"), label=label)
                    for amount, label in numeric.components
                ]
        result.append(cell)
        column += colspan
    return result if len(result) > 1 or result[0]["printed"] else []


def tidy_grid(text, renderer, block, longtable):
    events = list(grid_events(text, longtable))
    part_end = {event: at for at, (event, _) in enumerate(events) if event in LONG_PARTS}
    if part_end:
        first_head = part_end.get("endfirsthead", part_end.get("endhead", 0))
        headers = []
        for event, cells in events[:first_head]:
            if event == "row" and (row := build_row(cells, renderer, block, len(headers) + 1)):
                headers.append(row)
        rows = []
        for event, cells in events[max(part_end.values()) + 1:]:
            if event == "row" and (row := build_row(cells, renderer, block, len(headers) + len(rows) + 1)):
                rows.append(row)
        return headers, rows

    headers, rows, pending = [], [], []
    number = 0
    for event, cells in events:
        if event == "row":
            if row := build_row(cells, renderer, block, number + 1):
                pending.append(row)
                number += 1
        elif pending:
            # A rule closes the header block. Allow one numeric preamble
            # before the headings, as in K Table III.
            heading = event in {"hline", "midrule", "colrule"} and not headers and len(rows) < 2
            numbered = event in {"midrule", "colrule"} and not rows
            if heading and all((numbered or all(cell["value"] is None for cell in row if cell["column"] > 1))
                               and any(cell["value"] is None and cell["printed"] for cell in row)
                               for row in pending):
                headers.extend(pending)
            else:
                rows.extend(pending)
            pending.clear()
    rows.extend(pending)
    if not headers and all(event in {"row", "toprule", "bottomrule"} for event, _ in events):
        for index, row in enumerate(rows):
            if any(cell["value"] is not None for cell in row):
                return rows[:index], rows[index:]
    return headers, rows


def skip_grid_spec(text, at, environment):
    if environment in {"tabular*", "tabularx"}:
        _, at = group(text, at)
    _, at = group(text, at, "[")
    _, at = group(text, at)
    return at


def extract(folder, main=None):
    """Read one paper and return its float, longtable and bare tabular tables."""
    text = read_document(folder, main)
    start = re.search(r"\\begin\s*\{document\}", text)
    cls = re.search(r"\\documentclass\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}", text)
    counter = TableCounter(cls[1] if cls else "")
    renderer = Text()
    tables, frames = [], []
    at = 0
    while match := COMMAND.search(text, at):
        name = match[0][1:]
        at = match.end()
        if name in {"newcommand", "renewcommand", "providecommand", "DeclareRobustCommand"}:
            macro = definition(text, at)
            if macro:
                key, count, default, body, at = macro
                if key == "thetable" and not count:
                    counter.number_format = body
                elif name != "providecommand" or key not in renderer.macros:
                    renderer.macros[key] = (count, default, body)
        elif name == "DeclareSIUnit":
            _, at = group(text, at, "[")
            token = COMMAND.match(text, skip_space(text, at))
            if token:
                body, at = group(text, token.end())
                if body is not None:
                    renderer.macros[token[0][1:]] = (0, None, body)
        elif name == "setcounter":
            args, at = groups(text, at, 2)
            if args and args[0] in counter.counts and re.fullmatch(r"\s*[+-]?\d{1,4}\s*", args[1]):
                counter.counts[args[0]] = int(args[1])
        elif name == "appendix":
            counter.appendix = True
            counter.counts.update(chapter=0, section=0)
        elif name in {"chapter", "section"} and (not start or match.start() >= start.end()):
            if text[at:at + 1] != "*":
                counter.counts[name] += 1
                if name == "chapter" and counter.by_chapter:
                    counter.counts.update(section=0, table=0)
        elif name == "begin":
            env, at = group(text, at)
            if env is None or (start and match.start() < start.end() and env != "document"):
                continue
            table = frames[-1][1] if frames else None
            if env in TABLES or (table is None and env in GRIDS):
                number = counter.next_table() if env.startswith("longtable") else None
                table = dict(label=None, caption="", number=number, environment=env,
                             header_rows=[], rows=[], _grids=[])
                tables.append(table)
            body = skip_grid_spec(text, at, env) if env in GRIDS else at
            frames.append((env, table, body))
            at = body
        elif name == "end":
            env, at = group(text, at)
            if frames and frames[-1][0] == env:
                _, table, body = frames.pop()
                if env in GRIDS and not any(frame[0] in GRIDS for frame in frames):
                    table["_grids"].append((body, match.start(), env))
        elif name in {"caption", "label"} and frames and (table := frames[-1][1]) is not None:
            if name == "caption":
                starred = text[at:at + 1] == "*"
                at += starred
                _, at = group(text, at, "[")
            arg, at = group(text, at)
            if arg is None:
                continue
            if name == "label":
                table["label"] = table["label"] or arg.strip()
            elif not table["caption"]:
                table["caption"] = arg
                label = re.search(r"\\label\s*\{([^{}]+)\}", arg)
                if label:
                    table["label"] = table["label"] or label[1].strip()
                if not starred and table["environment"] in {"table", "table*"}:
                    table["number"] = counter.next_table()

    renderer.references = {table["label"]: table["number"] for table in tables
                           if table["label"] and table["number"]}
    for table in tables:
        table["caption"] = renderer.render(table["caption"])
        for block, (start, end, env) in enumerate(table.pop("_grids"), 1):
            headers, rows = tidy_grid(text[start:end], renderer, block, env.startswith("longtable"))
            table["header_rows"].extend(headers)
            table["rows"].extend(rows)
    return tables


def skip_longtable_caption(text, at):
    # The caption is a special alignment row, outside the data grid.
    at += text[at:at + 1] == "*"
    _, at = group(text, at, "[")
    _, at = group(text, at)
    label = re.match(r"\s*\\label(?![a-zA-Z])", text[at:])
    if label:
        _, at = group(text, at + label.end())
    end = re.match(r"\s*\\\\(?:\s*\[[^\]]*\])?", text[at:])
    return at + end.end() if end else at


ARXIV_ID = re.compile(r"(?<![\w./-])(?:\d{4}\.\d{4,5}|[a-zA-Z.-]+/\d{7})(?:v\d+)?(?![\w.-])")
TABLE_LOCATOR = re.compile(
    r"\b(?:tables?|tabs?\.)\s+(?:no\.\s*)?"
    r"(?P<number>(?:[A-Z][.-])?\d+(?:\.\d+)?|[IVXLCDM]+|[A-Z]\d+)(?![\w.]\w|\w)",
    re.IGNORECASE,
)


def arxiv_identifiers(text):
    text = re.sub(r"https?://(?:www\.)?arxiv.org/(?:abs|pdf)/", "", text)
    text = re.sub(r"\.pdf\b", "", text)
    return {re.sub(r"v\d+$", "", match[0]) for match in ARXIV_ID.finditer(text)}


def table_key(number):
    key = number.upper()
    if re.fullmatch(r"[IVXLCDM]+", key):
        values = dict(I=1, V=5, X=10, L=50, C=100, D=500, M=1000)
        digits = [values[letter] for letter in key]
        value = sum(-n if n < following else n for n, following in zip(digits, digits[1:] + [0]))
        if roman(value) == key:
            return str(value)
    return key


def printed_number(row):
    number = number_token(row["printed"].strip(), allow_unit=True)
    separate = row.get("sigma_printed")
    if number is not None and separate:
        sigma = number_token(separate.strip().lstrip("±").strip(), allow_unit=True)
        if sigma is None:
            return None
        return Number(number.value, sigma.value)
    return number


def known_numbers(table):
    for row in sorted([*table["header_rows"], *table["rows"]],
                      key=lambda cells: (cells[0]["block"], cells[0]["row"])):
        for cell in row:
            if cell["value"] is None:
                continue
            sigma = cell["uncertainty"]
            key = (Decimal(cell["value"]), Decimal(sigma) if sigma is not None else None,
                   tuple(Decimal(part["value"]) for part in cell.get("uncertainty_components", ())))
            context = [other["printed"] for other in row if other is not cell and other["printed"]]
            yield key, dict(cell, table=table["number"], context=context)


def choose_cells(exact, locator):
    """Disambiguate repeated readings using numeric row keys in the locator."""
    if len(exact) < 2:
        return exact
    row_locator = re.split(r"\bcolumn\b", locator, maxsplit=1, flags=re.IGNORECASE)[0]
    anchors = {exact_decimal(anchor[1], 0)
               for anchor in re.finditer(rf"=\s*({MANTISSA})(?![\d.])", row_locator)}
    if not anchors:
        return exact
    narrowed = [
        (index, cell) for index, cell in exact
        if any((number := number_token(text)) is not None and number.value in anchors
               for text in cell["context"])
    ]
    return narrowed or exact


def coordinates(cell):
    return cell["block"], cell["row"], cell["column"]


def compare(tables, rows, arxiv_id):
    """Join exact decimal values and uncertainties within each cited table."""
    ids = arxiv_identifiers(arxiv_id)
    if len(ids) != 1:
        raise ValueError("--arxiv must name one arXiv identifier")
    by_number = defaultdict(list)
    by_alias = defaultdict(list)
    key_index = defaultdict(list)
    table_cells = [list(known_numbers(table)) for table in tables]
    for index, (table, cells) in enumerate(zip(tables, table_cells)):
        if table["number"] is not None:
            by_number[table["number"].upper()].append(index)
            by_alias[table_key(table["number"])].append(index)
        for key, cell in cells:
            key_index[key].append((index, cell))

    in_scope = matched = out_of_scope = ambiguous = 0
    unmatched = []
    covered = set()
    for row in rows:
        source = row["source"]
        if not ids.intersection(arxiv_identifiers(source.get("identifier") or "")):
            continue
        locator = source.get("locator") or ""
        numbers = {match["number"].upper() for match in TABLE_LOCATOR.finditer(locator)}
        if not numbers:
            out_of_scope += 1
            continue
        in_scope += 1
        indexes = {index for number in numbers
                   for index in by_number[number] or by_alias[table_key(number)]}
        expected = printed_number(row)
        key = expected.key() if expected is not None else None
        exact = key_index.get(key, [])
        found = choose_cells([(index, cell) for index, cell in exact if index in indexes], locator)
        if found:
            matched += 1
            ambiguous += len(found) > 1
            covered.update((index, coordinates(cell)) for index, cell in found)
            continue

        candidates = [(candidate, cell) for index in sorted(indexes)
                      for candidate, cell in table_cells[index]]
        if expected is not None:
            value = Fraction(expected.value)
            uncertainty = None if expected.uncertainty is None else Fraction(expected.uncertainty)

            def distance(entry):
                candidate, _ = entry
                sigma = candidate[1]
                value_distance = abs(Fraction(candidate[0]) - value)
                sigma_distance = (abs(Fraction(sigma) - uncertainty)
                                  if sigma is not None and uncertainty is not None
                                  else int(sigma != uncertainty))
                return value_distance, sigma_distance

            candidates.sort(key=distance)
        if not indexes:
            reason = "Table number absent from extracted source"
        elif expected is None:
            reason = "Database printed value could not be parsed"
        elif exact:
            reason = "Exact digits occur elsewhere in the paper"
        else:
            reason = "No exact decimal pair in the cited table"
        unmatched.append(dict(id=row["id"], locator=locator, printed=row["printed"],
                              sigma_printed=row.get("sigma_printed"), reason=reason,
                              nearest=[cell for _, cell in candidates[:5]],
                              elsewhere=[cell for _, cell in exact[:5]]))

    uncovered = []
    for index, (table, cells) in enumerate(zip(tables, table_cells)):
        examples = [cell for key, cell in cells if (key[1] is not None or key[2])
                    and (index, coordinates(cell)) not in covered]
        uncovered.append(dict(table=table["number"], label=table["label"],
                              count=len(examples), examples=examples[:10]))
    return dict(in_scope=in_scope, matched=matched, out_of_scope=out_of_scope, ambiguous=ambiguous,
                unmatched=unmatched, uncovered=uncovered)


def cell_location(cell):
    desc = f"row {cell['row']}, column {cell['column']}"
    if cell["block"] != 1:
        desc = f"block {cell['block']}, {desc}"
    return desc


def describe_cell(cell):
    context = ", ".join(f"`{value}`" for value in cell["context"])
    desc = f"Table {cell['table'] or '(unnumbered)'}, {cell_location(cell)}"
    return f"`{cell['printed']}` ({desc})" + (f" alongside {context}" if context else "")


def markdown_report(result, arxiv_id):
    report = [
        f"# arXiv {arxiv_id} table comparison", "",
        "| In scope | Matched | Unmatched | Out of scope | Uncovered cells with uncertainty |",
        "| ---: | ---: | ---: | ---: | ---: |",
        f"| {result['in_scope']} | {result['matched']} | {len(result['unmatched'])} | "
        f"{result['out_of_scope']} | {sum(t['count'] for t in result['uncovered'])} |",
        "", "Coverage requires the printed value and uncertainty to match in the cited table. "
        "Numeric row keys in the locator distinguish repeated readings. "
        "The comparison uses the printed statistical and systematic components when given separately.",
    ]
    if result["ambiguous"]:
        report.extend(["", f"{result['ambiguous']} matched database rows have multiple candidate cells. "
                       "Each candidate contributes to coverage."])
    report.extend(["", "## Unmatched rows", ""])
    if not result["unmatched"]:
        report.append("All in-scope rows matched.")
    for miss in result["unmatched"]:
        report.extend([f"### {miss['id']}", "", f"- Cited at {miss['locator']}",
                       f"- Database reading `{miss['printed']}`", f"- {miss['reason']}."])
        if miss["sigma_printed"]:
            report.append(f"- Separately printed uncertainty `{miss['sigma_printed']}`")
        for field, heading in (("nearest", "Nearest in cited table"), ("elsewhere", "Exact elsewhere")):
            if miss[field]:
                report.append(f"- {heading}")
                report.extend(f"  - {describe_cell(cell)}" for cell in miss[field])
        report.append("")
    report.extend(["", "## Uncovered cells with uncertainty", ""])
    for entry in result["uncovered"]:
        label = f" ({entry['label']})" if entry["label"] else ""
        report.append(f"### Table {entry['table'] or '(unnumbered)'}{label} ({entry['count']} uncovered)")
        report.append("")
        report.extend(f"- {describe_cell(cell)}" for cell in entry["examples"])
        if entry["examples"]:
            report.append("")
    return "\n".join(report).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="unpacked LaTeX source folder")
    parser.add_argument("--main", help="relative path to the main TeX file")
    parser.add_argument("--output", type=Path, help="table JSON destination (default stdout)")
    parser.add_argument("--compare", type=Path, help="read-only ground-truth database JSON")
    parser.add_argument("--arxiv", help="arXiv identifier, required with --compare")
    parser.add_argument("--report", type=Path, help="Markdown comparison destination (default stderr)")
    args = parser.parse_args(argv)
    if args.compare and not args.arxiv:
        parser.error("--compare requires --arxiv")
    if args.report and not args.compare:
        parser.error("--report requires --compare")
    outputs = [path.resolve() for path in (args.output, args.report) if path is not None]
    if len(set(outputs)) != len(outputs) or (args.compare and args.compare.resolve() in outputs):
        parser.error("output paths must be distinct and cannot overwrite the database")
    try:
        tables = extract(args.folder, args.main)
        output = json.dumps(dict(arxiv=args.arxiv, tables=tables), ensure_ascii=False, indent=2) + "\n"
        if args.compare:
            database = json.loads(args.compare.read_text(encoding="utf-8"))
            report = markdown_report(compare(tables, database["rows"], args.arxiv), args.arxiv)
            if args.report:
                args.report.write_text(report, encoding="utf-8")
            else:
                sys.stderr.write(report)
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(output, end="")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
