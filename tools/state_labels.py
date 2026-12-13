"""Rule-based parsing of the frozen atomic-state notation."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import re

ORBITALS = "spdfghiklmnoqrtuvwxyz"
L_LETTERS = ORBITALS.upper()
ANGULAR = r"(?:\d+(?:/\d+)?|[jJ])"
JS = rf"{ANGULAR}(?:\s*,\s*{ANGULAR})*"
ORBITAL = rf"(?P<n>[1-9]\d*|n)(?P<orbital>[{ORBITALS}])"
SHELL = re.compile(rf"{ORBITAL}(?P<occupation>\d+(?![\d{ORBITALS}]))?")
TERM = re.compile(
    rf"(?P<multiplicity>\d+)?(?P<L>[{L_LETTERS}])?(?P<odd>[o°*]?)"
    rf"(?:\[(?P<K>{ANGULAR})\])?\s*(?P<J>{JS})?(?P<final_odd>[o°*]?)"
)
SHORTHAND = re.compile(
    rf"(?P<n>[1-9]\d*|n)\s*(?:(?:\^\s*|\s+)(?P<mult>\d+)\s*)?"
    rf"(?P<orbital>[{ORBITALS}{L_LETTERS}])(?P<odd>[o°*]?)\s*(?P<J>{JS})?"
)
PREFIX = re.compile(r"(?:(?P<mass>\d+))?(?P<symbol>[A-Z][a-z]?)"
                    r"(?P<charge>\d*\+|\s+I{2,4}(?=\s|$))?(?=\s|$)")
EFFECTIVE = re.compile(r"\|?\s*(?:nu|ν)(?:_Fc\s*=\s*(?P<Fc>[\d/]+))?"
                       r"\s*=\s*(?P<nu>\d+(?:\.\d+)?)\s*(?:,\s*(?P<fields>.*?))?>?")
F_FIELD = re.compile(r"(?:\(|\||(?<=\s))[fF]['′]*\s*=\s*(?P<F>[\d/]+)")
PROJECTION = re.compile(r"(?i)^m([FJ])?\s*=\s*((?:\+-|[+−±-])?[\d/]+)$")
J_FIELD = re.compile(r"J\s*=\s*([\d/]+)")


@dataclass(frozen=True)
class Shell:
    n: int | None
    orbital: str
    occupation: int = 1


@dataclass(frozen=True)
class State:
    label: str
    core: str | None = None
    configuration: tuple[Shell, ...] = ()
    n: int | None = None
    nu: float | None = None
    l: int | None = None
    multiplicity: int | None = None
    L: str | None = None
    J: str | None = None
    F: str | None = None
    K: str | None = None
    parity: str | None = None
    isotope: str | None = None
    qualifier: str | None = None
    core_F: str | None = None
    components: tuple["State", ...] = ()
    relation: str | None = None


def normalize_qualifier(value):
    parts = []
    for part in value.strip(" (),|<>").split(","):
        part = part.strip()
        if not part:
            continue
        projection = PROJECTION.fullmatch(part)
        if projection:
            suffix, number = projection.groups()
            part = "m" + (suffix or "").upper() + "=" + number.replace("−", "-")
        parts.append(part)
    return ", ".join(parts) or None


def take_configuration(value):
    """Read orbital tokens. A digit run before the next orbital belongs to its n."""
    value = re.sub(r"^\(([^()]+)\)(?=\s|$)", r"\1", value)
    shells = []
    while match := SHELL.match(value):
        number, orbital, occupation = match.groups()
        shells.append(Shell(None if number == "n" else int(number), orbital, int(occupation or 1)))
        value = value[match.end():].lstrip(" .")
    return tuple(shells), value


def term_fields(match):
    fields = match.groupdict()
    return {
        "multiplicity": int(fields["multiplicity"]) if fields["multiplicity"] else None,
        "L": fields["L"],
        "K": fields["K"],
        "J": re.sub(r"\s", "", fields["J"]) if fields["J"] else None,
    }


def effective_state(label, value):
    match = EFFECTIVE.fullmatch(value)
    if not match:
        return None
    fields = match["fields"] or ""
    angular = re.search(r"(?:^|,\s*)([lL])\s*=\s*(\d+)(?=\s*(?:,|$))", fields)
    l = int(angular[2]) if angular else None
    term = L_LETTERS[l] if angular and angular[1] == "L" and l < len(L_LETTERS) else None
    f = re.search(r"(?:^|,\s*)F\s*=\s*([\d/]+)", fields)
    explicit = re.search(r"\bl\s*=\s*(odd|even)", fields)
    parity = explicit[1] if explicit else (("odd" if l % 2 else "even") if l is not None else None)
    return State(label, nu=float(match["nu"]), l=l, L=term, F=f[1] if f else None,
                 core_F=match["Fc"], parity=parity)


def parse_state(label, *, ground_n=None):
    """Return a State, or None when a label does not identify a state."""
    return _parse_state(label.strip(), ground_n)


def _parse_state(label, ground_n):
    value = label.replace("−", "-").replace("′", "'").strip()
    if state := effective_state(label, value):
        return state
    circular = re.fullmatch(r"([1-9]\d*)C(?:\s*\(n=\1,\s*l=\|m\|=(\d+)\))?", value)
    if circular:
        n = int(circular[1])
        if circular[2] is None or int(circular[2]) == n - 1:
            return State(label, n=n, l=n - 1, parity="odd" if n % 2 == 0 else "even",
                         qualifier="circular")
    for delimiter, relation in (
        (r"\s+\+\s+", "pair"), (r"\s+/\s+", "alternatives"),
        (r"\s+-\s+|(?<=[\w)>])-(?=[\d(n])", "transition"),
        (r"\s*↔\s*|\s+to\s+", "transition"),
    ):
        pieces = re.split(delimiter, value)
        if len(pieces) > 1:
            if relation == "transition":
                # An interval may spell out the second F but share the electronic state.
                base = F_FIELD.split(pieces[0], maxsplit=1)[0].rstrip(" (|")
                pieces = [base + " " + p if re.match(r"^F'*\s*=", p) else p for p in pieces]
            parts = tuple(_parse_state(piece.strip(), ground_n) for piece in pieces)
            if all(part is not None for part in parts):
                return State(label, components=parts, relation=relation)
    parameter = re.fullmatch(r"delta(?:\d+|\s*\(constant\))", value)
    if parameter:
        return State(label, qualifier=parameter[0])
    threshold = re.fullmatch(r"(.+?)\s+limit\s+\(([A-Z][a-z]?\d*\+) ground state\)", value)
    if threshold and (state := _parse_state(threshold[1], ground_n)):
        return replace(state, label=label, core=threshold[2], qualifier="limit")
    core = isotope = None
    prefix = PREFIX.match(value)
    if prefix and (prefix["charge"] or prefix.end() < len(value)):
        species = prefix["symbol"]
        charge = (prefix["charge"] or "").strip()
        if charge.startswith("I"):
            ion = len(charge) - 1
            charge = (str(ion) if ion > 1 else "") + "+"
        core = species + charge if charge else None
        isotope = prefix["mass"] + species + charge if prefix["mass"] else None
        value = value[prefix.end():].strip()
    if value.lower() in {"limit", "ground state", "ionization limit"} and (core or isotope):
        return State(label, core=core, isotope=isotope, qualifier=value.lower())
    if core and re.fullmatch(r"(?:ion )?core(?: ground state, .+| \([^()]+\))", value):
        return State(label, core=core, isotope=isotope, qualifier=value)
    f = F_FIELD.search(value)
    F = None
    qualifier = None
    if f:
        F = f["F"]
        qualifier = normalize_qualifier(value[f.end():])
        value = value[:f.start()].rstrip(" (|")
    else:
        suffix = re.search(
            r"\s*(\((?!J\s*=)[^()]+\)|\bseries(?:\s+\(.*\))?|"
            r"\bm[FJ]?\s*=\s*(?:\+-|[+±-])?[\d/]+|"
            r"\|m\|\s*=\s*[\d/]+|\|[\d/]+_[A-Z]>)\s*$", value, flags=re.I,
        )
        if suffix and suffix.start():
            qualifier = suffix[1] if suffix[1].startswith("|") else normalize_qualifier(suffix[0])
            value = value[:suffix.start()].rstrip()
    # A single-electron j specifies its shell. A core j may precede a second shell.
    coupled = re.fullmatch(rf"({ORBITAL})\d+/\d+\s+(.+)", value)
    if coupled:
        inner, _ = take_configuration(coupled[1])
        outer = _parse_state(coupled[4], ground_n)
        if outer and outer.configuration and not outer.components:
            return replace(outer, label=label, core=core, isotope=isotope,
                           configuration=inner + outer.configuration, F=F, qualifier=qualifier,
                           multiplicity=None, L=None, parity=None)

    j_only = re.search(r"\s*\(\s*J\s*=\s*[\d/]+\s*\)$", value)
    j_override = J_FIELD.search(j_only[0])[1] if j_only else None
    if j_only:
        value = value[:j_only.start()].rstrip()
    shells, rest = take_configuration(value)
    fields = {}
    if not shells or rest.startswith("/"):
        # The terminal digits belong to j when followed by a fraction bar.
        jj = re.fullmatch(rf"(.*[{ORBITALS}])\s*(\d+/\d+)", value)
        if jj:
            shells, rest = take_configuration(jj[1])
            if shells and not rest:
                fields["J"] = jj[2]
    explicit_odd = False
    term = TERM.fullmatch(rest)
    if shells and (not rest or (term and (term["L"] or term["K"]))):
        if term:
            fields.update({key: val for key, val in term_fields(term).items() if val is not None})
            explicit_odd = bool(term["odd"] or term["final_odd"])
        if (len(shells) == 1 and shells[0].occupation == 2 and fields.get("L") == shells[0].orbital.upper()
                and "multiplicity" not in fields and "/" in (fields.get("J") or "")):
            # In e.g. "3d2 D5/2" the 2 belongs to the term: d² cannot give half-integral J.
            shells = (replace(shells[0], occupation=1),)
            fields["multiplicity"] = 2
        if len(shells) == 1 and not fields.get("L") and shells[-1].occupation == 1:
            fields.update(L=shells[-1].orbital.upper(), multiplicity=2)
    else:
        short = SHORTHAND.fullmatch(value)
        ambiguous = TERM.fullmatch(value)
        mult = ambiguous["multiplicity"] if ambiguous else None
        j = ambiguous["J"] if ambiguous else None
        ls_term = (mult is None or j and mult in {"1", "2", "3", "4", "5"} and
                   ("/" not in j or mult == "2" and ground_n != 1))
        if ambiguous and (ambiguous["K"] or ambiguous["L"] and ls_term):
            shells = ()
            fields = term_fields(ambiguous)
            explicit_odd = bool(ambiguous["odd"] or ambiguous["final_odd"])
        elif short:
            number, mult, orbital, odd, j = short.groups()
            shells = (Shell(None if number == "n" else int(number), orbital.lower()),)
            fields = {"multiplicity": int(mult or 2), "L": orbital.upper(),
                      "J": re.sub(r"\s", "", j) if j else None}
            explicit_odd = bool(odd)
        else:
            return None
    if j_override:
        fields["J"] = j_override
    parity = "odd" if explicit_odd else None
    if shells:
        shell = shells[-1]
        l = ORBITALS.index(shell.orbital)
        parity = parity or ("odd" if sum(ORBITALS.index(s.orbital) * s.occupation
                                         for s in shells) % 2 else "even")
        n = shell.n
    else:
        l = n = None
    return State(label, core, shells, n, l=l, F=F, parity=parity, isotope=isotope,
                 qualifier=qualifier, **fields)


def pattern(label):
    """Group unparsed spellings with the same syntax but different numbers."""
    return re.sub(r"\d+(?:[./]\d+)?", "#", " ".join(label.split()))


def coverage(rows, *, ground_n=None):
    """Count fully parsed rows and distinct rows containing each unparsed pattern."""
    counts = Counter()
    parsed = total = 0
    for row in rows:
        total += 1
        missed = {pattern(label) for label in row["states"]
                  if parse_state(label, ground_n=ground_n) is None}
        counts.update(missed)
        parsed += not missed
    return parsed, total, dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))
