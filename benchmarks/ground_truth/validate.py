#!/usr/bin/env python3
"""Check the ground-truth files in this directory. Standard library only.

Usage: python3 benchmarks/ground_truth/validate.py [FILE.json ...]

Each row holds two independent readings of the same published number: `value`/`sigma`
(reader 1, numeric) and `printed` (reader 2, the string as the source prints it). The
check fails when the two disagree, when a required field is missing, or when an id repeats.
"""
import json
import pathlib
import re
import sys

REQUIRED = ["id", "species", "quantity", "states", "value", "sigma", "unit", "kind",
            "convention", "source", "origin", "note", "printed"]
KINDS = {"measured", "derived", "theory", "defined"}
ID_RE = re.compile(r"^[a-z0-9_.+\-]+$")


def parse_printed(text):
    """Return (value, sigma) read from a printed string, or None when it has no leading number.

    Understands 13.89(21), 2.9 +- 0.2, (2.0 +- 0.7) x10^-3, 1 : 20538(342), 2pi x 7.481(15),
    digit groups separated by spaces, a leading ~, and a bare 10^3. A power of ten belongs to the unit.
    """
    s = text.replace("−", "-").replace("–", "-").replace("≈", "").replace("~", "")
    s = s.replace("2pi x", "").strip().lstrip("(").strip()
    s = re.sub(r"(?<=\d) (?=\d)", "", s)
    s = re.sub(r"^-\s+", "-", s)
    bare = re.match(r"10\^(-?\d+)", s)
    if bare:
        return 10.0 ** int(bare.group(1)), None
    m = re.match(r"(?:1\s*:\s*)?(-?\d[\d.]*)\s*(?:\(([\d.]+)\)|\+-\s*([\d.]+))?", s)
    if not m:
        return None
    value, paren, pm = m.groups()
    sigma = None
    if pm:
        sigma = float(pm)
    elif paren:
        decimals = len(value.split(".")[1]) if "." in value else 0
        sigma = float(paren) if "." in paren else int(paren) * 10.0 ** (-decimals)
    return float(value), sigma


def close(a, b):
    return abs(a - b) <= 1e-12 * max(abs(a), abs(b), 1e-300)


def check_file(path):
    doc = json.loads(path.read_text())
    errors, unparsed, seen = [], [], set()
    for row in doc["rows"]:
        rid = row.get("id", "<no id>")
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            errors.append(f"{rid}: missing {missing}")
            continue
        if rid in seen:
            errors.append(f"{rid}: duplicate id")
        seen.add(rid)
        if not ID_RE.match(rid):
            errors.append(f"{rid}: id has characters outside a-z 0-9 _ . + -")
        if row["kind"] not in KINDS:
            errors.append(f"{rid}: kind {row['kind']!r}")
        src = row["source"]
        if not all(src.get(k) for k in ("citation", "identifier", "locator")):
            errors.append(f"{rid}: source needs citation, identifier and locator")
        if row["sigma"] is not None and not row["sigma"] > 0:
            errors.append(f"{rid}: sigma must be positive or null")
        parsed = parse_printed(row["printed"])
        if parsed is None:
            unparsed.append(rid)
            continue
        pv, ps = parsed
        if not close(pv, float(row["value"])):
            errors.append(f"{rid}: value {row['value']} but printed {row['printed']!r}")
        if ps is not None and (row["sigma"] is None or not close(ps, row["sigma"])):
            errors.append(f"{rid}: sigma {row['sigma']} but printed {row['printed']!r}")
    return doc, errors, unparsed


def main(argv):
    here = pathlib.Path(__file__).parent
    # Database files are named by element symbol: Sr.json, Yb.json.
    files = [pathlib.Path(a) for a in argv] or sorted(
        p for p in here.glob("*.json") if re.fullmatch(r"[A-Z][a-z]?", p.stem))
    failed = False
    for path in files:
        doc, errors, unparsed = check_file(path)
        kinds = {}
        for row in doc["rows"]:
            kinds[row.get("kind")] = kinds.get(row.get("kind"), 0) + 1
        print(f"{path.name}: {len(doc['rows'])} rows {kinds}; {len(errors)} errors; "
              f"{len(unparsed)} printed strings without a leading number")
        for rid in unparsed:
            print(f"  not machine-checked: {rid}")
        for e in errors:
            print(f"  ERROR {e}")
        failed = failed or bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
