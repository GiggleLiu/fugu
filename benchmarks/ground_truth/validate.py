#!/usr/bin/env python3
"""Check the ground-truth files in this directory. Standard library only.

Usage: python3 benchmarks/ground_truth/validate.py [FILE.json ...]
       python3 benchmarks/ground_truth/validate.py --freeze YYYY-MM-DD

Each row holds two independent readings of the same published number: `value`/`sigma`
(reader 1, numeric) and `printed` (reader 2, the string as the source prints it). The
check fails when the two disagree, when a required field is missing, or when an id repeats.

The database is frozen. MANIFEST.json stores the SHA-256 of every element file, and the
check fails when a file no longer matches it. `--freeze` rewrites the manifest and is run
only after a correction has been recorded in ERRATA.md.
"""
from decimal import Decimal
import hashlib
import json
import pathlib
import re
import sys

REQUIRED = ["id", "species", "quantity", "states", "value", "sigma", "unit", "kind",
            "convention", "source", "origin", "note", "printed"]
V2_FIELDS = ["theory_input", "conditions", "sigma_printed"]
KINDS = {"measured", "derived", "theory", "defined"}
ID_RE = re.compile(r"^[a-z0-9_.+\-]+$")


NUM = r"[-+]?\d[\d.]*(?:[eE][-+]?\d+)?"


def parse_printed(text):
    """Return (value, sigma) read from a printed string, or None when it has no leading number.

    Understands 13.89(21), 2.9 +- 0.2, 4.9 kHz +- 0.6 kHz, (2.0 +- 0.7) x10^-3, 1.8 x10^4 +- 1.3 x10^4,
    1 : 20538(342), 2pi x 7.481(15), digit groups separated by spaces or commas, a leading ~, |x| for a magnitude, a leading 'h x', and a bare 10^3.
    A power of ten belongs to the unit. sigma is None when the string carries no uncertainty.
    When a source prints two parts and no total, as in 47.24(12)(42) or 5.216 +- 0.006stat +- 0.013sys,
    sigma is their sum in quadrature.
    """
    s = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2248", "").replace("~", "")
    s = s.replace("\u00b1", "+-").replace("\u03c0", "pi").replace("\u00d7", "x")
    s = re.sub(r"2\s*pi\s*x", "", s).replace("|", "").strip()
    s = re.sub(r"^h\s*x\s*", "", s).lstrip("(").strip()
    s = re.sub(r"(?<=\d)(?:[ \u2009\u202f]|, ?)(?=\d{3}(?!\d))", "", s)
    s = re.sub(r"(?<=\d)[ \u2009\u202f](?=\d)", "", s)
    s = re.sub(r"^-\s+", "-", s)
    bare = re.match(r"10\^(-?\d+)", s)
    if bare:
        return 10.0 ** int(bare.group(1)), None
    m = re.match(r"(?:1\s*:\s*)?(" + NUM + r")(.*)", s)
    if not m:
        return None
    value, rest = m.groups()
    mant = re.split("[eE]", value)[0]
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    parts = []
    while True:  # 13.89(21), 47.24(12)(42), 61.8(4.0)stat (5.1)sys
        paren = re.match(r"\s*\(([\d.]+)\)\s*(?:stat|sys)?\.?", rest)
        if not paren:
            break
        digits = paren.group(1)
        parts.append(float(digits) if "." in digits else int(digits) * 10.0 ** (-decimals))
        rest = rest[paren.end():]
    if not parts:  # value [unit] +- sigma [unit] [+- sigma]
        first = True
        while True:
            pm = re.match(r"\s*\)?\s*([^+]*?)\s*\+-\s*(" + NUM + r")", rest)
            if not pm:
                break
            between, sig = pm.groups()
            after = rest[pm.end():]
            if first and re.match(r"x?\s*10\^", between.strip()) and not after.strip().startswith(between.strip()):
                return None  # powers of ten differ between value and sigma: not machine-checked
            parts.append(float(sig))
            rest, first = after, False
    if not parts:
        return float(value), None
    if len(parts) > 2:
        return None
    return float(value), parts[0] if len(parts) == 1 else (parts[0] ** 2 + parts[1] ** 2) ** 0.5


def close(a, b, rel=1e-12):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def load_total_uncertainties(here):
    totals = {}
    for path in sorted((here / "errata").glob("*.json")):
        totals.update(json.loads(path.read_text(), parse_float=Decimal).get("new_sigma", {}))
    return totals


def check_file(path, totals=None):
    if totals is None:
        totals = load_total_uncertainties(path.parent)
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
        # A power of ten that the source prints after the number must be the one kept in unit.
        ten_printed = re.findall(r"(?:x|\u00d7)\s*10\^\(?(-?\d+)\)?(?![\d.])", row["printed"].replace("\u2212", "-"))
        ten_unit = re.findall(r"(?<![\d.])10\^\(?(-?\d+)\)?(?![\d.])", (row["unit"] or "").replace("\u2212", "-"))
        if ten_printed and ten_printed[-1:] != ten_unit[:1]:
            errors.append(f"{rid}: unit {row['unit']!r} but printed {row['printed']!r}")
        # The printed row still contains the independently read statistical part.
        sigma = row["sigma"]
        if rid in totals:
            erratum = totals[rid]
            total = float(format(erratum["new_sigma"], ".3g"))
            if sigma != total:
                errors.append(f"{rid}: sigma {sigma} but the erratum gives {total}")
            sigma = float(erratum["old_sigma"])
        parsed = parse_printed(row["printed"])
        if parsed is None:
            unparsed.append(rid)
            continue
        pv, ps = parsed
        if not close(pv, float(row["value"])):
            errors.append(f"{rid}: value {row['value']} but printed {row['printed']!r}")
        # A quadrature sum is stored to four significant digits.
        if ps is not None and (sigma is None or not close(ps, sigma, 1e-3)):
            errors.append(f"{rid}: sigma {sigma} but printed {row['printed']!r}")
        if ps is None and sigma is not None:
            # The uncertainty is printed apart from the number. Its second reading is sigma_printed.
            apart = parse_printed(re.sub(r"^\s*(\u00b1|\+-)\s*", "", row.get("sigma_printed") or ""))
            if apart is None or not close(apart[0], sigma):
                errors.append(f"{rid}: sigma {sigma} has no matching second reading "
                              f"(printed {row['printed']!r}, sigma_printed {row.get('sigma_printed')!r})")
    return doc, errors, unparsed


def check_v2(row):
    """Checks added in schema version 2."""
    rid, errors = row.get("id"), []
    for key in V2_FIELDS:
        if key not in row:
            errors.append(f"{rid}: missing field {key}")
    ti = row.get("theory_input")
    if row.get("kind") == "derived" and not isinstance(ti, bool):
        errors.append(f"{rid}: a derived row needs theory_input true or false")
    if row.get("kind") != "derived" and ti is not None:
        errors.append(f"{rid}: theory_input must be null unless kind is derived")
    if row.get("conditions") is not None and not (isinstance(row["conditions"], str) and row["conditions"].strip()):
        errors.append(f"{rid}: conditions must be null or a non-empty string")
    return errors


def can_judge(row, exclusions=()):
    """A row may judge a calculation only if it is a measurement, or follows from measurements alone, and has an error bar."""
    if row.get("sigma") is None or row.get("id") in exclusions:
        return False
    return row.get("kind") == "measured" or (row.get("kind") == "derived" and row.get("theory_input") is False)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def element_files(here):
    # Database files are named by element symbol: Sr.json, Yb.json.
    return sorted(p for p in here.glob("*.json") if re.fullmatch(r"[A-Z][a-z]?\+?", p.stem))


def write_manifest(here, date):
    files = element_files(here)
    doc = {"frozen": date, "files": {p.name: {"sha256": sha256(p), "rows": len(json.loads(p.read_text())["rows"])}
                                     for p in files}}
    (here / "MANIFEST.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"MANIFEST.json written for {len(files)} files, frozen {date}")


def check_manifest(here, files):
    path = here / "MANIFEST.json"
    if not path.exists():
        return ["MANIFEST.json is missing"]
    listed, errors = json.loads(path.read_text())["files"], []
    for p in files:
        if p.name not in listed:
            errors.append(f"{p.name}: not in MANIFEST.json")
        elif listed[p.name]["sha256"] != sha256(p):
            errors.append(f"{p.name}: differs from the frozen copy. Record the correction in ERRATA.md, then run --freeze")
    for name in listed:
        if not (here / name).exists():
            errors.append(f"{name}: listed in MANIFEST.json but missing")
    return errors


def check_rows(files, exclusions, totals):
    """Print the row checks for each file. Return True if any file has an error."""
    failed = False
    for path in files:
        doc, errors, unparsed = check_file(path, totals)
        if doc.get("schema_version") != 2:
            errors.append(f"schema_version is {doc.get('schema_version')!r}, expected 2")
        for row in doc["rows"]:
            errors.extend(check_v2(row))
        kinds = {}
        for row in doc["rows"]:
            kinds[row.get("kind")] = kinds.get(row.get("kind"), 0) + 1
        judges = sum(1 for row in doc["rows"] if can_judge(row, exclusions))
        print(f"{path.name}: {len(doc['rows'])} rows {kinds}; {judges} can judge; {len(errors)} errors; "
              f"{len(unparsed)} printed strings without a leading number")
        for rid in unparsed:
            print(f"  not machine-checked: {rid}")
        for e in errors:
            print(f"  ERROR {e}")
        failed = failed or bool(errors)
    return failed


def main(argv):
    here = pathlib.Path(__file__).parent
    partial = json.loads((here / "partial_uncertainty.json").read_text())
    disputed = json.loads((here / "known_disagreements.json").read_text())["cannot_judge"]
    exclusions = partial.keys() | disputed.keys()
    totals = load_total_uncertainties(here)
    if argv[:1] == ["--freeze"]:
        if len(argv) != 2 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", argv[1]):
            print("usage: validate.py --freeze YYYY-MM-DD")
            return 2
        if check_rows(element_files(here), exclusions, totals):
            print("not frozen: fix the errors above first")
            return 1
        write_manifest(here, argv[1])
        return 0
    files = [pathlib.Path(a) for a in argv] or element_files(here)
    failed = check_rows(files, exclusions, totals)
    if not argv:
        errors = check_manifest(here, files)
        for e in errors:
            print(f"  ERROR {e}")
        failed = failed or bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
