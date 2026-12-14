#!/usr/bin/env python3
"""Fit isotope shifts from the frozen ground-truth rows."""

import argparse
from collections import defaultdict
import hashlib
import json
from math import sqrt
import os
from pathlib import Path
import re
import subprocess
import tempfile

if __package__:
    from .ground_truth_map import FREQUENCY_HZ, Unreviewed, can_judge, catalog_energy_value, exact_state
else:
    from ground_truth_map import FREQUENCY_HZ, Unreviewed, can_judge, catalog_energy_value, exact_state

ROOT = Path(__file__).resolve().parents[1]
AMBIGUOUS = re.compile(
    r"not stated|not defined further|does not (?:state|define|write out)|"
    r"not written out explicitly|not spelled out|implied by the subscript|presumably nu", re.I
)
COMPONENT = re.compile(
    r"named hyperfine|hyperfine component position|between the measured hyperfine components", re.I
)
CENTROID = re.compile(r"cent(?:er|re) of gravity|centroid|hyperfine-free", re.I)
# The indexed operands are isotope arguments of a frequency, not state labels.
FREQUENCY = r"(?:nu|omega_0|f)"
OPERAND = rf"{FREQUENCY}(?:\s*\(\s*([^()]*)\s*\)|\s*\^{{([^{{}}]*)}}|_?([0-9]+|A'?))"
SUBTRACTION = re.compile(rf"{OPERAND}\s*-\s*{OPERAND}", re.I)


class FitExclusion(ValueError):
    def __init__(self, rule, reason):
        super().__init__(reason)
        self.rule = rule


def mass_tokens(text, element):
    symbol = re.escape(element.rstrip("+"))
    return tuple(int(a) for a in re.findall(rf"(?<!\w)(\d+)\s*{symbol}(?![a-zA-Z])", text))


def explicit_pair(text, element):
    """The ordered mass numbers of a pair label, when it names both masses."""
    symbol = re.escape(element.rstrip("+")) + r"\+?"
    token = rf"(\d+)(?:\s*{symbol})?"
    pair = re.search(rf"\bpair\s*\(?\s*{token}\s*(?:,|-|minus)\s*{token}\b", text, re.I)
    return tuple(map(int, pair.groups())) if pair else None


def transition_pair(row, element):
    """Return (subtrahend, minuend) from the frozen sign metadata."""
    convention = row.get("convention") or ""
    if not convention or AMBIGUOUS.search(convention):
        raise FitExclusion("sign", "the source does not state an unambiguous sign and observable")

    species = mass_tokens(row["species"], element)
    locator = row["source"]["locator"]
    pair = explicit_pair(convention, element) or explicit_pair(locator, element)
    indexed = re.search(r"\brow delta nu (\d+),(\d+)\b", locator, re.I)
    if pair is None and indexed:
        pair = tuple(map(int, indexed.groups()))
    match = SUBTRACTION.search(convention)
    if match:
        left, right = (
            next(value.strip() for value in match.groups()[i:i + 3] if value is not None)
            for i in (0, 3)
        )

        def mass(operand):
            number = re.match(r"^\d+", operand)
            if number:
                return int(number[0])
            # An ordered pair follows the same order as (A', A) or (A, A').
            if pair and left.lower() in ("a", "a'") and right.lower() in ("a", "a'"):
                return pair[0 if operand == left else 1]
            if operand.lower() in ("a", "a'", "isotope", "line", f"a{element.lower()}"):
                if species:
                    others = [a for a in species if a not in {
                        int(number[0]) for term in (left, right) if (number := re.match(r"^\d+", term))
                    }]
                    if len(others) == 1:
                        return others[0]
            return None

        b, a = mass(left), mass(right)
        if a is None and b is not None and pair:
            a = next((x for x in pair if x != b), None)
        if a is not None and b is not None and a != b:
            return a, b

    lower = convention.lower()
    # Reference forms where the source defines minuend minus reference.
    relative = re.search(
        r"referenced to (\d+)|center of gravity relative to (\d+)", lower
    )
    if relative and len(species) == 1:
        a = int(next(x for x in relative.groups() if x))
        return a, species[0]

    table_reference = re.search(r"table \w+ header delta nu\^\{aa'\} \(a=(\d+)\)", lower)
    if table_reference and "relative to" in lower and len(species) == 1:
        return int(table_reference[1]), species[0]

    # Subscript or pair forms with direction supplied by the convention.
    above = re.search(r"\((\d+) above (\d+)\)", lower)
    if above:
        return int(above[2]), int(above[1])
    if pair and ("j lighter isotope" in lower or "i the lighter and j the heavier" in lower):
        a, b = sorted(pair)
        return (b, a) if "j lighter isotope" in lower else (a, b)
    if lower.startswith("delta nu between ") and pair:
        labels = mass_tokens(convention.split(";")[0], element)
        if len(labels) >= 2 and set(labels[:2]) == set(pair):
            return labels[1], labels[0]

    # Signed upper-state shifts on optical lines use the ground as zero.
    # Barmes et al., PRL 111, 023007 (2013) (arXiv:1306.4368) Table I prints "85Rb-87Rb" = +131 533.2 kHz
    # for nu_cg(87Rb, 5S-7S) - nu_cg(85Rb, 5S-7S) (first token is subtrahend, second is minuend).
    # Scope this reversed-label convention to that verified source so other papers cannot invert silently.
    if re.match(r"upper \([^)]+\) state isotope shift labelled", lower):
        source_id = (row.get("source") or {}).get("identifier") or ""
        labels = mass_tokens(convention, element)
        if len(labels) == 2 and re.fullmatch(r"arXiv:1306\.4368(?:v\d+)?", source_id):
            return labels[0], labels[1]

    named = re.search(r"\b(deuterium|hydrogen|tritium) minus (deuterium|hydrogen|tritium)\b", lower)
    if named:
        masses = {"hydrogen": 1, "deuterium": 2, "tritium": 3}
        return masses[named[2]], masses[named[1]]

    raise FitExclusion("sign", "no supported ordered isotope difference in the convention")


def normalize_level(label, atom):
    family = atom["class"]
    label = re.sub(r"(?<=[A-Z])[°o](?=\d)", "", label.replace("′", "'"))
    label = re.sub(r"^\(([^()]+)\) ", r"\1 ", label)
    if family == "divalent":
        # Put the s configuration first, as expected by the mapping generator.
        label = re.sub(r"^(\d+[pdfghik])(\d+s) ", r"\2\1 ", label)
    else:
        label = re.sub(r"^(\d+)([spdfghik])(?=\d+/2$)", lambda m: m[1] + m[2].upper(), label)
        label = re.sub(r"^(\d+)\s+2(?=[A-Z])", r"\1^2", label)
        term = re.fullmatch(r"2([SPDFGHIK]\d+/2)", label)
        if term:
            anchors = atom["quantum_defects"]["low_n_anchors"]
            candidates = [
                state for state in anchors if re.fullmatch(r"\d+" + re.escape(term[1]), state)
            ]
            if candidates:
                label = min(candidates, key=lambda state: int(re.match(r"\d+", state)[0]))
    try:
        return exact_state(label, family)
    except Unreviewed:
        # Retain identified configurations outside the CLI's single-series state parser.
        if family == "divalent" and (
            re.fullmatch(r"(?:\d+[spdfghik]\d* *)+ (?:\d+[SPDFGHIK]\d+|\(J = \d+\))", label)
            or re.fullmatch(r"[A-Z][a-z]?\+ core \d+[spdfghik]\d+/2 nl", label)
        ):
            return label
        raise FitExclusion("state", f"cannot identify electronic level {label!r}") from None


def ground_level(atom):
    if atom["class"] == "divalent":
        energies = atom["mqdt"]["low_n_levels_cm"]
        return min(energies, key=lambda label: catalog_energy_value(energies[label]))
    anchors = atom["quantum_defects"]["low_n_anchors"]
    if anchors:
        return max(anchors, key=lambda label: catalog_energy_value(anchors[label]))
    return None


def prepare_row(row, element, atom):
    convention = row.get("convention") or ""
    states = row["states"]
    masses = mass_tokens(row["species"], element)
    named_component = COMPONENT.search(convention)
    odd_rule = re.search(r"odd isotopes", convention, re.I)
    row_is_centroid = CENTROID.search(convention.partition("this row:")[2])
    if any(re.search(r"\bF\s*'?\s*=", state) for state in states) or (
        named_component and not row_is_centroid and (not odd_rule or any(a % 2 for a in masses))
    ) or "between the measured hyperfine components" in convention.lower():
        raise FitExclusion("hyperfine", "resolved hyperfine component")
    if re.search(r"\bmJ\s*=.*\bcomponent\b", row.get("conditions") or "", re.I):
        raise FitExclusion("component", "specified Zeeman component at finite field")
    if not can_judge(row):
        raise FitExclusion("eligibility", "requires a measurement-only value with positive sigma")
    note = row.get("note") or ""
    if re.search(r"hyperfine centroid from second.order perturbation", note, re.I):
        raise FitExclusion("eligibility", "the hyperfine centroid uses a calculated second-order correction")
    a, b = transition_pair(row, element)
    if re.search(
        r"improved.precision values including the direct .* measurement.*correlated with each other"
        r"|^based on two measurements\b",
        note, re.I,
    ):
        raise FitExclusion("pooled", "combines isotope-pair measurements across holdout groups")
    if len(states) == 1 and re.match(r"upper \([^)]+\) state isotope shift labelled", convention, re.I):
        ground = ground_level(atom)
        if ground is None:
            raise FitExclusion("state", "no ground label for the upper-state shift")
        lower, upper = ground, normalize_level(states[0], atom)
    elif len(states) == 2:
        lower, upper = (normalize_level(label, atom) for label in states)
    else:
        raise FitExclusion("state", "requires two identifiable electronic levels")
    hz = FREQUENCY_HZ.get(row["unit"])
    if hz is None:
        raise FitExclusion("unit", f"no frequency conversion for {row['unit']!r}")
    factor = hz / FREQUENCY_HZ["MHz"]
    return {
        "id": row["id"], "lower": lower, "upper": upper, "iso_a": a, "iso_b": b,
        "mhz": row["value"] * factor, "sigma_mhz": row["sigma"] * factor,
        "value": row["value"], "sigma": row["sigma"], "unit": row["unit"], "convention": convention,
    }


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def catalog(atoms_dir):
    groups = defaultdict(list)
    for path in sorted(atoms_dir.glob("*.json")):
        atom = read_json(path)
        if isinstance(atom, dict) and isinstance(atom.get("species"), str):
            groups[re.sub(r"^\d+", "", atom["species"])].append(atom)
    return {
        element: max(atoms, key=lambda atom: (atom.get("natural_abundance") or {}).get("value", 0))
        for element, atoms in groups.items()
    }


def run_fit(binary, rows_path, holdout=()):
    command = [str(binary), "fit-isotope-shifts", str(rows_path), "--json"]
    if holdout:
        command.extend(["--holdout", ",".join(holdout)])
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode:
        raise ValueError(completed.stderr.strip() or f"fit exited with status {completed.returncode}")
    return json.loads(completed.stdout)


def fit_quality(fit):
    ratio = None
    if fit is None:
        statement = "No eligible rows. Chi-square, degrees of freedom and Birge ratio are unavailable."
    else:
        chi2, dof = fit["chi2"], fit["dof"]
        ratio = sqrt(chi2 / dof) if dof else None
        ratio_text = f"{ratio:.8g}" if ratio is not None else "undefined with zero degrees of freedom"
        statement = f"Chi-square {chi2:.8g}, degrees of freedom {dof}, Birge ratio {ratio_text}."
    scale = max(1.0, ratio or 0.0)
    if scale > 1.0:
        statement += " Prediction uncertainties are multiplied by the Birge ratio."
    return {"birge_ratio": ratio, "prediction_sigma_scale": scale, "statement": statement}


def build(binary, database, atoms_dir, out, work):
    manifest = read_json(database / "MANIFEST.json")
    nuclear_digest = hashlib.sha256((atoms_dir / "nuclear.json").read_bytes()).hexdigest()
    atoms = catalog(atoms_dir)
    groups = {}
    legacy_files = set()
    for filename in sorted(manifest["files"]):
        species = Path(filename).stem
        source_rows = [row for row in read_json(database / filename)["rows"] if row["quantity"] == "isotope_shift"]
        if not source_rows:
            continue
        if species not in atoms:
            raise ValueError(f"No catalog species for ground-truth file {filename}")
        atom = atoms[species]
        group_key = species
        group = groups.setdefault(group_key, {
            "z": atom["Z"]["value"], "grounds": {}, "rows": [], "excluded": defaultdict(list),
        })
        symbol = re.sub(r"[\d+-]+$", "", species)
        if species != symbol:
            legacy_files.add(f"{symbol}.json")
        ground = ground_level(atom)
        if ground is not None:
            group["grounds"][species] = ground
        for row in source_rows:
            try:
                group["rows"].append({"species": species, **prepare_row(row, species, atom)})
            except FitExclusion as error:
                group["excluded"][error.rule].append({
                    "species": species, "id": row["id"], "reason": str(error),
                })

    records = {}
    for species, group in sorted(groups.items()):
        rows, omitted = group["rows"], group["excluded"]
        filename = f"{species}.json"
        payload = {"z": group["z"], "grounds": group["grounds"], "rows": rows}
        rows_path = work / filename
        write_json(rows_path, payload)
        try:
            result = run_fit(binary, rows_path) if rows else {"fit": None}
        except ValueError as error:
            raise ValueError(f"{species}: {error}") from error
        quality = fit_quality(result["fit"])
        record = {
            "schema": "isotope-shifts-v2", "element": species, "database_freeze": manifest["frozen"],
            "nuclear_sha256": nuclear_digest, **payload,
            "excluded": dict(sorted(omitted.items())), "fit": result["fit"], "fit_quality": quality,
            "masses_u": result.get("masses_u", {}), "r2_prior_fm2": result.get("r2_prior_fm2", {}),
        }
        if not rows:
            record["reason"] = "no eligible isotope-shift rows"
        records[filename] = record
        counts = ", ".join(f"{rule}={len(entries)}" for rule, entries in sorted(omitted.items()))
        print(f"{species}: {len(rows)} used, {counts or 'none excluded'}. {quality['statement']}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    for filename, record in records.items():
        write_json(out / filename, record)
    for filename in sorted(legacy_files - records.keys()):
        old_path = out / filename
        if old_path.is_file() and read_json(old_path).get("schema") == "isotope-shifts-v2":
            old_path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    parser.add_argument("--fugu", type=Path, default=target / "release/fugu")
    parser.add_argument("--out", type=Path, default=ROOT / "atoms/isotope_shifts")
    parser.add_argument("--check", action="store_true", help="verify that regeneration makes no changes")
    parser.add_argument("--work-dir", type=Path, help="retain CLI input files in this directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="fugu-isotope-shifts-") as temporary:
        work = args.work_dir or Path(temporary) / "inputs"
        work.mkdir(parents=True, exist_ok=True)
        out = Path(temporary) / "check" if args.check else args.out
        build(args.fugu.resolve(), ROOT / "benchmarks/ground_truth", ROOT / "atoms", out, work)
        if args.check:
            expected = {p.name: p.read_bytes() for p in out.glob("*.json")}
            checked = {p.name: p.read_bytes() for p in args.out.glob("*.json")}
            changed = sorted(name for name in expected.keys() | checked.keys()
                             if expected.get(name) != checked.get(name))
            if changed:
                parser.exit(1, f"Stale isotope-shift files (run make isotope-shifts): {', '.join(changed)}\n")
            print(f"Isotope-shift fits: {len(expected)} generated files match")


if __name__ == "__main__":
    main()
