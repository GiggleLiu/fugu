#!/usr/bin/env python3
"""Validate the frozen pure ab initio scorecards and render the row-level summary, without solving."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
METHODS = {
    "hydrogen_analytic",
    "bound_state_qed",
    "dirac_fock",
    "dirac_fock_rpa",
    "ccsd",
    "ccsdt",
    "ccsd_response",
    "ccsd_perturbative_triples",
    "ea_eom_ccsd",
    "ea_eom_ccsdt",
    "ea_ccsd_response",
    "ea_ccsdt_response",
    "ea_eom_ccsd_triples",
    "ee_eom_ccsd",
    "ee_eom_ccsd_triples",
    "dea_eom_ccsd",
    "cbs_extrapolation",
    "dirac_bloch_qdt",
    "normal_mass_shift",
    "specific_mass_shift",
    "angular_algebra",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_rows():
    manifest = load(BASE / "observables.json")
    if {path.name for path in BASE.glob("*.scores.json")} != {
        f"{element}.scores.json" for element in manifest
    }:
        raise ValueError("ab initio scores and observables cover different elements")
    for element, targets in sorted(manifest.items()):
        solver = targets.get("solver", "ea")
        data = load(BASE / f"{element}.scores.json")
        rows = data["scores"]
        if solver == "hydrogen":
            ids = [entry["id"] for entry in targets.get("hydrogen", [])]
            if targets.get("observables"):
                raise ValueError(f"{element} hydrogen target must not use 'observables'")
        else:
            ids = [rid for group in targets.get("observables", {}).values() for rid in group]
            if targets.get("hydrogen"):
                raise ValueError(f"{element} non-hydrogen target must not use 'hydrogen'")
        if (not ids or data["element"] != element or len(ids) != len(set(ids))
                or sorted(ids) != sorted(row["id"] for row in rows)):
            raise ValueError(f"{element} has missing, extra or repeated score rows")
        if solver != "hydrogen" and len({row["basis"] for row in rows}) != 1:
            raise ValueError(f"{element} has inconsistent solver commands")
        references = {r["id"]: r for r in load(BASE.parent / f"{element}.json")["rows"]}
        for row in rows:
            ref = references[row["id"]]
            allowed_species = (targets["isotope"], element)
            if solver == "hydrogen":
                allowed_species = (targets["isotope"], element, "2H")
            valid_basis = (
                row["basis"].startswith(("transition ", "hyperfine ", "level "))
                if solver == "hydrogen"
                else row["basis"].startswith("dcb --cc ")
            )
            # serde_json and Python can parse a long decimal one ULP apart.
            # This checks serialization only. Score thresholds use the original sigma.
            if (row["id"] != row["row"] or row["class"] != "ab_initio"
                    or not valid_basis
                    or not row["method"] or set(row["method"]) - METHODS
                    or row.get("e1_source") == "stored_literature"
                    or not math.isfinite(row["calc"]) or not math.isfinite(row["reference"])
                    or any(row[k] != ref[k] for k in ("unit", "quantity"))
                    or abs(row["reference"] - ref["value"]) > math.ulp(ref["value"])
                    or ref["species"] not in allowed_species):
                raise ValueError(f"check ab initio mapping and reference for {row['id']}")
            sigma = ref["sigma"]
            if row["s_ref"] != (None if sigma is None else float(f"{sigma:.6g}")):
                raise ValueError(f"stale reference uncertainty for {row['id']}")
            status = "info"
            if row["judge"]:
                status = "pass" if abs(row["calc"] - row["reference"]) <= 3 * sigma else "fail"
            if row["status"] != status:
                raise ValueError(f"stale ab initio status for {row['id']}")
        yield element, solver, rows


def table_row(label, rows):
    counts = Counter(row["status"] for row in rows)
    errors = [100 * abs((r["calc"] - r["reference"]) / r["reference"])
              for r in rows if r["reference"]]
    median = f"{statistics.median(errors):.3f}" if errors else "n/a"
    return (f"| {label} | {len(rows)} | {counts['pass']} | {counts['fail']} | "
            f"{counts['info']} | {median} |")


def render():
    items = list(checked_rows())
    elements = {el: rows for el, _, rows in items}
    by_solver = defaultdict(list)
    quantities = defaultdict(list)
    all_rows = []
    for _, solver, rows in items:
        by_solver[solver].extend(rows)
        for row in rows:
            quantities[row["quantity"]].append(row)
            all_rows.append(row)
    lines = [
        "# Pure ab initio benchmark",
        "",
        "Zero-catalog first-principles benchmarks grouped by valence sector (`hydrogen`, `ea`, `dea`).",
        "See the [protocol](README.md) for the uniform basis settings and strict method allowlist.",
        "Counts and medians give each reference row equal weight, including repeat measurements.",
        "Relative errors omit zero references. Informational rows do not determine a pass.",
    ]
    for title, groups in (("Solver", by_solver), ("Element", elements), ("Quantity", quantities)):
        lines.extend([
            "",
            f"| {title} | Rows | Within 3σ | Outside 3σ | Info | Median absolute relative error (%) |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        lines.extend(table_row(name, rows) for name, rows in sorted(groups.items()))
        lines.append(table_row("Total", all_rows))
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    output = BASE / "SUMMARY.md"
    text = render()
    if parser.parse_args().check:
        if not output.exists() or output.read_text(encoding="utf-8") != text:
            raise SystemExit(
                "ab initio summary is stale. Run benchmarks/ground_truth/ab_initio/summary.py"
            )
    else:
        output.write_text(text, encoding="utf-8")
