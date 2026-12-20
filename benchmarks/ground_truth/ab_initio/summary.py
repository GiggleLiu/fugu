#!/usr/bin/env python3
"""Validate the frozen EA scorecards and render the row-level summary, without solving."""

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent
METHODS = {"ea_eom_ccsd", "ea_ccsd_response"}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_rows():
    manifest = load(BASE / "observables.json")
    if {path.name for path in BASE.glob("*.scores.json")} != {
        f"{element}.scores.json" for element in manifest
    }:
        raise ValueError("EA scores and observables cover different elements")
    for element, targets in sorted(manifest.items()):
        data = load(BASE / f"{element}.scores.json")
        rows = data["scores"]
        ids = [rid for group in targets["observables"].values() for rid in group]
        if (not ids or data["element"] != element or len(ids) != len(set(ids))
                or sorted(ids) != sorted(row["id"] for row in rows)):
            raise ValueError(f"{element} has missing, extra or repeated score rows")
        if len({row["basis"] for row in rows}) != 1:
            raise ValueError(f"{element} has inconsistent solver commands")
        references = {r["id"]: r for r in load(BASE.parent / f"{element}.json")["rows"]}
        for row in rows:
            ref = references[row["id"]]
            # serde_json and Python can parse a long decimal one ULP apart.
            # This checks serialization only. Score thresholds use the original sigma.
            if (row["id"] != row["row"] or row["class"] != "ab_initio"
                    or not row["basis"].startswith("dcb --cc ")
                    or not row["method"] or set(row["method"]) - METHODS
                    or not math.isfinite(row["calc"]) or not math.isfinite(row["reference"])
                    or any(row[k] != ref[k] for k in ("unit", "quantity"))
                    or abs(row["reference"] - ref["value"]) > math.ulp(ref["value"])
                    or ref["species"] not in (targets["isotope"], element)):
                raise ValueError(f"check EA mapping and reference for {row['id']}")
            sigma = ref["sigma"]
            if row["s_ref"] != (None if sigma is None else float(f"{sigma:.6g}")):
                raise ValueError(f"stale reference uncertainty for {row['id']}")
            status = "info"
            if row["judge"]:
                status = "pass" if abs(row["calc"] - row["reference"]) <= 3 * sigma else "fail"
            if row["status"] != status:
                raise ValueError(f"stale EA status for {row['id']}")
        yield element, rows


def table_row(label, rows):
    counts = Counter(row["status"] for row in rows)
    errors = [100 * abs((r["calc"] - r["reference"]) / r["reference"])
              for r in rows if r["reference"]]
    median = f"{statistics.median(errors):.3f}" if errors else "n/a"
    return (f"| {label} | {len(rows)} | {counts['pass']} | {counts['fail']} | "
            f"{counts['info']} | {median} |")


def render():
    elements = dict(checked_rows())
    quantities = defaultdict(list)
    all_rows = []
    for rows in elements.values():
        for row in rows:
            quantities[row["quantity"]].append(row)
            all_rows.append(row)
    lines = [
        "# EA-EOM-CCSD benchmark",
        "",
        "This small basis tests reproducibility. See the [protocol](README.md) for its limits.",
        "Counts and medians give each reference row equal weight, including repeat measurements.",
        "Relative errors omit zero references. Informational rows do not determine a pass.",
    ]
    for title, groups in (("Element", elements), ("Quantity", quantities)):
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
            raise SystemExit("EA summary is stale. Run benchmarks/ground_truth/ab_initio/summary.py")
    else:
        output.write_text(text, encoding="utf-8")
