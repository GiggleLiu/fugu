"""Inventory direct level and series selections against single-series labeling anchors.

This is an offline screen for domain risks. It does not identify the runtime solver.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def selected_n(operand, species, term, series):
    cmd = operand.get("cmd", [])
    if len(cmd) < 3 or cmd[1] != species:
        return None
    if cmd[0] == "level":
        match = re.fullmatch(r"(\d+)_" + re.escape(term), cmd[2])
        return int(match[1]) if match else None
    if cmd[0] == "series" and "--f" not in cmd:
        for key in ("l", "s", "j"):
            flag = "--" + key
            if flag not in cmd or float(cmd[cmd.index(flag) + 1]) != series[key]:
                return None
        match = re.match(r"\[n=(\d+)\]\.", operand["value"])
        if not match:
            raise ValueError(f"expected a principal-n selector in {operand}")
        return int(match[1])
    return None


def inventory(mqdt, species, term, mappings, scores):
    series = mqdt["single_series"][term]
    anchors = sorted(int(n) for n, _ in series["anchors"])
    counts = defaultdict(Counter)
    for row in mappings:
        for operand in (row, row.get("minus", {})):
            n = selected_n(operand, species, term, series)
            if n is None:
                continue
            if f"{n}_{term}" in mqdt["low_n_levels_cm"]:
                group = "catalog-entry"
            elif not anchors:
                group = "unknown"
            elif n < anchors[0]:
                group = "below"
            elif n > anchors[-1]:
                group = "above"
            else:
                group = "inside"
            counts[group, n][scores[row["id"]]["status"]] += 1
    return anchors, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species")
    parser.add_argument("terms", nargs="+")
    args = parser.parse_args()
    species = args.species
    database = ROOT / "benchmarks/ground_truth"
    element = species.lstrip("0123456789")
    mqdt = json.loads((ROOT / "atoms" / f"{species}.json").read_text())["mqdt"]
    mappings = json.loads((database / f"{element}.fugu.json").read_text())["mappings"]
    scores = json.loads((database / f"{element}.scores.json").read_text())["scores"]
    by_id = {s["id"]: s for s in scores}
    if len(by_id) != len(scores) or by_id.keys() != {row["id"] for row in mappings}:
        parser.error("score IDs must be unique and match the mappings")
    for term in args.terms:
        if term not in mqdt["single_series"]:
            parser.error(f"{species} has no single-series entry for {term}")
        anchors, counts = inventory(mqdt, species, term, mappings, by_id)
        print(species, term, "anchors", anchors)
        for group in sorted({g for g, _ in counts}):
            ns = sorted(n for g, n in counts if g == group)
            total = sum((counts[group, n] for n in ns), Counter())
            print(" ", group, ns, dict(sorted(total.items())))


if __name__ == "__main__":
    main()
