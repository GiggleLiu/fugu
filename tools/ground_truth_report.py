#!/usr/bin/env python3
"""Compare two directories of fugu ground-truth snapshots."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
from statistics import median
import sys

# Permit both direct script invocation and imports by the offline tests.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.ground_truth_map import FREQUENCY_HZ, HZ_PER_MHZ


def load_snapshots(directory):
    snapshots = {}
    for path in sorted(directory.iterdir()):
        if path.name.endswith(".scores.json"):
            snapshot = json.loads(path.read_text(encoding="utf-8"), parse_float=Decimal)
            snapshots[snapshot["element"]] = {score["id"]: score for score in snapshot["scores"]}
    return snapshots


def summarize(scores):
    counts = Counter(score["status"] for score in scores.values())
    return ", ".join(
        f"{counts[status]} {status.replace('_', ' ')}"
        for status in ("pass", "fail", "no_answer", "info")
    )


def classify(old, new):
    if old is None:
        return "New"
    if new is None:
        return "Regressions"
    old_status, new_status = old["status"], new["status"]
    if old_status == "pass" and new_status == "fail":
        return "Regressions"
    if old_status == "fail" and new_status == "pass":
        return "Improvements"
    if old["calc"] is not None and new["calc"] is None:
        return "Regressions"
    if old_status != "info" and new_status == "info":
        return "Regressions"
    if old["calc"] is None and new["calc"] is not None:
        return "Improvements"
    old_r, new_r = old.get("r"), new.get("r")
    if old_status == new_status == "fail" and old_r is not None and new_r is not None:
        if new_r > old_r * Decimal("1.10"):
            return "Regressions"
        if old_r > new_r * Decimal("1.10"):
            return "Improvements"
    return None


def absolute_miss(score):
    unit = (score["unit"] or "").partition(",")[0]
    miss = Decimal(score["absolute_miss"])
    if unit in FREQUENCY_HZ:
        return "MHz", miss * FREQUENCY_HZ[unit] / HZ_PER_MHZ
    if score["reference"] != 0:
        return "%", 100 * miss / abs(score["reference"])
    return None


def distance_table(snapshots):
    quantities = defaultdict(list)
    for scores in snapshots.values():
        for score in scores.values():
            if "quantity" not in score:
                continue
            rows = quantities[score["quantity"]]
            if score["judge"] and score.get("r") is not None:
                rows.append(score)

    yield "| Quantity | N | Median r | Within 1 | Within 3 | Within 10 | Median absolute miss |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for quantity, rows in sorted(quantities.items()):
        distances = [score["r"] for score in rows]
        n = len(distances)
        middle = f"{float(median(distances)):.6g}" if distances else "n/a"
        cells = [quantity, str(n), middle]
        for threshold in (1, 3, 10):
            count = sum(r <= threshold for r in distances)
            cells.append(f"{count / n:.1%}" if n >= 10 else str(count))

        misses = defaultdict(list)
        for score in rows:
            result = absolute_miss(score)
            if result is not None:
                unit, value = result
                misses[unit].append(value)
        medians = [
            f"{float(median(misses[unit])):.6g}{suffix}"
            for unit, suffix in (("MHz", " MHz"), ("%", "%")) if unit in misses
        ]
        cells.append(", ".join(medians) or "n/a")
        yield "| " + " | ".join(cells) + " |"


def table_cell(score, key):
    value = score.get(key) if score is not None else None
    return "n/a" if value is None else str(value)


def render_report(old, new):
    lines = []
    sections = {title: [] for title in ("Regressions", "Improvements", "New")}
    for element in sorted(old.keys() | new.keys()):
        before, after = old.get(element, {}), new.get(element, {})
        lines.append(f"{element}: {summarize(after)}; was {summarize(before)}")
        for mapping_id in sorted(before.keys() | after.keys()):
            old_score, new_score = before.get(mapping_id), after.get(mapping_id)
            section = classify(old_score, new_score)
            if section is None:
                continue
            cells = [
                element, mapping_id,
                *(table_cell(score, key)
                  for key in ("status", "r", "calc") for score in (old_score, new_score)),
            ]
            if section == "Regressions":
                cells.append(
                    "mapping disappeared" if new_score is None
                    else "value lost" if old_score["calc"] is not None and new_score["calc"] is None
                    else "no longer judged" if new_score["status"] == "info" else ""
                )
            sections[section].append("| " + " | ".join(cell.replace("|", r"\|") for cell in cells) + " |")

    lines.extend(["", "## Distance by quantity", ""])
    lines.extend(distance_table(new))
    lines.append("")
    lines.append("Counts are shown for N below 10. A percent miss requires a nonzero reference.")
    header = "| Element | ID | Old status | New status | Old r | New r | Old calc | New calc |"
    separator = "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |"
    for title, rows in sections.items():
        lines.extend(["", f"## {title}", ""])
        if not rows:
            lines.append("No regressions." if title == "Regressions" else "None.")
            continue
        if title == "Regressions":
            lines.extend([header + " Reason |", separator + " --- |"])
        else:
            lines.extend([header, separator])
        lines.extend(rows)
    lines.extend(["", "## New elements", ""])
    lines.extend([f"- {element}" for element in sorted(new.keys() - old.keys())] or ["None."])
    return "\n".join(lines).lstrip("\n"), bool(sections["Regressions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old_dir", type=Path)
    parser.add_argument("new_dir", type=Path)
    args = parser.parse_args()
    try:
        old = load_snapshots(args.old_dir)
        new = load_snapshots(args.new_dir)
    except (OSError, ValueError) as err:
        parser.error(str(err))
    report, has_regressions = render_report(old, new)
    print(report)
    return int(has_regressions)


if __name__ == "__main__":
    raise SystemExit(main())
