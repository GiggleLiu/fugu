#!/usr/bin/env python3
"""Compare two directories of fugu ground-truth snapshots."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path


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
    failures = ("fail", "no_answer")
    if old_status == "pass" and new_status in failures:
        return "Regressions"
    if old_status in failures and new_status == "pass":
        return "Fixed"
    if old_status != "info" and new_status == "info":
        return "Regressions"
    old_pull, new_pull = old["pull"], new["pull"]
    if (old_status == new_status and old_pull is not None and new_pull is not None
            and abs(old_pull - new_pull) > Decimal("0.5")):
        return "Moved"
    return None


def table_cell(score, key):
    value = score[key] if score is not None else None
    return "n/a" if value is None else str(value)


def render_report(old, new):
    lines = []
    sections = {title: [] for title in ("Regressions", "Fixed", "Moved", "New")}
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
                  for key in ("status", "pull", "calc") for score in (old_score, new_score)),
            ]
            if section == "Regressions":
                cells.append(
                    "mapping disappeared" if new_score is None
                    else "no longer judged" if new_score["status"] == "info" else ""
                )
            sections[section].append("| " + " | ".join(cell.replace("|", r"\|") for cell in cells) + " |")

    header = "| Element | ID | Old status | New status | Old pull | New pull | Old calc | New calc |"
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
