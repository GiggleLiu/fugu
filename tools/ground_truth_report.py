#!/usr/bin/env python3
"""Compare ground-truth snapshots or generate their coverage and accuracy summary."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
from statistics import median

if __package__:
    from .ground_truth_map import UNIT_FACTORS, Unreviewed, unit_factor
else:
    from ground_truth_map import UNIT_FACTORS, Unreviewed, unit_factor

ABSOLUTE_QUANTITIES = json.loads(
    Path(__file__).with_name("ground_truth_miss.json").read_text(encoding="utf-8")
)
BAND_HEADERS = ("<1e-6", "1e-6–<1e-4", "1e-4–<1e-2", "1e-2–1e-1", ">1e-1")
MISS_HEADERS = ("Median miss", *BAND_HEADERS, "Other units")
MISS_LEGEND = (
    "Median miss is the absolute error divided by the reference magnitude (rel) "
    "for judged answers with a nonzero reference. "
    "For quantities listed in `tools/ground_truth_miss.json`, it is an absolute miss (abs) "
    "in one common unit, including answers with a zero reference. "
    "Other units counts judged answers excluded from the absolute median because their units "
    "could not be converted. The five band columns count relative misses."
)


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


def relative_miss_band(miss):
    for index, edge in enumerate((1e-6, 1e-4, 1e-2)):
        if miss < edge:
            return index
    return 3 if miss <= 1e-1 else 4


def markdown_row(cells, padding=" "):
    body = f"{padding}|{padding}".join(str(cell).replace("|", r"\|") for cell in cells)
    return f"|{padding}{body}{padding}|"


def median_text(values):
    return f"{median(values):.6g}" if values else "n/a"


def miss_cells(quantity, scores):
    unit = ABSOLUTE_QUANTITIES.get(quantity)
    misses = []
    other_units = 0
    for score in scores:
        if not score["judge"] or score["calc"] is None:
            continue
        reference = float(score["reference"])
        error = abs(float(score["calc"]) - reference)
        if unit is not None:
            source = score["unit"]
            try:
                if source == unit:
                    factor = 1
                elif unit in UNIT_FACTORS:
                    factor = unit_factor(unit, source)
                else:
                    raise Unreviewed(f"No conversion from {source!r} to {unit!r}")
            except Unreviewed:
                other_units += 1
            else:
                misses.append(error * factor)
        elif reference != 0:
            misses.append(error / abs(reference))

    if unit is not None:
        value = f"{median_text(misses)} {unit}" if misses else "n/a"
        return [f"abs {value}", *("—" for _ in BAND_HEADERS), other_units]

    bands = Counter(map(relative_miss_band, misses))
    return [f"rel {median_text(misses)}", *(bands[index] for index in range(len(BAND_HEADERS))), "—"]


def group_by_quantity(scores):
    quantities = defaultdict(list)
    for score in scores:
        if "quantity" in score:
            quantities[score["quantity"]].append(score)
    return quantities


def judged_distances(scores):
    return [float(score["r"]) for score in scores if score["judge"] and score.get("r") is not None]


def distance_table(snapshots):
    quantities = group_by_quantity(score for scores in snapshots.values() for score in scores.values())
    header = ("Quantity", "N", "Median r", "Within 1", "Within 3", "Within 10", *MISS_HEADERS)
    yield markdown_row(header)
    yield markdown_row(["---", *(["---:"] * (len(header) - 1))])
    for quantity, rows in sorted(quantities.items()):
        distances = judged_distances(rows)
        n = len(distances)
        cells = [quantity, n, median_text(distances)]
        for threshold in (1, 3, 10):
            count = sum(r <= threshold for r in distances)
            cells.append(f"{count / n:.1%}" if n >= 10 else str(count))
        yield markdown_row([*cells, *miss_cells(quantity, rows)])


def summary_table(measured, scores, unmapped_measured):
    groups = group_by_quantity(scores)
    header = ("Quantity", "Measured with σ", "Mapped", "Judged", "Pass", "Fail", "No answer",
              "Info only", "Median r", "Share within 3", *MISS_HEADERS)
    yield markdown_row(header, padding="")
    yield markdown_row(["---", *(["---:"] * (len(header) - 1))], padding="")
    for quantity, rows in sorted(groups.items()):
        statuses = Counter(score["status"] for score in rows)
        answered = statuses["pass"] + statuses["fail"]
        share = f"{statuses['pass'] / answered:.1%}" if answered else "n/a"
        cells = [quantity, measured[quantity], len(rows), answered + statuses["no_answer"],
                 *(statuses[status] for status in ("pass", "fail", "no_answer", "info")),
                 median_text(judged_distances(rows)), share, *miss_cells(quantity, rows)]
        yield markdown_row(cells, padding="")
    yield ""
    yield (f"Unmapped quantities: {len(measured.keys() - groups.keys())}. "
           f"Unmapped measured rows: {unmapped_measured}.")


def render_summary(directory, snapshots):
    manifest = json.loads((directory / "MANIFEST.json").read_text(encoding="utf-8"))
    measured = {}
    overall = Counter()
    unmapped_measured = {}
    for filename in sorted(manifest["files"]):
        rows = json.loads((directory / filename).read_text(encoding="utf-8"))["rows"]
        counts = Counter({row["quantity"]: 0 for row in rows})
        counts.update(row["quantity"] for row in rows
                      if row["kind"] == "measured" and row["sigma"] is not None)
        element = Path(filename).stem
        mapped_ids = {score["row"] for score in snapshots.get(element, {}).values()}
        unmapped_measured[element] = sum(
            row["kind"] == "measured" and row["id"] not in mapped_ids for row in rows
        )
        measured[element] = counts
        overall.update(counts)

    lines = [
        "# Ground-truth summary", "",
        "Generated by `make ground-truth` from the frozen database and the score snapshots.", "",
        "Measured with σ counts database rows of kind `measured` with a stated uncertainty. "
        "Mapped counts scores, including separate mappings of the same measurement. "
        "Judged includes no answers. Share within 3 is the fraction of judged answers that pass.", "",
        MISS_LEGEND, "", "## Overall", "",
    ]
    lines.extend(summary_table(
        overall, (score for scores in snapshots.values() for score in scores.values()),
        sum(unmapped_measured.values()),
    ))
    for element, counts in sorted(measured.items()):
        lines.extend(["", f"## {element}", ""])
        lines.extend(summary_table(counts, snapshots.get(element, {}).values(), unmapped_measured[element]))
    return "\n".join(lines) + "\n"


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
    lines.append(f"Counts are shown for N below 10. {MISS_LEGEND}")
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write-summary", action="store_true", help="regenerate SUMMARY.md")
    modes.add_argument("--check-summary", action="store_true", help="check SUMMARY.md for staleness")
    parser.add_argument("directory", type=Path)
    parser.add_argument("new_dir", type=Path, nargs="?")
    args = parser.parse_args()
    try:
        old = load_snapshots(args.directory)
        if args.write_summary or args.check_summary:
            if args.new_dir is not None:
                parser.error("summary mode takes one directory")
            path = args.directory / "SUMMARY.md"
            summary = render_summary(args.directory, old)
            if args.write_summary:
                path.write_text(summary, encoding="utf-8")
            elif not path.exists() or path.read_bytes() != summary.encode("utf-8"):
                parser.error(f"{path} is stale. Regenerate it with make ground-truth.")
            return 0
        if args.new_dir is None:
            parser.error("comparison mode takes two directories")
        new = load_snapshots(args.new_dir)
    except (OSError, ValueError) as err:
        parser.error(str(err))
    report, has_regressions = render_report(old, new)
    print(report)
    return int(has_regressions)


if __name__ == "__main__":
    raise SystemExit(main())
