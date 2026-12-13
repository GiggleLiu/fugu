#!/usr/bin/env python3
"""Audit alkali Ritz level coverage by independent paper. Emit JSON without fitting or writing."""
from __future__ import annotations

from collections import defaultdict
import json
from math import isfinite
import re

if __package__:
    from . import build_catalog_energies as energies
else:
    import build_catalog_energies as energies


def paper(row):
    """Require a primary paper with a stable identifier and a table or text locator."""
    source = row.get("source") or {}
    if row.get("origin") or re.search(r"quoted by|attributed to", energies.metadata(row)):
        return None
    if not all((source.get(k) or "").strip() for k in ("identifier", "citation", "locator")):
        return None
    identifier = energies.source_paper(row)[1].casefold().strip()
    # Ignore copy annotations on DOIs. Never use a free-form URL as a second paper.
    match = re.fullmatch(
        r"(doi:10\.\d{4,9}/[^\s;,]+|arxiv:(?:[a-z.-]+/\d{7}|\d{4}\.\d{4,5}))(?: \([^)]*\))?",
        identifier,
    )
    return match[1] if match else None


def citation(row):
    words = re.findall(r"\w+", row["source"]["citation"].casefold())
    return tuple(word for word in words if word != "and")


def level(row, atom, ground):
    labels = [energies.state_label(label, "alkali") for label in row["states"]]
    if row["quantity"] == "transition_frequency":
        if len(labels) != 2 or ground not in labels:
            raise energies.Refusal("transition must start or end at ground")
        labels.remove(ground)
    if len(labels) != 1 or not labels[0] or labels[0] == ground:
        raise energies.Refusal("unresolved level or transition endpoints")
    upper = labels[0]
    energies.anchor(row, atom, ground, upper)
    if row["unit"] == "2π THz" or not isfinite(row["value"]) or row["value"] <= 0:
        raise energies.Refusal("invalid or ambiguous excitation")
    if energies.convert(row["value"], row["unit"]) >= atom["Ip_cm"]["value"]:
        raise energies.Refusal("excitation at or above ionization threshold")
    series = upper.lstrip("0123456789")
    n = int(upper.removesuffix(series))
    meta = atom["quantum_defects"]["series_meta"].get(series)
    if not meta or n < meta["n_min"] or n > meta.get("n_max", n):
        raise energies.Refusal("outside catalog series range")
    return series, n


def audit(atom, rows, nuclear, cannot_judge, partial):
    """One audit per isotope. A complete source is the smallest possible holdout."""
    ground = energies.ground_state(atom)
    groups = {key: defaultdict(list) for key in atom["quantum_defects"]["series"]}
    refused = {}
    published = set()
    citations = defaultdict(set)
    threshold = None
    seen = set()
    for row in sorted(rows, key=lambda r: r["id"]):
        key = row["id"]
        if key in seen:
            raise ValueError(f"duplicate row id {key}")
        seen.add(key)
        if key == atom["Ip_cm"].get("row") and row["quantity"] == "ionization_energy":
            threshold = paper(row)
            if threshold:
                citations[citation(row)].add(threshold)
        if row["quantity"] not in energies.ANCHOR_QUANTITIES | {"quantum_defect"}:
            continue
        try:
            energies.isotope_refusal(row, atom, nuclear)
            if row["quantity"] == "quantum_defect":
                published.update(energies.series_label(label) for label in row["states"])
                continue
            energies.eligible(row, cannot_judge)
            if key in partial or row.get("theory_input"):
                raise energies.Refusal("partial uncertainty or theoretical input")
            series, n = level(row, atom, ground)
            source = paper(row)
            if not source:
                raise energies.Refusal("unverified primary paper")
            citations[citation(row)].add(source)
            groups[series][source].append((n, key))
        except energies.Refusal as error:
            if row["quantity"] in energies.ANCHOR_QUANTITIES:
                refused[key] = error.reason + (f" ({error.detail})" if error.detail else "")

    ambiguous = {source for sources in citations.values() if len(sources) > 1 for source in sources}
    report = {}
    for series, sources in sorted(groups.items()):
        reasons = []
        if series in published:
            reasons.append("published series data")
        if not sources:
            reasons.append("no usable levels")
        elif len(sources) == 1:
            reasons.append("single source")
        if ambiguous.intersection(sources):
            reasons.append("conflicting identifiers for one citation")
        if not threshold:
            reasons.append("unverified ionization source")
        folds = []
        if not reasons:
            for held in sorted(sources.keys() - {threshold}):
                train = sorted(sources.keys() - {held})
                # Two Ritz parameters require at least three distinct n for residuals.
                if len({n for src in train for n, _ in sources[src]}) >= 3:
                    folds.append({"train": train, "holdout": held})
            if not folds:
                reasons.append("too few distinct training levels")
        if threshold in sources:
            reasons.append("ionization source cannot judge")
        report[series] = {
            "eligible": bool(folds), "notes": reasons, "folds": folds,
            "sources": {src: [key for _, key in sorted(entries)]
                        for src, entries in sorted(sources.items())},
        }
    return {"threshold_source": threshold, "series": report, "excluded": refused}


def main():
    root = energies.ROOT
    db = root / "benchmarks/ground_truth"
    atoms = energies.read(root / "atoms/sources/canonical_db.json")["species"]
    nuclear = energies.read(root / "atoms/nuclear.json")
    disputed = energies.read(db / "known_disagreements.json")["cannot_judge"]
    partial = energies.read(db / "partial_uncertainty.json")
    result = {}
    for atom in atoms:
        if atom["class"] != "alkali" or not energies.ground_state(atom):
            continue
        species = atom["species"]
        rows = energies.read(db / f"{energies.bare_species(species)}.json")["rows"]
        result[species] = audit(atom, rows, nuclear, disputed, partial)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
