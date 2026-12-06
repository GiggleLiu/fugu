"""Precision comparison rows: fugu vs ARC vs PairInteraction, scored against experiment."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

REF_TYPES = ("experiment", "theory", "exact")
DEV_UNITS = ("ppm", "%", "abs")
CIRCULAR_MARKERS = ("ARC", "PAIRINT")


@dataclass(frozen=True)
class FuguSpec:
    args: list[str]
    json_path: str
    scale: float = 1.0
    abs: bool = False


@dataclass(frozen=True)
class HoldoutSpec:
    species: str
    series: str
    n_split: int
    level_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Row:
    id: str
    group: str
    quantity: str
    ref_value: float | None
    ref_unc: float | None
    unit: str
    ref_type: Literal["experiment", "theory", "exact"]
    citation: str
    conditions: dict
    dev_unit: Literal["ppm", "%", "abs"]
    fugu: FuguSpec
    holdout: HoldoutSpec | None = None
    note: str = ""


_REQUIRED = ("id", "group", "quantity", "unit", "ref_type", "citation", "dev_unit", "fugu")


def _parse_row(raw: dict) -> Row:
    rid = raw.get("id", "<missing id>")
    for key in _REQUIRED:
        if key not in raw:
            raise ValueError(f"row {rid}: missing field '{key}'")
    if raw["ref_type"] not in REF_TYPES:
        raise ValueError(f"row {rid}: unknown ref_type '{raw['ref_type']}'")
    if raw["dev_unit"] not in DEV_UNITS:
        raise ValueError(f"row {rid}: unknown dev_unit '{raw['dev_unit']}'")
    cite = raw["citation"].upper().replace(" ", "")
    if any(m in cite for m in CIRCULAR_MARKERS):
        raise ValueError(f"row {rid}: citation '{raw['citation']}' is ARC/PairInteraction-derived (circular)")
    f = raw["fugu"]
    if "args" not in f or "json_path" not in f:
        raise ValueError(f"row {rid}: fugu needs 'args' and 'json_path'")
    holdout = None
    if raw.get("holdout") is not None:
        h = raw["holdout"]
        holdout = HoldoutSpec(h["species"], h["series"], int(h["n_split"]), list(h.get("level_ids", [])))
        if raw.get("ref_value") is not None:
            raise ValueError(f"row {rid}: holdout rows take no scalar ref_value")
    elif raw.get("ref_value") is None:
        raise ValueError(f"row {rid}: missing ref_value")
    return Row(
        id=rid,
        group=raw["group"],
        quantity=raw["quantity"],
        ref_value=raw.get("ref_value"),
        ref_unc=raw.get("ref_unc"),
        unit=raw["unit"],
        ref_type=raw["ref_type"],
        citation=raw["citation"],
        conditions=dict(raw.get("conditions", {})),
        dev_unit=raw["dev_unit"],
        fugu=FuguSpec(list(f["args"]), f["json_path"], float(f.get("scale", 1.0)), bool(f.get("abs", False))),
        holdout=holdout,
        note=raw.get("note", ""),
    )


def load_rows(path: Path) -> list[Row]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows: list[Row] = []
    seen: set[str] = set()
    for raw in data["rows"]:
        row = _parse_row(raw)
        if row.id in seen:
            raise ValueError(f"row {row.id}: duplicate id")
        seen.add(row.id)
        rows.append(row)
    return rows
