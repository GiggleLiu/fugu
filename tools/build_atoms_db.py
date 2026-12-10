#!/usr/bin/env python3
"""Self-contained provenance-backed atom database generator for fugu.

Reads the tracked canonical source database `atoms/sources/canonical_db.json`
(no external `dev_problem.json` or machine-specific paths required) and emits
schema-version-2 JSON files in `atoms/*.json` plus `atoms/index.json`.

Usage:
  python3 tools/build_atoms_db.py          # regenerate atoms/*.json and atoms/index.json
  python3 tools/build_atoms_db.py --check  # fail non-zero if tracked files drift
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ATOMS_DIR = ROOT / "atoms"
CANONICAL_DB = ATOMS_DIR / "sources" / "canonical_db.json"

VALID_SERIES_SOURCES = {"measured", "computed", "analytic", "multichannel"}
VALID_CONVENTIONS = {"iterative_n_star", "fixed_n_minus_delta0"}


def validate_record(rec: dict) -> None:
    sp = rec.get("species")
    if not sp:
        raise ValueError("record missing 'species'")
    if rec.get("schema_version") != 2:
        raise ValueError(f"{sp}: expected schema_version=2, got {rec.get('schema_version')!r}")
    for req in ("class", "Z", "core", "mass_amu", "nuclear_spin_I", "Ip_cm", "R_mu_cm"):
        if req not in rec:
            raise ValueError(f"{sp}: missing required field {req!r}")
    qd = rec.get("quantum_defects")
    if qd is not None:
        series = qd.get("series", {})
        meta = qd.get("series_meta", {})
        if set(series.keys()) != set(meta.keys()):
            raise ValueError(
                f"{sp}: series_meta keys {sorted(meta)} != series keys {sorted(series)}"
            )
        for skey, coefficients in series.items():
            if not isinstance(coefficients, list) or not coefficients:
                raise ValueError(f"{sp} {skey}: expected a nonempty Ritz coefficient list")
        for skey, sm in meta.items():
            src = sm.get("source")
            if src not in VALID_SERIES_SOURCES:
                raise ValueError(f"{sp} {skey}: invalid series_meta.source={src!r}")
            conv = sm.get("convention", "iterative_n_star")
            if conv not in VALID_CONVENTIONS:
                raise ValueError(f"{sp} {skey}: invalid series_meta.convention={conv!r}")
            if "n_min" not in sm or int(sm["n_min"]) < 1:
                raise ValueError(f"{sp} {skey}: missing or invalid n_min={sm.get('n_min')!r}")
            if "sigma_mu" not in sm or float(sm["sigma_mu"]) < 0.0:
                raise ValueError(f"{sp} {skey}: missing or invalid sigma_mu={sm.get('sigma_mu')!r}")


def build_outputs(canonical: dict) -> tuple[dict[str, str], str]:
    species_list = canonical["species"]
    files: dict[str, str] = {}
    index_rows = []
    for rec in species_list:
        validate_record(rec)
        sp = rec["species"]
        files[f"{sp}.json"] = json.dumps(rec, indent=2) + "\n"
        index_rows.append(
            {
                "species": sp,
                "Z": int(round(float(rec["Z"]["value"]))),
                "z_net": int(rec.get("z_net", 1)),
                "class": rec["class"],
                "core": rec["core"],
                "Ip_cm": float(rec["Ip_cm"]["value"]),
                "nuclear_spin_I": float(rec["nuclear_spin_I"]["value"]),
            }
        )
    index_text = json.dumps({"species": index_rows}, indent=2) + "\n"
    return files, index_text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify atoms/*.json and atoms/index.json match canonical_db.json without writing.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=CANONICAL_DB,
        help="Path to canonical_db.json (default: atoms/sources/canonical_db.json).",
    )
    args = parser.parse_args()

    if not args.source.is_file():
        print(f"error: canonical database not found at {args.source}", file=sys.stderr)
        return 1

    canonical = json.loads(args.source.read_text())
    files, index_text = build_outputs(canonical)

    if args.check:
        diffs = []
        for fname, expected in sorted(files.items()):
            path = ATOMS_DIR / fname
            if not path.is_file() or path.read_text() != expected:
                diffs.append(fname)
        idx_path = ATOMS_DIR / "index.json"
        if not idx_path.is_file() or idx_path.read_text() != index_text:
            diffs.append("index.json")
        if diffs:
            print(
                f"error: {len(diffs)} file(s) out of sync with {args.source}: {', '.join(diffs)}",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {len(files)} atom files and index.json match {args.source.name}")
        return 0

    ATOMS_DIR.mkdir(parents=True, exist_ok=True)
    for fname, content in sorted(files.items()):
        (ATOMS_DIR / fname).write_text(content)
    (ATOMS_DIR / "index.json").write_text(index_text)
    print(f"Wrote {len(files)} atom files and index.json to {ATOMS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
