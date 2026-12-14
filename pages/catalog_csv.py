"""Unpack frozen datasheet-v1 catalog JSONs and emit per-species CSV files matching export.rs."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

CSV_HEADER = (
    "key,label,value,unc,unit,method,reference_value,reference_unc,"
    "citation,bracket,cmd,json_path,omitted_reason"
)


def _csv_field(s: str) -> str:
    if any(ch in s for ch in (',', '"', '\n', '\r')):
        return '"' + s.replace('"', '""') + '"'
    return s


def _num(x: object) -> str:
    if x is None:
        return ""
    if isinstance(x, bool):
        return "true" if x else "false"
    if isinstance(x, float):
        # Match Rust f64 Display closely without trailing .0 noise for integers.
        return f"{x:.17g}" if abs(x) < 1e-4 or abs(x) >= 1e16 else repr(x)
    return str(x)


def _render_csv(rows: list[tuple[str, str, dict | None, str]]) -> str:
    out = [CSV_HEADER]
    for label, key, cell, reason in rows:
        if cell is not None:
            ref = cell.get("reference") or {}
            fields = [
                _csv_field(str(key)),
                _csv_field(str(label)),
                _num(cell.get("value")),
                _num(cell.get("unc")),
                _csv_field(str(cell.get("unit") or "")),
                str(cell.get("method") or ""),
                _num(ref.get("value")) if ref else "",
                _num(ref.get("unc")) if ref else "",
                _csv_field(str(ref.get("citation") or "")) if ref else "",
                "true" if cell.get("bracket") else "false",
                _csv_field(str(cell.get("cmd") or "")),
                _csv_field(str(cell.get("json_path") or "")),
                "",
            ]
        else:
            fields = [""] * 13
            fields[0] = _csv_field(str(key))
            fields[1] = _csv_field(str(label))
            fields[12] = _csv_field(str(reason))
        out.append(",".join(fields))
    return "\r\n".join(out) + "\r\n"


def emit_species_csvs(sheet: dict, stem: str, out_dir: Path) -> None:
    """Write the four datasheet CSVs for one species JSON into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)

    level_rows: list[tuple[str, str, dict | None, str]] = []
    for row in sheet.get("levels") or []:
        state = str(row.get("state") or "")
        for cell in row.get("cells") or []:
            level_rows.append((state, str(cell.get("key") or ""), cell, ""))
        for om in row.get("omitted") or []:
            q = str(om.get("quantity") or "")
            level_rows.append((state, f"levels.{state}.{q}", None, str(om.get("reason") or "")))

    transition_rows: list[tuple[str, str, dict | None, str]] = []
    for tr in sheet.get("transitions") or []:
        label = f"{tr.get('lower', '')} -> {tr.get('upper', '')} ({tr.get('multipole', '')})"
        for cell in tr.get("cells") or []:
            transition_rows.append((label, str(cell.get("key") or ""), cell, ""))

    pol_sec = sheet.get("polarizability") or {}
    pol_rows: list[tuple[str, str, dict | None, str]] = []
    for cell in pol_sec.get("cells") or []:
        k = str(cell.get("key") or "")
        pol_rows.append((k, k, cell, ""))
    for om in pol_sec.get("omitted") or []:
        q = str(om.get("quantity") or "")
        pol_rows.append((q, q, None, str(om.get("reason") or "")))

    rydberg_rows: list[tuple[str, str, dict | None, str]] = []
    for table in sheet.get("rydberg") or []:
        series = str(table.get("series") or "")
        for row in table.get("rows") or []:
            n = row.get("n", "")
            label = f"{series} n={n}"
            for cell in row.get("cells") or []:
                rydberg_rows.append((label, str(cell.get("key") or ""), cell, ""))
            for om in row.get("omitted") or []:
                q = str(om.get("quantity") or "")
                rydberg_rows.append(
                    (label, f"rydberg.{series}.{n}.{q}", None, str(om.get("reason") or ""))
                )

    for suffix, rows in (
        ("-levels.csv", level_rows),
        ("-transitions.csv", transition_rows),
        ("-polarizability.csv", pol_rows),
        ("-rydberg.csv", rydberg_rows),
    ):
        (out_dir / f"{stem}{suffix}").write_bytes(_render_csv(rows).encode("utf-8"))


def unpack_frozen_catalog(archive: Path, out_dir: Path) -> int:
    """Extract frozen `catalog.json` + species JSONs into `out_dir` and emit CSVs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name = Path(member.name).name
            if not name.endswith(".json") or name != member.name:
                continue
            src = tf.extractfile(member)
            if src is None:
                continue
            (out_dir / name).write_bytes(src.read())

    index_path = out_dir / "catalog.json"
    bundle = json.loads(index_path.read_text(encoding="utf-8"))
    if bundle.get("schema") != "datasheet-v1" or not isinstance(bundle.get("species"), list):
        raise ValueError(f"{archive}: catalog.json does not have datasheet-v1 schema")

    for sp in bundle["species"]:
        fname = sp.get("file", "")
        sheet_path = out_dir / fname
        sheet = json.loads(sheet_path.read_text(encoding="utf-8"))
        emit_species_csvs(sheet, Path(fname).stem, out_dir)
    return len(bundle["species"])
