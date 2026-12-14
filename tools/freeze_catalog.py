#!/usr/bin/env python3
"""Freeze compact --n-step 5 catalog JSONs into benchmarks/catalog_freeze.tar.gz."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ARCHIVE = ROOT / "benchmarks" / "catalog_freeze.tar.gz"


def _compact_bytes(obj: object) -> bytes:
    return (json.dumps(obj, separators=(",", ":"), ensure_ascii=False, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _read_archive_jsons(archive: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".json"):
                continue
            src = tf.extractfile(member)
            if src is not None:
                out[member.name] = json.loads(src.read().decode("utf-8"))
    return out


def _strip_volatile(bundle: dict) -> dict:
    return {k: v for k, v in bundle.items() if k not in ("commit", "generated")}


def pack_catalog_bundle(
    src_dir: Path,
    out_archive: Path,
    *,
    commit: str | None = None,
    generated: str | None = None,
) -> bool:
    """Pack compact catalog.json and species JSONs deterministically.

    Returns False without rewriting `out_archive` when all species sheets and
    summaries match the existing archive (ignoring `commit` and `generated`).
    """
    catalog = json.loads((src_dir / "catalog.json").read_text(encoding="utf-8"))
    if catalog.get("schema") != "datasheet-v1" or not isinstance(catalog.get("species"), list):
        raise ValueError("src_dir/catalog.json is not a valid datasheet-v1 bundle")

    files: dict[str, dict] = {"catalog.json": catalog}
    for sp in catalog["species"]:
        fname = sp["file"]
        files[fname] = json.loads((src_dir / fname).read_text(encoding="utf-8"))

    if out_archive.is_file():
        try:
            existing = _read_archive_jsons(out_archive)
        except (OSError, tarfile.TarError, json.JSONDecodeError):
            existing = {}
        if set(existing) == set(files):
            same_sheets = all(existing[k] == files[k] for k in files if k != "catalog.json")
            same_cat = _strip_volatile(existing["catalog.json"]) == _strip_volatile(catalog)
            if same_sheets and same_cat:
                return False

    if commit is not None:
        catalog["commit"] = commit
    if generated is not None:
        catalog["generated"] = generated

    out_archive.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_archive.with_suffix(".tmp")
    with tmp_path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.USTAR_FORMAT) as tf:
                for name in sorted(files):
                    data = _compact_bytes(files[name])
                    info = tarfile.TarInfo(name=name)
                    info.size = len(data)
                    info.mtime = 0
                    info.mode = 0o644
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    tf.addfile(info, io.BytesIO(data))
    tmp_path.replace(out_archive)
    return True


def _git_commit_and_utc() -> tuple[str, str]:
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()
    ts = subprocess.check_output(
        ["git", "show", "-s", "--format=%cI", "HEAD"], cwd=ROOT, text=True
    ).strip()
    # Normalize ISO-8601 timestamp to UTC YYYY-MM-DDTHH:MM:SSZ.
    import datetime as dt

    parsed = dt.datetime.fromisoformat(ts).astimezone(dt.timezone.utc)
    return commit, parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def check_freeze(archive: Path) -> int:
    if not archive.is_file():
        print(f"error: frozen catalog archive not found: {archive}", file=sys.stderr)
        return 1
    files = _read_archive_jsons(archive)
    cat = files.get("catalog.json")
    if not cat or cat.get("schema") != "datasheet-v1" or not isinstance(cat.get("species"), list):
        print(f"error: {archive} has invalid catalog.json schema", file=sys.stderr)
        return 1
    expected = sorted(p.stem for p in (ROOT / "atoms").glob("[0-9]*.json"))
    got = sorted(sp["species"] for sp in cat["species"])
    if got != expected:
        print(f"error: frozen catalog species mismatch: got {len(got)}, expected {len(expected)}", file=sys.stderr)
        return 1
    missing = [sp["file"] for sp in cat["species"] if sp["file"] not in files]
    if missing:
        print(f"error: frozen catalog missing files: {', '.join(missing)}", file=sys.stderr)
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_ARCHIVE, help="Output .tar.gz path")
    parser.add_argument(
        "--fugu-bin",
        type=Path,
        default=ROOT / "target" / "release" / "fugu",
        help="Path to release fugu binary",
    )
    parser.add_argument("--n-step", type=int, default=5, help="Rydberg n step for frozen export")
    parser.add_argument("--check", action="store_true", help="Verify frozen archive integrity only")
    args = parser.parse_args()

    if args.check:
        return check_freeze(args.out)

    if not args.fugu_bin.is_file():
        print(f"error: fugu binary not found at {args.fugu_bin}; run `make build` first", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="fugu-freeze-") as td:
        tmp_dir = Path(td)
        subprocess.run(
            [
                str(args.fugu_bin),
                "catalog-export",
                "--n-step",
                str(args.n_step),
                "--out-dir",
                str(tmp_dir),
            ],
            cwd=ROOT,
            check=True,
        )
        commit, generated = _git_commit_and_utc()
        changed = pack_catalog_bundle(tmp_dir, args.out, commit=commit, generated=generated)

    size_kb = args.out.stat().st_size / 1024.0
    status = "updated" if changed else "unchanged (metadata preserved)"
    print(f"{args.out}: {status}, {size_kb:.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
