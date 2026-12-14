"""Tests for frozen catalog unpacking, deterministic packing, and CSV parity."""

import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).resolve().parent / "fixtures"


class CatalogCsvTest(unittest.TestCase):
    def _tmpdir(self) -> Path:
        td = tempfile.TemporaryDirectory(prefix="fugu-cat-freeze-")
        self.addCleanup(td.cleanup)
        return Path(td.name)

    def test_emits_four_csvs_matching_export_rs_schema(self):
        from pages.catalog_csv import CSV_HEADER, emit_species_csvs

        for name in ("87Rb", "88Sr", "40Cap", "138Ba"):
            sheet = json.loads((FIX / f"{name}.json").read_text(encoding="utf-8"))
            out = self._tmpdir()
            emit_species_csvs(sheet, name, out)
            for kind in ("levels", "transitions", "polarizability", "rydberg"):
                raw = (out / f"{name}-{kind}.csv").read_bytes()
                self.assertTrue(raw.startswith((CSV_HEADER + "\r\n").encode("utf-8")), (name, kind))
            if name == "87Rb":
                pol_csv = (out / "87Rb-polarizability.csv").read_text(encoding="utf-8")
                self.assertIn("within 2 nm of the 780.24 nm E1 resonance", pol_csv)
                lvl_csv = (out / "87Rb-levels.csv").read_text(encoding="utf-8")
                self.assertIn("levels.5S1/2.lifetime_us", lvl_csv)
                self.assertIn("no E1 radiative decay channel to a lower state", lvl_csv)
            if name == "40Cap":
                ryd_lines = (out / "40Cap-rydberg.csv").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(ryd_lines), 1)

    def test_freeze_preserves_metadata_when_sheets_unchanged(self):
        from tools.freeze_catalog import pack_catalog_bundle

        src = self._tmpdir()
        for fname in ("catalog.json", "87Rb.json", "40Cap.json"):
            (src / fname).write_text((FIX / fname).read_text(encoding="utf-8"), encoding="utf-8")
        cat = json.loads((src / "catalog.json").read_text(encoding="utf-8"))
        cat["species"] = [s for s in cat["species"] if s["file"] in ("87Rb.json", "40Cap.json")]
        cat["commit"] = "abc1234"
        cat["generated"] = "2026-12-10T00:00:00Z"
        (src / "catalog.json").write_text(json.dumps(cat), encoding="utf-8")
        archive = src / "freeze.tar.gz"
        self.assertTrue(pack_catalog_bundle(src, archive))
        first_bytes = archive.read_bytes()

        # Mutate only commit and generated; re-packing must keep archive byte-identical.
        cat["commit"] = "def5678"
        cat["generated"] = "2026-12-13T12:00:00Z"
        (src / "catalog.json").write_text(json.dumps(cat), encoding="utf-8")
        self.assertFalse(pack_catalog_bundle(src, archive))
        self.assertEqual(archive.read_bytes(), first_bytes)


class FrozenArchiveCheckTest(unittest.TestCase):
    def test_committed_freeze_covers_all_28_species_and_unpacks_cleanly(self):
        from pages.build import missing_catalog_csvs
        from pages.catalog_csv import unpack_frozen_catalog

        archive = ROOT / "benchmarks" / "catalog_freeze.tar.gz"
        self.assertTrue(archive.is_file(), "run make freeze-catalog")
        self.assertLess(archive.stat().st_size, 1_500_000)
        td = tempfile.TemporaryDirectory(prefix="fugu-unpack-")
        self.addCleanup(td.cleanup)
        out = Path(td.name)
        count = unpack_frozen_catalog(archive, out)
        self.assertEqual(count, 28)
        self.assertEqual(missing_catalog_csvs(out), [])


if __name__ == "__main__":
    unittest.main()
