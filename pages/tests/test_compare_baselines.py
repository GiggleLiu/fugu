import builtins
import importlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pages.precision import load_rows  # noqa: E402

ROWS = load_rows(ROOT / "benchmarks" / "precision_rows.json")


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.cb = importlib.import_module("tools.compare_baselines")

    def snap(self, adapters):
        return self.cb.build_snapshot(
            ROWS, adapters, run_date="2026-12-06",
            protocol={"rule": "documented defaults"},
            versions={"arc": "3.9.1", "pairinteraction": "2.1.0"},
        )

    def test_snapshot_has_every_row(self):
        s = self.snap({"arc": {}, "pairinteraction": {}})
        self.assertEqual(set(s["rows"]), {r.id for r in ROWS})
        cell = s["rows"]["rb87_tuneout_f2"]["arc"]
        self.assertIsNone(cell["value"])
        self.assertIn("not supported by arc", cell["reason"])

    def test_adapter_exception_becomes_reason(self):
        def boom(row):
            raise ValueError("x-broke")
        s = self.snap({"arc": {"rb87_alpha0": boom}, "pairinteraction": {}})
        cell = s["rows"]["rb87_alpha0"]["arc"]
        self.assertIsNone(cell["value"])
        self.assertIn("x-broke", cell["reason"])

    def test_adapter_value_kept(self):
        s = self.snap({"arc": {"rb87_alpha0": lambda row: {"value": 318.0, "basis": "n<=40"}},
                       "pairinteraction": {}})
        self.assertEqual(s["rows"]["rb87_alpha0"]["arc"], {"value": 318.0, "basis": "n<=40"})

    def test_protocol_and_versions_recorded(self):
        s = self.snap({"arc": {}, "pairinteraction": {}})
        self.assertEqual(s["protocol"], {"rule": "documented defaults"})
        self.assertEqual(s["tools"]["arc"]["version"], "3.9.1")
        self.assertEqual(s["run_date"], "2026-12-06")

    def test_catalog_name_maps_pairinteraction_species(self):
        self.assertEqual(self.cb._catalog_name("Yb174"), "174Yb")
        self.assertEqual(self.cb._catalog_name("Sr88"), "88Sr")

    def test_measured_anchors_are_catalog_values(self):
        a = self.cb._measured_anchors("174Yb")
        self.assertAlmostEqual(a["26_1D2"], 50240.290618)
        self.assertAlmostEqual(a["26_3D2"], 50240.035775)

    def test_lookup_detects_values_equal_to_measured_levels(self):
        anchors = {"14_1D2": 45153.28988, "16_1D2": 45362.14128}
        self.assertTrue(self.cb._is_lookup({"14_1D2": 45153.28988, "16_1D2": 45362.141281}, anchors))
        self.assertFalse(self.cb._is_lookup({"14_1D2": 45153.2895, "16_1D2": 45362.1419}, anchors))

    def test_module_imports_without_arc(self):
        real_import = builtins.__import__

        def guarded(name, *a, **k):
            if name.split(".")[0] in ("arc", "pairinteraction"):
                raise ImportError(name)
            return real_import(name, *a, **k)

        sys.modules.pop("tools.compare_baselines", None)
        builtins.__import__ = guarded
        try:
            importlib.import_module("tools.compare_baselines")
        finally:
            builtins.__import__ = real_import

    def test_committed_baselines_marks_lookups_and_overlap_unverified(self):
        import json

        data = json.loads((ROOT / "benchmarks" / "baselines.json").read_text(encoding="utf-8"))
        rows = data["rows"]
        for rid in ("rb87_d1_gamma", "rb87_d2_gamma"):
            self.assertTrue(rows[rid]["arc"].get("lookup"), f"{rid} arc should be lookup")
            self.assertTrue(rows[rid]["arc"].get("reason"), f"{rid} arc should state lookup reason")
        for rid in ("sr88_1d2_holdout", "sr88_3d2_holdout", "yb174_holdout"):
            self.assertTrue(rows[rid]["pairinteraction"].get("overlap_unverified"),
                            f"{rid} PI should be overlap_unverified")


if __name__ == "__main__":
    unittest.main()
