import json
import tempfile
import unittest
from pathlib import Path

from pages.precision import load_rows

ROOT = Path(__file__).resolve().parents[2]
ROWS_FILE = ROOT / "benchmarks" / "precision_rows.json"

REQUIRED_IDS = [
    "rb87_tuneout_f2", "rb87_tuneout_f1", "k39_tuneout",
    "li7_alpha0", "na23_alpha0", "rb87_alpha0", "cs133_alpha0",
    "rb87_d1_dipole", "rb87_d2_dipole", "rb87_d1_gamma", "rb87_d2_gamma",
    "rb87_c3_ravets", "rb87_forster_field", "rydberg_dc_pol",
    "sr88_1d2_holdout", "sr88_3d2_holdout", "yb174_holdout",
    "sr88_lifetime_madjarov", "sr88_magic_empirical", "sr88_magic_ab_initio",
]


def _row(**over):
    base = {
        "id": "x", "group": "Trapping", "quantity": "q", "ref_value": 1.0,
        "ref_unc": None, "unit": "nm", "ref_type": "experiment",
        "citation": "Someone 2020", "conditions": {}, "dev_unit": "ppm",
        "fugu": {"args": ["tuneout", "87Rb"], "json_path": "a.b"},
    }
    base.update(over)
    return base


def _write(rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
    json.dump({"rows": rows}, f)
    f.close()
    return Path(f.name)


class LoadRowsTest(unittest.TestCase):
    def test_repo_rows_file_is_valid(self):
        rows = load_rows(ROWS_FILE)
        ids = {r.id for r in rows}
        for required in REQUIRED_IDS:
            self.assertIn(required, ids)

    def test_rejects_circular_citation(self):
        path = _write([_row(id="c6", citation="Beterov/ARC")])
        with self.assertRaisesRegex(ValueError, "c6"):
            load_rows(path)

    def test_rejects_duplicate_id(self):
        path = _write([_row(id="dup"), _row(id="dup")])
        with self.assertRaisesRegex(ValueError, "dup"):
            load_rows(path)

    def test_rejects_unknown_ref_type(self):
        path = _write([_row(id="bad", ref_type="guess")])
        with self.assertRaisesRegex(ValueError, "bad"):
            load_rows(path)

    def test_holdout_row_has_no_scalar_ref(self):
        rows = load_rows(ROWS_FILE)
        r = next(r for r in rows if r.id == "sr88_1d2_holdout")
        self.assertIsNone(r.ref_value)
        self.assertGreater(r.holdout.n_split, 0)


if __name__ == "__main__":
    unittest.main()
