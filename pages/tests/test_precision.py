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


from pages.precision import FuguSpec, HoldoutSpec, Row, render_precision_table, score  # noqa: E402


def mkrow(**over):
    base = dict(
        id="r", group="Trapping", quantity="Q", ref_value=790.032388, ref_unc=None,
        unit="nm", ref_type="experiment", citation="Leonard 2015", conditions={},
        dev_unit="ppm", fugu=FuguSpec(["x"], "v"),
    )
    base.update(over)
    return Row(**base)


def snap(rows_cells, **over):
    s = {
        "tools": {"arc": {"version": "3.9.1"}, "pairinteraction": {"version": "2.1.0"}},
        "run_date": "2026-12-06",
        "protocol": {"rule": "documented defaults, converged basis"},
        "rows": rows_cells,
    }
    s.update(over)
    return s


class ScoreTest(unittest.TestCase):
    def test_score_ppm(self):
        s = score(mkrow(), {"value": 790.0331}, None)
        self.assertAlmostEqual(s.dev, 0.9012, places=3)
        self.assertIn("ppm", s.label)

    def test_score_negative_ref_keeps_sign(self):
        r = mkrow(ref_value=-536.2, dev_unit="%")
        s = score(r, {"value": -530.0}, None)
        self.assertAlmostEqual(s.dev, 1.1563, places=3)
        self.assertTrue(s.label.startswith("+"))

    def test_small_percent_not_rounded_to_zero(self):
        s = score(mkrow(ref_value=164.2, dev_unit="%"), {"value": 164.2064}, None)
        self.assertNotIn("0.00 %", s.label)
        self.assertIn("+0.0039 %", s.label)

    def test_score_none_for_missing_value(self):
        self.assertIsNone(score(mkrow(), {"value": None, "reason": "n/a"}, None))

    def test_holdout_rms_uses_intersection(self):
        r = mkrow(ref_value=None, dev_unit="abs", unit="cm⁻¹",
                  holdout=HoldoutSpec("88Sr", "1D2,3D2", 12))
        exp = {"a": 100.0, "b": 200.0, "c": 300.0}
        s = score(r, {"value": None, "levels": {"a": 100.3, "b": 199.6}}, exp)
        self.assertEqual(s.n, 2)
        self.assertAlmostEqual(s.dev, ((0.3**2 + 0.4**2) / 2) ** 0.5, places=9)


class RenderTest(unittest.TestCase):
    def render(self, rows, fugu_cells, snapshot):
        return render_precision_table(rows, fugu_cells, snapshot, fugu_version="0.6.0", commit="abc1234")

    def test_best_highlight_and_ties(self):
        r = mkrow()
        html = self.render([r], {"r": {"value": 790.0331}},
                           snap({"r": {"arc": {"value": 790.0331}, "pairinteraction": {"value": 790.1}}}))
        self.assertEqual(html.count('class="tool is-best"'), 2)

    def test_only_fugu_no_highlight(self):
        r = mkrow()
        html = self.render([r], {"r": {"value": 790.0331}},
                           snap({"r": {"arc": {"value": None, "reason": "not supported by arc"},
                                       "pairinteraction": {"value": None, "reason": "x"}}}))
        self.assertNotIn("is-best", html)
        self.assertIn('title="not supported by arc"', html)

    def test_theory_badge(self):
        r = mkrow(ref_type="theory", citation="Safronova 2013")
        html = self.render([r], {"r": {"value": 790.0331}}, snap({}))
        self.assertIn('class="ref-theory"', html)
        self.assertIn("vs. theory", html)

    def test_missing_snapshot_row(self):
        html = self.render([mkrow()], {"r": {"value": 790.0331}}, snap({}))
        self.assertIn('title="not in snapshot"', html)

    def test_missing_snapshot_file(self):
        html = self.render([mkrow()], {"r": {"value": 790.0331}}, None)
        self.assertIn('title="no baseline snapshot"', html)

    def test_footer_versions(self):
        s = snap({"r": {"arc": {"value": 790.03, "basis": "n 40-60"}, "pairinteraction": {"value": None, "reason": "x"}}})
        html = self.render([mkrow()], {"r": {"value": 790.0331}}, s)
        for needle in ["3.9.1", "2.1.0", "2026-12-06", "0.6.0@abc1234", "tools/compare_baselines.py",
                       "How we ran the baselines", "documented defaults, converged basis", "n 40-60"]:
            self.assertIn(needle, html)

    def test_tool_note_is_visible(self):
        r = mkrow(ref_value=None, dev_unit="abs", unit="cm⁻¹", holdout=HoldoutSpec("88Sr", "1D2,3D2", 12))
        fcell = {"value": None, "levels": {"a": 1.0}, "exp_levels": {"a": 1.0}}
        s = snap({"r": {"arc": {"value": None, "levels": {"a": 1.0}, "reason": "shipped parameters may include the held-out levels"},
                        "pairinteraction": {"value": None, "reason": "x"}}})
        html = self.render([r], {"r": fcell}, s)
        self.assertIn('<span class="tool-note">shipped parameters may include the held-out levels</span>', html)

    def test_fugu_not_built(self):
        html = self.render([mkrow()], None, snap({}))
        self.assertIn("not built", html)

    def test_escapes_html(self):
        html = self.render([mkrow(quantity="<b>x</b>")], None, snap({}))
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", html)
