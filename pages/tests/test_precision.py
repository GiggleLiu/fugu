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
        r = mkrow(ref_value=None, dev_unit="abs", unit="cm⁻¹", holdout=HoldoutSpec("88Sr", "1D2,3D2", 12, ["16_1D2"]))
        fcell = {"value": None, "levels": {"16_1D2": 45362.0}}
        s = snap({"r": {"arc": {"value": None, "levels": {"16_1D2": 45362.2}, "reason": "shipped parameters may include the held-out levels"},
                        "pairinteraction": {"value": None, "reason": "x"}}})
        html = self.render([r], {"r": fcell}, s)
        self.assertIn('<span class="tool-note">shipped parameters may include the held-out levels</span>', html)

    def test_fugu_not_built(self):
        html = self.render([mkrow()], None, snap({}))
        self.assertIn("not built", html)

    def test_escapes_html(self):
        html = self.render([mkrow(quantity="<b>x</b>")], None, snap({}))
        self.assertIn("&lt;b&gt;x&lt;/b&gt;", html)


from pages.precision import holdout_reference, precision_warnings  # noqa: E402


class ReviewFixTest(unittest.TestCase):
    def render(self, rows, fugu_cells, snapshot):
        return render_precision_table(rows, fugu_cells, snapshot, fugu_version="0.6.0", commit="abc1234")

    def sr_row(self, ids):
        return mkrow(id="r", ref_value=None, dev_unit="abs", unit="cm⁻¹",
                     holdout=HoldoutSpec("88Sr", "1D2,3D2", 12, ids))

    def test_holdout_reference_comes_from_catalog_anchors(self):
        ref = holdout_reference(self.sr_row(["14_1D2", "16_1D2", "18_1D2"]))
        self.assertEqual(set(ref), {"14_1D2", "16_1D2", "18_1D2"})
        self.assertAlmostEqual(ref["16_1D2"], 45362.14128)

    def test_holdout_reference_without_ids_takes_all_above_split(self):
        ref = holdout_reference(self.sr_row([]))
        self.assertEqual(len(ref), 6)  # n = 14, 16, 18 for both series

    def test_baselines_scored_when_fugu_not_built(self):
        r = self.sr_row(["14_1D2", "16_1D2", "18_1D2"])
        ref = holdout_reference(r)
        s = snap({"r": {"arc": {"value": None, "levels": {k: v + 0.1 for k, v in ref.items()}},
                        "pairinteraction": {"value": None, "reason": "x"}}})
        html = self.render([r], None, s)
        self.assertIn("RMS 0.1 cm⁻¹", html)

    def test_missing_levels_are_visible(self):
        r = self.sr_row(["14_1D2", "16_1D2", "18_1D2"])
        ref = holdout_reference(r)
        part = {k: ref[k] for k in ["14_1D2", "16_1D2"]}
        sc = score(r, {"value": None, "levels": part}, ref)
        self.assertIn("2 of 3", sc.label)

    def test_lookup_cell_not_highlighted_and_labelled(self):
        r = mkrow()
        s = snap({"r": {"arc": {"value": 790.032388, "lookup": True, "reason": "ARC returns a tabulated measured value"},
                        "pairinteraction": {"value": None, "reason": "x"}}})
        html = self.render([r], {"r": {"value": 790.0331}}, s)
        self.assertNotIn("is-best", html)
        self.assertIn("ARC returns a tabulated measured value", html)

    def test_no_best_when_all_within_reference_uncertainty(self):
        r = mkrow(ref_value=162.7, ref_unc=0.8, dev_unit="%")
        s = snap({"r": {"arc": {"value": 163.0}, "pairinteraction": {"value": None, "reason": "x"}}})
        html = self.render([r], {"r": {"value": 163.4}}, s)
        self.assertNotIn("is-best", html)
        self.assertEqual(html.count("within 1σ"), 2)

    def test_best_still_awarded_when_one_outside_uncertainty(self):
        r = mkrow(ref_value=162.7, ref_unc=0.8, dev_unit="%")
        s = snap({"r": {"arc": {"value": 165.0}, "pairinteraction": {"value": None, "reason": "x"}}})
        html = self.render([r], {"r": {"value": 163.0}}, s)
        self.assertEqual(html.count('class="tool is-best"'), 1)

    def test_warnings_for_missing_and_stale_rows_and_fugu_failure(self):
        rows = [mkrow(id="a"), mkrow(id="b")]
        s = snap({"a": {}, "zombie": {}})
        w = precision_warnings(rows, {"a": {"value": 1.0}, "b": {"value": None, "reason": "fugu failed: boom"}}, s)
        text = "\n".join(w)
        self.assertIn("b", text)
        self.assertIn("not in snapshot", text)
        self.assertIn("zombie", text)
        self.assertIn("fugu failed: boom", text)

    def test_overlap_unverified_cell_not_highlighted_and_labelled(self):
        r = self.sr_row(["14_1D2", "16_1D2", "18_1D2"])
        ref = holdout_reference(r)
        fcell = {"value": None, "levels": {k: v + 1.0 for k, v in ref.items()}}
        s = snap({"r": {
            "arc": {"value": None, "levels": ref, "lookup": True, "reason": "tabulated"},
            "pairinteraction": {"value": None, "levels": {k: v + 0.01 for k, v in ref.items()},
                                "overlap_unverified": True, "reason": "shipped parameters may include the held-out levels"},
        }})
        html = self.render([r], {"r": fcell}, s)
        self.assertNotIn("is-best", html)
        self.assertIn("overlap unverified", html)
        self.assertIn("table lookup", html)
        self.assertIn("out-of-sample", html)

    def test_kpi_tie_not_win_missing_snapshot_not_exclusive_and_zero_dev_no_ratio(self):
        r = mkrow(ref_value=100.0, dev_unit="%")
        # Tie must not be counted as a win.
        s_tie = snap({"r": {"arc": {"value": 101.0}, "pairinteraction": {"value": None, "reason": "x"}}})
        html_tie = self.render([r], {"r": {"value": 101.0}}, s_tie)
        self.assertIn("0 / 1 wins", html_tie)
        # Missing snapshot must not count as exclusive.
        html_nosnap = self.render([r], {"r": {"value": 100.5}}, None)
        self.assertIn("+ 0 exclusive", html_nosnap)
        self.assertNotIn("is-exclusive", html_nosnap)
        # Exact zero deviation must not emit an artificial ratio pill.
        s_zero = snap({"r": {"arc": {"value": 105.0}, "pairinteraction": {"value": None, "reason": "x"}}})
        html_zero = self.render([r], {"r": {"value": 100.0}}, s_zero)
        self.assertIn("1 / 1 wins", html_zero)
        self.assertNotIn("× closer", html_zero)

    def test_exclusive_fugu_row_gets_exclusive_class_not_is_best(self):
        r = mkrow()
        s = snap({"r": {
            "arc": {"value": None, "reason": "ARC polarizability is fine-structure resolved; no hyperfine (F) tune-out"},
            "pairinteraction": {"value": None, "reason": "no public API for ground-state polarizability or tune-out"},
        }})
        html = self.render([r], {"r": {"value": 790.0331}}, s)
        self.assertNotIn("is-best", html)
        self.assertIn('class="tool is-exclusive"', html)
        self.assertIn("fugu only", html)
        self.assertIn("no hyperfine", html)
        self.assertIn("no ground α₀", html)

    def test_win_margin_badge_and_large_ppm_percent_label(self):
        r = mkrow(ref_value=813.428, dev_unit="ppm")
        sc = score(r, {"value": 814.366}, None)
        self.assertIn("ppm", sc.label)
        self.assertIn("%", sc.label)
        r2 = mkrow(ref_value=100.0, dev_unit="%")
        s = snap({"r": {"arc": {"value": 110.0}, "pairinteraction": {"value": None, "reason": "x"}}})
        html = self.render([r2], {"r": {"value": 100.5}}, s)
        self.assertIn('class="tool is-best"', html)
        self.assertIn("20× closer", html)

    def test_kpi_strip_and_capability_matrix_render(self):
        r = mkrow(ref_value=100.0, dev_unit="%")
        s = snap({"r": {"arc": {"value": 110.0}, "pairinteraction": {"value": None, "reason": "x"}}})
        gt = {"passed": 1391, "total": 2531, "n_elements": 18, "n_groups": 17, "has_mosaic": False}
        html = render_precision_table([r], {"r": {"value": 100.5}}, s,
                                      fugu_version="0.6.0", commit="abc1234",
                                      ground_truth_stats=gt)
        self.assertIn('class="precision-kpis"', html)
        self.assertIn("1,391 / 2,531", html)
        self.assertIn('class="cap-matrix"', html)
        self.assertIn("First-principles relativistic solver", html)
