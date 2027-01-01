"""Offline contract tests for the laboratory dynamics scorer."""
from collections import Counter
import unittest

import score


def sample(time, ground=0.5, excited=0.5, coherence_im=0.0):
    return {
        "time_s": time, "ground": ground, "excited": excited, "dark": 0.0,
        "lost": 1.0 - ground - excited, "recapture": ground + excited,
        "coherence": [0.0, coherence_im], "ramsey_amplitude": 2 * abs(coherence_im),
    }


class ScoreTests(unittest.TestCase):
    def test_dataset_coverage_and_calibration_neighbors(self):
        cases, _ = score.dataset()
        self.assertEqual(Counter(key.split(".")[0] for key in cases),
                         {"sr87": 10, "sr88": 10, "ramp": 8, "noise": 3})
        self.assertEqual(sum(len(case["time_s"]) for case in cases.values()), 300)
        for isotope, depths in {
            87: [10, 20, 30, 40, 50, 60, 70],
            88: [10, 19.5, 32.5, 42, 53.5, 64.5, 76],
        }.items():
            rows = [case for case in cases.values() if case.get("isotope") == isotope]
            actual = {(case["suffix"], case["depth_er"]): case["calibration_depths_er"]
                      for case in rows}
            expected = {(suffix, depth): [left, right] for suffix in (0, 1)
                        for left, depth, right in zip(depths, depths[1:], depths[2:])}
            self.assertEqual(actual, expected)

    def test_frozen_baseline_and_summary(self):
        cases, digest = score.dataset()
        scores = score.baseline(cases, digest)
        self.assertEqual((score.HERE / "SUMMARY.md").read_text(), score.summary(scores))
        with self.assertRaisesRegex(ValueError, "frozen data changed"):
            score.baseline(cases, "wrong digest")

    def test_ramp_checks_complex_error_and_recapture(self):
        case = {"id": "ramp.test", "time_s": [0], "ground": [0.5], "excited": [0.5],
                "dark": [0], "lost": [0], "coherence_re": [0], "coherence_im": [0]}
        row = sample(0)
        # Each component is below tolerance, but the complex magnitude is above it.
        delta = 0.8 * score.TOL
        row.update(coherence=[delta, delta], ramsey_amplitude=2 * 2**0.5 * delta)
        result = score.score(case, [row])
        self.assertEqual(len(score.failures(case["id"], result)), 1)
        with self.assertRaisesRegex(ValueError, "recapture"):
            score.score(case, [dict(row, recapture=0.5)])

    def test_mae_normalizes_each_trace_and_excludes_first_time(self):
        case = {
            "isotope": 87, "time_s": [1, 2, 3],
            "ground": [0.1, 0.2, 0.3], "excited": [0.8, 0.56, 0.4],
            "reference_ground": [0.2, 0.15, 0.1],
            "reference_excited": [0.4, 0.3, 0.2],
        }
        rows = [sample(0), sample(1, 0.2, 0.4), sample(2, 0.15, 0.3), sample(3, 0.1, 0.2)]
        result = score.score(case, rows)
        self.assertAlmostEqual(result["ground_mae"], (0.125 + 0.125) / 2)
        self.assertAlmostEqual(result["excited_mae"], 0.05 / 2)
        self.assertEqual(result["max_abs"], 0)
        with self.assertRaisesRegex(ValueError, "missing or extra samples"):
            score.score(case, rows[:-1])
        with self.assertRaisesRegex(ValueError, "wrong output grid"):
            score.score(case, [*rows[:-1], dict(rows[-1], time_s=3.01)])

    def test_regression_gate_checks_each_channel_at_the_current_depth(self):
        prior = {"max_abs": 0, "ground_mae": 0.02, "excited_mae": 0.06}
        key = "sr87.s0.d20"
        self.assertEqual(score.failures(key, dict(prior, ground_mae=0.01), prior), [])
        worse = dict(prior, ground_mae=0.01, excited_mae=0.06 + 2 * score.TOL)
        issues = score.failures(key, worse, prior)
        self.assertEqual(len(issues), 1)
        self.assertIn(f"{key}: excited_mae", issues[0])

    def test_gaussian_gate_rejects_wrong_signed_contrast(self):
        case = {"id": "noise.test", "time_s": [1], "cosine": [0.3],
                "pulse_allowance": 0.01, "stderr": [0.02]}
        prep = [sample(0), sample(0.1)]
        correct = score.score(case, [*prep, sample(1, coherence_im=-0.15)])
        wrong = score.score(case, [*prep, sample(1, coherence_im=0.15)])
        self.assertEqual(score.failures(case["id"], correct), [])
        self.assertAlmostEqual(wrong["max_se"], (0.6 - 0.01) / 0.02)
        self.assertIn("max_se", score.failures(case["id"], wrong)[0])
