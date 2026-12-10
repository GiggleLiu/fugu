import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "tools" / "ground_truth_report.py"


def score(status, *, id="example.mapping", r=0.4, calc=10.4, miss=0.4,
          quantity="lifetime", unit="ns", reference=10, pull=0.4):
    return {
        "id": id, "row": "example.reference", "class": "lifetime", "basis": "model",
        "quantity": quantity, "unit": unit, "judge": status != "info",
        "status": status, "reference": reference, "s_ref": 1, "calc": calc,
        "s_calc": 0 if calc is not None else None, "pull": pull,
        "absolute_miss": miss if calc is not None else None, "r": r if calc is not None else None,
    }


def run_report(old, new):
    with tempfile.TemporaryDirectory(prefix="fugu-ground-truth-report-") as tmp:
        for name, snapshots in [("old", old), ("new", new)]:
            directory = Path(tmp) / name
            directory.mkdir()
            for element, scores in snapshots.items():
                (directory / f"{element}.scores.json").write_text(
                    json.dumps({"element": element, "scores": scores}) + "\n",
                    encoding="utf-8",
                )
        return subprocess.run(
            [sys.executable, str(REPORT), str(Path(tmp) / "old"), str(Path(tmp) / "new")],
            cwd=ROOT, capture_output=True, text=True,
        )


class GroundTruthReportTest(unittest.TestCase):
    def assert_report(self, proc, *, regressions=False):
        self.assertEqual(proc.returncode, int(regressions), proc.stderr or proc.stdout)
        sections = {}
        for section in proc.stdout.split("\n## ")[1:]:
            heading, _, body = section.partition("\n")
            sections[heading] = body.strip()
        self.assertEqual(list(sections), ["Distance by quantity", "Regressions", "Improvements", "New", "New elements"])
        self.assertEqual(sections["Regressions"] == "No regressions.", not regressions)
        return sections

    def test_pass_to_fail_is_a_regression(self):
        proc = run_report({"Sr": [score("pass")]}, {"Sr": [score("fail", r=4, calc=14)]})
        sections = self.assert_report(proc, regressions=True)
        self.assertIn("| example.mapping | pass | fail | 0.4 | 4 | 10.4 | 14 |", sections["Regressions"])
        self.assertIn("Sr: 0 pass, 1 fail, 0 no answer, 0 info; was 1 pass, 0 fail, 0 no answer, 0 info",
                      proc.stdout)

    def test_pass_to_no_answer_is_a_regression(self):
        proc = run_report(
            {"Sr": [score("pass")]}, {"Sr": [score("no_answer", r=None, calc=None)]},
        )
        sections = self.assert_report(proc, regressions=True)
        self.assertIn("| example.mapping | pass | no_answer |", sections["Regressions"])

    def test_informational_status_does_not_regress(self):
        for status, r, calc in [("pass", 0.4, 10.4), ("fail", 4, 14), ("info", 4, 14)]:
            with self.subTest(status=status):
                proc = run_report(
                    {"Sr": [score("info")]}, {"Sr": [score(status, r=r, calc=calc)]},
                )
                self.assert_report(proc)

    def test_judge_turned_informational_is_a_regression(self):
        for status in ("pass", "fail", "no_answer"):
            proc = run_report({"Sr": [score(status)]}, {"Sr": [score("info")]})
            sections = self.assert_report(proc, regressions=True)
            self.assertIn(f"| example.mapping | {status} | info |", sections["Regressions"])
            self.assertIn("| no longer judged |", sections["Regressions"])

    def test_informational_value_does_not_replace_a_judged_answer(self):
        proc = run_report(
            {"Sr": [score("no_answer", calc=None)]},
            {"Sr": [score("info")]},
        )
        sections = self.assert_report(proc, regressions=True)
        self.assertIn("no longer judged", sections["Regressions"])

    def test_fail_to_pass_is_an_improvement(self):
        proc = run_report({"Sr": [score("fail", r=4, calc=14)]}, {"Sr": [score("pass")]})
        sections = self.assert_report(proc)
        self.assertIn("| example.mapping | fail | pass |", sections["Improvements"])

    def test_disappearing_mapping_is_a_regression(self):
        for new in [{"Sr": []}, {}]:
            with self.subTest(new=new):
                proc = run_report({"Sr": [score("pass")]}, new)
                sections = self.assert_report(proc, regressions=True)
                self.assertIn("| example.mapping | pass |", sections["Regressions"])
                self.assertIn("mapping disappeared", sections["Regressions"])

    def test_new_mapping_is_listed(self):
        proc = run_report(
            {"Sr": [score("pass")]}, {"Sr": [score("pass"), score("pass", id="added.mapping")]},
        )
        sections = self.assert_report(proc)
        self.assertIn("| added.mapping |", sections["New"])

    def test_value_loss_is_a_regression_and_recovery_is_an_improvement(self):
        for status in ("fail", "info"):
            with self.subTest(status=status):
                value = {"Sr": [score(status, r=8, calc=18)]}
                missing = {"Sr": [score("info" if status == "info" else "no_answer", calc=None)]}
                sections = self.assert_report(run_report(value, missing), regressions=True)
                self.assertIn("value lost", sections["Regressions"])
                sections = self.assert_report(run_report(missing, value))
                self.assertIn("example.mapping", sections["Improvements"])

    def test_failing_distance_change_uses_a_strict_ten_percent_gate(self):
        for start, end, expected in [
            (10, 11, None), (10, 11.01, "Regressions"),
            (11, 10, None), (11.01, 10, "Improvements"),
        ]:
            with self.subTest(start=start, end=end):
                old = {"Sr": [score("fail", r=start)]}
                new = {"Sr": [score("fail", r=end)]}
                sections = self.assert_report(
                    run_report(old, new), regressions=expected == "Regressions",
                )
                for heading in ("Regressions", "Improvements"):
                    self.assertEqual("example.mapping" in sections[heading], heading == expected)

    def test_changes_in_pull_or_passing_distance_are_unlisted(self):
        old = {"Sr": [score("pass", r=0.4, pull=0.4)]}
        new = {"Sr": [score("pass", r=2.5, pull=8)]}
        proc = run_report(old, new)
        self.assert_report(proc)
        self.assertNotIn("example.mapping", proc.stdout)

    def test_distance_table_combines_elements_and_converts_absolute_misses(self):
        rows = {
            "Sr": [
                score("pass", r=1, miss=2, quantity="transition_frequency", unit="MHz"),
                score("pass", id="wave.a", r=2, miss=1, quantity="magic_wavelength",
                      unit="nm", reference=100),
                score("fail", id="wave.b", r=4, miss=2, quantity="magic_wavelength",
                      unit="MHz, offset from 400000 MHz"),
                score("pass", id="tau.a", r=1, miss=2),
            ],
            "Yb": [
                score("pass", r=3, miss=4000, quantity="transition_frequency", unit="kHz"),
                score("fail", id="tau.b", r=10, miss=4, reference=-10),
                score("fail", id="tau.zero", r=13, miss=5, reference=0),
                score("info", id="tau.info", r=10, miss=9000),
                score("no_answer", id="tau.missing", calc=None),
            ],
        }
        sections = self.assert_report(run_report(rows, rows))
        table = sections["Distance by quantity"]
        self.assertIn("| transition_frequency | 2 | 2 | 1 | 2 | 2 | 3 MHz |", table)
        self.assertIn("| magic_wavelength | 2 | 3 | 0 | 1 | 2 | 2 MHz, 1% |", table)
        self.assertIn("| lifetime | 3 | 10 | 1 | 1 | 2 | 30% |", table)

    def test_distance_table_prints_shares_at_ten_rows(self):
        rows = {"Sr": [
            score("pass" if r <= 3 else "fail", id=str(r), r=r) for r in range(1, 11)
        ]}
        table = self.assert_report(run_report(rows, rows))["Distance by quantity"]
        self.assertIn("| lifetime | 10 | 5.5 | 10.0% | 30.0% | 100.0% | 4% |", table)

    def test_new_element_is_listed(self):
        proc = run_report({"Sr": [score("pass")]}, {"Sr": [score("pass")], "Yb": [score("pass")]})
        sections = self.assert_report(proc)
        self.assertIn("Yb", sections["New elements"])
        self.assertNotIn("Sr", sections["New elements"])


if __name__ == "__main__":
    unittest.main()
