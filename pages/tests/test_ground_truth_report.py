import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "tools" / "ground_truth_report.py"


def score(status, *, id="example.mapping", pull=0.4, calc=10.4):
    return {
        "id": id, "row": "example.reference", "class": "lifetime", "basis": "model",
        "judge": status != "info", "status": status, "reference": 10, "s_ref": 1,
        "calc": calc, "s_calc": 0 if calc is not None else None, "pull": pull,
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
        self.assertEqual(list(sections), ["Regressions", "Fixed", "Moved", "New", "New elements"])
        self.assertEqual(sections["Regressions"] == "No regressions.", not regressions)
        return sections

    def test_pass_to_fail_is_a_regression(self):
        proc = run_report({"Sr": [score("pass")]}, {"Sr": [score("fail", pull=4, calc=14)]})
        sections = self.assert_report(proc, regressions=True)
        self.assertIn("| example.mapping | pass | fail | 0.4 | 4 | 10.4 | 14 |", sections["Regressions"])
        self.assertIn("Sr: 0 pass, 1 fail, 0 no answer, 0 info; was 1 pass, 0 fail, 0 no answer, 0 info",
                      proc.stdout)

    def test_pass_to_no_answer_is_a_regression(self):
        proc = run_report(
            {"Sr": [score("pass")]}, {"Sr": [score("no_answer", pull=None, calc=None)]},
        )
        sections = self.assert_report(proc, regressions=True)
        self.assertIn("| example.mapping | pass | no_answer |", sections["Regressions"])

    def test_informational_status_does_not_regress(self):
        for status, pull, calc in [("pass", 0.4, 10.4), ("fail", 4, 14),
                                   ("no_answer", None, None), ("info", 4, 14)]:
            with self.subTest(status=status):
                proc = run_report(
                    {"Sr": [score("info")]}, {"Sr": [score(status, pull=pull, calc=calc)]},
                )
                self.assert_report(proc)

    def test_judge_turned_informational_is_a_regression(self):
        for status in ("pass", "fail", "no_answer"):
            proc = run_report({"Sr": [score(status)]}, {"Sr": [score("info")]})
            sections = self.assert_report(proc, regressions=True)
            self.assertIn(f"| example.mapping | {status} | info |", sections["Regressions"])
            self.assertIn("| no longer judged |", sections["Regressions"])

    def test_fail_to_pass_is_fixed(self):
        proc = run_report({"Sr": [score("fail", pull=4, calc=14)]}, {"Sr": [score("pass")]})
        sections = self.assert_report(proc)
        self.assertIn("| example.mapping | fail | pass |", sections["Fixed"])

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

    def test_pull_change_above_half_is_moved(self):
        proc = run_report({"Sr": [score("pass")]}, {"Sr": [score("pass", pull=1.1, calc=11.1)]})
        sections = self.assert_report(proc)
        self.assertIn("| example.mapping | pass | pass | 0.4 | 1.1 | 10.4 | 11.1 |", sections["Moved"])

    def test_pull_change_at_most_half_is_unlisted(self):
        for old, new in [(0.4, 0.6), (0.6, 1.1)]:
            with self.subTest(old=old, new=new):
                proc = run_report(
                    {"Sr": [score("pass", pull=old)]}, {"Sr": [score("pass", pull=new)]},
                )
                self.assert_report(proc)
                self.assertNotIn("example.mapping", proc.stdout)

    def test_new_element_is_listed(self):
        proc = run_report({"Sr": [score("pass")]}, {"Sr": [score("pass")], "Yb": [score("pass")]})
        sections = self.assert_report(proc)
        self.assertIn("Yb", sections["New elements"])
        self.assertNotIn("Sr", sections["New elements"])


if __name__ == "__main__":
    unittest.main()
