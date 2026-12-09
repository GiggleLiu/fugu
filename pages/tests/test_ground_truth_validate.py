import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.ground_truth import validate


class GroundTruthValidateTest(unittest.TestCase):
    def check_decay_rate(self, unit):
        row = {
            "id": "test.decay_rate",
            "species": "88Sr+",
            "quantity": "decay_rate",
            "states": ["5P3/2", "5S1/2"],
            "value": 1.425,
            "sigma": 0.015,
            "unit": unit,
            "kind": "measured",
            "convention": None,
            "source": {"citation": "Test source", "identifier": "test", "locator": "Table 1"},
            "origin": "test fixture",
            "note": None,
            "printed": "1.425(15) x10^8 s^-1",
            "theory_input": None,
            "conditions": None,
            "sigma_printed": None,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.json"
            path.write_text(json.dumps({"schema_version": 2, "rows": [row]}), encoding="utf-8")
            _, errors, unparsed = validate.check_file(path)
        self.assertEqual(unparsed, [])
        return errors

    def test_matching_unit_exponent_passes(self):
        self.assertEqual(self.check_decay_rate("x10^8 s^-1"), [])

    def test_mismatched_unit_exponent_reports_row_and_exponents(self):
        errors = self.check_decay_rate("x10^6 s^-1")
        self.assertEqual(len(errors), 1, errors)
        self.assertRegex(errors[0], r"^test\.decay_rate:.*10\^6.*x10\^8")
