"""Offline checks for single-series request classification."""
import unittest

from tools.audit_series_domains import inventory


class SeriesDomainTest(unittest.TestCase):
    def setUp(self):
        self.series = {"l": 1, "s": 1, "j": 2, "anchors": [[8, 100], [12, 200]]}
        self.mqdt = {"single_series": {"3P2": self.series}, "low_n_levels_cm": {"6_3P2": 50}}
        self.scores = {"line": {"status": "pass"}}

    def check_rows(self, *rows):
        return inventory(self.mqdt, "99X", "3P2", rows, self.scores)[1]

    def test_both_operands_use_selected_n_not_batch_bounds(self):
        cmd = ["series", "99X", "--l", "1", "--s", "1", "--j", "2",
               "--n-min", "7", "--n-max", "80"]
        row = {"id": "line", "cmd": cmd, "value": "[n=13].energy_cm",
               "minus": {"cmd": cmd, "value": "[n=8].energy_cm"}}
        self.assertEqual(self.check_rows(row), {
            ("above", 13): {"pass": 1}, ("inside", 8): {"pass": 1},
        })

    def test_catalog_and_other_routes(self):
        def level(species, label):
            return {"id": "line", "cmd": ["level", species, label]}
        rows = [level("99X", label) for label in ("6_3P2", "7_3P2", "7_3P1", "7_3P2_F1")]
        rows += [level("98X", "7_3P2"), {"id": "line", "cmd": ["stark", "99X", "7_3P2"]}]
        self.assertEqual(self.check_rows(*rows), {
            ("catalog-entry", 6): {"pass": 1}, ("below", 7): {"pass": 1},
        })

    def test_empty_anchors_cannot_establish_domain(self):
        self.series["anchors"] = []
        row = {"id": "line", "cmd": ["level", "99X", "8_3P2"]}
        self.assertEqual(self.check_rows(row), {("unknown", 8): {"pass": 1}})
