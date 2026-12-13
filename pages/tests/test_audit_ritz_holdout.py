"""Whole-paper holdouts for alkali Ritz levels."""
import unittest

from tools.audit_ritz_holdout import audit


def row(n, paper=1, **kw):
    return {
        "id": f"{paper}-{n}", "species": "99X", "quantity": "level_energy",
        "states": [f"{n}P1/2"], "kind": "measured", "unit": "cm^-1",
        "value": 10000 - n, "sigma": 0.01,
        "convention": "energy above the ground state (hyperfine centroid)",
        "source": {"identifier": f"arXiv:2001.0000{paper}v1",
                   "citation": f"Paper {paper}", "locator": "Table I"},
        **kw,
    }


ATOM = {
    "species": "99X", "class": "alkali", "nuclear_spin_I": {"value": 0.5},
    "Ip_cm": {"row": "threshold", "value": 10000},
    "quantum_defects": {
        "low_n_anchors": {"4S1/2": [10000, "ref"]}, "series": {"P1/2": [1, 0.5]},
        "series_meta": {"P1/2": {"n_min": 8}},
    },
}


def check(rows, ip=3):
    threshold = row(4, ip, id="threshold", quantity="ionization_energy")
    return audit(ATOM, [threshold, *rows], [], {"disputed": "known conflict"}, {"partial"})


class RitzHoldoutTest(unittest.TestCase):
    def test_all_rows_of_one_paper_stay_together(self):
        rows = [row(n) for n in [10, 11, 12]]
        rows[2]["source"]["identifier"] = "arXiv:2001.00001v2"
        rows.append(row(13, 2, quantity="transition_frequency", states=["4S1/2", "13P1/2"]))
        rows.append(row(14, 2))
        self.assertEqual(check(rows), check(reversed(rows)))
        series = check(rows)["series"]["P1/2"]
        self.assertTrue(series["eligible"])
        fold, = series["folds"]
        train, = fold["train"]
        self.assertEqual(series["sources"][train], ["1-10", "1-11", "1-12"])
        self.assertEqual(series["sources"][fold["holdout"]], ["2-13", "2-14"])

    def test_threshold_source_cannot_be_held_out(self):
        rows = [row(n) for n in [10, 11, 12]] + [row(13, 2)]
        self.assertFalse(check(rows, ip=2)["series"]["P1/2"]["eligible"])
        self.assertTrue(check(rows, ip=1)["series"]["P1/2"]["eligible"])

    def test_requires_independent_paper_and_distinct_training_levels(self):
        rows = [row(10), row(11), row(11, id="repeat")]
        self.assertFalse(check(rows)["series"]["P1/2"]["eligible"])
        self.assertFalse(check(rows + [row(15, 2)])["series"]["P1/2"]["eligible"])

    def test_ambiguous_identifiers_or_published_series_prevent_split(self):
        rows = [row(n) for n in [10, 11, 12]] + [row(13, 2)]
        coefficient = row(0, quantity="quantum_defect", states=["np1/2"])
        self.assertFalse(check(rows + [coefficient])["series"]["P1/2"]["eligible"])
        rows[-1]["source"]["citation"] = "Paper 1"
        self.assertFalse(check(rows)["series"]["P1/2"]["eligible"])

    def test_alias_of_threshold_and_duplicate_row_ids_fail_closed(self):
        rows = [row(n) for n in [10, 11, 12]] + [row(13, 2)]
        rows[-1]["source"]["citation"] = "PAPER, 3."
        self.assertFalse(check(rows)["series"]["P1/2"]["eligible"])
        with self.assertRaisesRegex(ValueError, "duplicate row"):
            check([row(12), row(13, 2, id="1-12")])

    def test_excluded_rows_cannot_supply_an_independent_paper(self):
        rows = [row(10, kind="theory"), row(11, sigma=None), row(12, id="disputed"),
                row(13, id="partial"), row(14, states=["14p"]), row(15, convention=""),
                row(16, species="98X"), row(17, origin="Quoted paper"),
                row(18, source={}), row(19, states=["19p1/2 F=1"]), row(7),
                row(20, value=10000), row(21, note="quoted by a later paper")]
        result = check(rows)
        self.assertEqual(set(result["excluded"]), {r["id"] for r in rows})
        self.assertEqual(result["series"]["P1/2"]["sources"], {})
