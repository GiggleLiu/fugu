"""Contract tests for offline extraction of frozen atomic data."""
import json
import re
import unittest

from pages.card_data import build_card, build_cards, section_for
from tools.state_labels import parse_state


def row(identifier, quantity, states, value=100, sigma=1, unit="MHz", **fields):
    return {
        "id": identifier, "species": "88Sr", "quantity": quantity, "states": states,
        "value": value, "sigma": sigma, "unit": unit, "printed": f"{value} {unit}",
        "kind": "measured", "conditions": None,
        "source": {"identifier": f"ref:{identifier}", "citation": identifier},
    } | fields


def card(rows, scores=()):
    return build_card("Sr", rows, scores, [], "fixture")


def section(result, name):
    return next(s for s in result["sections"] if s["id"] == name)


class CardDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = build_cards()

    def test_deduplicates_by_converted_uncertainty_and_keeps_conditions(self):
        labels = ["5s2 1S0", "5s5p 3P1"]
        data = [
            row("b", "transition_frequency", labels, 400, 0.1, "GHz"),
            row("a", "transition_frequency", ["(5s2) 1S0", labels[1]], 400000, 1),
            row("c", "transition_frequency", labels, sigma=4, conditions="B=1 G"),
            row("d", "transition_frequency", labels, sigma=None),
            row("e", "transition_frequency", labels, kind="theory"),
        ]
        scores = [
            {"row": "a", "status": "info", "class": "transition", "quantity": "transition_frequency",
             "calc": 400000, "reference": 400000, "s_calc": 0.5, "unit": "MHz", "r": 0},
            {"row": "c", "status": "info", "class": "catalog_input", "quantity": "transition_frequency",
             "calc": None, "s_calc": None},
        ]
        output = section(card(data, scores), "optical_lines_levels")["rows"]
        self.assertEqual({r["id"] for r in output}, {"a", "c"})
        winner = next(r for r in output if r["id"] == "a")
        self.assertEqual(winner["alternates"][0]["value"], 400)
        self.assertEqual(winner["alternates"][0]["unit"], "GHz")
        self.assertEqual(winner["fugu"]["flag"], "takes this value")
        self.assertEqual(winner["fugu"]["uncertainty"], 0.5)
        self.assertEqual(winner["priority_rank"], 1)
        self.assertEqual(next(r for r in output if r["id"] == "c")["fugu"]["flag"],
                         "takes this value")

    def test_method_comes_from_the_selected_score(self):
        data = [row("line", "transition_frequency", ["5s2 1S0", "5s5p 3P1"])]
        score = {"row": "line", "status": "info", "class": "transition",
                 "quantity": "transition_frequency", "unit": "MHz"}
        scores = [dict(score, id="line.default", calc=101, method=["model"]),
                  dict(score, id="line.alt", calc=102, method=["alternative"])]
        entry, = section(card(data, scores), "optical_lines_levels")["rows"]
        self.assertEqual((entry["fugu"]["value"], entry["fugu"]["method"]), (101, ["model"]))

    def test_sections_and_rydberg_boundary(self):
        cases = [
            ("transition_frequency", "5s8d 3D1", "optical_lines_levels"),
            ("ionization_energy", "5s2 1S0", "optical_lines_levels"),
            ("lifetime", "5s9d 3D1", "rydberg"),
            ("transition_frequency", "5s9d 3D1 + 5s8d 3D1", "rydberg"),
            ("stark_polarizability", "|nu_Fc=1=6.6834680, L=0, F=1/2>", "rydberg"),
            ("other:hyperfine_shift", "5s7d 3D1 F=7/2", "hyperfine"),
            ("isotope_shift", "5s5p 3P1", "isotope_shifts"),
            ("magic_wavelength", "5s5p 3P1", "trapping"),
            ("c6", "5s2 1S0", "interactions"),
            ("other:dc_stark_shift_rate", "5s2 1S0", "zeeman_stark"),
            ("reduced_e2", "5s7d 3D1", "lifetimes_decays"),
        ]
        for quantity, label, expected in cases:
            with self.subTest(label=label, quantity=quantity):
                self.assertEqual(section_for(quantity, [parse_state(label)], 5), expected)

    def test_series_groups_and_no_rydberg_singles(self):
        data = [row(f"r{n}", "level_energy", [f"5s{n}d 3D1"], n * 10)
                for n in (7, 8, 9, 10)]
        data.append(row("ground", "level_energy", ["5s2 1S0"], 0, 0))
        score = {"row": "r9", "status": "pass", "class": "rydberg_energy",
                 "quantity": "level_energy", "calc": 89, "s_calc": None, "unit": "MHz"}
        result = card(data, [score])
        optical = section(result, "optical_lines_levels")
        self.assertEqual([r["id"] for r in optical["rows"]], ["ground", "r7", "r8"])
        self.assertEqual(optical["groups"][0]["n_range"], [7, 8])
        rydberg = section(result, "rydberg")
        self.assertFalse(rydberg.get("rows"))
        group, = rydberg["groups"]
        self.assertEqual(group["n_range"], [9, 10])
        self.assertEqual(group["value_range"], [90, 100])
        self.assertEqual(group["member_ids"], ["r9", "r10"])
        self.assertEqual(group["fugu_count"], 1)
        self.assertEqual(group["fugu_range"], [89, 89])
        self.assertEqual(len(result["diagram"]["rydberg_series"][0]["members"]), 2)

    def test_diagram_anchors_and_connections(self):
        result = card([
            row("wrong", "level_energy", ["5s5p 3P0"], 100, 1, "cm^-1"),
            row("origin", "transition_frequency", ["5s2 1S0", "5s5p 3P0"],
                2997.92458, 0.01, "GHz"),
            row("edge", "transition_frequency", ["5s5p 3P0", "5s6s 3S1"],
                1000, 0.1, "cm^-1"),
            row("foreign", "level_energy", ["5s 2S1/2"], 50, 0.1, "cm^-1", species="88Sr+"),
            row("ion", "ionization_energy", ["5s2 1S0"], 5.7, 0.01, "eV"),
        ])["diagram"]
        self.assertEqual([x["row_id"] for x in result["levels"] if x["energy_cm-1"] > 0],
                         ["origin", "edge"])
        self.assertAlmostEqual(result["levels"][-1]["energy_cm-1"], 1100)
        self.assertAlmostEqual(result["transitions"][-1]["wavelength_nm"], 10000)
        self.assertAlmostEqual(result["ionization_limit"]["energy_cm-1"], 45973.6004, places=3)

    def test_diagram_uses_full_two_photon_interval(self):
        data = [row("line", "transition_frequency", ["5s2 1S0", "5s6s 3S1"],
                    1000, 1, "cm^-1", convention="printed value is HALF the frequency interval")]
        result = card(data)["diagram"]
        self.assertEqual(result["levels"][-1]["energy_cm-1"], 2000)
        self.assertEqual(result["transitions"][0]["wavelength_nm"], 5000)

    def test_rydberg_pair_series_keeps_a_fixed_low_partner(self):
        data = [row("ground", "level_energy", ["5s2 1S0"], 0, 0),
                row("pair-a", "c6", ["5s91s 1S0 + 5s6s 1S0"]),
                row("pair-b", "c6", ["5s92s 1S0 + 5s6s 1S0"])]
        group, = section(card(data), "rydberg")["groups"]
        self.assertEqual(group["n_range"], [91, 92])
        self.assertIn("+ 5s6s 1S0", group["series_label"])

    def test_isotope_grid_uses_isotope_columns_and_keeps_reference(self):
        lower, upper = ["5s2 1S0", "5s5p 3P1"]
        rows = [row("a", "isotope_shift", [lower, upper], species="84Sr",
                    convention="nu(84Sr) - nu(88Sr)"),
                row("b", "isotope_shift", [lower, upper], species="84Sr",
                    convention="nu(84Sr) - nu(86Sr)"),
                row("c", "isotope_shift", [lower, upper], species="86Sr",
                    convention="nu(86Sr) - nu(88Sr)")]
        result = section(card(rows), "isotope_shifts")
        self.assertEqual(result["grid"]["isotopes"], ["84Sr", "86Sr"])
        self.assertEqual(result["grid"]["lines"][0]["cells"], [["a", "b"], ["c"]])
        self.assertEqual({r["isotope_pair"] for r in result["rows"]},
                         {"84Sr / 88Sr", "84Sr / 86Sr", "86Sr / 88Sr"})

    def test_sr_and_rb_cooling_and_repump_lines(self):
        sr, rb = (self.cards[x]["diagram"]["transitions"] for x in ("Sr", "Rb"))
        for transitions, targets in ((sr, [460.862, 689.449, 679.289, 707.197]),
                                     (rb, [780.246, 780.23268])):
            for target in targets:
                with self.subTest(wavelength=target):
                    self.assertTrue(any(abs(x["wavelength_nm"] - target) < 0.002
                                        for x in transitions))
        repump = next(t for t in rb if t.get("kind") == "derived" and t["species"] == "87Rb")
        self.assertAlmostEqual(repump["wavelength_nm"], 780.23268, places=5)
        self.assertEqual(len(repump["row_ids"]), 4)
        cooling = next(t for t in rb if abs(t["wavelength_nm"] - 780.246) < 0.0001)
        levels = {level["id"]: level for level in self.cards["Rb"]["diagram"]["levels"]}
        self.assertAlmostEqual(levels[cooling["lower_level"]]["energy_cm-1"]
                               - levels[repump["lower_level"]]["energy_cm-1"],
                               0.22798047, places=7)

    def test_header_grid_sources_and_no_score_vocabulary(self):
        sr = self.cards["Sr"]
        self.assertEqual((sr["header"]["Z"], sr["header"]["charge"]), (38, 0))
        self.assertEqual(sr["header"]["ground_state"]["n"], 5)
        self.assertAlmostEqual(sr["header"]["standard_atomic_weight"], 87.62, places=2)
        self.assertIsNone(self.cards["Fr"]["header"]["standard_atomic_weight"])
        yb = self.cards["Yb+"]["header"]["ground_state"]
        self.assertEqual((yb["n"], yb["L"], yb["J"]), (6, "S", "1/2"))
        grid = section(sr, "isotope_shifts")["grid"]
        self.assertGreater(len(grid["lines"]), 1)
        self.assertIn("84Sr", grid["isotopes"])
        self.assertEqual(len(self.cards), 18)
        forbidden = re.compile(r"(?i)\b(?:pass|fail|miss|status)\b")
        for symbol, result in self.cards.items():
            with self.subTest(symbol=symbol):
                serialized = json.dumps(result)
                self.assertFalse(forbidden.search(serialized))
                self.assertNotRegex(serialized, r'"r"\s*:')
                self.assertEqual(result["header"]["paper_count"], len(result["sources"]))
