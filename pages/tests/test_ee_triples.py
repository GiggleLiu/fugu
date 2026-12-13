"""Small synthetic CcReport fragments, without solving any atomic model."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.ee_triples import HA_TO_CM, diagnose

ROOT = Path(__file__).resolve().parents[2]


def catalog(isotope):
    return json.loads((ROOT / "atoms" / f"{isotope}.json").read_text())


def report(z=38, mass=88):
    # The singlet-like root has index zero, with an inverted energy order.
    states = [{"j": 0, "parity": 0, "label": "1S0"}, {"j": 1, "parity": 0}]
    lines = []
    for index, (energy, delta, g, d) in enumerate([(10_000, 300, 1.1, 4.5), (10_200, -100, 1.49, 0.2)]):
        label = f"J=1 odd #{index}"
        states.append({"label": label, "root_index": index, "j": 1.0, "parity": 1,
                       "method": ["ee_eom_ccsd"], "energy_cm": energy, "energy_au": energy / HA_TO_CM,
                       "triples_shift_cm": delta, "g_j": g,
                       "field_methods": {"triples_shift_cm": ["ee_eom_ccsd_triples"]}})
        lines.append({"lower": "1S0", "upper": label, "multipole": "E1", "omega_cm": energy,
                      "reduced_me": d, "units": "e a0"})
    return {"sector_kind": "ClosedShellEe", "method": ["ccsd"], "z": z, "mass_number": mass,
            "ion_charge": 0, "active_core_electrons": 10, "n_fno": 6, "l_max": 4,
            "states": states, "transitions": lines[::-1]}


class EeTriplesTest(unittest.TestCase):
    def test_single_addition_and_signed_gap_survive_a_crossing(self):
        data = report()
        sr = catalog("88Sr")
        result = diagnose(data, sr)
        self.assertEqual(result["assignment"], "provisional")
        self.assertEqual(result["1P1"]["label"], "J=1 odd #0")
        self.assertEqual(result["1P1"]["ccsd_plus_triples_cm"], 10_300)
        self.assertEqual(result["3P1"]["ccsd_plus_triples_cm"], 10_100)
        gap = result["singlet_minus_triplet"]
        self.assertEqual((gap["ccsd_cm"], gap["triples_shift_cm"], gap["ccsd_plus_triples_cm"]),
                         (-200, 400, 200))
        self.assertEqual(gap["ccsd_plus_triples_error_cm"], 200 - gap["catalog_cm"])
        self.assertEqual(data, report())
        data["states"].reverse()
        self.assertEqual(diagnose(data, sr)["singlet_minus_triplet"], gap)

    def test_cli_reads_one_report_and_refuses_missing_shift(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cc.json"
            args = [sys.executable, ROOT / "tools/ee_triples.py", path, ROOT / "atoms/88Sr.json"]
            data = report()
            path.write_text(json.dumps(data))
            output = subprocess.run(args, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(output.stdout)["species"], "88Sr")
            data["states"][-1]["triples_shift_cm"] = None
            path.write_text(json.dumps(data))
            failed = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("triples_shift_cm", failed.stderr)
            self.assertEqual(failed.stdout, "")

    def test_yb_catalog_and_zero_shift(self):
        data = report(70, 174)
        data["states"][-2]["triples_shift_cm"] = 0.0
        yb = catalog("174Yb")
        result = diagnose(data, yb)
        self.assertEqual(result["1P1"]["catalog_cm"], yb["mqdt"]["low_n_levels_cm"]["6_1P1"]["value"])
        self.assertEqual(result["1P1"]["ccsd_plus_triples_cm"], 10_000)

    def test_catalog_dipoles_cannot_change_root_identity(self):
        atom = catalog("88Sr")
        dipoles = atom["mqdt"]["low_n_e1_au"]
        dipoles["5_1S0-5_1P1"] = 3.0
        dipoles["5_1S0-5_3P1"] = 0.0
        result = diagnose(report(), atom)
        self.assertAlmostEqual(result["1P1"]["ccsd_e1_error_percent"], 50.0)
        self.assertIsNone(result["3P1"]["ccsd_e1_error_percent"])
        dipoles["5_1S0-5_1P1"] = 0.01
        dipoles["5_1S0-5_3P1"] = 4.5
        swapped = diagnose(report(), atom)
        self.assertEqual(swapped["1P1"]["label"], result["1P1"]["label"])
        self.assertEqual(swapped["3P1"]["label"], result["3P1"]["label"])

    def test_ambiguous_g_or_conflicting_dipoles_suppress_term_claims(self):
        for g, strength in [(1.25, 4.5), (1.49, 4.5), (1.1, 0.2), (1.1, 0.1)]:
            data = report()
            data["states"][-2]["g_j"] = g
            data["transitions"][-1]["reduced_me"] = strength
            result = diagnose(data, catalog("88Sr"))
            self.assertEqual(result["assignment"], "ambiguous")
            self.assertEqual(len(result["roots"]), 2)
            self.assertNotIn("singlet_minus_triplet", result)
            self.assertNotIn("1P1", result)

    def test_reject_missing_or_duplicated_evidence_and_preapplied_shift(self):
        for modify in [
            lambda r: r.update(sector_kind="OneValenceEa"),
            lambda r: r.update(mass_number=87),
            lambda r: r["states"].pop(),
            lambda r: r["states"][-1].update(root_index=0),
            lambda r: r["states"][-1].update(root_index=None),
            lambda r: r["states"][-1].update(label="J=1 odd #0"),
            lambda r: r["states"][-1].update(g_j=None),
            lambda r: r["states"][-1].update(triples_shift_cm=None),
            lambda r: r["states"][-1].update(triples_shift_cm=float("nan")),
            lambda r: r["states"][-1].update(field_methods={}),
            lambda r: r["states"][-1].update(energy_cm=10_100),
            lambda r: r["states"][-1].update(method=["ee_eom_ccsd_triples"]),
            lambda r: r["states"][-1]["field_methods"].update(energy_cm=["ee_eom_ccsd_triples"]),
            lambda r: r["transitions"].pop(),
            lambda r: r["transitions"].append(r["transitions"][0]),
            lambda r: r["transitions"][0].update(omega_cm=10_100),
        ]:
            data = report()
            modify(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                diagnose(data, catalog("88Sr"))
