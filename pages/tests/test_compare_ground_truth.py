import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from tools import compare_ground_truth as compare


class ArcAtom:
    groundStateN = 2
    ionisationEnergy = 5.4

    def getEnergy(self, n, l, j):
        return {(2, 0): -5.4, (2, 1): -3.6, (3, 1): -1.4}[n, l]

    def getReducedMatrixElementJ(self, *states):
        self.states = states
        return -3.25

    def getLiteratureDME(self, *states):
        assert self.states == states
        return (1, 3.25)

    def getStateLifetime(self, n, l, j, *, temperature, includeLevelsUpTo=None):
        assert (n, l, j) == (2, 1, 0.5)
        if temperature == 0:
            assert includeLevelsUpTo is None
            return 27e-9
        assert temperature == 295 and includeLevelsUpTo >= n
        return 24e-9

    def getLandegjExact(self, l, j):
        assert (l, j) == (1, 0.5)
        return 0.6659


class PiKet:
    def __init__(self, *, species, n, l, j, m, database):
        assert species in ("Rb", "Sr88_ion", "Sr88_sqdt") and database == "stub-db"
        self.n = n

    def get_energy(self, *, unit):
        assert unit == "GHz"
        return {5: 0.0, 6: 9000.0 * compare.CM_TO_GHZ}[self.n]

    def get_lifetime(self, *, temperature, temperature_unit, unit):
        assert (temperature_unit, unit) == ("K", "us")
        return {0: 0.028, 295: 0.025}[temperature]


class PiTermKet(PiKet):
    def __init__(self, *, s, **args):
        super().__init__(**args)


def reference(id, unit, value=1, printed="1.00(10)"):
    return {"id": id, "unit": unit, "value": value, "printed": printed, "sigma": 0.1}


def mapped(id, row, cmd, value, scale=1, **fields):
    return {"id": id, "row": row, "class": row, "cmd": cmd, "value": value, "scale": scale, **fields}


class CompareGroundTruthTest(unittest.TestCase):
    def setUp(self):
        self.arc = compare.Arc(SimpleNamespace(Lithium7=ArcAtom))
        self.pi = compare.PairInteraction(SimpleNamespace(KetAtom=PiKet), "stub-db")

    def test_supported_dipole_uses_symmetric_reduced_magnitude_and_marks_lookup(self):
        row = reference("r", "e a0", 3.25)
        entry = mapped("z", "r", ["transition", "7Li", "2S1/2", "2P1/2"],
                       "reduced_e1_ea0", abs=True)
        self.assertEqual(compare.cell(self.arc, row, entry),
                         {"value": 3.25, "unit": "e a0", "basis": "table lookup"})

    def test_pairinteraction_species_keys(self):
        expected = {
            "1H": "H", "6Li": "Li", "7Li": "Li", "23Na": "Na", "39K": "K",
            "40K": "K", "41K": "K", "85Rb": "Rb", "87Rb": "Rb", "133Cs": "Cs",
            "88Sr+": "Sr88_ion", "88Sr": "Sr88_sqdt", "171Yb": "Yb171_mqdt",
            "173Yb": "Yb173_mqdt", "174Yb": "Yb174_mqdt",
        }
        self.assertEqual(compare.PI_ATOMS, expected)
        for isotope, key in expected.items():
            with self.subTest(isotope=isotope):
                self.assertEqual(self.pi.model(isotope), key)

    def test_missing_local_pairinteraction_table(self):
        with tempfile.TemporaryDirectory() as temporary:
            database = SimpleNamespace(download_missing=False, database_dir=Path(temporary))
            pi = compare.PairInteraction(SimpleNamespace(), database)
            entry = mapped("z", "r", ["transition", "173Yb", "6_1S0", "6_3P0"], "frequency_ghz")
            self.assertEqual(compare.cell(pi, reference("r", "GHz"), entry),
                             {"value": None, "reason": "table not downloaded"})

    def test_pairinteraction_reports_a_failed_table_lookup_with_the_same_reason(self):
        def missing_ket(**kwargs):
            raise RuntimeError("No tables found for species 'Cs'. Check /some/machine/path")

        pi = compare.PairInteraction(SimpleNamespace(KetAtom=missing_ket), "stub-db")
        entry = mapped("z", "r", ["lifetime", "133Cs", "6P1/2"], "tau_radiative_us")
        self.assertEqual(compare.cell(pi, reference("r", "ns"), entry),
                         {"value": None, "reason": "table not downloaded"})

    def test_tool_error_is_stable_across_exception_types_and_messages(self):
        row = reference("r", "ns")
        entry = mapped("z", "r", ["lifetime", "133Cs", "6P1/2"], "tau_radiative_us")
        for error in (RuntimeError("a path and traceback"), ValueError("host-specific diagnostics")):
            def broken_ket(**kwargs):
                raise error

            pi = compare.PairInteraction(SimpleNamespace(KetAtom=broken_ket), "stub-db")
            self.assertEqual(compare.cell(pi, row, entry),
                             {"value": None, "reason": "tool calculation failed"})

    def test_isotope_sensitive_frequency_is_not_assigned_to_a_generic_rb_table(self):
        row = reference("r", "GHz")
        entry = mapped("z", "r", ["transition", "87Rb", "5S1/2", "5P1/2"], "frequency_ghz")
        self.assertEqual(compare.cell(self.pi, row, entry),
                         {"value": None, "reason": "table isotope is ambiguous at this precision"})
        entry["cmd"] = ["transition", "40K", "4S1/2", "4P1/2"]
        self.assertEqual(compare.cell(self.pi, row, entry),
                         {"value": None, "reason": "table describes 39K"})

    def test_mqdt_uses_the_only_state_within_the_energy_window(self):
        row = reference("r", "cm^-1")
        entry = mapped("z", "r", ["level", "174Yb", "30_3D2"], "energy_cm")

        def result(energies):
            def basis(species, *, n, l, j, m, database):
                assert (species, n, l, j, m) == ("Yb174_mqdt", (30, 30), (2, 2), (2, 2), (0, 0))
                return SimpleNamespace(kets=[
                    SimpleNamespace(get_energy=lambda *, unit, e=e: e * compare.CM_TO_GHZ)
                    for e in energies
                ])

            with tempfile.TemporaryDirectory() as temporary:
                fugu = Path(temporary) / "fugu"
                fugu.write_text("#!/bin/sh\nprintf '%s\\n' '{\"energy_cm\": 50295.3}'\n", encoding="utf-8")
                fugu.chmod(0o700)
                pi = compare.PairInteraction(SimpleNamespace(BasisAtom=basis), "stub-db", fugu=fugu)
                return compare.cell(pi, row, entry)

        self.assertAlmostEqual(result((50295.31, 50296.0))["value"], 50295.31)
        self.assertEqual(result((50295.31, 50295.5)),
                         {"value": None, "reason": "multiple MQDT states within 0.25 cm^-1"})
        self.assertEqual(result((50296.0,)),
                         {"value": None, "reason": "no MQDT state within 0.25 cm^-1"})

    def test_energy_lookup_has_provenance_from_the_tools_stored_level(self):
        with tempfile.TemporaryDirectory() as temporary:
            atom = ArcAtom()
            atom.dataFolder = temporary
            atom.levelDataFromNIST = "levels.ascii"
            (Path(temporary) / "levels.ascii").write_text(
                "1s2.2s | 2S | 1/2 | 0.000000 | \n"
                "1s2.2p | 2P | 1/2 | 1.800000 | \n",
                encoding="utf-8",
            )
            arc = compare.Arc(SimpleNamespace(Lithium7=lambda: atom))
            entry = mapped("z", "r", ["transition", "7Li", "2S1/2", "2P1/2"], "frequency_ghz")
            self.assertEqual(compare.cell(arc, reference("r", "GHz"), entry)["basis"], "table lookup")

    def test_reference_unit_and_ground_zero(self):
        row = reference("r", "cm^-1", 1)
        entry = mapped("z", "r", ["level", "7Li", "2S1/2"], "binding_energy_cm",
                       minus={"cmd": ["level", "7Li", "3P1/2"], "value": "binding_energy_cm"})
        self.assertAlmostEqual(compare.cell(self.arc, row, entry)["value"], 4 * compare.CM_PER_EV)
        entry = mapped("z", "r", ["transition", "88Sr+", "5S1/2", "6P1/2"], "frequency_ghz",
                       scale=1e6, offset=1000)
        result = compare.cell(self.pi, {**row, "unit": "kHz"}, entry)
        self.assertEqual(result["unit"], "kHz")
        self.assertAlmostEqual(result["value"], 9000 * 29_979_245.8 - 1000, delta=0.0001)
        entry = mapped("z", "r", ["level", "87Rb", "5S1/2"], "binding_energy_cm")
        self.assertIn("origin", compare.cell(self.pi, row, entry)["reason"])
        pi = compare.PairInteraction(SimpleNamespace(KetAtom=PiTermKet), "stub-db")
        entry = mapped("z", "r", ["level", "88Sr", "6_1P1"], "energy_cm")
        self.assertEqual(compare.cell(pi, row, entry)["value"], 9000.0)

    def test_electronic_g_uses_fine_structure_and_free_electron_spin_g(self):
        row = reference("r", None)
        entry = mapped("z", "r", ["zeeman", "7Li", "2P1/2"], "lande_gj")
        self.assertAlmostEqual(compare.cell(self.arc, row, entry)["value"], 0.6659)
        entry["value"] = "lande_gf"
        self.assertIn("hyperfine", compare.cell(self.arc, row, entry)["reason"])

    def test_lifetime_temperature_and_photoionization(self):
        row = reference("r", "ns")
        entry = mapped("z", "r", ["lifetime", "7Li", "2P1/2", "--temp", "0"],
                       "tau_radiative_us", scale=1000)
        self.assertAlmostEqual(compare.cell(self.arc, row, entry)["value"], 27.0)
        entry["cmd"][1:3] = ["87Rb", "5P1/2"]
        self.assertAlmostEqual(compare.cell(self.pi, row, entry)["value"], 28.0)
        entry["cmd"][1:3] = ["88Sr", "4_1D2"]
        entry["cmd"][-1] = "0"
        entry["value"] = "tau_radiative_us"
        self.assertIn("intercombination and E2", compare.cell(self.arc, row, entry)["reason"])

    def test_lifetime_can_show_a_value_with_a_channel_note(self):
        row = reference("r", "ns")
        note = "the temperature matches, but direct blackbody photoionization is not covered"
        for tool, species, state, lifetime in (
            (self.arc, "7Li", "2P1/2", 24.0),
            (self.pi, "87Rb", "5P1/2", 25.0),
        ):
            with self.subTest(tool=tool):
                entry = mapped("z", "r", ["lifetime", species, state, "--temp", "295"],
                               "tau_total_with_pi_us", scale=1000)
                cell = compare.cell(tool, row, entry)
                self.assertIsNotNone(cell["value"], cell)
                self.assertAlmostEqual(cell["value"], lifetime)
                self.assertEqual(cell["unit"], "ns")
                self.assertIn("T=295 K", cell["basis"])
                self.assertEqual(cell["note"], note)
                self.assertNotIn("reason", cell)
                entry["value"] = "tau_total_us"
                self.assertNotIn("note", compare.cell(tool, row, entry))

    def test_incomplete_lifetime_displays_the_estimate_and_preserves_convergence_failure(self):
        class UnconvergedAtom(ArcAtom):
            def getStateLifetime(self, n, l, j, *, temperature, includeLevelsUpTo):
                assert temperature == 295
                return (100 - includeLevelsUpTo) * 1e-9

        arc = compare.Arc(SimpleNamespace(Lithium7=UnconvergedAtom))
        row = reference("r", "ns")
        entry = mapped("z", "r", ["lifetime", "7Li", "2P1/2", "--temp", "295"],
                       "tau_total_with_pi_us", scale=1000)
        cell = compare.cell(arc, row, entry)
        self.assertIsNotNone(cell["value"], cell)
        self.assertAlmostEqual(cell["value"], 59.0)
        self.assertIn("photoionization is not covered", cell["note"])
        self.assertIn("basis did not converge", cell["note"])
        self.assertIn("nmax=41", cell["basis"])

        entry["value"] = "tau_total_us"
        cell = compare.cell(arc, row, entry)
        self.assertIsNone(cell["value"])
        self.assertIn("basis did not converge", cell["reason"])

    def test_basis_search_uses_the_printed_unit_and_precision(self):
        calls = []

        class Polarizability:
            def __init__(self, atom, n, l, j):
                self.args = (n, l, j)

            def defineBasis(self, minimum, maximum):
                calls.append((minimum, maximum))

            def getPolarizability(self, wavelength, *, units):
                assert self.args == (2, 0, 0.5) and wavelength == 1 and units == "a.u."
                return 10.0, 0, 0, 1.0

        self.arc.calculations = SimpleNamespace(DynamicPolarizability=Polarizability)
        row = reference("r", "a.u.")
        entry = mapped("z", "r", ["pol", "7Li", "2S1/2"], "alpha_scalar_au")
        result = compare.cell(self.arc, row, entry)
        self.assertEqual(result["value"], 11)
        self.assertIn("nmax=27", result["basis"])
        self.assertEqual(calls, [(2, 17), (2, 27)])

    def test_snapshot_covers_all_mapping_ids_and_is_order_stable(self):
        rows = {"rows": [reference("r", "ns")]}
        entries = [
            mapped("z", "r", ["lifetime", "7Li", "2P1/2", "--temp", "0"], "tau_radiative_us"),
            mapped("a", "r", ["tuneout", "7Li"], "wavelength_nm"),
        ]
        args = dict(adapters={"arc": self.arc, "pairinteraction": self.pi}, run_date="2026-12-09",
                    versions={"arc": "3.10.2", "pairinteraction": "2.7.0"})
        first = compare.build_snapshot(rows, {"mappings": entries}, **args)
        second = compare.build_snapshot(rows, {"mappings": list(reversed(entries))}, **args)
        self.assertEqual(list(first["cells"]), ["a", "z"])
        self.assertEqual(json.dumps(first), json.dumps(second))
        self.assertEqual(set(first["cells"]["a"]), {"arc", "pairinteraction"})
        self.assertIn("reason", first["cells"]["a"]["arc"])
        self.assertEqual(first["tools"], args["versions"])

    def test_cli_names_missing_package(self):
        program = Path(compare.__file__)
        result = subprocess.run([sys.executable, "-S", str(program)], text=True, capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("ARC-Alkali-Rydberg-Calculator==3.10.2", result.stderr)
        self.assertIn("compare-ground-truth", result.stderr)

    def test_cli_writes_one_comparison_file_per_mapping_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            command = [sys.executable, "-S", str(Path(compare.__file__)), "--directory", temporary]
            (root / "arc.py").write_text(
                "class Lithium7:\n"
                "    def getStateLifetime(self, *state, temperature):\n"
                "        return 2.7e-8\n",
                encoding="utf-8",
            )
            (root / "pairinteraction.py").write_text("def Database(**kwargs): pass\n", encoding="utf-8")
            for package, pin in [("ARC_Alkali_Rydberg_Calculator", "3.10.2"), ("pairinteraction", "2.7.0")]:
                info = root / f"{package}-{pin}.dist-info"
                info.mkdir()
                (info / "METADATA").write_text(f"Name: {package}\nVersion: {pin}\n", encoding="utf-8")
            frozen = json.dumps({"rows": [reference("r", "ns")]})
            entry = mapped("lifetime", "r", ["lifetime", "7Li", "2P1/2", "--temp", "0"],
                           "tau_radiative_us", scale=1000)
            for element in ("Li", "Mg+"):
                (root / f"{element}.json").write_text(frozen, encoding="utf-8")
                entries = [entry] if element == "Li" else []
                (root / f"{element}.fugu.json").write_text(json.dumps({"mappings": entries}), encoding="utf-8")
            result = subprocess.run(command, env={"PYTHONPATH": temporary}, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((root / "Li.json").read_text(), frozen)
            output = json.loads((root / "Li.compare.json").read_text())
            self.assertAlmostEqual(output["cells"]["lifetime"]["arc"]["value"], 27)
            self.assertEqual(json.loads((root / "Mg+.compare.json").read_text())["cells"], {})


if __name__ == "__main__":
    unittest.main()
