import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import ground_truth_map as rules

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "tools" / "ground_truth_map.py"


def row(id, **fields):
    return {
        "id": id, "species": "88Sr+", "quantity": "level_energy", "states": ["4D5/2"],
        "unit": "MHz", "kind": "measured", "theory_input": None, "sigma": 1,
        "value": 2000, "conditions": None, "convention": "positive binding energy from the ionization limit",
        "note": None, **fields,
    }


ROWS = [
    row("level"),
    row("ambiguous", states=["4D"]),
    row("theory", kind="theory"),
    row("defined", kind="defined"),
    row("no-sigma", sigma=None),
    row("with-theory", kind="derived", theory_input=True),
    row("derived", kind="derived", theory_input=False, unit="cm^-1"),
    row("unavailable", quantity="hyperfine_constant"),
    row("unknown-zero", convention=None),
    row("bare-isotope", species="Sr+"),
]


class GroundTruthMapTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="fugu-ground-truth-map-")
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root / "tools").mkdir()
        self.generator = root / "tools" / GENERATOR.name
        shutil.copyfile(GENERATOR, self.generator)
        (root / "atoms").mkdir()
        for name in ["index.json", "88Sr+.json"]:
            shutil.copyfile(ROOT / "atoms" / name, root / "atoms" / name)
        self.database = root / "benchmarks" / "ground_truth"
        self.database.mkdir(parents=True)
        self.mapping_path = self.database / "Sr+.fugu.json"
        (self.database / "known_disagreements.json").write_text(
            '{"flags": [], "cannot_judge": {}}', encoding="utf-8",
        )
        (self.database / "Sr+.json").write_text(
            json.dumps({"element": "Sr+", "rows": ROWS}), encoding="utf-8",
        )

    def generate(self):
        result = subprocess.run(
            [sys.executable, str(self.generator), "Sr+"], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.mapping_path.read_bytes())

    def test_units_convert_source_values_to_fugu_units(self):
        c, h, hartree, bohr = (
            rules.CODATA_2022[name] for name in ("c_m_s", "h_j_s", "hartree_j", "bohr_m")
        )
        atomic_c6 = (hartree / h) * (bohr / 1e-6)**6 / 1e9
        spectroscopic_c6 = (100 * c) * (1e-10 / 1e-6)**6 / 1e9
        expected = {
            "GHz um^6": {
                "a.u.": atomic_c6, "a.u. (C6 n^-11)": atomic_c6,
                "10^-58 J m^6": 1e-58 / h / (1e-6)**6 / 1e9,
                "cm^-1 A^6": spectroscopic_c6,
                "10^7 cm^-1 A^6": 1e7 * spectroscopic_c6,
                "THz um^6": 1e12 / 1e9, "GHz um^6": 1, "GHz·µm^6": 1,
            },
            "fraction": {
                None: 1, "": 1, "dimensionless": 1, "%": 1 / 100,
                "10^-5": 10**-5, "10^-4": 10**-4,
                "1:N": 1, "10^4": 10**4,
            },
        }
        self.assertEqual(rules.UNIT_FACTORS.keys(), expected.keys())
        for target, factors in expected.items():
            self.assertEqual(rules.UNIT_FACTORS[target].keys(), factors.keys())
            for unit, factor in factors.items():
                with self.subTest(target=target, unit=unit):
                    self.assertAlmostEqual(rules.unit_factor(target, unit) / factor, 1.0, places=14)
        self.assertEqual(rules.unit_factor("GHz um^6", "x10^-58 J m^6"), expected["GHz um^6"]["10^-58 J m^6"])
        self.assertEqual(rules.unit_factor("fraction", "10^4 (printed as 1 : N x 10^4)"), 10_000)
        self.assertEqual(rules.unit_factor("fraction", "1:N (branching ratio printed as 1 : 20 538(342))"), 1)

    def test_reference_isotope_requires_catalog_abundances(self):
        atoms = {
            "86Sr": {"natural_abundance": {"value": 0.1}},
            "88Sr": {"natural_abundance": {"value": 0.8}},
            "88Sr+": {"natural_abundance": {"value": 0.01}},
        }
        lifetime = row("lifetime", species="Sr", quantity="lifetime", unit="ns",
                       states=["5s5p 1P1"], convention="natural lifetime")
        catalog = {species: {**atom, "class": "divalent", "nuclear_spin_I": 0}
                   for species, atom in atoms.items()}
        entry, = rules.build({"element": "Sr", "rows": [lifetime]}, {}, catalog, {})["mappings"]
        self.assertEqual(entry["cmd"], ["lifetime", "88Sr", "5_1P1", "--temp", "0"])
        self.assertIn("highest catalog natural abundance", entry["basis"])
        self.assertEqual(rules.resolve_isotope(lifetime, atoms), "88Sr")
        self.assertEqual(rules.resolve_isotope({**lifetime, "species": "86Sr"}, atoms), "86Sr")
        self.assertEqual(rules.resolve_isotope({**lifetime, "species": "Sr+"}, atoms), "88Sr+")
        for quantity, unit in [
            ("transition_frequency", "MHz, offset from 30 MHz"),
            ("ionization_energy", "eV"),
            ("wavelength_vacuum", "nm"),
        ]:
            with self.subTest(quantity=quantity):
                with self.assertRaisesRegex(rules.Unreviewed, "needs the isotope-shift model"):
                    rules.resolve_isotope({**lifetime, "quantity": quantity, "unit": unit}, atoms)
        with self.assertRaisesRegex(rules.Unreviewed, "quantum defects"):
            rules.resolve_isotope({**lifetime, "quantity": "quantum_defect", "unit": None}, atoms)
        with self.assertRaisesRegex(rules.Unreviewed, "natural abundance"):
            rules.resolve_isotope(lifetime, {**atoms, "88Sr": {}})
        for tie in [0.1, 0.0]:
            with self.assertRaisesRegex(rules.Unreviewed, "unique"):
                rules.resolve_isotope(lifetime, {
                    "86Sr": {"natural_abundance": {"value": tie}},
                    "88Sr": {"natural_abundance": {"value": tie}},
                })

    def test_generator_proposes_a_reviewable_ground_pair_and_branching_fraction(self):
        branch = row("fraction", species="88Sr+", quantity="branching_ratio",
                     states=["5S1/2", "5P1/2"], unit="%",
                     convention="Branching fraction of decay from 5P1/2 to 5S1/2")
        pair = row("pair", species="88Sr", quantity="c6", unit="a.u.",
                   states=["5s2 1S0", "5s2 1S0"],
                   convention="ground-state pair, V = -C6/R^6")
        result = rules.build({"element": "Sr", "rows": [branch, pair]}, {}, {
            "88Sr+": {"class": "ion"}, "88Sr": {"class": "divalent"},
        }, {})
        fraction, dispersion = result["mappings"]
        self.assertEqual(fraction["cmds"], {"a": "lifetime 88Sr+ 5P1/2 --temp 0"})
        self.assertIn("a.top_channels[final_state=5S1/2].rate_s_inv", fraction["expr"])
        self.assertIn("a.rate_radiative_s_inv", fraction["expr"])
        self.assertIn("/ 0.01", fraction["expr"])
        odds = {**branch, "unit": None, "convention": "p/(1-p), p = fraction of 5P1/2 decays to 5S1/2"}
        self.assertIn(" / (a.rate_radiative_s_inv - a.top_channels", rules.branching_ratio(odds, {"class": "ion"})["expr"])
        self.assertEqual(dispersion["cmds"], {"a": "pair 88Sr 5_1S0 --state2 5_1S0"})
        self.assertTrue(dispersion["expr"].startswith("-a.c6_ghz_um6 / "))
        with self.assertRaisesRegex(rules.Unreviewed, "sign"):
            rules.c6({**pair, "convention": "ground-state pair"}, {"class": "divalent"})

    def test_rule_matches_level_state_energy_zero_and_units(self):
        mapping = self.generate()
        self.assertEqual([entry["row"] for entry in mapping["mappings"]], ["derived", "level"])
        entry = mapping["mappings"][1]
        self.assertEqual(entry["cmd"], ["level", "88Sr+", "4D5/2"])
        self.assertEqual(entry["value"], "binding_energy_cm")
        self.assertEqual(entry["sigma"], "uncertainty.binding_energy_cm_unc")
        self.assertEqual(entry["scale"], 29979.2458)
        self.assertTrue(entry["judge"])
        self.assertTrue(entry["generated"])
        self.assertNotIn("require_sigma", entry)

    def test_generated_outputs_omit_missing_sigma_and_regenerate_old_entries(self):
        self.assertNotIn("sigma", rules.output(["example"], "value"))
        mapping = self.generate()
        for entry in mapping["mappings"]:
            del entry["generated"]
            entry["require_sigma"] = True
            entry["scale"] = -1
        self.mapping_path.write_text(json.dumps(mapping))
        regenerated = self.generate()
        self.assertEqual([entry["scale"] for entry in regenerated["mappings"]], [1.0, 29979.2458])
        self.assertTrue(all("require_sigma" not in entry for entry in regenerated["mappings"]))

    def test_disputed_reference_stays_mapped_for_information(self):
        (self.database / "known_disagreements.json").write_text(
            json.dumps({"flags": [], "cannot_judge": {"level": "disputed with another measurement"}}),
            encoding="utf-8",
        )
        entries = {entry["row"]: entry for entry in self.generate()["mappings"]}
        self.assertFalse(entries["level"]["judge"])
        self.assertEqual(entries["level"]["why_not_judge"],
                         "disputed measurement, see known_disagreements.json")
        self.assertTrue(entries["derived"]["judge"])

    def test_unreviewed_and_unavailable_account_for_eligible_rows(self):
        mapping = self.generate()
        self.assertEqual(set(mapping["unreviewed"]), {"ambiguous", "unknown-zero", "bare-isotope"})
        self.assertIn("state", mapping["unreviewed"]["ambiguous"].lower())
        self.assertIn("zero", mapping["unreviewed"]["unknown-zero"])
        self.assertIn("isotope", mapping["unreviewed"]["bare-isotope"].lower())
        self.assertIn("hyperfine_constant", mapping["not_available"])
        self.assertIn("hyperfine", mapping["not_available"]["hyperfine_constant"])

    def test_regeneration_preserves_measured_and_informational_source_reviews(self):
        reviewed = {
            "level": {"reason": "Source does not identify F"},
            "theory": {"reason": "Source does not identify the angle"},
        }
        self.mapping_path.write_text(json.dumps({
            "unreviewed": {**reviewed, "bare-isotope": "old generated reason"},
        }))
        mapping = self.generate()
        for id, reason in reviewed.items():
            self.assertEqual(mapping["unreviewed"][id], reason)
        self.assertEqual(mapping["unreviewed"]["bare-isotope"], "needs the isotope-shift model")
        self.assertNotIn("level", {entry["row"] for entry in mapping["mappings"]})

    def test_stable_bytes_and_handwritten_mapping(self):
        manual = {
            "id": "manual", "row": "level", "cmd": ["level", "88Sr+", "4D5/2"],
            "scale": 29979.2458, "sigma": "uncertainty.binding_energy_cm_unc",
            "value": "binding_energy_cm", "class": "level_energy", "basis": "model", "judge": True,
        }
        self.mapping_path.write_text(json.dumps({"mappings": [manual], "skip": {},
                                                "not_available": {}, "unreviewed": {}}))
        mapping = self.generate()
        self.assertEqual([entry for entry in mapping["mappings"] if entry["row"] == "level"], [manual])
        first = self.mapping_path.read_bytes()
        self.generate()
        self.assertEqual(self.mapping_path.read_bytes(), first)

    def test_a_conversion_does_not_judge_a_flagged_source_frequency(self):
        states = ["5S1/2", "5P1/2"]
        first = row("frequency", quantity="transition_frequency", states=states, unit="MHz",
                    note="Do not use this row as a judge until the source is clarified.",
                    source={"identifier": "test-source", "locator": "Table 1, row 'Frequency'"})
        converted = row("converted", quantity="other:transition_energy", states=states, unit="eV",
                        kind="derived", theory_input=False, note="photon energy h nu from the frequency of Table 1",
                        source={"identifier": "test-source", "locator": "Table 1, row 'Transition Energy'"})
        (self.database / "Sr+.json").write_text(
            json.dumps({"element": "Sr+", "rows": [first, converted, *ROWS[2:]]}), encoding="utf-8",
        )
        mapping = self.generate()
        self.assertNotIn("converted", {entry["row"] for entry in mapping["mappings"]})
        self.assertIn("frequency", mapping["unreviewed"]["converted"])

    def test_missing_isotope_takes_precedence_over_unavailable_quantity(self):
        rows = [row("missing", species="87Sr+", quantity="hyperfine_constant"),
                row("supported", quantity="hyperfine_constant")]
        result = rules.build({"element": "Sr+", "rows": rows}, {}, {"88Sr+": {"class": "ion"}}, {})
        self.assertIn("absent from the fugu catalog", result["unreviewed"]["missing"])
        self.assertIn("No resolved", result["unreviewed"]["supported"])
        self.assertNotIn("hyperfine_constant", result["not_available"])

    def test_ion_ground_referenced_level_uses_binding_energy_difference(self):
        result = rules.level_energy(
            row("level", species="40Ca+", states=["38S1/2"], unit="GHz",
                convention="frequency measured from the 4S1/2 ground state"),
            {"class": "ion", "nuclear_spin_I": 0},
        )
        self.assertEqual(result["cmd"], ["level", "40Ca+", "4S1/2"])
        self.assertEqual(result["minus"]["cmd"], ["level", "40Ca+", "38S1/2"])
        self.assertEqual(result["scale"], 29.9792458)

        centroid = row("centroid", species="40Ca+", states=["5P3/2"], unit="GHz",
                       convention="centroid frequency above 4S1/2")
        result = rules.level_energy(centroid, {"class": "ion", "nuclear_spin_I": 0})
        self.assertEqual(result["cmd"], ["level", "40Ca+", "4S1/2"])

    def test_identified_ion_threshold_uses_catalog_uncertainty(self):
        ref = row("threshold", species="40Ca+", states=["4S1/2", "Ca2+ limit"], unit="GHz",
                  convention=None)
        atom = {"class": "ion", "nuclear_spin_I": 0, "Ip_cm": {"uncertainty": 0.05}}
        result = rules.ionization_energy(ref, atom)
        self.assertEqual(result["cmd"], ["atom", "show", "40Ca+"])
        self.assertEqual(result["sigma"], "Ip_cm.uncertainty")
        self.assertEqual(result["basis"], "embedded catalog input")

    def test_ion_multiplicity_is_resolved_from_the_source(self):
        ref = row("interval", species="40Ca+", states=["2D3/2", "2P1/2"],
                  quantity="transition_frequency", unit="kHz",
                  source={"identifier": "arXiv:1504.03139v1"})
        atom = {"class": "ion", "nuclear_spin_I": 0}
        self.assertEqual(rules.transition_frequency(ref, atom)["cmd"],
                         ["transition", "40Ca+", "3D3/2", "4P1/2"])
        with self.assertRaisesRegex(rules.Unreviewed, "principal quantum number"):
            rules.transition_frequency({**ref, "source": {}}, atom)

    def test_steck_normalisation_is_not_a_unit_conversion(self):
        ref = row("dipole", species="23Na", states=["3^2S1/2", "3^2P1/2"], unit="a.u.",
                  convention="Steck normalisation Eq. (39); other convention is larger by sqrt(2J+1)")
        with self.assertRaisesRegex(rules.Unreviewed, "Steck"):
            rules.reduced_e1(ref, {"class": "alkali", "nuclear_spin_I": 1.5})

    def test_hydrogen_codata_resolved_centroid_interval(self):
        ref = row("hydrogen", species="1H", states=["2S1/2", "8S1/2"], unit="kHz",
                  convention=None, source={"identifier": "arXiv:2409.03787v1", "locator": "Table XI, item A9"})
        self.assertEqual(rules.transition_frequency(ref, {"class": "alkali", "nuclear_spin_I": 0.5})["cmd"],
                         ["transition", "1H", "2S1/2", "8S1/2"])

    def test_barium_signed_offset_uses_printed_iodine_zero(self):
        ref = row("offset", species="138Ba", states=["6s2 1S0", "6s6p 3P1"], convention=None,
                  unit="MHz, offset from the I2 P(52)(0-15) a1 line at 12636.64357(1) cm^-1")
        result = rules.transition_frequency(ref, {"class": "divalent", "nuclear_spin_I": 0})
        self.assertEqual(result["scale"], 1000)
        self.assertAlmostEqual(result["offset"], 378837043.67201954, delta=1e-7)

    def test_ion_quadrupole_uses_the_e2_multipole(self):
        ref = row("quadrupole", species="40Ca+", states=["4s 2S1/2", "3d 2D5/2"], unit="e a0^2",
                  convention="|S^E2| in absolute value, from A_ki = 1.11995e18 |S^E2|^2/(lambda^5 g_k)")
        result = rules.reduced_e2(ref, {"class": "ion", "nuclear_spin_I": 0})
        self.assertEqual(result["cmd"], ["transition", "40Ca+", "4S1/2", "3D5/2", "--multipole", "e2"])
        self.assertEqual(result["sigma"], "uncertainty.reduced_e2_ea02_unc")
