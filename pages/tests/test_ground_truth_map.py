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
    def test_labelled_low_level_lifetimes_use_spontaneous_rates(self):
        atom = {
            "class": "divalent", "nuclear_spin_I": 0,
            "mqdt": {"low_n_levels_cm": {"3_3P1": 21870.0, "3_1D2": 45800.0}},
        }
        cases = [("3s3p 3P1", "ms", "3_3P1", 0.001),
                 ("3d4s 1D2", "x10^6 ns", "3_1D2", 0.001)]
        for term, unit, label, scale in cases:
            measured = row("lifetime", species="24Mg", quantity="lifetime", states=[term],
                           unit=unit, convention=None)
            mapped = rules.lifetime(measured, atom)
            self.assertEqual(mapped["cmd"], ["lifetime", "24Mg", label, "--temp", "0"])
            self.assertEqual(mapped["value"], "tau_radiative_us")
            self.assertEqual(mapped["scale"], scale)

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="fugu-ground-truth-map-")
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root / "tools").mkdir()
        self.generator = root / "tools" / GENERATOR.name
        shutil.copyfile(GENERATOR, self.generator)
        units = GENERATOR.with_name("ground_truth_units.json")
        shutil.copyfile(units, self.generator.with_name(units.name))
        (root / "atoms").mkdir()
        for name in ["index.json", "88Sr+.json", "nuclear.json"]:
            shutil.copyfile(ROOT / "atoms" / name, root / "atoms" / name)
        self.database = root / "benchmarks" / "ground_truth"
        self.database.mkdir(parents=True)
        self.mapping_path = self.database / "Sr+.fugu.json"
        (self.database / "known_disagreements.json").write_text(
            '{"flags": [], "cannot_judge": {}}', encoding="utf-8",
        )
        (self.database / "partial_uncertainty.json").write_text("{}", encoding="utf-8")
        (self.database / "Sr+.json").write_text(
            json.dumps({"element": "Sr+", "rows": ROWS}), encoding="utf-8",
        )

    def generate(self):
        result = subprocess.run(
            [sys.executable, str(self.generator), "Sr+"], capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(self.mapping_path.read_bytes())

    def test_isotope_shifts_use_the_whole_signed_holdout_group(self):
        shifts = [
            row("forward", quantity="isotope_shift", unit="kHz"),
            row("reverse", quantity="isotope_shift"),
            row("other-pair", quantity="isotope_shift"),
            row("component", quantity="isotope_shift"),
            row("sign", quantity="isotope_shift"),
        ]
        def selected(id, a, b, lower="5S1/2", upper="5P1/2"):
            return {"id": id, "species": "Sr+", "iso_a": a, "iso_b": b,
                    "lower": lower, "upper": upper}
        isotope_fits = {
            "rows": [selected("forward", 88, 86), selected("reverse", 86, 88, "5P1/2", "5S1/2"),
                     selected("other-pair", 86, 84)],
            "fit": {"information_only": False},
            "excluded": {
                "hyperfine": [{"id": "component", "reason": "resolved hyperfine component"}],
                "sign": [{"id": "sign", "reason": "ambiguous sign"}],
            },
        }
        database = {"element": "Sr+", "rows": shifts}
        existing = {"not_available": {"isotope_shift": "obsolete"}}
        result = rules.build(database, existing, {}, {}, isotope_fits=isotope_fits)
        mapped = {entry["row"]: entry for entry in result["mappings"]}
        self.assertEqual(mapped["forward"]["cmd"],
                         ["transition", "86Sr+", "5S1/2", "5P1/2", "--isotope-reference", "88",
                          "--isotope-shift-only", "--holdout", "forward,reverse"])
        self.assertEqual(mapped["forward"]["value"], "isotope_shift_mhz")
        self.assertEqual(mapped["forward"]["sigma"], "isotope_shift_sigma_mhz")
        self.assertEqual(mapped["forward"]["scale"], 1000.0)
        self.assertEqual(mapped["reverse"]["cmd"][1:4], ["88Sr+", "5P1/2", "5S1/2"])
        self.assertEqual(mapped["reverse"]["cmd"][-1], "forward,reverse")
        self.assertEqual(mapped["other-pair"]["cmd"][-1], "other-pair")
        self.assertEqual(result["not_available"], {"component": "resolved hyperfine component"})
        self.assertEqual(result["unreviewed"], {"sign": "ambiguous sign"})

        isotope_fits["fit"]["information_only"] = True
        result = rules.build(database, result, {}, {}, isotope_fits=isotope_fits)
        self.assertFalse(any(entry["judge"] for entry in result["mappings"]))

    def test_units_convert_source_values_to_fugu_units(self):
        c, h, hartree, bohr = (
            rules.CODATA_2022[name] for name in ("c_m_s", "h_j_s", "hartree_j", "bohr_m")
        )
        atomic_c6 = (hartree / h) * (bohr / 1e-6)**6 / 1e9
        spectroscopic_c6 = (100 * c) * (1e-10 / 1e-6)**6 / 1e9
        expected = {
            "MHz": {
                "Hz": 1e-6, "kHz": 1e-3, "MHz": 1, "GHz": 1e3,
                "THz": 1e6, "cm^-1": 29979.2458, "mHz": 1e-9, "MHz (h x MHz)": 1,
            },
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

    def test_reference_isotope_uses_nuclear_abundances_for_catalog_isotopes(self):
        atoms = {"86Sr": {}, "88Sr": {}, "88Sr+": {}}
        nuclear = {
            "86Sr": {"abundance_percent": {"value": "9.86"}},
            "88Sr": {"abundance_percent": {"value": "82.58"}},
            "90Sr": {"abundance_percent": {"value": "99"}},
        }
        lifetime = row("lifetime", species="Sr", quantity="lifetime", unit="ns",
                       states=["5s5p 1P1"], convention="natural lifetime")
        catalog = {species: {**atom, "class": "divalent", "nuclear_spin_I": 0}
                   for species, atom in atoms.items()}
        entry, = rules.build({"element": "Sr", "rows": [lifetime]}, {}, catalog, {}, nuclear)["mappings"]
        self.assertEqual(entry["cmd"], ["lifetime", "88Sr", "5_1P1", "--temp", "0"])
        self.assertIn("highest catalog natural abundance", entry["basis"])
        self.assertEqual(rules.resolve_isotope(lifetime, atoms, nuclear), "88Sr")
        self.assertEqual(rules.resolve_isotope({**lifetime, "species": "86Sr"}, atoms, nuclear), "86Sr")
        self.assertEqual(rules.resolve_isotope({**lifetime, "species": "Sr+"}, atoms, nuclear), "88Sr+")
        for quantity, unit in [
            ("transition_frequency", "MHz, offset from 30 MHz"),
            ("ionization_energy", "eV"),
            ("wavelength_vacuum", "nm"),
        ]:
            with self.subTest(quantity=quantity):
                with self.assertRaisesRegex(rules.Unreviewed, "needs the isotope-shift model"):
                    rules.resolve_isotope({**lifetime, "quantity": quantity, "unit": unit}, atoms, nuclear)
        with self.assertRaisesRegex(rules.Unreviewed, "quantum defects"):
            rules.resolve_isotope({**lifetime, "quantity": "quantum_defect", "unit": None}, atoms, nuclear)
        self.assertEqual(rules.resolve_isotope(lifetime, atoms, {"86Sr": nuclear["86Sr"]}), "86Sr")
        with self.assertRaisesRegex(rules.Unreviewed, "natural abundance"):
            rules.resolve_isotope(lifetime, atoms, {})
        for tie in ["9.86", "0"]:
            with self.assertRaisesRegex(rules.Unreviewed, "unique"):
                rules.resolve_isotope(lifetime, atoms, {
                    "86Sr": {"abundance_percent": {"value": tie}},
                    "88Sr": {"abundance_percent": {"value": tie}},
                })

    def test_generator_reads_abundances_from_the_nuclear_file(self):
        lifetime = row("lifetime", species="Sr+", quantity="lifetime", unit="ns",
                       states=["5P1/2"], convention="natural lifetime")
        (self.database / "Sr+.json").write_text(
            json.dumps({"element": "Sr+", "rows": [lifetime]}), encoding="utf-8",
        )
        entry, = self.generate()["mappings"]
        self.assertEqual(entry["cmd"], ["lifetime", "88Sr+", "5P1/2", "--temp", "0"])
        self.assertIn("highest catalog natural abundance", entry["basis"])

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
        self.assertIn("hyperfine constant A, B or C unspecified",
                      mapping["not_available"]["unavailable"])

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

    def test_catalog_and_hyperfine_component_errors_are_distinct(self):
        rows = [row("missing", species="87Sr+", quantity="hyperfine_constant"),
                row("supported", quantity="hyperfine_constant")]
        result = rules.build({"element": "Sr+", "rows": rows}, {}, {"88Sr+": {"class": "ion"}}, {})
        self.assertIn("outside the fugu catalog", result["not_available"]["missing"])
        self.assertIn("hyperfine constant A, B or C unspecified",
                      result["not_available"]["supported"])
        self.assertNotIn("hyperfine_constant", result["not_available"])

    def test_hyperfine_a_and_intervals_use_the_calculated_mhz(self):
        atoms = {"87Rb": {"class": "alkali", "nuclear_spin_I": 99}}
        nuclear = {"87Rb": {"spin": {"value": "3/2"}, "Q_barn": {"value": "0.1335"}}}
        rows = [
            row("a", species="87Rb", quantity="hyperfine_constant", states=["5^2S1/2"], convention="A", unit="kHz"),
            row("magnitude", species="87Rb", quantity="hyperfine_constant", states=["5^2S1/2"],
                convention="A", printed="|10(1)| MHz"),
            row("assigned-sign", species="87Rb", quantity="hyperfine_constant", states=["5^2S1/2"],
                convention="A", value=-10, printed="-10(1) MHz",
                note="sign assigned by the survey from a scaling law"),
            row("splitting", species="87Rb", quantity="hyperfine_splitting", states=["5S1/2"], unit="mHz"),
            row("splitting-rev", species="87Rb", quantity="hyperfine_splitting",
                states=["5S1/2"], convention="E(F=1) - E(F=2)", unit="MHz"),
            row("splitting-unsigned-neg", species="87Rb", quantity="hyperfine_splitting",
                states=["5S1/2"], convention="zero-field splitting", value=-6834.0, unit="MHz"),
            row("b", species="87Rb", quantity="hyperfine_constant", states=["5P3/2"], convention="B", unit="MHz"),
            row("c", species="87Rb", quantity="other:hyperfine_constant_C", states=["5P3/2"], convention="C"),
            row("large-j-f", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2 F=2 - F=3"], convention="E(F=3) - E(F=2)", unit="MHz"),
            row("large-j-delta-only", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2"], convention="Delta nu_3-2", unit="MHz"),
            row("large-j-rev", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2 F=2 - F=3"], convention="zero-field splitting E(F=2) - E(F=3)", unit="MHz"),
            row("large-j-printed-abs", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2 F=2 - F=3"], convention="E(F=2) - E(F=3)", printed="|87.0(1)| MHz", unit="MHz"),
            row("large-j-unsigned-formula", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2 F=2 - F=3"], convention="unsigned |E(F=2) - E(F=3)|", unit="MHz"),
            row("large-j-bad-mag", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2 F=1 - F=2"], printed="|51.6(1)| MHz",
                source={"locator": "Delta nu_3-2"}, unit="MHz"),
            row("large-j-abs", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2 F=2 - F=3"], convention="zero-field splitting", unit="MHz"),
            row("large-j-ambig", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2 F=2 - F=3"], convention="F'=2 - F'=3 interval Delta_D", unit="MHz"),
            row("large-j-lewty-neg", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2"], convention="column header -deltaW (Hz), transition F=0 -> F=1", unit="MHz"),
            row("large-j-lewty-pos", species="87Rb", quantity="hyperfine_splitting",
                states=["5P3/2"], convention="deltaW, transition F=0 -> F=1", unit="MHz"),
            row("large-j", species="87Rb", quantity="hyperfine_splitting", states=["5P3/2"]),
            row("large-j-suffix", species="87Rb", quantity="hyperfine_splitting", states=["6H11/2"]),
            row("uncatalogued", species="85Rb", quantity="hyperfine_constant", states=["5S1/2"], convention="A"),
        ]
        result = rules.build({"element": "Rb", "rows": rows}, {}, atoms, {}, nuclear, {"a": "only statistical"})
        by_id = {entry["id"]: entry for entry in result["mappings"]}
        a = by_id["a"]
        assigned = by_id["assigned-sign"]
        b = by_id["b"]
        large_j_f = by_id["large-j-f"]
        magnitude = by_id["magnitude"]
        split = by_id["splitting"]
        self.assertEqual(a["cmd"], ["hyperfine", "87Rb", "5S1/2"])
        self.assertEqual(a["value"], "a_mhz")
        self.assertEqual(a["scale"], 1000)
        self.assertFalse(a["judge"])
        self.assertEqual(a["why_not_judge"], "only statistical")
        self.assertNotIn("abs", a)
        self.assertTrue(magnitude["abs"])
        self.assertEqual(magnitude["value"], "a_mhz")
        self.assertTrue(assigned["abs"])
        self.assertEqual(assigned["scale"], -1)
        self.assertEqual(b["cmd"], ["hyperfine", "87Rb", "5P3/2"])
        self.assertEqual(b["value"], "b_mhz")
        self.assertEqual(large_j_f["cmds"], {"a": "hyperfine 87Rb 5P3/2"})
        self.assertEqual(large_j_f["expr"], "(3 * a.a_mhz + 1 * a.b_mhz)")
        self.assertEqual(by_id["large-j-delta-only"]["expr"], "(3 * a.a_mhz + 1 * a.b_mhz)")
        self.assertEqual(by_id["large-j-rev"]["expr"], "(-3 * a.a_mhz - 1 * a.b_mhz)")
        self.assertEqual(by_id["large-j-printed-abs"]["expr"], "abs((3 * a.a_mhz + 1 * a.b_mhz))")
        self.assertEqual(by_id["large-j-unsigned-formula"]["expr"], "abs((3 * a.a_mhz + 1 * a.b_mhz))")
        self.assertEqual(by_id["large-j-abs"]["expr"], "abs((3 * a.a_mhz + 1 * a.b_mhz))")
        self.assertEqual(by_id["large-j-lewty-neg"]["expr"], "(1 * a.a_mhz - 1 * a.b_mhz)")
        self.assertEqual(by_id["large-j-lewty-pos"]["expr"], "(-1 * a.a_mhz + 1 * a.b_mhz)")
        self.assertEqual(split["cmds"], {"a": "hyperfine 87Rb 5S1/2"})
        self.assertEqual(split["expr"], "(1.5 + 0.5) * a.a_mhz / 1e-09")
        self.assertEqual(by_id["splitting-rev"]["expr"], "-(1.5 + 0.5) * a.a_mhz")
        self.assertEqual(by_id["splitting-unsigned-neg"]["expr"], "abs((1.5 + 0.5) * a.a_mhz)")
        padded = row("padded-j", species="87Rb", quantity="hyperfine_splitting",
                     states=["5S01/2"], unit="MHz")
        self.assertEqual(rules.hyperfine_mapping(padded, atoms, nuclear)["expr"], "(1.5 + 0.5) * a.a_mhz")
        reasons = result["not_available"]
        self.assertIn("octupole", reasons["c"])
        self.assertIn("Need two explicit F levels", reasons["large-j"])
        self.assertIn("Need two explicit F levels", reasons["large-j-suffix"])
        self.assertIn("sign or subtraction order", result["unreviewed"]["large-j-ambig"])
        self.assertIn("disagrees with the state F levels", reasons["large-j-bad-mag"])
        self.assertIn("outside the fugu catalog", reasons["uncatalogued"])

    def test_hyperfine_A_uses_evaluated_isotope_outside_catalog(self):
        requested = row("a", species="210Fr", quantity="hyperfine_constant",
                        states=["7s 2S1/2"], convention="A")
        atom = {"class": "alkali", "nuclear_spin_I": 1.5}
        nucleus = {
            "spin": {"value": "6"}, "mu_N": {"value": "4.38"}, "r_rms_fm": {"value": "5.55"},
        }
        entry = rules.hyperfine_mapping(requested, {"223Fr": atom}, {"210Fr": nucleus})
        self.assertEqual(entry["cmd"], ["hyperfine", "210Fr", "7S1/2"])
        self.assertEqual(entry["value"], "a_mhz")
        splitting = rules.hyperfine_mapping(
            {**requested, "quantity": "hyperfine_splitting", "unit": "MHz"},
            {"223Fr": atom}, {"210Fr": nucleus},
        )
        self.assertEqual(splitting["cmds"], {"a": "hyperfine 210Fr 7S1/2"})
        self.assertEqual(splitting["expr"], "(6 + 0.5) * a.a_mhz")
        no_mu = {"spin": {"value": "6"}, "Q_barn": {"value": "0.19"}, "r_rms_fm": {"value": "5.55"}}
        b_req = row("b-nomu", species="210Fr", quantity="hyperfine_constant",
                    states=["7p 2P3/2"], convention="B")
        with self.assertRaisesRegex(rules.Unreviewed, "magnetic moment"):
            rules.hyperfine_mapping(b_req, {"223Fr": atom}, {"210Fr": no_mu})

    def test_hyperfine_mapping_feeds_explicit_ritz_table_for_diffuse_alkali_states(self):
        atom = {
            "class": "alkali",
            "Z": {"value": 37},
            "nuclear_spin_I": 1.5,
            "quantum_defects": {
                "convention": "fixed_n_minus_delta0",
                "series": {"S1/2": [3.1311804, 0.1784]},
                "series_meta": {"S1/2": {"convention": "fixed_n_minus_delta0"}},
            },
        }
        nuclear = {"87Rb": {"spin": {"value": "3/2"}}}
        localized = row("loc", species="87Rb", quantity="hyperfine_constant",
                        states=["7S1/2"], convention="A", unit="MHz")
        diffuse = row("dif", species="87Rb", quantity="hyperfine_constant",
                      states=["10S1/2"], convention="A", unit="MHz")
        self.assertEqual(
            rules.hyperfine_mapping(localized, {"87Rb": atom}, nuclear)["cmd"],
            ["hyperfine", "87Rb", "7S1/2"],
        )
        self.assertEqual(
            rules.hyperfine_mapping(diffuse, {"87Rb": atom}, nuclear)["cmd"],
            [
                "hyperfine", "87Rb", "10S1/2",
                "--qdt-anchor", "7S1/2",
                "--ritz-mu", "3.1311804,0.1784",
                "--ritz-convention", "fixed",
            ],
        )

    def test_resolved_frequency_needs_both_endpoints_and_complete_hyperfine(self):
        reference = row("interval", species="87Rb", quantity="transition_frequency",
                        states=["5S1/2 F=2", "5P1/2 (F'=1)"], convention=None)
        atom = {"class": "alkali", "nuclear_spin_I": 1.5}
        entry = rules.transition_frequency(reference, atom)
        self.assertEqual(entry["cmd"], ["transition", "87Rb", "5S1/2_F2", "5P1/2_F1"])
        with self.assertRaisesRegex(rules.Unreviewed, "other endpoint"):
            rules.transition_frequency({**reference, "states": ["5S1/2 F=2", "5P1/2"]}, atom)
        quad = rules.transition_frequency(
            {**reference, "states": ["5S1/2 F=2", "5P3/2 F=3"]}, atom
        )
        self.assertEqual(quad["cmd"], ["transition", "87Rb", "5S1/2_F2", "5P3/2_F3"])
        rb_with_z = {**atom, "Z": {"value": 37}}
        with self.assertRaisesRegex(rules.Unreviewed, "Dirac-Fock radial box"):
            rules.transition_frequency(
                {**reference, "states": ["5P3/2 F=3", "19S1/2 F=2"]}, rb_with_z
            )
        with self.assertRaisesRegex(rules.Unreviewed, "Dirac-Fock radial box"):
            rules.transition_frequency(
                {**reference, "states": ["5P3/2 F=3", "6G9/2 F=5"]}, rb_with_z
            )
        h_atom = {"class": "alkali", "Z": {"value": 1}, "nuclear_spin_I": 0.5}
        h_trans = rules.transition_frequency(
            row("h-1s-6s", species="1H", quantity="transition_frequency",
                states=["1S1/2 F=1", "6S1/2 F=1"], unit="GHz"),
            h_atom,
        )
        self.assertEqual(h_trans["cmd"], ["transition", "1H", "1S1/2_F1", "6S1/2_F1", "--bound-qed"])
        entry = rules.transition_frequency(
            {**reference, "states": ["5S1/2 F=2", "5P3/2 (center of gravity)"]}, atom
        )
        self.assertEqual(entry["cmd"][-1], "5P3/2")

    def test_polarizability_cgs_si_units_tuneout_and_divalent_hyperfine(self):
        k_atom = {"class": "alkali", "Z": {"value": 19}, "nuclear_spin_I": 1.5}
        pol_cgs = row("pol-cgs", species="39K", quantity="polarizability",
                      states=["4S1/2"], unit="x10^-24 cm^3",
                      convention="static dipole polarizability")
        pol_entry = rules.polarizability(pol_cgs, k_atom)
        self.assertEqual(pol_entry["cmd"], ["pol", "39K", "4S1/2"])
        self.assertEqual(pol_entry["value"], "alpha_scalar_au")
        self.assertAlmostEqual(
            pol_entry["scale"], (rules.CODATA_2022["bohr_m"] * 1e10) ** 3, places=9
        )

        pol_diff = row("pol-diff", species="7Li", quantity="polarizability",
                       states=["2S1/2", "2P1/2"], unit="kHz/(kV/cm)^2",
                       convention="differential static scalar polarizability alpha(2P1/2) - alpha(2S1/2)")
        diff_entry = rules.polarizability(pol_diff, k_atom)
        self.assertEqual(diff_entry["cmd"], ["pol", "7Li", "2P1/2"])
        self.assertEqual(diff_entry["minus"]["cmd"], ["pol", "7Li", "2S1/2"])

        tuneout = row("to-k", species="39K", quantity="tuneout_wavelength",
                      states=["4S1/2"], unit="nm",
                      conditions="zero-field, linearly polarized",
                      convention="ground-state centroid scalar polarizability tune-out vacuum wavelength between D1 and D2")
        to_entry = rules.tuneout_wavelength(tuneout, k_atom)
        self.assertEqual(to_entry["cmd"], ["tuneout", "39K"])
        self.assertEqual(to_entry["value"], "wavelength_nm")
        with self.assertRaisesRegex(rules.Unreviewed, "explicitly in vacuum"):
            rules.tuneout_wavelength({**tuneout, "convention": "scalar polarizability between D1 and D2 in air"}, k_atom)
        with self.assertRaisesRegex(rules.Unreviewed, "scalar D1–D2 zero"):
            rules.tuneout_wavelength({**tuneout, "convention": "longest tune-out vacuum wavelength"}, k_atom)
        with self.assertRaisesRegex(rules.Unreviewed, "hyperfine sublevel"):
            rules.tuneout_wavelength(
                {**tuneout, "conditions": "F=3, zero-field"}, k_atom
            )
        with self.assertRaisesRegex(rules.Unreviewed, "hyperfine-centroid convention"):
            rules.tuneout_wavelength(
                {**tuneout, "convention": "scalar polarizability tune-out vacuum wavelength between D1 and D2"},
                k_atom,
            )
        with self.assertRaisesRegex(rules.Unreviewed, "disagrees with F"):
            rules.tuneout_wavelength(
                {**tuneout, "states": ["4S1/2 F=2"], "conditions": "F=1, zero-field"},
                k_atom,
            )
        with self.assertRaisesRegex(rules.Unreviewed, "isotope-shift model"):
            rules.resolve_isotope(
                {**tuneout, "species": "K"},
                {"39K": k_atom},
                {"39K": {"abundance_percent": {"value": 93.2581}}},
            )

        sr_atom = {"class": "divalent", "Z": {"value": 38}, "nuclear_spin_I": 4.5}
        sr_nuc = {"87Sr": {"spin": {"value": "9/2"}, "Q_barn": {"value": "0.305"}}}
        sr_b = row("sr-b", species="87Sr", quantity="hyperfine_constant",
                   states=["5s5p 3P1"], convention="B", unit="MHz")
        self.assertEqual(
            rules.hyperfine_mapping(sr_b, {"87Sr": sr_atom}, sr_nuc)["cmd"],
            ["hyperfine", "87Sr", "5_3P1"],
        )
        self.assertEqual(
            rules.hyperfine_mapping(sr_b, {"87Sr": sr_atom}, sr_nuc)["value"],
            "b_mhz",
        )
        sr_high = row("sr-hi", species="87Sr", quantity="hyperfine_constant",
                      states=["5s5d 3D1"], convention="A", unit="MHz")
        with self.assertRaisesRegex(rules.Unreviewed, "principal valence states"):
            rules.hyperfine_mapping(sr_high, {"87Sr": sr_atom}, sr_nuc)

        sr_life = row("sr-life", species="88Sr", quantity="lifetime",
                      states=["5s10p 1P1"], unit="us", conditions="300 K blackbody radiation")
        with self.assertRaisesRegex(rules.NotAvailable, "photoionization"):
            rules.lifetime(sr_life, sr_atom)
        sr_atoms = {"88Sr": {**sr_atom, "nuclear_spin_I": 0.0}}
        first_build = rules.build({"element": "Sr", "rows": [sr_life]}, {}, sr_atoms, {})
        self.assertIn("sr-life", first_build["not_available"])
        sr_life_0k = {**sr_life, "conditions": "natural lifetime"}
        rebuilt = rules.build({"element": "Sr", "rows": [sr_life_0k]}, first_build, sr_atoms, {})
        self.assertNotIn("sr-life", rebuilt["not_available"])
        self.assertEqual([m["row"] for m in rebuilt["mappings"]], ["sr-life"])

        yb_atom = {"class": "divalent", "Z": {"value": 70}, "nuclear_spin_I": 0.0}
        yb_half = row("yb-half", species="174Yb", quantity="transition_frequency",
                      states=["6s2 1S0", "6s30s 1S0"], unit="GHz",
                      convention="printed value is half the frequency interval between the two states")
        half_entry = rules.transition_frequency(yb_half, yb_atom)
        self.assertAlmostEqual(half_entry["scale"], 0.5)

        yb_kuroda = row("yb-kuroda", species="174Yb", quantity="stark_polarizability",
                        states=["6s40d 1D2"], unit="h mHz/(V/cm)^2 (alpha0/nu6s^7)",
                        conditions="m_J = 0",
                        convention="Delta E = -(1/2) alpha0 F^2")
        kuroda_entry = rules.stark_polarizability(yb_kuroda, yb_atom)
        self.assertEqual(kuroda_entry["cmds"], {"a": "stark 174Yb 40_1D2 --mj 0", "b": "level 174Yb 40_1D2"})
        self.assertIn("b.nu", kuroda_entry["expr"])

    def test_principal_fj_separation_uses_the_printed_reference_and_sign(self):
        reference = row("interval", species="87Sr", quantity="other:level_separation",
                        states=["5s40s 3S1 F=11/2", "5s40s 1S0 F=9/2"],
                        convention="DeltaE = E(state) - E(5sns 3S1, F=11/2) of the same n")
        entry = rules.level_separation(reference, {"class": "divalent", "nuclear_spin_I": 4.5})
        self.assertEqual(entry["cmd"], ["level", "87Sr", "40_1S0_F9/2"])
        self.assertEqual(entry["minus"]["cmd"], ["level", "87Sr", "40_3S1_F11/2"])

    def test_odd_parity_hyperfine_g_factor_uses_upper_ionic_threshold(self):
        reference = row("odd-gf", species="171Yb", quantity="g_factor", unit="dimensionless",
                        states=["|nu_Fc=1=40.5956832, L=odd (1 or 3), F=3/2>"],
                        convention="g_F multiplying m_F mu_B B")
        atom = {"class": "divalent", "nuclear_spin_I": 0.5}
        entry = rules.g_factor(reference, atom)
        self.assertEqual(entry["cmd"], ["level", "171Yb", "40.5956832_ODD_F3/2"])
        self.assertEqual(entry["value"], "lande_gf")

        lower_threshold = {**reference, "states": [reference["states"][0].replace("Fc=1", "Fc=0")]}
        with self.assertRaisesRegex(rules.Unreviewed, "upper ionic hyperfine threshold"):
            rules.g_factor(lower_threshold, atom)

    def test_signed_g4_states_select_the_singlet_and_triplet(self):
        self.assertEqual(rules.exact_state("6s34g + G4", "divalent"), "34_1G4")
        self.assertEqual(rules.exact_state("6s34g - G4", "divalent"), "34_3G4")

    def test_mqdt_inputs_are_identified_by_paper_and_fitted_spectrum(self):
        atom = {"class": "divalent", "nuclear_spin_I": 0.5}
        source = {"identifier": "arXiv:2406.01482v2", "locator": "Table S25, row 1"}
        reference = row("energy", species="171Yb", states=["|nu_Fc=1=26.7220724, L=0, F=1/2>"],
                        convention="energy above the 6s2 1S0 ground state", source=source)
        sources = {"arXiv:2406.01482": {"171Yb": ["S25"]}}
        results = rules.build({"element": "Yb", "rows": [reference]}, {}, {"171Yb": atom}, {},
                              mqdt_sources=sources)
        entry, = results["mappings"]
        self.assertFalse(entry["judge"])
        self.assertEqual(entry["class"], "catalog_input")
        self.assertEqual(entry["why_not_judge"], "the model's parameters come from this paper")
        self.assertFalse(rules.mqdt_fit_input({**reference, "quantity": "g_factor"}, sources))
        self.assertFalse(rules.mqdt_fit_input({**reference, "species": "174Yb"}, sources))
        roman = {
            **reference,
            "species": "174Yb",
            "quantity": "transition_frequency",
            "source": {"identifier": "arXiv:1805.02712v2", "locator": "Table IV (6s(n+1)s-6snd), row n = 28"},
        }
        roman_sources = {"arXiv:1805.02712": {"174Yb": ["IV"]}}
        self.assertTrue(rules.mqdt_fit_input(roman, roman_sources))
        self.assertFalse(rules.mqdt_fit_input({**roman, "source": {**roman["source"], "locator": "Table V, row 1"}}, roman_sources))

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
        result = rules.transition_frequency(ref, {"class": "alkali", "nuclear_spin_I": 0.5})
        self.assertEqual(result["cmd"], ["transition", "1H", "2S1/2", "8S1/2", "--bound-qed"])
        self.assertNotIn("sigma", result)
        # Missing Bethe logarithm stays on PointDirac with uncertainty.
        ref_5s = row("hydrogen-5s", species="1H", states=["2S1/2", "5S1/2"], unit="kHz",
                     convention="hyperfine centroid frequency")
        res_5s = rules.transition_frequency(ref_5s, {"class": "alkali", "nuclear_spin_I": 0.5})
        self.assertEqual(res_5s["cmd"], ["transition", "1H", "2S1/2", "5S1/2"])
        self.assertEqual(res_5s["sigma"], rules.FREQUENCY_SIGMA)

    def test_ab_initio_isotope_shifts_for_underdetermined_one_valence_species(self):
        # 3-isotope alkali (K): King-plot holdout cannot separate K and F, so use --cc-isotope-shift.
        k_rows = [
            row("k41-d1", species="41K", quantity="isotope_shift", unit="MHz"),
            row("k40-5p", species="40K", quantity="isotope_shift", unit="MHz"),
            row("k41-fs", species="41K", quantity="isotope_shift", unit="MHz"),
        ]
        k_fits = {
            "rows": [
                {"id": "k41-d1", "species": "K", "iso_a": 39, "iso_b": 41, "lower": "4S1/2", "upper": "4P1/2"},
                {"id": "k40-5p", "species": "K", "iso_a": 39, "iso_b": 40, "lower": "4S1/2", "upper": "5P1/2"},
                {"id": "k41-fs", "species": "K", "iso_a": 39, "iso_b": 41, "lower": "4P1/2", "upper": "4P3/2"},
            ],
            "fit": {"information_only": False},
            "excluded": {},
        }
        k_atoms = {"39K": {"class": "alkali", "Z": {"value": 19}, "z_net": 1}}
        k_nuclear = {f"{a}K": {"r_rms_fm": {"value": 3.4}} for a in (39, 40, 41)}
        k_res = rules.build({"element": "K", "rows": k_rows}, {}, k_atoms, {}, nuclear=k_nuclear, isotope_fits=k_fits)
        k_mapped = {e["row"]: e for e in k_res["mappings"]}
        self.assertEqual(k_mapped["k41-d1"]["cmd"], ["transition", "41K", "4S1/2", "4P1/2", "--isotope-reference", "39", "--cc-isotope-shift"])
        self.assertTrue(k_mapped["k41-d1"]["judge"])
        self.assertNotIn("sigma", k_mapped["k41-d1"])
        # Intra-multiplet fine-structure interval stays off --cc-isotope-shift (omits relativistic recoil).
        self.assertIn("--isotope-shift-only", k_mapped["k41-fs"]["cmd"])

        # 2-isotope hydrogen (H): use --bound-qed transition frequency difference.
        h_rows = [row("hd-1s2s", species="2H", quantity="isotope_shift", unit="kHz")]
        h_fits = {
            "rows": [{"id": "hd-1s2s", "species": "H", "iso_a": 1, "iso_b": 2, "lower": "1S1/2", "upper": "2S1/2"}],
            "fit": {"information_only": True},
            "excluded": {},
        }
        h_atoms = {"1H": {"class": "alkali", "Z": {"value": 1}, "z_net": 1}}
        h_res = rules.build({"element": "H", "rows": h_rows}, {}, h_atoms, {}, isotope_fits=h_fits)
        h_entry, = h_res["mappings"]
        self.assertTrue(h_entry["judge"])
        self.assertEqual(h_entry["cmds"], {
            "a": "transition 2H 1S1/2 2S1/2 --bound-qed",
            "b": "transition 1H 1S1/2 2S1/2 --bound-qed",
        })
        self.assertEqual(h_entry["expr"], "(a.frequency_ghz - b.frequency_ghz) * 1000000")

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

    def test_catalog_inputs_exclude_only_the_source_and_matching_series(self):
        source = {"identifier": "arXiv:1000.0001v2", "citation": "Paper A"}
        rows = [
            row("coefficient", quantity="quantum_defect", states=["nD5/2", "delta0"],
                unit="dimensionless", source=source),
            row("fitted-level", source={**source, "identifier": "arXiv:1000.0001v3"}),
            row("fitted-transition", quantity="transition_frequency",
                states=["5S1/2", "8D5/2"], source=source),
            row("other-series", states=["4D3/2"], source=source),
            row("other-paper", source={**source, "identifier": "arXiv:1000.0002v1"}),
            row("quoted", source=source, origin="Independent paper"),
        ]
        atom = {"class": "ion", "nuclear_spin_I": 0, "quantum_defects": {
            "low_n_anchors": {"5S1/2": [1.0, "old"]},
        }}
        provenance = {"ports": [{"species": "88Sr+", "item": "series/D5/2", "data": [
            {"row": "coefficient", "order": 0, "paper": ["identifier", "arXiv:1000.0001"],
             "scale": 1},
        ]}]}
        results = rules.build({"element": "Sr+", "rows": rows}, {}, {"88Sr+": atom}, {},
                              energy_provenance=provenance)
        entries = {entry["row"]: entry for entry in results["mappings"]}
        self.assertEqual(entries["coefficient"]["why_not_judge"],
                         "this row is the source of a catalog number")
        self.assertEqual(entries["coefficient"]["value"], "quantum_defects.series.D5/2.0")
        for key in ("fitted-level", "fitted-transition"):
            self.assertEqual(entries[key]["why_not_judge"],
                             "the catalog's series parameters were fitted to this paper's levels")
            self.assertEqual(entries[key]["class"], "catalog_input")
            self.assertFalse(entries[key]["judge"])
        for key in ("other-series", "other-paper", "quoted"):
            self.assertTrue(entries[key]["judge"])

    def test_quoted_row_used_in_wrapper_fit_is_catalog_input(self):
        source = {"identifier": "arXiv:1000.0001v2", "citation": "Paper A"}
        rows = [
            row("quoted-independent", source=source, origin="Independent paper"),
            row(
                "quoted-in-fit",
                source=source,
                origin="Earlier paper",
                note="quoted by a later paper (Table II literature rows used in their global fit)",
            ),
        ]
        atom = {"class": "ion", "nuclear_spin_I": 0, "quantum_defects": {
            "low_n_anchors": {"5S1/2": [1.0, "old"]},
        }}
        provenance = {"ports": [{"species": "88Sr+", "item": "series/D5/2", "data": [
            {"row": "coefficient", "order": 0, "paper": ["identifier", "arXiv:1000.0001"],
             "scale": 1},
        ]}]}
        results = rules.build({"element": "Sr+", "rows": rows}, {}, {"88Sr+": atom}, {},
                              energy_provenance=provenance)
        entries = {entry["row"]: entry for entry in results["mappings"]}
        self.assertTrue(entries["quoted-independent"]["judge"])
        self.assertEqual(entries["quoted-in-fit"]["class"], "catalog_input")
        self.assertFalse(entries["quoted-in-fit"]["judge"])
        self.assertEqual(
            entries["quoted-in-fit"]["why_not_judge"],
            "the catalog's series parameters were fitted to this paper's levels",
        )

    def test_catalog_reversion_restores_handwritten_judging(self):
        source = {"identifier": "arXiv:1000.0001v2", "citation": "Paper A"}
        reference = row("level", source=source)
        database = {"element": "Sr+", "rows": [reference]}
        atom = {"class": "ion", "nuclear_spin_I": 0}
        handwritten = {"id": "level", "row": "level", "cmd": ["level", "88Sr+", "4D5/2"],
                       "value": "binding_energy_cm", "scale": 1, "class": "level_energy",
                       "basis": "handwritten conversion", "judge": True}
        provenance = {"ports": [{"species": "88Sr+", "item": "series/D5/2", "data": [
            {"row": "coefficient", "order": 0, "paper": ["identifier", "arXiv:1000.0001"]},
        ]}]}
        masked = rules.build(database, {"mappings": [handwritten]}, {"88Sr+": atom}, {},
                             energy_provenance=provenance)
        self.assertFalse(masked["mappings"][0]["judge"])
        restored = rules.build(database, masked, {"88Sr+": atom}, {}, energy_provenance={"ports": []})
        entry, = restored["mappings"]
        self.assertTrue(entry["judge"])
        self.assertEqual((entry["class"], entry["basis"]), ("level_energy", "handwritten conversion"))
        self.assertNotIn("why_not_judge", entry)

    def test_catalog_reversion_restores_generated_judging(self):
        reference = row("level")
        existing = {"mappings": [{"id": "level", "row": "level", "class": "catalog_input",
                                  "judge": False, "generated": True}]}
        results = rules.build({"element": "Sr+", "rows": [reference]}, existing,
                              {"88Sr+": {"class": "ion", "nuclear_spin_I": 0}}, {},
                              energy_provenance={"ports": []})
        entry, = results["mappings"]
        self.assertTrue(entry["judge"])
        self.assertEqual(entry["class"], "level_energy")

    def test_catalog_ionization_input_keeps_same_paper_levels_judging(self):
        source = {"identifier": "arXiv:1000.0001v2", "citation": "Paper A"}
        rows = [
            row("threshold", quantity="ionization_energy", states=["5S1/2"], source=source),
            row("quoted-threshold", quantity="ionization_energy", states=["5S1/2"], source={},
                origin="Paper A", convention="first ground-state ionization limit"),
            row("d3", states=["4D3/2"], source=source),
            row("d5", states=["4D5/2"], source=source),
            row("other", states=["5P1/2"], source=source),
            row("transition", quantity="transition_frequency", states=["5S1/2", "4D3/2"],
                source=source, convention="hyperfine-free line centre"),
        ]
        atom = {"class": "ion", "nuclear_spin_I": 0, "Ip_cm": {"uncertainty": 1.0}}
        provenance = {"ports": [{"species": "88Sr+", "item": "Ip_cm", "aliases": ["quoted-threshold"], "data": [
            {"row": "threshold", "paper": ["identifier", "arXiv:1000.0001"], "scale": 1, "fit_series": ["D"]},
        ]}]}
        result = rules.build({"element": "Sr+", "rows": rows}, {}, {"88Sr+": atom}, {},
                             energy_provenance=provenance)
        entries = {entry["row"]: entry for entry in result["mappings"]}
        self.assertFalse(entries["threshold"]["judge"])
        for key in ("d3", "d5", "other", "transition", "quoted-threshold"):
            self.assertTrue(entries[key]["judge"], key)

    def test_derived_isotope_bound_qed_transition(self):
        # Use the real catalog atom JSON representation (`Z`, not `atomic_number`).
        h1 = json.loads((rules.ROOT / "atoms" / "1H.json").read_text(encoding="utf-8"))
        nuclear = {
            "1H": {"A": 1, "spin": {"value": "1/2"}},
            "2H": {"A": 2, "spin": {"value": "1"}},
        }
        d_row = row(
            "h2-1s2s",
            species="2H",
            quantity="transition_frequency",
            states=["1S1/2", "2S1/2"],
            unit="kHz",
            convention="hyperfine centroid transition frequency",
        )
        for fits in ({"rows": [], "fit": {"levels": {"H": {}}, "lambda": {"1": 0.0, "2": 0.0}, "information_only": True}}, None):
            entry, info = rules.derived_isotope_transition(d_row, {"1H": h1}, nuclear, fits, {})
            self.assertEqual(entry["cmd"], ["transition", "2H", "1S1/2", "2S1/2", "--bound-qed"])
            self.assertIsNone(info)
            self.assertNotIn("sigma", entry)

    def test_derived_interval_of_catalog_anchors_is_informational(self):
        paper_a = {"identifier": "doi:10.1103/example.2020", "citation": "R. Li et al., PRL 124, 063002 (2020)"}
        paper_b = {"identifier": "arXiv:1212.2220", "citation": "R. C. Brown et al., PRA 87, 032504 (2013)"}
        paper_c = {"identifier": "arXiv:1301.9999", "citation": "J. Smith et al., PRA 88, 012345 (2013)"}
        paper_same_author_diff_paper = {
            "identifier": "arXiv:1305.9999", "citation": "R. C. Brown et al., PRA 88, 099999 (2013)",
        }
        paper_coauthor = {
            "identifier": "arXiv:1306.9999", "citation": "J. Smith, R. C. Brown, PRA 87, 032504 (2013)",
        }
        paper_cross = {"identifier": "arXiv:1302.9999", "citation": "C. J. Sansonetti et al., PRA 88, 022222 (2013)"}
        self.assertEqual(rules._citation_identities(paper_b["citation"]), {("brown", "87", "032504", "2013")})
        self.assertEqual(rules._citation_identities(paper_c["citation"]), {("smith", "88", "012345", "2013")})
        self.assertEqual(
            rules._citation_identities("Sansonetti et al., PRL 107, 023001 (2011) & PRL 109, 259901(E) (2012)"),
            {("sansonetti", "107", "023001", "2011"), ("sansonetti", "109", "259901", "2012")},
        )
        self.assertEqual(rules._citation_identities("Brown et al. (2013)"), set())
        atom6 = {
            "class": "alkali", "nuclear_spin_I": 1.0,
            "quantum_defects": {"low_n_anchors": {
                "2P1/2": {"value": 28583.8, "source": paper_a["citation"]},
                "2P3/2": {"value": 28583.5, "source": paper_a["citation"]},
            }},
        }
        atom7 = {
            "class": "alkali", "nuclear_spin_I": 1.5,
            "quantum_defects": {"low_n_anchors": {
                "2P1/2": [28583.5, "Sansonetti et al., PRL 107, 023001 (2011); Brown et al., PRA 87, 032504 (2013)"],
                "2P3/2": {"value": 28583.2, "source": paper_b["citation"]},
            }},
        }
        atom7_base = {
            "class": "alkali", "nuclear_spin_I": 1.5,
            "quantum_defects": {"low_n_anchors": {
                "2P1/2": [28583.5, "Sansonetti et al., PRL 107, 023001 (2011); Brown et al., PRA 87, 032504 (2013)"],
                "2P3/2": [28583.2, "Sansonetti et al., PRL 107, 023001 (2011); Brown et al., PRA 87, 032504 (2013)"],
            }},
        }
        rows = [
            row("fs6-self", species="6Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity", source=paper_a),
            row("fs6-indep", species="6Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity", source=paper_b),
            row("fs7-self", species="7Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity", source=paper_b),
            row("fs7-quoted", species="7Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity",
                source=paper_b, origin="H. Orth et al., Z. Phys. A 273, 221 (1975)"),
            row("fs7-quoted-same", species="7Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity",
                source=paper_c, origin="R. C. Brown et al., Phys. Rev. A 87, 032504 (2013)"),
        ]
        provenance = {"ports": [
            {"species": "6Li", "item": "anchor/2P1/2", "data": [{"row": "d1", "paper": ["identifier", paper_a["identifier"]], "scale": 1}]},
            {"species": "6Li", "item": "anchor/2P3/2", "data": [{"row": "d2", "paper": ["identifier", paper_a["identifier"]], "scale": 1}]},
            {"species": "7Li", "item": "anchor/2P3/2", "data": [{"row": "d2-7", "paper": ["identifier", paper_b["identifier"]], "scale": 1}]},
        ]}
        result = rules.build({"element": "Li", "rows": rows}, {}, {"6Li": atom6, "7Li": atom7}, {},
                             energy_provenance=provenance)
        by_id = {m["row"]: m for m in result["mappings"]}
        self.assertFalse(by_id["fs6-self"]["judge"])
        self.assertEqual(by_id["fs6-self"]["class"], "catalog_input")
        self.assertFalse(by_id["fs7-self"]["judge"])
        self.assertEqual(by_id["fs7-self"]["class"], "catalog_input")
        self.assertFalse(by_id["fs7-quoted-same"]["judge"])
        self.assertEqual(by_id["fs7-quoted-same"]["class"], "catalog_input")
        self.assertTrue(by_id["fs6-indep"]["judge"])
        self.assertTrue(by_id["fs7-quoted"]["judge"])

        # Negative tests on base-anchor citation matching: different author, same author & year
        # with different volume/page, coauthor-only match, or cross-segment mix all stay judged.
        neg_rows = [
            row("fs7-same-year-other-author", species="7Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity", source=paper_c),
            row("fs7-same-author-diff-paper", species="7Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity", source=paper_same_author_diff_paper),
            row("fs7-coauthor", species="7Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity", source=paper_coauthor),
            row("fs7-cross-segment", species="7Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="derived", theory_input=False,
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity", source=paper_cross),
        ]
        neg_result = rules.build({"element": "Li", "rows": neg_rows}, {}, {"7Li": atom7_base}, {})
        neg_by_id = {m["row"]: m for m in neg_result["mappings"]}
        for key in neg_by_id:
            self.assertTrue(neg_by_id[key]["judge"], key)

        # Classification must occur before divalent `batch_levels` rewrites `level` to `series`.
        div_paper = {"identifier": "doi:10.1103/div.2024", "citation": "A. Doe et al., PRA 109, 012345 (2024)"}
        div_atom = {
            "class": "divalent", "nuclear_spin_I": 0.0,
            "mqdt": {"low_n_levels_cm": {
                "5_3P0": {"value": 14317.5, "source": div_paper["citation"]},
                "5_3P1": {"value": 14504.3, "source": div_paper["citation"]},
            }},
        }
        div_rows = [
            row("div-interval", species="88Sr", quantity="transition_frequency",
                states=["5s5p 3P0", "5s5p 3P1"], unit="GHz", kind="derived", theory_input=False,
                convention="states listed [i, f]", source=div_paper),
            row("div-unsigned", species="88Sr", quantity="transition_frequency",
                states=["5s5p 3P0", "5s5p 3P1"], unit="GHz", kind="derived", theory_input=False,
                convention="ordinary transition frequency", source=div_paper),
            row("div-wavelength", species="88Sr", quantity="wavelength_vacuum",
                states=["5s5p 3P0", "5s5p 3P1"], unit="nm", kind="derived", theory_input=False,
                convention="vacuum wavelength", source=div_paper),
            row("div-e1", species="88Sr", quantity="reduced_e1",
                states=["5s5p 3P0", "5s5p 3P1"], unit="a.u.", kind="derived", theory_input=False,
                convention="|<lj||r||l'j'>|", source=div_paper),
            row("div-extra", species="88Sr", quantity="level_energy",
                states=["5s6p 3P0"], unit="cm^-1", kind="measured",
                convention="energy above the 5s2 1S0 ground state", source=paper_c),
        ]
        div_prov = {"ports": [
            {"species": "88Sr", "item": "anchor/5_3P0", "data": [{"row": "p0", "paper": ["identifier", div_paper["identifier"]], "scale": 1}]},
            {"species": "88Sr", "item": "anchor/5_3P1", "data": [{"row": "p1", "paper": ["identifier", div_paper["identifier"]], "scale": 1}]},
        ]}
        div_res = rules.build({"element": "Sr", "rows": div_rows}, {}, {"88Sr": div_atom}, {},
                              energy_provenance=div_prov)
        div_by_id = {m["row"]: m for m in div_res["mappings"]}
        self.assertFalse(div_by_id["div-interval"]["judge"])
        self.assertEqual(div_by_id["div-interval"]["class"], "catalog_input")
        self.assertEqual(div_by_id["div-interval"]["minus"]["cmd"][0], "series")
        self.assertFalse(div_by_id["div-unsigned"]["judge"])
        self.assertEqual(div_by_id["div-unsigned"]["class"], "catalog_input")
        self.assertEqual(div_by_id["div-unsigned"]["cmd"][0], "transition")
        self.assertFalse(div_by_id["div-wavelength"]["judge"])
        self.assertEqual(div_by_id["div-wavelength"]["class"], "catalog_input")
        self.assertTrue(div_by_id["div-e1"]["judge"])

    def test_base_anchor_direct_and_quoted_measurements_are_informational(self):
        nasiri = {"identifier": "https://example.invalid/nasiri", "citation": "S. Nasiri et al., ADNDT 149, 101559 (2023)"}
        brown = {"identifier": "arXiv:1212.2220", "citation": "R. C. Brown et al., PRA 87, 032504 (2013)"}
        other = {"identifier": "arXiv:1301.9999", "citation": "J. Smith et al., PRA 88, 012345 (2013)"}
        atom7 = {
            "class": "alkali", "nuclear_spin_I": 1.5,
            "Ip_cm": {"value": 43487.1594},
            "quantum_defects": {"low_n_anchors": {
                "2S1/2": [43487.1594, "NIST ASD / Bushaw et al., PRA 75, 052503 (2007)"],
                "2P1/2": [28583.511295, "Sansonetti et al., PRL 107, 023001 (2011) & PRL 109, 259901(E) (2012); Brown et al., PRA 87, 032504 (2013)"],
                "2P3/2": {"value": 28583.175953, "source": brown["citation"]},
            }},
        }
        rows = [
            row("d1-quoted", species="7Li", quantity="transition_frequency",
                states=["2 2S1/2", "2 2P1/2"], unit="cm^-1", kind="derived", theory_input=False,
                convention="transition energy (wavenumber), hyperfine centre of gravity",
                source=nasiri, origin="C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011)"),
            row("d1-erratum", species="7Li", quantity="transition_frequency",
                states=["2 2S1/2", "2 2P1/2"], unit="MHz", kind="measured",
                convention="hyperfine centre of gravity",
                source=nasiri, origin="C. J. Sansonetti et al., Phys. Rev. Lett. 109, 259901(E) (2012)"),
            row("d1-direct", species="7Li", quantity="transition_frequency",
                states=["2 2S1/2", "2 2P1/2"], unit="MHz", kind="measured",
                convention="hyperfine centre of gravity", source=brown),
            row("d1-indep", species="7Li", quantity="transition_frequency",
                states=["2 2S1/2", "2 2P1/2"], unit="cm^-1", kind="measured",
                convention="hyperfine centre of gravity",
                source=nasiri, origin="L. J. Radziemski et al., Phys. Rev. A 52, 4462 (1995)"),
            row("d1-hf", species="7Li", quantity="transition_frequency",
                states=["2 2S1/2 F=1", "2 2P1/2 F=1"], unit="MHz", kind="measured",
                convention="ordinary frequency",
                source=nasiri, origin="C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011)"),
            row("fs-sansonetti", species="7Li", quantity="other:fine_structure_interval",
                states=["2p 2P1/2", "2p 2P3/2"], unit="MHz", kind="measured",
                convention="E(2P3/2) - E(2P1/2), hyperfine centres of gravity",
                source=brown, origin="C. J. Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011)"),
        ]
        prov = {"ports": [
            {"species": "7Li", "item": "anchor/2P3/2", "data": [{"row": "d2", "paper": ["identifier", brown["identifier"]], "scale": 1}]},
        ]}
        res = rules.build({"element": "Li", "rows": rows}, {}, {"7Li": atom7}, {}, energy_provenance=prov)
        by_id = {m["row"]: m for m in res["mappings"]}
        self.assertFalse(by_id["d1-quoted"]["judge"])
        self.assertEqual(by_id["d1-quoted"]["class"], "catalog_input")
        self.assertEqual(by_id["d1-quoted"]["why_not_judge"], "this row quotes the measurement used by the catalog")
        self.assertFalse(by_id["d1-erratum"]["judge"])
        self.assertEqual(by_id["d1-erratum"]["class"], "catalog_input")
        self.assertEqual(by_id["d1-erratum"]["why_not_judge"], "this row quotes the measurement used by the catalog")
        self.assertFalse(by_id["d1-direct"]["judge"])
        self.assertEqual(by_id["d1-direct"]["class"], "catalog_input")
        self.assertEqual(by_id["d1-direct"]["why_not_judge"], "this row is the source of a catalog number")
        self.assertTrue(by_id["d1-indep"]["judge"])
        self.assertTrue(by_id["d1-hf"]["judge"])
        self.assertTrue(by_id["fs-sansonetti"]["judge"])

        # Divalent single-level base anchor must be classified before `batch_levels` rewrites `level` to `series`.
        div_atom = {
            "class": "divalent", "nuclear_spin_I": 0.0,
            "mqdt": {"low_n_levels_cm": {
                "5_1S0": 0.0,
                "5_3P0": [14317.5, "A. Doe et al., PRA 109, 012345 (2024)"],
            }},
        }
        div_rows = [
            row("div-level-quoted", species="88Sr", quantity="level_energy",
                states=["5s5p 3P0"], unit="cm^-1", kind="measured",
                convention="energy above the 5s2 1S0 ground state",
                source=other, origin="A. Doe et al., Phys. Rev. A 109, 012345 (2024)"),
            row("div-level-other", species="88Sr", quantity="level_energy",
                states=["5s6p 3P0"], unit="cm^-1", kind="measured",
                convention="energy above the 5s2 1S0 ground state", source=other),
        ]
        div_res = rules.build({"element": "Sr", "rows": div_rows}, {}, {"88Sr": div_atom}, {})
        div_by_id = {m["row"]: m for m in div_res["mappings"]}
        self.assertFalse(div_by_id["div-level-quoted"]["judge"])
        self.assertEqual(div_by_id["div-level-quoted"]["class"], "catalog_input")
        self.assertEqual(div_by_id["div-level-quoted"]["cmd"][0], "series")
        self.assertTrue(div_by_id["div-level-other"]["judge"])

    def test_ported_anchor_excludes_quoted_origin_and_unit_converted_table(self):
        atom = {
            "class": "divalent", "nuclear_spin_I": 0.0,
            "mqdt": {"low_n_levels_cm": {"5_1S0": 0.0, "5_3P0": 14317.5}},
        }
        paper = "A. Doe et al., PRA 109, 012345 (2024)"
        table = {"identifier": "compiled-frequency-table", "locator": "Table 1, frequency"}
        anchor = row("clock", species="88Sr", quantity="transition_frequency",
                     states=["5s2 1S0", "5s5p 3P0"], unit="MHz",
                     value=14317.5 * 29979.2458,
                     convention="frequency from the 5s2 1S0 ground state", source=table, origin=paper)
        same_paper = {**anchor, "id": "clock-reprinted", "source": {"identifier": "separate-reprint"}}
        converted = {
            **anchor, "id": "converted", "quantity": "other:wavenumber_vacuum", "unit": "cm^-1",
            "value": 14317.5, "kind": "derived", "theory_input": False, "origin": None,
            "convention": "vacuum wavenumber nu/c",
            "source": {**table, "locator": "Table 1, vacuum wavenumber"},
        }
        independent = {**converted, "id": "independent",
                       "source": {**converted["source"], "identifier": "independent-paper"}}
        provenance = {"ports": [{
            "species": "88Sr", "item": "anchor/5_3P0",
            "data": [{"row": anchor["id"], "paper": ["citation", paper], "scale": 1}],
        }]}
        result = rules.build({"element": "Sr", "rows": [anchor, same_paper, converted, independent]},
                             {}, {"88Sr": atom}, {}, energy_provenance=provenance)
        entries = {entry["row"]: entry for entry in result["mappings"]}
        for ref, reason in [
            (same_paper, "this row quotes the measurement used by the catalog"),
            (converted, "this row converts the frequency used by the catalog"),
        ]:
            with self.subTest(row=ref["id"]):
                entry = entries[ref["id"]]
                self.assertFalse(entry["judge"])
                self.assertEqual(entry["class"], "catalog_input")
                self.assertEqual(entry["why_not_judge"], reason)
        self.assertTrue(entries["independent"]["judge"])

        # The same article may report independent frequency standards in
        # different campaigns (e.g. Lindvall et al., Tables III and IV).
        primary = {**anchor, "origin": None}
        separate = {**primary, "id": "separate", "conditions": "earlier campaign",
                    "source": {**table, "locator": "Table 2, frequency"}}
        provenance["ports"][0]["data"][0]["paper"] = list(rules.source_paper(primary))
        result = rules.build({"element": "Sr", "rows": [primary, separate]},
                             {}, {"88Sr": atom}, {}, energy_provenance=provenance)
        entries = {entry["row"]: entry for entry in result["mappings"]}
        self.assertFalse(entries["clock"]["judge"])
        self.assertTrue(entries["separate"]["judge"])

    def test_base_series_meta_origin_and_same_paper_isotope_holdout(self):
        na_atom = {
            "class": "alkali",
            "nuclear_spin_I": 1.5,
            "Ip_cm": {"value": 41449.451},
            "quantum_defects": {
                "series_meta": {
                    "S1/2": {"citation": "Lorenzen & Niemax 1983; Ciocca et al., PRA 45, 4720 (1992)"},
                },
                "low_n_anchors": {"3S1/2": [41449.451, "NIST ASD"]},
            },
        }
        sansonetti = {"identifier": "JPCRD2008", "citation": "J. E. Sansonetti (2008)"}
        na_rows = [
            row("na-11s", species="23Na", quantity="level_energy", states=["11s 2S1/2"],
                unit="cm^-1", kind="measured", convention="energy above 3s 2S1/2",
                source=sansonetti, origin="M. Ciocca et al., Phys. Rev. A 45, 4720 (1992)"),
            row("na-10s", species="23Na", quantity="level_energy", states=["10s 2S1/2"],
                unit="cm^-1", kind="measured", convention="energy above 3s 2S1/2",
                source=sansonetti, origin="P. Risberg, Ark. Fys. 10, 583 (1956)"),
        ]
        na_res = rules.build({"element": "Na", "rows": na_rows}, {}, {"23Na": na_atom}, {})
        na_by_id = {m["row"]: m for m in na_res["mappings"]}
        self.assertFalse(na_by_id["na-11s"]["judge"])
        self.assertEqual(na_by_id["na-11s"]["class"], "catalog_input")
        self.assertTrue(na_by_id["na-10s"]["judge"])

        rb85_atom = {
            "class": "alkali",
            "nuclear_spin_I": 2.5,
            "Ip_cm": {"value": 33690.7989},
            "quantum_defects": {
                "low_n_anchors": {
                    "5S1/2": [33690.7989, "Li 2003"],
                    "5P1/2": [21111.8479, "Sansonetti 2006"],
                },
            },
        }
        banerjee = {"identifier": "arXiv:physics/0209019v1", "citation": "Banerjee et al. (2002)"}
        other = {"identifier": "arXiv:2001.00001v1", "citation": "Other (2020)"}
        rb_rows = [
            row("rb85-d1-ban", species="85Rb", quantity="transition_frequency",
                states=["5S1/2 F=3", "5P1/2 F'=3"], unit="MHz", kind="measured",
                convention=None, source=banerjee),
            row("rb85-d1-other", species="85Rb", quantity="transition_frequency",
                states=["5S1/2 F=3", "5P1/2 F'=3"], unit="MHz", kind="measured",
                convention=None, source=other),
            row("rb-is-ban", species="Rb", quantity="isotope_shift",
                states=["5S1/2", "5P1/2"], unit="MHz", kind="derived",
                convention="nu(87Rb) - nu(85Rb)", source=banerjee),
        ]
        rb_fits = {
            "fit": {"reference": 87, "information_only": True},
            "rows": [{
                "id": "rb-is-ban", "species": "Rb", "lower": "5S1/2", "upper": "5P1/2",
                "iso_a": 85, "iso_b": 87, "mhz": 77.586, "sigma_mhz": 0.07,
            }],
            "excluded": {},
        }
        nuclear = {"85Rb": {"A": 85, "spin": {"value": "5/2"}}}
        rb_res = rules.build(
            {"element": "Rb", "rows": rb_rows}, {}, {"85Rb": rb85_atom}, {},
            nuclear=nuclear, isotope_fits=rb_fits,
        )
        rb_by_id = {m["row"]: m for m in rb_res["mappings"]}
        self.assertEqual(rb_by_id["rb85-d1-ban"]["cmd"][-2:], ["--holdout", "rb-is-ban"])
        self.assertNotIn("--holdout", rb_by_id["rb85-d1-other"]["cmd"])
