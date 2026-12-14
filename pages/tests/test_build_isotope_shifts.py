import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import build_isotope_shifts
from tools.build_isotope_shifts import FitExclusion, build, prepare_row, read_json, transition_pair, write_json


class BuildIsotopeShiftsTests(unittest.TestCase):
    atom = {
        "class": "ion",
        "quantum_defects": {"low_n_anchors": {
            "4S1/2": {"value": 10_000},
            "4P1/2": {"value": 2_000},
        }},
    }

    def row(self, **updates):
        return {
            "id": "synthetic-row", "kind": "measured", "theory_input": None,
            "species": "42Ca+", "states": ["2S1/2", "4p 2P°1/2"],
            "convention": "delta nu = nu(40Ca+) - nu(ACa+)", "conditions": None,
            "note": None, "value": -500.0, "sigma": 3.0, "unit": "kHz",
            "source": {"locator": "Table II, row 42"},
            **updates,
        }

    def test_preserves_printed_sign_and_converts_units(self):
        row = self.row()
        result = prepare_row(row, "Ca+", self.atom)
        self.assertEqual((result["lower"], result["upper"]), ("4S1/2", "4P1/2"))
        self.assertEqual((result["iso_a"], result["iso_b"]), (42, 40))
        self.assertEqual((result["mhz"], result["sigma_mhz"]), (-0.5, 0.003))
        self.assertEqual(result["convention"], row["convention"])

    def test_ordered_pair_not_inferred_from_sign_of_value(self):
        row = self.row(convention="nu^{A'A} = nu(A') - nu(A) for isotope pair (A', A)",
                       source={"locator": "Table II, pair (42, 40)"}, value=-2.0)
        self.assertEqual(transition_pair(row, "Ca+"), (40, 42))
        row["source"]["locator"] = "Table II, pair (40, 42)"
        self.assertEqual(transition_pair(row, "Ca+"), (42, 40))

    def test_ambiguous_sign_and_named_components_have_distinct_reasons(self):
        cases = (
            (self.row(convention="nu(42Ca+) - nu(40Ca+); sign convention not stated"), "sign"),
            (self.row(states=["4S1/2 F=1", "4P1/2"]), "hyperfine"),
            (self.row(conditions="mJ = 0 component, B = 1 mT"), "component"),
            (self.row(kind="derived", theory_input=True), "eligibility"),
            (self.row(sigma=None), "eligibility"),
            (self.row(note="Hyperfine centroid from second-order perturbation analysis."), "eligibility"),
        )
        for row, rule in cases:
            with self.subTest(rule=rule):
                with self.assertRaises(FitExclusion) as error:
                    prepare_row(row, "Ca+", self.atom)
                self.assertEqual(error.exception.rule, rule)

    def test_reused_cross_pair_measurements_are_ineligible_for_group_holdout(self):
        for note in (
            "Improved-precision values including the direct (40,44) measurement; correlated with each other",
            "Based on two measurements (44-42 and 42-40).",
        ):
            with self.subTest(note=note):
                row = self.row(note=note)
                with self.assertRaises(FitExclusion) as error:
                    prepare_row(row, "Ca+", self.atom)
                self.assertEqual(error.exception.rule, "pooled")

    def test_centroid_qualifier_is_not_a_named_component(self):
        row = self.row(
            species="43Ca+", convention="nu(A) - nu(40Ca+); odd isotopes: named hyperfine component or centroid; this row: hyperfine centroid")
        self.assertEqual(prepare_row(row, "Ca+", self.atom)["iso_b"], 43)

    def test_does_not_guess_sign_from_pair_label(self):
        row = self.row(convention="column for pair 42-40")
        with self.assertRaises(FitExclusion) as error:
            transition_pair(row, "Ca+")
        self.assertEqual(error.exception.rule, "sign")

    def test_upper_state_shift_label_uses_second_isotope_minus_first(self):
        row = self.row(
            species="Rb",
            states=["7S1/2"],
            convention="upper (7S) state isotope shift labelled 85Rb-87Rb",
            source={"identifier": "arXiv:1306.4368v1", "locator": "Table I, upper state isotope shift 85Rb-87Rb"},
        )
        self.assertEqual(transition_pair(row, "Rb"), (85, 87))
        other = self.row(
            species="Rb",
            states=["7S1/2"],
            convention="upper (7S) state isotope shift labelled 85Rb-87Rb",
            source={"identifier": "arXiv:9999.00001v1", "locator": "Table I"},
        )
        with self.assertRaises(FitExclusion) as error:
            transition_pair(other, "Rb")
        self.assertEqual(error.exception.rule, "sign")

    def test_does_not_merge_distinct_electronic_configurations(self):
        row = self.row(
            species="136Ba", states=["6s2 1S0", "5d6p 3D°1"],
            convention="nu(A) - nu(138Ba)")
        atom = {"class": "divalent"}
        first = prepare_row(row, "Ba", atom)
        row["states"][1] = "5d6p 3Do1"
        self.assertEqual(prepare_row(row, "Ba", atom)["upper"], first["upper"])
        row["states"][1] = "6s5d 3D1"
        self.assertNotEqual(prepare_row(row, "Ba", atom)["upper"], first["upper"])

    def test_fit_quality_scales_up_only_with_positive_dof(self):
        for fit, ratio, scale in (
            ({"chi2": 18.0, "dof": 2}, 3.0, 3.0),
            ({"chi2": 2.0, "dof": 2}, 1.0, 1.0),
            ({"chi2": 0.5, "dof": 2}, 0.5, 1.0),
            ({"chi2": 0.0, "dof": 0}, None, 1.0),
            (None, None, 1.0),
        ):
            with self.subTest(fit=fit):
                quality = build_isotope_shifts.fit_quality(fit)
                self.assertEqual(quality["birge_ratio"], ratio)
                self.assertEqual(quality["prediction_sigma_scale"], scale)
                statement = quality["statement"]
                self.assertIn("chi-square", statement.lower())
                self.assertIn("degrees of freedom", statement)
                self.assertIn("Birge ratio", statement)
                self.assertEqual("multiplied by" in statement, scale > 1)

    def test_build_writes_one_record_per_species_without_obsolete_duplicates(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            atoms, database, out, work = (root / n for n in ("atoms", "database", "out", "work"))
            for path in (atoms, database, out, work):
                path.mkdir()
            nuclear = atoms / "nuclear.json"
            write_json(nuclear, [])
            species_data = (("Ca", 20, "neutral g"), ("Ca+", 20, "ion g"), ("Be+", 4, "beryllium g"))
            write_json(database / "MANIFEST.json", {
                "files": {f"{species}.json": {} for species, _, _ in species_data}, "frozen": "test",
            })
            for species, z, ground in species_data:
                write_json(atoms / f"{species}.json", {
                    "species": f"40{species}", "Z": {"value": z}, "class": "divalent",
                    "mqdt": {"low_n_levels_cm": {ground: 0}},
                })
                write_json(database / f"{species}.json", {"rows": [
                    self.row(id=f"{species}-shift", species=f"42{species}",
                             convention=f"nu(42{species}) - nu(40{species})",
                             states=["4s2 1S0", "4s4p 3P1"], quantity="isotope_shift",
                             sigma=None if species == "Be+" else 3.0),
                ]})
            write_json(out / "Ca+.json", {"schema": "isotope-shifts-v1", "element": "Ca+"})
            write_json(out / "Be.json", {"schema": "isotope-shifts-v2", "element": "Be"})
            write_json(out / "unrelated.json", {})

            def fit(_binary, rows_path):
                payload = read_json(rows_path)
                self.assertEqual({row["species"] for row in payload["rows"]}, {rows_path.stem})
                return {"fit": {"chi2": 4.0 if rows_path.stem == "Ca+" else 0.25, "dof": 1}}

            with patch("tools.build_isotope_shifts.run_fit", side_effect=fit) as run:
                for _ in range(2):
                    build(root / "unused-fugu", database, atoms, out, work)
                self.assertEqual(run.call_count, 4)

            expected = {"Be+.json", "Ca.json", "Ca+.json"}
            self.assertEqual({p.name for p in out.iterdir()}, expected | {"unrelated.json"})
            self.assertEqual({p.name for p in work.iterdir()}, expected)
            for species, z, ground in species_data:
                record = read_json(out / f"{species}.json")
                self.assertEqual(record["z"], z)
                self.assertEqual(record["grounds"], {species: ground})
                scale = 2.0 if species == "Ca+" else 1.0
                self.assertEqual(record["fit_quality"]["prediction_sigma_scale"], scale)
            omitted = read_json(out / "Be+.json")
            self.assertEqual(omitted["excluded"]["eligibility"][0]["species"], "Be+")
