import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from tools import build_catalog_energies as energies


SPECIES = "99X"
FIXED = "delta(n) = delta0 + delta2/(n-delta0)^2"
ITERATIVE = "delta(n) = delta0 + delta2/(n-delta(n))^2"


def row(key, **fields):
    return {
        "id": key, "quantity": "ionization_energy", "species": SPECIES,
        "states": ["4s 2S1/2"], "value": 10000.125, "sigma": 0.1,
        "unit": "cm^-1", "printed": "10 000.125(100) cm^-1",
        "kind": "measured", "convention": "ground-state centre of gravity",
        "source": {"identifier": "arXiv:1000.0001v2", "citation": "Paper A", "locator": "Table I"},
        **fields,
    }


def coefficient(order, convention=FIXED, paper="a", **fields):
    return row(
        f"{paper}-{order}", quantity="quantum_defect", states=["np1/2", f"delta{order}"],
        value=0.1, sigma=0.001, unit="dimensionless", printed="0.100(1)",
        convention=convention,
        source={"identifier": paper, "citation": paper, "locator": f"Table I, row delta{order}"},
        **fields,
    )


class CatalogEnergiesTests(unittest.TestCase):
    def setUp(self):
        self.canonical = {"species": [{
            "species": SPECIES, "class": "alkali", "nuclear_spin_I": {"value": 1.5},
            "ground_hfs_GHz": {"value": 8, "uncertainty": 0.1, "unit": "GHz"},
            "Ip_cm": {"value": 10000, "uncertainty": 1, "unit": "cm^-1", "source": "old"},
            "R_mu_cm": {"value": 109000, "unit": "cm^-1", "source": "old"},
            "quantum_defects": {
                "series": {"P1/2": [1.0, 0.2]},
                "series_meta": {"P1/2": {"n_min": 10, "source": "measured",
                                          "convention": "fixed_n_minus_delta0", "sigma_mu": 0.01}},
                "low_n_anchors": {"4S1/2": [10000, "old"], "4P1/2": [8000, "old"]},
            },
        }]}

    def build(self, rows, **kwargs):
        return energies.build(deepcopy(self.canonical), rows, **kwargs)

    def test_smallest_eligible_uncertainty_and_printed_value(self):
        rows = [
            row("wide", sigma=0.2),
            row("right"),
            row("theory", kind="theory", sigma=0.00001),
            row("no-sigma", sigma=None),
            row("cannot-judge", sigma=0.00001),
            row("unknown-reference", convention=None, sigma=0.00001),
            row("other-isotope", species="98X", sigma=0.00001),
        ]
        catalog, record = self.build(rows, cannot_judge={"cannot-judge": "source conflict"})
        self.assertEqual(catalog["species"][0]["Ip_cm"]["row"], "right")
        item = record["ports"][0]
        self.assertEqual(item["data"][0]["printed"], rows[1]["printed"])
        self.assertEqual(item["data"][0]["value"], 10000.125)
        self.assertEqual({r["row"]: r["reason"] for r in record["refusals"]}, {
            "wide": "higher uncertainty", "theory": "not measurement-only",
            "no-sigma": "no uncertainty", "cannot-judge": "cannot judge",
            "unknown-reference": "refused: not stated", "other-isotope": "different isotope",
        })

    def test_named_ground_hyperfine_component_uses_interval_and_weights(self):
        catalog, _ = self.build([row("F1", states=["4s 2S1/2 F=1"], convention=None)])
        ip = catalog["species"][0]["Ip_cm"]
        self.assertAlmostEqual(ip["value"], 10000.125 - 5 / energies.cm_to_ghz())
        self.assertAlmostEqual(ip["uncertainty"], (0.1**2 + (0.0625 / energies.cm_to_ghz())**2)**0.5)

    def test_missing_form_missing_order_and_mixed_papers(self):
        for rows, reason in (
            ([coefficient(0, ""), coefficient(2, "")], "refused: not stated"),
            ([coefficient(0)], "incomplete series"),
            ([coefficient(0), coefficient(2, paper="b")], "incomplete series"),
        ):
            with self.subTest(reason=reason):
                catalog, record = self.build(rows)
                self.assertEqual(catalog, self.canonical)
                self.assertFalse(record["ports"])
                self.assertEqual({r["reason"] for r in record["refusals"]}, {reason})

    def test_series_takes_supported_form_from_the_paper(self):
        rows = [coefficient(order, ITERATIVE, note="fit over 12 <= n <= 40")
                for order in (0, 2)]
        catalog, record = self.build(rows)
        self.assertEqual(len(record["ports"]), 1)
        series = catalog["species"][0]["quantum_defects"]["series_meta"]["P1/2"]
        self.assertEqual(series["convention"], "iterative_n_star")
        self.assertEqual((series["n_min"], series["n_max"]), (12, 40))

    def test_series_accepts_any_contiguous_number_of_terms(self):
        for count in (1, 4, 7):
            with self.subTest(count=count):
                orders = list(range(0, count * 2, 2))
                formula = "delta(n) = delta0" + "".join(
                    f" + delta{order}/(n-delta0)^{order}" for order in orders[1:]
                )
                if count == 1:
                    formula += " (fixed_n_minus_delta0)"
                rows = [coefficient(order, formula, note="fit over 12 <= n <= 40")
                        for order in orders]
                catalog, record = self.build(rows)
                series = catalog["species"][0]["quantum_defects"]["series"]["P1/2"]
                self.assertEqual([coef.get("row") if isinstance(coef, dict) else coef for coef in series],
                                 [r["id"] for r in rows])
                self.assertEqual([datum["order"] for datum in record["ports"][0]["data"]], orders)

    def test_adjacent_fit_ranges_and_orbital_in_locator(self):
        self.assertEqual(energies.fit_range(
            row("fit", note="fit of own levels n=22-100 plus literature levels n=4-21"), "D3/2"
        ), {(4, 100)})
        rows = [
            {**coefficient(order), "source": {
                "identifier": "a", "citation": "a", "locator": f"Table I, row delta{order}, column d3/2",
            }}
            for order in (0, 2)
        ]
        catalog, record = self.build(rows)
        self.assertEqual(len(record["ports"]), 1)
        self.assertEqual(catalog["species"][0]["quantum_defects"]["series"]["P1/2"][1]["row"], "a-2")

    def test_coefficient_order_comes_from_the_written_exponent(self):
        convention = "delta(n) = delta0 + delta1/(n-delta0)^2"
        rows = [coefficient(0, convention), coefficient(1, convention, note="fit over 12 <= n <= 40")]
        catalog, record = self.build(rows)
        qd = catalog["species"][0]["quantum_defects"]
        self.assertEqual([coef["row"] for coef in qd["series"]["P1/2"]], ["a-0", "a-1"])
        self.assertEqual((qd["series_meta"]["P1/2"]["n_min"],
                          qd["series_meta"]["P1/2"]["n_max"]), (12, 40))
        self.assertEqual(record["ports"][0]["data"][1]["order"], 2)

    def test_anchor_requires_identified_ground_and_centroids(self):
        fields = dict(quantity="transition_frequency", states=["4s 2S1/2", "4p 2P1/2"],
                      value=2000.0, unit="cm^-1", printed="2000.0(1) cm^-1")
        catalog, record = self.build([
            row("known", convention="hyperfine-free line centre", **fields),
            row("unknown", convention=None, **fields),
        ])
        anchor = catalog["species"][0]["quantum_defects"]["low_n_anchors"]["4P1/2"]
        self.assertEqual(anchor["row"], "known")
        self.assertEqual(anchor["value"], 8000)
        self.assertEqual(record["refusals"][0]["reason"], "refused: not stated")

    def test_ionization_port_keeps_unported_anchor_excitation_and_is_reversible(self):
        base = self.canonical["species"][0]
        original_binding = base["quantum_defects"]["low_n_anchors"]["4P1/2"][0]
        original_excitation = base["Ip_cm"]["value"] - original_binding
        rows = [row("threshold")]
        catalog, provenance = self.build(rows)
        atom = catalog["species"][0]
        anchors = atom["quantum_defects"]["low_n_anchors"]
        self.assertEqual(atom["Ip_cm"]["value"] - anchors["4P1/2"][0], original_excitation)
        self.assertEqual(anchors["4S1/2"][0], atom["Ip_cm"]["value"])
        self.assertEqual(anchors["4P1/2"][1], "old")
        rerun, audit = energies.build(deepcopy(catalog), rows, previous=provenance)
        self.assertEqual((rerun, audit), (catalog, provenance))
        restored, _ = energies.build(catalog, rows, previous=provenance,
                                     blocked={(SPECIES, "Ip_cm"): "test refusal"})
        self.assertEqual(restored, self.canonical)

    def test_check_is_reproducible_and_refusal_restores_legacy_value(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "atoms/sources").mkdir(parents=True)
            (root / "benchmarks/ground_truth").mkdir(parents=True)
            canonical = root / "atoms/sources/canonical_db.json"
            canonical.write_text(json.dumps(self.canonical))
            db = root / "benchmarks/ground_truth"
            (db / "MANIFEST.json").write_text(json.dumps({"files": {"X.json": {}}}))
            (db / "X.json").write_text(json.dumps({"rows": [row("right")]}))
            (db / "known_disagreements.json").write_text('{"cannot_judge": {}}')
            (root / "atoms/nuclear.json").write_text("[]")
            args = [sys.executable, energies.__file__, "--root", str(root)]
            subprocess.run(args, capture_output=True, check=True)
            saved = canonical.read_text()
            provenance = root / "atoms/sources/energy_provenance.json"
            saved_record = provenance.read_text()
            subprocess.run([*args, "--check"], capture_output=True, check=True)
            self.assertEqual((canonical.read_text(), provenance.read_text()), (saved, saved_record))

            canonical.write_text(saved.replace("10000.125", "10000.126"))
            mismatch = subprocess.run([*args, "--check"], capture_output=True, text=True)
            self.assertNotEqual(mismatch.returncode, 0)
            (root / "atoms/sources/energy_port_refused.json").write_text(json.dumps({
                "refusals": [{"species": SPECIES, "item": "Ip_cm", "reason": "median r worsened"}],
            }))
            subprocess.run(args, capture_output=True, check=True)
            self.assertEqual(json.loads(canonical.read_text()), self.canonical)
            subprocess.run([*args, "--check"], capture_output=True, check=True)

    def test_matching_same_paper_threshold_is_linked(self):
        convention = FIXED + "; E_I/hc = 10000.125(100) cm^-1; R_X = 109000.000(5) cm^-1"
        fit_rows = [coefficient(0, convention, paper="arXiv:1000.0001v3"),
                    coefficient(2, convention, paper="arXiv:1000.0001v1")]
        catalog, record = self.build([row("threshold"), *fit_rows])
        series = catalog["species"][0]["quantum_defects"]["series_meta"]["P1/2"]
        self.assertEqual(series["fit_threshold"]["row"], "threshold")
        self.assertEqual(record["ports"][1]["data"][-1]["role"], "fit threshold")

        other_paper = row("threshold", source={"identifier": "different source", "citation": "other"})
        _, record = self.build([other_paper, *fit_rows])
        self.assertEqual(len(record["ports"]), 2)
        self.assertNotIn("role", record["ports"][1]["data"][-1])

    def test_rydberg_revision_ports_when_its_level_shift_is_small(self):
        printed = "109000.000001090(1) cm^-1"
        convention = f"{FIXED}; R_X = {printed}"
        rows = [coefficient(order, convention, note="n = 12-40") for order in (0, 2)]
        _, record = self.build(rows)
        self.assertEqual(len(record["ports"]), 1)
        fit = record["ports"][0]["fit_constants"]
        self.assertEqual(fit["paper"]["R_mu_cm"]["printed"], printed)
        self.assertIsNone(fit["paper"]["Ip_cm"])
        self.assertEqual(fit["catalog"], {"Ip_cm": 10000, "R_mu_cm": 109000})
        self.assertAlmostEqual(fit["max_ratio"], 1.995e-7, delta=1e-10)
        self.assertEqual(fit["worst_n"], 40)

    def test_series_constants_scale_rydberg_shift_and_uncertainty_with_charge_squared(self):
        convention = f"{FIXED}; E_I/hc = 10000.12 cm^-1; R_X = 109002 cm^-1"
        group = [(coefficient(order, convention), order, 0.0, 0.001, {0, 2})
                 for order in (0, 2)]
        neutral = self.canonical["species"][0]
        ion = {**neutral, "class": "ion", "z_net": 2}
        # At nu = 10 the Rydberg-constant shift is 0.02 cm^-1 for the neutral
        # and 0.08 cm^-1 for the ion. The ion's uncertainty is four times larger.
        neutral_sigma = 2 * 109002 * 0.001 / 10**3
        for atom, expected in [(neutral, 0.10 / neutral_sigma),
                               (ion, 0.04 / (4 * neutral_sigma))]:
            with self.subTest(charge=atom.get("z_net", 1)):
                _, audit = energies.series_constants(
                    group, atom, [], [], "P1/2", 10, 10, "fixed_n_minus_delta0",
                )
                self.assertAlmostEqual(audit["max_ratio"], expected)

    def test_threshold_shift_is_refused_at_the_most_sensitive_n(self):
        # With delta0 = delta2 = 0, the sigma at n=20 is 0.02725 cm^-1.
        convention = f"{ITERATIVE}; E_I/hc = 10000.3975 cm^-1"
        rows = [row("new-threshold", value=10000.125, sigma=0.01)]
        rows.extend({**coefficient(order, convention, note="10 <= n <= 20"), "value": 0}
                    for order in (0, 2))
        _, record = self.build(rows)
        self.assertEqual([p["item"] for p in record["ports"]], ["Ip_cm"])
        for refusal in record["refusals"]:
            self.assertEqual(refusal["reason"], "fit constants shift level beyond uncertainty")
            self.assertEqual(refusal["fit_constants"]["worst_n"], 20)
            self.assertAlmostEqual(refusal["fit_constants"]["max_ratio"], 10)
        self.assertEqual(len(record["refusals"]), 2)

    def test_open_ended_fit_range_checks_sixty_levels_beyond_stated_minimum(self):
        convention = f"{FIXED}; R_X = 109000.000001090(1) cm^-1"
        rows = [coefficient(order, convention, note="fit over n >= 15") for order in (0, 2)]
        _, record = self.build(rows)
        self.assertEqual(len(record["ports"]), 1)
        fit = record["ports"][0]["fit_constants"]
        self.assertEqual((fit["n_min"], fit["n_max"], fit["worst_n"]), (15, 75, 75))

    def test_stated_denominator_can_be_named_by_the_paper(self):
        formula = "delta(n) = delta0 + delta2 t_n + delta4 t_n^2, t_n = 1/(n - delta(n))^2"
        rows = [coefficient(order, formula) for order in (0, 2, 4)]
        catalog, record = self.build(rows)
        self.assertEqual(len(record["ports"]), 1)
        qd = catalog["species"][0]["quantum_defects"]
        self.assertEqual(qd["series_meta"]["P1/2"]["convention"], "iterative_n_star")
        self.assertEqual(len(qd["series"]["P1/2"]), 3)

    def test_unrecognized_ritz_expressions_are_refused(self):
        other = "delta(n) = delta0 + delta2/(n-mu1)^2"
        indirect = "delta(n) = delta0 + delta2 t, t = 1/(n-delta(n))"
        for convention, reason in ((other, "unsupported Ritz convention"),
                                   (indirect, "refused: not stated")):
            with self.subTest(convention=convention):
                _, record = self.build([coefficient(0, convention), coefficient(2, convention)])
                self.assertEqual({r["reason"] for r in record["refusals"]}, {reason})

    def test_equal_minimum_uncertainty_does_not_choose_between_measurements(self):
        catalog, record = self.build([row("method-a"), row("method-b", value=10000.2)])
        self.assertEqual(catalog, self.canonical)
        self.assertEqual({r["reason"] for r in record["refusals"]}, {"tied minimum uncertainty"})

    def test_explicit_quotation_uses_primary_and_records_the_alias(self):
        primary = row("primary", source={"citation": "Example et al., Journal (2001)", "identifier": "p"})
        quote = row("quote", note="Value is attributed in the table to ref. [22] (Example et al. 2001)")
        _, record = self.build([primary, quote])
        port, = record["ports"]
        self.assertEqual(port["data"][0]["row"], "primary")
        self.assertEqual(port["aliases"], ["quote"])

    def test_ionization_fit_names_an_orbital_family(self):
        _, record = self.build([row("limit", note="Global fit of measured np Rydberg series.")])
        self.assertEqual(record["ports"][0]["data"][0]["fit_series"], ["P"])

    def test_equal_minimum_leading_uncertainty_leaves_series_unchanged(self):
        rows = [coefficient(order, paper=paper) for paper in ("one", "two") for order in (0, 2)]
        catalog, record = self.build(rows)
        self.assertEqual(catalog, self.canonical)
        self.assertEqual({r["reason"] for r in record["refusals"]}, {"tied minimum leading uncertainty"})

    def test_ion_term_labels_resolve_principal_quantum_number(self):
        cases = [
            ("2S1/2", "40Ca+", "arXiv:1309.7033v2", "4S1/2"),
            ("2P1/2", "40Ca+", "arXiv:1309.7033v2", "4P1/2"),
            ("2P3/2", "40Ca+", "arXiv:1608.07572v1", "4P3/2"),
            ("2D3/2", "40Ca+", "arXiv:1504.03139v1", "3D3/2"),
            ("2D5/2", "40Ca+", "arXiv:2602.05626v1", "3D5/2"),
            ("S1/2", "40Ca+", "arXiv:2602.05626v1", "4S1/2"),
            ("D5/2", "40Ca+", "arXiv:2602.05626v1", "3D5/2"),
            # Unmapped source or full configuration labels must keep their parsed n.
            ("2P1/2", "40Ca+", "arXiv:0000.00000v1", "2P1/2"),
            ("4s 2S1/2", "40Ca+", "arXiv:1309.7033v2", "4S1/2"),
        ]
        for label, sp, src, expected in cases:
            with self.subTest(label=label, src=src):
                self.assertEqual(energies.state_label(label, "ion", sp, src), expected)
        self.assertEqual(energies.state_label("2P1/2", "alkali", "40Ca+", "arXiv:1309.7033v2"), "4P1/2")
        self.assertEqual(energies.state_label("2P1/2", "alkali", SPECIES, "arXiv:1000.0001v2"), "2P1/2")
        self.assertEqual(energies.state_label("4s", "alkali", SPECIES, "arXiv:1000.0001v2"), "4S1/2")
