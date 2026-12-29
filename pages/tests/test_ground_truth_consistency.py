import json
import tempfile
import unittest
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from tools import ground_truth_consistency as audit


def row(row_id, value, **fields):
    return {
        "id": row_id, "species": "171Yb", "quantity": "hyperfine_constant",
        "states": ["6s6p 1P1"], "unit": "MHz", "sigma": 1, "value": value,
        "printed": str(value), "kind": "measured", "theory_input": None,
        "conditions": None, "convention": "magnetic dipole constant A",
        "origin": None, "note": None,
        "source": {"identifier": row_id, "citation": row_id, "locator": "Table I"},
        **fields,
    }


def line(row_id, start, end, value, **fields):
    return row(
        row_id, value, species="174Yb", quantity="transition_frequency",
        states=[start, end], convention="states listed [i, f], full interval",
        **fields,
    )


class SameQuantityTest(unittest.TestCase):
    def test_agreement_and_unit_conversion(self):
        first = row("a", 100)
        second = row("b", 100100, sigma=800, unit="kHz", states=["(6s6p) 1P1"])
        result = audit.audit([first, second])
        self.assertEqual(result.compared, 2)
        self.assertEqual(result.agreement, 1)
        self.assertEqual(result.flags, [])

    def test_disagreement(self):
        result = audit.audit([row("a", 100), row("b", 108)])
        flag, = result.flags
        self.assertEqual(flag.kind, "sources disagree")
        self.assertEqual(flag.ids, ("a", "b"))
        self.assertAlmostEqual(flag.d, -8 / 2**0.5)

    def test_sign_convention(self):
        flag, = audit.audit([row("a", 100), row("b", -100.5)]).flags
        self.assertEqual(flag.kind, "sign convention")
        self.assertGreater(flag.d, 100)

    def test_secondary_copy_is_one_measurement_and_small_difference_flags(self):
        first = row("measurement", 100, source={
            "identifier": "arXiv:1234.56789v2", "citation": "A. Author, Phys. Rev. A 21, 241 (1980)",
            "locator": "Table I",
        })
        copy = row("constant.author1980.via_review", 101, origin="Author et al., PRA 21, 241 (1980)")
        other = row("other", 100)
        result = audit.audit([first, copy, other])
        self.assertEqual(result.agreement, 1)
        self.assertEqual(result.compared, 3)
        flag, = result.flags
        self.assertEqual(flag.kind, "secondary copy differs")
        self.assertEqual(set(flag.ids), {first["id"], copy["id"]})
        self.assertLess(abs(flag.d), 1)

    def test_secondary_power_of_ten_and_identical_copy(self):
        origin = "A. Author, Phys. Rev. A 21, 241 (1980)"
        first = row("measurement.author1980.via_a", 15, origin=origin, unit="x10^3 MHz")
        copy = row("measurement.author1980.via_b", 15000, origin=origin, sigma=1000)
        self.assertEqual(audit.audit([first, copy]).flags, [])
        copy["unit"] = "x10^3 MHz"
        flag, = audit.audit([first, copy]).flags
        self.assertEqual(flag.kind, "secondary copy differs")

    def test_unknown_state_or_subquantity_is_not_comparable(self):
        result = audit.audit([
            row("a", 100), row("b", 300, states=["6p"]),
            row("c", 300, convention="fitted coefficient"),
        ])
        self.assertEqual(set(result.not_comparable), {"b", "c"})
        self.assertEqual(result.compared, 0)
        self.assertEqual(result.flags, [])

    def test_ritz_coefficients_are_not_comparable(self):
        rows = [
            row(f"{source}.delta0", value, species="133Cs", quantity="quantum_defect",
                states=["n S1/2"], unit="dimensionless",
                convention="delta(n) = delta0 + delta2/(n-delta0)^2")
            for source, value in (("a", 1), ("b", 20))
        ]
        result = audit.audit(rows)
        self.assertEqual(set(result.not_comparable), {"a.delta0", "b.delta0"})
        self.assertEqual(result.compared, 0)
        self.assertEqual(result.flags, [])

    def test_conditions_and_subquantity_are_part_of_the_key(self):
        result = audit.audit([
            row("a", 100, conditions="B = 1 G"),
            row("b", 1000, conditions="B = 2 G"),
            row("c", 1000, conditions="B = 1 G", convention="electric quadrupole constant B"),
        ])
        self.assertEqual(result.flags, [])
        self.assertEqual(result.compared, 0)
        self.assertEqual(result.not_comparable, {})

    def test_same_field_in_different_units_and_explicit_component_label(self):
        result = audit.audit([
            row("a", 100, conditions="B = 1 G"),
            row("b", 100, conditions="B = 0.100 mT", states=["6s6p 1P1 (A)"], convention=None),
        ])
        self.assertEqual(result.agreement, 1)

    def test_same_document_explicitly_names_the_primary_result(self):
        source = {"identifier": "review", "citation": "Review", "locator": "Table VII"}
        first = row("first", 100, origin="Author, Phys. Rev. A 21, 241 (1980)", source=source)
        copy = row("copy", 101, source=source, note="The recommended value is the Author (1980) measurement.")
        flag, = audit.audit([first, copy]).flags
        self.assertEqual(flag.kind, "secondary copy differs")

    def test_via_ids_identify_a_measurement_without_a_full_citation(self):
        first = row("constant.author1980", 102)
        copy = row("constant.author1980.via_review", 100)
        flag, = audit.audit([first, copy]).flags
        self.assertEqual(flag.kind, "secondary copy differs")

    def test_one_paper_can_have_a_journal_reference_and_doi_in_its_citation(self):
        first = row("first", 100, source={
            "identifier": "doi:10.1103/PhysRevA.21.241",
            "citation": "A. Author, Phys. Rev. A 21, 241 (1980), DOI:10.1103/PhysRevA.21.241",
            "locator": "Table I",
        })
        copy = row("copy", 110, origin="Author (1980)")
        flag, = audit.audit([first, copy]).flags
        self.assertEqual(flag.kind, "secondary copy differs")

    def test_reused_measurements_do_not_make_independent_review_result(self):
        result = audit.audit([
            row("measured", 100),
            row("average", 300, note="weighted average computed by Allegrini et al."),
        ])
        self.assertIn("average", result.not_comparable)
        self.assertEqual(result.agreement, 0)
        self.assertEqual(result.flags, [])

    def test_ordered_transitions_with_swapped_endpoints_agree(self):
        a, b = "6s31s 1S0", "6s31p 1P1"
        result = audit.audit([line("ab", a, b, 100), line("ba", b, a, -100)])
        self.assertEqual(result.agreement, 1)
        self.assertEqual(result.flags, [])

    def test_odd_isotope_shift_needs_a_centroid_or_component(self):
        unresolved = row("shift", 100, quantity="isotope_shift",
                         states=["6s2 1S0", "6s6p 1P1"], convention="nu(A) - nu(174)")
        centroid = {**unresolved, "id": "centroid",
                    "convention": "nu(A) - nu(174), hyperfine centroid"}
        result = audit.audit([unresolved, centroid])
        self.assertEqual(set(result.not_comparable), {"shift"})

    def test_ineligible_rows_are_excluded(self):
        result = audit.audit([
            row("a", 100), row("theory", 500, kind="theory"),
            row("derived", 500, kind="derived", theory_input=True),
            row("no-sigma", 500, sigma=None),
        ])
        self.assertEqual(result.eligible, 1)
        self.assertEqual(result.flags, [])


class RitzTest(unittest.TestCase):
    def test_peper_mislabeled_p_state(self):
        # Two routes assign the same 6s31p 1P1 label terms 1.7 cm^-1 apart.
        # The two anchors are synthetic. The microwave intervals use the S18/S19 digits.
        start = "6s2 1S0"
        a, b, p = "6s31s 1S0", "6s30d 3D2", "6s31p 1P1"
        rows = [
            line("s-anchor", start, a, 1507000000),
            line("d-anchor", start, b, 1507276741.1400),
            line("s18", a, p, 111552.79, sigma=0.1),
            line("s19-wrong-label", b, p, -114223.63, sigma=0.1),
        ]
        self.assertEqual(audit.audit(rows[:3]).flags, [])
        # The uncontested three edges close when measured against their implied path.
        good = {**rows[-1], "value": -165188.35}
        self.assertEqual(audit.audit([*rows[:3], good]).flags, [])
        result = audit.audit(rows)
        self.assertEqual(result.graph_edges, 4)
        self.assertEqual(result.cycles, 1)
        self.assertEqual(result.closed, 0)
        self.assertEqual(len(result.flags), 4)
        for flag in result.flags:
            self.assertEqual(flag.kind, "ritz closure")
            self.assertEqual(set(flag.ids), {r["id"] for r in rows})
            self.assertAlmostEqual(abs(float(flag.delta)) / 29979245800, 1.7, places=6)
        triangle = [
            line("anchor-d-minus-s", a, b, 276741.14), rows[2],
            line("reference-d-to-p", b, p, -165188.35),
        ]
        self.assertEqual(audit.audit(triangle).closed, 1)
        mislabeled = audit.audit([*triangle, rows[-1]])
        self.assertTrue(any(flag.ids[0] == rows[-1]["id"] for flag in mislabeled.flags))

    def test_disconnected_graph_and_ground_gauge(self):
        rows = [
            line("a", "6s2 1S0", "6s31s 1S0", 10),
            line("b", "6s30d 3D2", "6s31p 1P1", -2),
        ]
        edges = [audit.ritz_edge(r) for r in rows]
        solutions = audit.fit_components(edges)
        self.assertEqual(len(solutions), 2)
        self.assertEqual(solutions[0].levels[edges[0].start], 0)
        self.assertEqual(solutions[0].levels[edges[0].end], Decimal(10000000))
        self.assertEqual(audit.audit(rows).flags, [])

    def test_resolved_component_and_external_offset_stay_out(self):
        resolved = line("f", "6s2 1S0", "6s31p 1P1 F=1", 10)
        offset = line("offset", "6s2 1S0", "6s31p 1P1", 10, unit="MHz, offset from 100 MHz")
        self.assertEqual(audit.audit([resolved, offset]).graph_edges, 0)

    def test_nonzero_applied_electric_field_stays_out_of_ritz(self):
        a, b = "6s2 1S0", "6s31p 1P1"
        first = line("zero", a, b, 10, conditions="E = 0 V/cm")
        second = line("field", a, b, 100, conditions="E = 1 V/cm")
        result = audit.audit([first, second])
        self.assertEqual(result.graph_edges, 1)
        self.assertEqual(result.flags, [])

    def test_vacuum_wavelength_has_propagated_uncertainty(self):
        row = line("lambda", "6s2 1S0", "6s31p 1P1", 500, unit="nm", sigma=0.1)
        edge = audit.ritz_edge({**row, "quantity": "wavelength_vacuum"})
        self.assertEqual(edge.value, Decimal("599584916000000"))
        self.assertAlmostEqual(edge.sigma, 119916983200)

    def test_shortest_contradictory_cycle_can_be_longer_than_shortest_cycle(self):
        a, b, c = "6s2 1S0", "6s31s 1S0", "6s31p 1P1"
        rows = [line("a", a, b, 100), line("weak-copy", a, b, 140, sigma=20),
                line("ac", a, c, 60), line("cb", c, b, 70)]
        result = audit.audit(rows)
        flag = next(f for f in result.flags if f.kind == "ritz closure" and f.ids[0] == "a")
        self.assertEqual(set(flag.ids), {"a", "ac", "cb"})

    def test_frozen_strontium_triplet_cycle_and_converted_wavelength(self):
        rows = json.loads((audit.DIRECTORY / "Sr.json").read_text(), parse_float=Decimal)["rows"]
        result = audit.audit(rows)
        wrong = "sr88.transition_frequency.5s5p_3p2-5s6s_3s1"
        wavelength = wrong.replace("transition_frequency", "wavelength_vacuum")
        self.assertIn(wavelength, result.ritz_excluded)
        flag = next(f for f in result.flags if f.kind == "ritz closure" and f.ids[0] == wrong)
        self.assertEqual(len(flag.ids), 4)
        self.assertAlmostEqual(abs(float(flag.delta)) / 1e9, 2.765, places=2)

    def test_guard_checks_new_and_stale_flags_and_keeps_reviewed_reason(self):
        flag, = audit.audit([row("a", 1), row("b", 50)]).flags
        old = {**flag.entry(), "class": "literature", "reason": "reviewed by the database owner"}
        self.assertEqual(audit.guard([flag], [old]), (set(), set()))
        self.assertTrue(audit.guard([flag], [])[0])
        self.assertTrue(audit.guard([], [old])[1])
        self.assertTrue(all(audit.guard([replace(flag, kind="sign convention")], [old])))
        self.assertEqual(audit.baseline_entries([flag], [old], {}), [old])


class DisputedMeasurementsTest(unittest.TestCase):
    def test_calcium_ionization_fits_share_the_disputed_status(self):
        rows = json.loads((audit.DIRECTORY / "Ca+.json").read_text(), parse_float=Decimal)["rows"]
        high_n = next(row for row in rows if row["id"] == "ca40+.ionization_energy.highs.andrijauskas2021")
        field_fit = {**high_n, "id": "field-fit",
                     "conditions": "fit of this work's high-n S states only, with B = 5 G"}
        result = audit.audit([*rows, field_fit])
        known = audit.known_disagreements([result], [], {})
        for fit in ("s", "d", "highs"):
            row_id = f"ca40+.ionization_energy.{fit}.andrijauskas2021"
            self.assertEqual(known["cannot_judge"][row_id],
                             "same primary source and comparison key as ca40+.ionization_energy.all.andrijauskas2021")
        self.assertEqual(result.pairs_flagged, 5)
        self.assertNotIn("field-fit", known["cannot_judge"])

    def test_settlement_excludes_only_the_wrong_side_and_its_same_quantity_copies(self):
        first = row("a", 50)
        result = audit.audit([
            first,
            row("a.second-fit", 51, source=first["source"]),
            row("a.other-state", 51, source=first["source"], states=["6s6p 3P1"]),
            row("b", 1),
        ])
        flag, = result.flags
        reviewed = [{**flag.entry(), "class": "literature", "reason": "Two published values differ."}]
        settled = {"a": "The first source cites a corrected value."}
        known = audit.known_disagreements([result], reviewed, settled)
        self.assertEqual(known["cannot_judge"], {
            "a": "settled: The first source cites a corrected value.",
            "a.second-fit": "same primary source and comparison key as a",
        })
        entry, = known["flags"]
        self.assertEqual(entry["class"], "literature")
        self.assertEqual(entry["reason"], "Two published values differ.\n\n"
                         "Settled a: The first source cites a corrected value.")
        self.assertEqual(audit.known_disagreements([result], known["flags"], settled), known)
        revised = audit.known_disagreements([result], known["flags"], {"a": "Revised reason."})
        self.assertEqual(revised["flags"][0]["reason"], "Two published values differ.\n\n"
                         "Settled a: Revised reason.")

    def test_unreviewed_disputes_exclude_both_rows(self):
        result = audit.audit([row("a", 1), row("b", 50)])
        known = audit.known_disagreements([result], [], {})
        self.assertEqual(known["flags"][0]["class"], "not reviewed")
        self.assertEqual(known["cannot_judge"], {"a": "disputed with b", "b": "disputed with a"})

    def test_settled_copy_dispute_keeps_the_correct_primary(self):
        primary = "constant.author1980"
        copy = primary + ".via_review"
        result = audit.audit([row(primary, 100), row(copy, 150)])
        flag, = result.flags
        self.assertEqual(flag.kind, "secondary copy differs")
        known = audit.known_disagreements([result], [], {copy: "The review misquoted the source."})
        self.assertEqual(known["cannot_judge"], {copy: "settled: The review misquoted the source."})

    def test_exempt_flags_stay_listed_without_excluding_rows(self):
        result = audit.audit([row("a", 1), row("b", 50)])
        flag, = result.flags
        for classification in ("sign convention", "not independent", "check artifact"):
            with self.subTest(classification=classification):
                known = audit.known_disagreements(
                    [result], [{**flag.entry(), "class": classification}], {},
                )
                self.assertEqual(len(known["flags"]), 1)
                self.assertEqual(known["cannot_judge"], {})
        for d, excluded in [(-4.99, {}), (-5, {"a": "disputed with b", "b": "disputed with a"})]:
            with self.subTest(d=d):
                copy_flag = replace(flag, kind="secondary copy differs", d=d)
                known = audit.known_disagreements([replace(result, flags=[copy_flag])], [], {})
                self.assertEqual(len(known["flags"]), 1)
                self.assertEqual(known["cannot_judge"], excluded)

    def test_settled_row_must_still_be_in_a_flag(self):
        result = audit.audit([row("a", 1), row("b", 50), row("c", 1, conditions="B = 1 G")])
        with self.assertRaisesRegex(ValueError, "c"):
            audit.known_disagreements([result], [], {"c": "No longer flagged."})

    def test_source_errata_validation_and_merge(self):
        result = audit.audit([row("a", 1), row("b", 50), row("c", 1, conditions="B = 1 G")])
        known = audit.known_disagreements(
            [result],
            [],
            {},
            errata={"c": "source internal: verified erratum"},
            all_row_ids={"a", "b", "c"},
        )
        self.assertEqual(known["cannot_judge"]["c"], "source internal: verified erratum")
        for bad in ([], "not a dict", {"c": "   "}):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "source_errata.json"):
                    audit.known_disagreements([result], [], {}, errata=bad, all_row_ids={"a", "b", "c"})
        with self.assertRaisesRegex(ValueError, "unknown rows"):
            audit.known_disagreements([result], [], {}, errata={"missing": "reason"}, all_row_ids={"a", "b", "c"})
        with self.assertRaisesRegex(ValueError, "overlaps settled"):
            audit.known_disagreements([result], [], {"a": "settled"}, errata={"a": "erratum"}, all_row_ids={"a", "b"})

    def test_mapping_hygiene_rejects_obsolete_reasons_and_unreviewed_growth(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "Rb.fugu.json").write_text(json.dumps({
                "not_available": {
                    "b-row": "The electric-quadrupole operator for B is unavailable",
                },
                "unreviewed": {"u1": "reason 1", "u2": "reason 2"},
            }), encoding="utf-8")
            errors, total = audit.check_mapping_hygiene(tmp_dir, unreviewed_cap=1)
            self.assertEqual(total, 2)
            self.assertTrue(any("obsolete not_available reason" in err for err in errors))
            self.assertTrue(any("exceeding monotonic cap 1" in err for err in errors))
        repo_errors, repo_total = audit.check_mapping_hygiene()
        self.assertEqual(repo_errors, [])
        self.assertLessEqual(repo_total, audit.UNREVIEWED_ROW_CAP)
