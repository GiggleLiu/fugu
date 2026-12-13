import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools import cc_divalent_hyperfine as hfs

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools" / "cc_divalent_hyperfine.py"
SR_GROUND_TRUTH = ROOT / "benchmarks" / "ground_truth" / "Sr.json"

NUCLEAR_TABLE = hfs.load_nuclear_table()
NUCLEAR_BY_ISOTOPE = {r["isotope"]: r for r in NUCLEAR_TABLE}

SR87_SPIN = 4.5
SR87_MU = -1.09316
SR87_GI = SR87_MU / SR87_SPIN
SR87_Q = 0.305

SR87_REF_A = -260.084
SR87_REF_B = -35.658
SR87_FACTOR_A = SR87_REF_A / SR87_GI
SR87_FACTOR_B = SR87_REF_B / SR87_Q


def make_state(
    label,
    j,
    parity,
    root_index,
    energy_au,
    *,
    g_j=None,
    a_per_gi=0.0,
    a_mhz=None,
    b_per_q=0.0,
    b_mhz=None,
):
    return {
        "method": ["ee_eom_ccsd"] if label != "1S0" else ["ccsd"],
        "label": label,
        "j": float(j),
        "parity": parity,
        "root_index": root_index,
        "energy_au": energy_au,
        "energy_cm": energy_au * 219474.6313632,
        "triples_shift_cm": None,
        "g_j": g_j,
        "g_j_relaxed": None,
        "hfs_a_per_gi_mhz": a_per_gi,
        "hfs_a_mhz": a_mhz,
        "hfs_a_fixed_mhz": None,
        "hfs_b_per_q_mhz_per_barn": b_per_q,
        "hfs_b_mhz": b_mhz,
        "hfs_b_fixed_mhz": None,
        "alpha0_au": None,
        "alpha2_au": None,
        "lifetime_s": None,
    }


def make_e1(upper, reduced_me, *, lower="1S0", units="e a0", omega_cm=15000.0):
    return {
        "method": ["ee_eom_ccsd"],
        "upper": upper,
        "lower": lower,
        "multipole": "E1",
        "omega_cm": omega_cm,
        "wavelength_nm": 1e7 / omega_cm,
        "reduced_me": reduced_me,
        "units": units,
        "einstein_a_s_inv": 1.0,
    }


def make_sr87_report(
    *,
    mass_number=87,
    a_per_gi=SR87_FACTOR_A,
    b_per_q=SR87_FACTOR_B,
    include_scaled=False,
    triplet_g_j=1.4996,
    singlet_g_j=1.0004,
    triplet_e1=0.151,
    singlet_e1=5.248,
    triplet_energy_au=0.0660,
    singlet_energy_au=0.0989,
    singlet_a_per_gi=14.0,
    singlet_b_per_q=128.0,
    swap_j1_order=False,
):
    a_scaled = SR87_GI * a_per_gi if (include_scaled and a_per_gi is not None) else None
    b_scaled = SR87_Q * b_per_q if (include_scaled and b_per_q is not None) else None
    s_a_scaled = SR87_GI * singlet_a_per_gi if (include_scaled and singlet_a_per_gi is not None) else None
    s_b_scaled = SR87_Q * singlet_b_per_q if (include_scaled and singlet_b_per_q is not None) else None
    zero_scaled = 0.0 if include_scaled else None

    triplet_label = "J=1 odd #1" if swap_j1_order else "J=1 odd #0"
    singlet_label = "J=1 odd #0" if swap_j1_order else "J=1 odd #1"

    triplet_state = make_state(
        triplet_label, 1, 1, 1 if swap_j1_order else 0, triplet_energy_au,
        g_j=triplet_g_j, a_per_gi=a_per_gi, a_mhz=a_scaled, b_per_q=b_per_q, b_mhz=b_scaled,
    )
    singlet_state = make_state(
        singlet_label, 1, 1, 0 if swap_j1_order else 1, singlet_energy_au,
        g_j=singlet_g_j, a_per_gi=singlet_a_per_gi, a_mhz=s_a_scaled,
        b_per_q=singlet_b_per_q, b_mhz=s_b_scaled,
    )
    j1_states = [singlet_state, triplet_state] if swap_j1_order else [triplet_state, singlet_state]

    states = [
        make_state("1S0", 0, 0, 0, 0.0, g_j=None, a_per_gi=0.0, a_mhz=zero_scaled, b_per_q=0.0, b_mhz=zero_scaled),
        make_state("J=0 odd #0", 0, 1, 0, 0.0652, g_j=0.0, a_per_gi=0.0, a_mhz=zero_scaled, b_per_q=0.0, b_mhz=zero_scaled),
        *j1_states,
        make_state(
            "J=2 odd #0", 2, 1, 0, 0.0678, g_j=1.500,
            a_per_gi=876.0, a_mhz=(SR87_GI * 876.0 if include_scaled else None),
            b_per_q=220.0, b_mhz=(SR87_Q * 220.0 if include_scaled else None),
        ),
        make_state("J=2 even #0", 2, 0, 0, 0.0830, g_j=1.167, a_per_gi=100.0, b_per_q=50.0),
        make_state("J=2 even #1", 2, 0, 1, 0.0918, g_j=1.000, a_per_gi=50.0, b_per_q=20.0),
    ]
    transitions = [
        make_e1(triplet_label, triplet_e1, omega_cm=triplet_energy_au * 219474.6313632),
        make_e1(singlet_label, singlet_e1, omega_cm=singlet_energy_au * 219474.6313632),
    ]
    return {
        "method": ["ccsd"],
        "field_methods": {},
        "z": 38,
        "mass_number": mass_number,
        "ion_charge": 0,
        "sector_kind": "ClosedShellEe",
        "active_core_electrons": 10,
        "active_core_shells": [[4, -1], [4, 1], [4, -2], [5, -1]],
        "n_virt_radials": 4,
        "l_max": 3,
        "n_fno": 4,
        "core_corr_au": -0.25,
        "ground_alpha0_eom_au": None,
        "ground_alpha0_ccsd_au": None,
        "states": states,
        "transitions": transitions,
        "wall_time_s": 1.2,
    }


def make_divalent_report(z, mass_number, valence_n, *, a_per_gi, b_per_q, shells=None):
    if shells is None:
        shells = [[valence_n - 1, -1], [valence_n - 1, 1], [valence_n - 1, -2], [valence_n, -1]]
    return {
        "method": ["ccsd"],
        "field_methods": {},
        "z": z,
        "mass_number": mass_number,
        "ion_charge": 0,
        "sector_kind": "ClosedShellEe",
        "active_core_electrons": 10,
        "active_core_shells": shells,
        "n_virt_radials": 4,
        "l_max": 3,
        "n_fno": 4,
        "core_corr_au": -0.2,
        "ground_alpha0_eom_au": None,
        "ground_alpha0_ccsd_au": None,
        "states": [
            make_state("1S0", 0, 0, 0, 0.0),
            make_state("J=1 odd #0", 1, 1, 0, 0.068, g_j=1.498, a_per_gi=a_per_gi, b_per_q=b_per_q),
            make_state("J=1 odd #1", 1, 1, 1, 0.105, g_j=1.002, a_per_gi=12.0, b_per_q=40.0),
        ],
        "transitions": [
            make_e1("J=1 odd #0", 0.08, omega_cm=14900.0),
            make_e1("J=1 odd #1", 4.90, omega_cm=23000.0),
        ],
        "wall_time_s": 0.5,
    }


def make_ref_row(
    row_id,
    *,
    species="87Sr",
    quantity="hyperfine_constant",
    states=("5s5p 3P1",),
    value=SR87_REF_A,
    sigma=0.002,
    unit="MHz",
    kind="measured",
    theory_input=None,
    convention="magnetic dipole constant A",
    conditions=None,
    note=None,
    printed=None,
):
    return {
        "id": row_id,
        "species": species,
        "quantity": quantity,
        "states": list(states),
        "value": value,
        "sigma": sigma,
        "unit": unit,
        "kind": kind,
        "theory_input": theory_input,
        "convention": convention,
        "conditions": conditions,
        "note": note,
        "printed": printed or str(value),
    }


class TestCcDivalentHyperfine(unittest.TestCase):
    # --- 1. Correct assignment ---

    def test_correct_assignment_87sr_standard_order(self):
        report = make_sr87_report()
        rows = [
            make_ref_row("sr87.hyperfine_constant.5s5p_3p1_a", value=SR87_REF_A, sigma=0.002),
            make_ref_row(
                "sr87.hyperfine_constant.5s5p_3p1_b",
                value=SR87_REF_B,
                sigma=0.006,
                convention="electric quadrupole constant B",
            ),
        ]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(result["assignment"]["status"], "assigned")
        self.assertEqual(result["assignment"]["target_state"], "5s5p 3P1")
        self.assertEqual(result["assignment"]["triplet_label"], "J=1 odd #0")
        self.assertEqual(result["assignment"]["singlet_label"], "J=1 odd #1")
        self.assertAlmostEqual(result["target_hyperfine"]["a_mhz"], SR87_REF_A, places=9)
        self.assertAlmostEqual(result["target_hyperfine"]["b_mhz"], SR87_REF_B, places=9)
        self.assertEqual(result["summary"]["pass"], 2)
        self.assertEqual(result["summary"]["fail"], 0)
        for item in result["validations"]:
            self.assertEqual(item["status"], "pass")
            self.assertTrue(item["judge"])
            self.assertTrue(item["sign_match"])

    def test_correct_assignment_independent_of_root_order_and_labels(self):
        report = make_sr87_report(swap_j1_order=True)
        extracted = hfs.extract_report_hyperfine(report, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(extracted["assignment"]["status"], "assigned")
        self.assertEqual(extracted["assignment"]["triplet_label"], "J=1 odd #1")
        self.assertEqual(extracted["assignment"]["singlet_label"], "J=1 odd #0")
        self.assertAlmostEqual(extracted["target_hyperfine"]["a_mhz"], SR87_REF_A, places=9)
        self.assertAlmostEqual(extracted["target_hyperfine"]["b_mhz"], SR87_REF_B, places=9)

    def test_assignment_never_uses_hyperfine_constants_or_target_rows(self):
        # Put exact measured 3P1 hyperfine constants on the singlet root, and
        # completely wrong constants on the triplet root. Root selection must
        # still choose the triplet root by (g_j, E1, energy) and FAIL validation.
        report = make_sr87_report(
            a_per_gi=-100.0 / SR87_GI,
            b_per_q=-10.0 / SR87_Q,
            singlet_a_per_gi=SR87_FACTOR_A,
            singlet_b_per_q=SR87_FACTOR_B,
        )
        rows = [
            make_ref_row("sr87.hyperfine_constant.5s5p_3p1_a", value=SR87_REF_A, sigma=0.002),
            make_ref_row(
                "sr87.hyperfine_constant.5s5p_3p1_b",
                value=SR87_REF_B,
                sigma=0.006,
                convention="electric quadrupole constant B",
            ),
        ]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(result["assignment"]["status"], "assigned")
        self.assertEqual(result["assignment"]["triplet_label"], "J=1 odd #0")
        self.assertAlmostEqual(result["target_hyperfine"]["a_mhz"], -100.0, places=9)
        self.assertAlmostEqual(result["target_hyperfine"]["b_mhz"], -10.0, places=9)
        self.assertEqual(result["summary"]["pass"], 0)
        self.assertEqual(result["summary"]["fail"], 2)

    def test_species_agnostic_assignment_and_noble_gas_rejection(self):
        ca_report = make_divalent_report(20, 43, 4, a_per_gi=520.0, b_per_q=110.0)
        ca = hfs.extract_report_hyperfine(ca_report, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(ca["nuclear"]["species"], "43Ca")
        self.assertEqual(ca["assignment"]["target_state"], "4s4p 3P1")
        self.assertEqual(ca["assignment"]["status"], "assigned")

        yb_report = make_divalent_report(70, 173, 6, a_per_gi=4000.0, b_per_q=-300.0)
        yb = hfs.extract_report_hyperfine(yb_report, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(yb["nuclear"]["species"], "173Yb")
        self.assertEqual(yb["assignment"]["target_state"], "6s6p 3P1")
        self.assertEqual(yb["assignment"]["status"], "assigned")

        # Closed-shell noble gas (2s^2 2p^6) must be rejected, not labeled 2s2p 3P1.
        ne_report = make_divalent_report(
            10, 20, 2, a_per_gi=0.0, b_per_q=0.0, shells=[[2, -1], [2, 1], [2, -2]],
        )
        with self.assertRaisesRegex(ValueError, "occupied 2p subshell"):
            hfs.identify_odd_j1_triplet(ne_report)

    # --- 2. Ambiguous assignments ---

    def test_ambiguous_assignment_single_odd_j1_root(self):
        report = make_sr87_report()
        report["states"] = [s for s in report["states"] if s["label"] != "J=1 odd #1"]
        rows = [make_ref_row("sr87.hyperfine_constant.5s5p_3p1_a")]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(result["assignment"]["status"], "ambiguous")
        self.assertIsNone(result["target_hyperfine"])
        self.assertEqual(result["validations"][0]["status"], "ambiguous")
        self.assertIsNone(result["validations"][0]["calc"])
        self.assertEqual(result["summary"]["pass"], 0)

    def test_ambiguous_assignment_two_triplet_like_roots(self):
        report = make_sr87_report(triplet_g_j=1.49, singlet_g_j=1.47)
        assignment = hfs.identify_odd_j1_triplet(report)
        self.assertEqual(assignment.status, "ambiguous")
        self.assertIn("2 triplet-like", assignment.reason)

    def test_ambiguous_assignment_mixed_lande_g(self):
        report = make_sr87_report(triplet_g_j=1.25, singlet_g_j=1.01)
        assignment = hfs.identify_odd_j1_triplet(report)
        self.assertEqual(assignment.status, "ambiguous")
        self.assertIn("strongly mixed", assignment.reason)

    def test_ambiguous_assignment_g_j_and_e1_conflict(self):
        report = make_sr87_report(triplet_e1=5.1, singlet_e1=0.2)
        assignment = hfs.identify_odd_j1_triplet(report)
        self.assertEqual(assignment.status, "ambiguous")
        self.assertIn("conflict", assignment.reason)

    def test_ambiguous_assignment_weak_e1_contrast(self):
        report = make_sr87_report(triplet_e1=2.0, singlet_e1=4.0)
        assignment = hfs.identify_odd_j1_triplet(report)
        self.assertEqual(assignment.status, "ambiguous")
        self.assertIn("contrast", assignment.reason)

    def test_ambiguous_assignment_inverted_energy_order(self):
        report = make_sr87_report(triplet_energy_au=0.11, singlet_energy_au=0.07)
        assignment = hfs.identify_odd_j1_triplet(report)
        self.assertEqual(assignment.status, "ambiguous")
        self.assertIn("not below", assignment.reason)

    def test_ambiguous_assignment_missing_or_malformed_e1_or_g_j(self):
        missing_g = make_sr87_report(triplet_g_j=None)
        self.assertEqual(hfs.identify_odd_j1_triplet(missing_g).status, "ambiguous")

        missing_e1 = make_sr87_report()
        missing_e1["transitions"] = [missing_e1["transitions"][1]]
        self.assertEqual(hfs.identify_odd_j1_triplet(missing_e1).status, "ambiguous")

        duplicate_e1 = make_sr87_report()
        duplicate_e1["transitions"].append(make_e1("J=1 odd #0", 0.151))
        self.assertEqual(hfs.identify_odd_j1_triplet(duplicate_e1).status, "ambiguous")

        wrong_units_e1 = make_sr87_report()
        wrong_units_e1["transitions"][0]["units"] = "a.u."
        self.assertEqual(hfs.identify_odd_j1_triplet(wrong_units_e1).status, "ambiguous")

    # --- 3. Signs ---

    def test_signs_negative_mu_vs_positive_mu(self):
        sr = hfs.extract_report_hyperfine(
            make_sr87_report(a_per_gi=1000.0, b_per_q=-100.0), nuclear_records=NUCLEAR_TABLE,
        )
        self.assertLess(sr["nuclear"]["mu_nm"], 0.0)
        self.assertAlmostEqual(sr["target_hyperfine"]["a_mhz"], (SR87_MU / SR87_SPIN) * 1000.0, places=9)
        self.assertLess(sr["target_hyperfine"]["a_mhz"], 0.0)

        ba135 = NUCLEAR_BY_ISOTOPE["135Ba"]
        ba_mu = float(ba135["mu_N"]["value"])
        ba_spin = hfs.parse_spin(ba135["spin"]["value"])
        self.assertGreater(ba_mu, 0.0)
        ba_report = make_divalent_report(56, 135, 6, a_per_gi=1000.0, b_per_q=100.0)
        ba = hfs.extract_report_hyperfine(ba_report, nuclear_records=NUCLEAR_TABLE)
        self.assertAlmostEqual(ba["target_hyperfine"]["a_mhz"], (ba_mu / ba_spin) * 1000.0, places=9)
        self.assertGreater(ba["target_hyperfine"]["a_mhz"], 0.0)

    def test_wrong_sign_fails_validation_and_magnitude_only_is_unmapped(self):
        report = make_sr87_report(a_per_gi=-SR87_FACTOR_A, b_per_q=-SR87_FACTOR_B)
        rows = [
            make_ref_row("signed_a", value=SR87_REF_A, sigma=0.002),
            make_ref_row("mag_a", value=abs(SR87_REF_A), sigma=0.002, printed="|260.084(2)|"),
        ]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        by_id = {v["id"]: v for v in result["validations"]}

        self.assertEqual(by_id["signed_a"]["status"], "fail")
        self.assertFalse(by_id["signed_a"]["sign_match"])
        self.assertAlmostEqual(by_id["signed_a"]["calc"], +260.084, places=9)
        self.assertAlmostEqual(by_id["signed_a"]["residual"], +520.168, places=9)

        self.assertEqual(by_id["mag_a"]["status"], "unmapped")
        self.assertIsNone(by_id["mag_a"]["calc"])

    # --- 4. Missing moments ---

    def test_missing_moments_spin_zero_88sr(self):
        report = make_sr87_report(mass_number=88, a_per_gi=1000.0, b_per_q=-100.0)
        rows = [
            make_ref_row("sr88_a", species="88Sr", value=0.0, sigma=0.001),
            make_ref_row("sr88_b", species="88Sr", value=0.0, sigma=0.001, convention="electric quadrupole constant B"),
        ]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(result["nuclear"]["spin_i"], 0.0)
        self.assertIsNone(result["nuclear"]["mu_nm"])
        self.assertIsNone(result["nuclear"]["q_barn"])
        self.assertIsNone(result["target_hyperfine"]["a_mhz"])
        self.assertIsNone(result["target_hyperfine"]["b_mhz"])
        for item in result["validations"]:
            self.assertEqual(item["status"], "unavailable")
            self.assertIsNone(item["calc"])
        self.assertEqual(result["summary"]["pass"], 0)

    def test_missing_moments_spin_half_171yb(self):
        yb171 = NUCLEAR_BY_ISOTOPE["171Yb"]
        yb_mu = float(yb171["mu_N"]["value"])
        report = make_divalent_report(70, 171, 6, a_per_gi=4000.0, b_per_q=-300.0)
        extracted = hfs.extract_report_hyperfine(report, nuclear_records=NUCLEAR_TABLE)
        self.assertAlmostEqual(extracted["target_hyperfine"]["a_mhz"], (yb_mu / 0.5) * 4000.0, places=9)
        self.assertIsNone(extracted["target_hyperfine"]["b_mhz"])
        self.assertIn("I=0.5<1", extracted["target_hyperfine"]["b_reason"])

    def test_missing_moments_absent_q_barn_with_i_ge_1_7be(self):
        be7 = NUCLEAR_BY_ISOTOPE["7Be"]
        self.assertIsNone(be7["Q_barn"])
        be_mu = float(be7["mu_N"]["value"])
        report = make_divalent_report(4, 7, 2, a_per_gi=500.0, b_per_q=25.0, shells=[[1, -1], [2, -1]])
        rows = [
            make_ref_row("be7_a", species="7Be", states=("2s2p 3P1",), value=(be_mu / 1.5) * 500.0, sigma=0.01),
            make_ref_row(
                "be7_b", species="7Be", states=("2s2p 3P1",), value=-1.0, sigma=0.01,
                convention="electric quadrupole constant B",
            ),
        ]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        by_id = {v["id"]: v for v in result["validations"]}
        self.assertEqual(by_id["be7_a"]["status"], "pass")
        self.assertEqual(by_id["be7_b"]["status"], "unavailable")
        self.assertIsNone(by_id["be7_b"]["calc"])
        self.assertIn("Q_barn", by_id["be7_b"]["reason"])

        # Report smuggling a guessed hfs_b_mhz despite missing Q_barn must fail loudly.
        report["states"][1]["hfs_b_mhz"] = 1.23
        with self.assertRaisesRegex(ValueError, "missing nuclear quadrupole moment"):
            hfs.extract_report_hyperfine(report, nuclear_records=NUCLEAR_TABLE)

    def test_missing_moments_absent_mu_n_and_unknown_isotope(self):
        custom_nuclear = [{
            "isotope": "99Sr",
            "Z": 38,
            "A": 99,
            "spin": {"value": "3/2"},
            "mu_N": None,
            "Q_barn": {"value": "+0.25"},
            "r_rms_fm": {"value": "4.30"},
        }]
        report = make_sr87_report(mass_number=99, a_per_gi=1000.0, b_per_q=-100.0)
        extracted = hfs.extract_report_hyperfine(report, nuclear_records=custom_nuclear)
        self.assertIsNone(extracted["target_hyperfine"]["a_mhz"])
        self.assertAlmostEqual(extracted["target_hyperfine"]["b_mhz"], -25.0, places=9)

        report["states"][2]["hfs_a_mhz"] = -50.0
        with self.assertRaisesRegex(ValueError, "missing nuclear magnetic moment"):
            hfs.extract_report_hyperfine(report, nuclear_records=custom_nuclear)

        with self.assertRaisesRegex(ValueError, "not found in nuclear table"):
            hfs.extract_report_hyperfine(make_sr87_report(), nuclear_records=NUCLEAR_TABLE, isotope="999Sr")

    # --- 5. Negative B ---

    def test_negative_b_from_negative_electronic_factor_87sr(self):
        report = make_sr87_report(b_per_q=SR87_FACTOR_B)
        self.assertLess(SR87_FACTOR_B, 0.0)
        self.assertGreater(SR87_Q, 0.0)
        rows = [
            make_ref_row(
                "sr87_b_ok", value=SR87_REF_B, sigma=0.006,
                convention="electric quadrupole constant B",
            ),
            make_ref_row(
                "sr87_b_flipped", value=+abs(SR87_REF_B), sigma=0.006,
                convention="electric quadrupole constant B",
            ),
        ]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        by_id = {v["id"]: v for v in result["validations"]}
        self.assertLess(result["target_hyperfine"]["b_mhz"], 0.0)
        self.assertEqual(by_id["sr87_b_ok"]["status"], "pass")
        self.assertTrue(by_id["sr87_b_ok"]["sign_match"])
        self.assertEqual(by_id["sr87_b_flipped"]["status"], "fail")
        self.assertFalse(by_id["sr87_b_flipped"]["sign_match"])

    def test_negative_b_from_negative_nuclear_q_43ca(self):
        ca43_q = float(NUCLEAR_BY_ISOTOPE["43Ca"]["Q_barn"]["value"])
        self.assertLess(ca43_q, 0.0)

        # Positive electronic B/Q with negative nuclear Q -> negative B.
        neg_b_report = make_divalent_report(20, 43, 4, a_per_gi=500.0, b_per_q=+120.0)
        neg_b = hfs.extract_report_hyperfine(neg_b_report, nuclear_records=NUCLEAR_TABLE)
        self.assertAlmostEqual(neg_b["target_hyperfine"]["b_mhz"], ca43_q * 120.0, places=9)
        self.assertLess(neg_b["target_hyperfine"]["b_mhz"], 0.0)

        # Negative electronic B/Q with negative nuclear Q -> positive B.
        pos_b_report = make_divalent_report(20, 43, 4, a_per_gi=500.0, b_per_q=-120.0)
        pos_b = hfs.extract_report_hyperfine(pos_b_report, nuclear_records=NUCLEAR_TABLE)
        self.assertAlmostEqual(pos_b["target_hyperfine"]["b_mhz"], ca43_q * (-120.0), places=9)
        self.assertGreater(pos_b["target_hyperfine"]["b_mhz"], 0.0)

    # --- 6. Incompatible units ---

    def test_compatible_frequency_units_conversion(self):
        report = make_sr87_report()
        rows = [
            make_ref_row("mhz", value=SR87_REF_A, sigma=0.002, unit="MHz"),
            make_ref_row("khz", value=SR87_REF_A * 1e3, sigma=2.0, unit="kHz"),
            make_ref_row("ghz", value=SR87_REF_A * 1e-3, sigma=2e-6, unit="GHz"),
            make_ref_row("hz", value=SR87_REF_A * 1e6, sigma=2e3, unit="Hz"),
            make_ref_row("cm", value=SR87_REF_A / 29979.2458, sigma=1e-6, unit="cm^-1"),
            make_ref_row("h_mhz", value=SR87_REF_A, sigma=0.002, unit="MHz (h x MHz)"),
        ]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(result["summary"]["pass"], len(rows))
        for item in result["validations"]:
            self.assertEqual(item["status"], "pass")
            self.assertAlmostEqual(item["residual"], 0.0, places=8)
            self.assertLess(item["rel_error"], 1e-12)

    def test_incompatible_units_rejected_and_never_passed(self):
        report = make_sr87_report()
        bad_units = ["MHz/G", "barn", "mb", "nm", "dimensionless", "", None, "2pi MHz"]
        rows = [
            make_ref_row(f"bad_{idx}", value=SR87_REF_A, sigma=1.0, unit=unit)
            for idx, unit in enumerate(bad_units)
        ]
        result = hfs.validate_references(report, rows, nuclear_records=NUCLEAR_TABLE)
        self.assertEqual(result["summary"]["incompatible_unit"], len(bad_units))
        self.assertEqual(result["summary"]["pass"], 0)
        for item in result["validations"]:
            self.assertEqual(item["status"], "incompatible_unit")
            self.assertIsNone(item["calc"])
            self.assertFalse(item["judge"])

    # --- 7. No double multiplying ---

    def test_no_double_multiplying_across_report_modes(self):
        factors_only = make_sr87_report(include_scaled=False)
        both_present = make_sr87_report(include_scaled=True)
        scaled_only = make_sr87_report(include_scaled=True)
        for state in scaled_only["states"]:
            state["hfs_a_per_gi_mhz"] = None
            state["hfs_b_per_q_mhz_per_barn"] = None

        r_factors = hfs.extract_report_hyperfine(factors_only, nuclear_records=NUCLEAR_TABLE)
        r_both = hfs.extract_report_hyperfine(both_present, nuclear_records=NUCLEAR_TABLE)
        r_scaled = hfs.extract_report_hyperfine(scaled_only, nuclear_records=NUCLEAR_TABLE)

        self.assertEqual(r_factors["target_hyperfine"]["a_source"], "scaled_from_hfs_a_per_gi_mhz")
        self.assertEqual(r_factors["target_hyperfine"]["b_source"], "scaled_from_hfs_b_per_q_mhz_per_barn")
        self.assertEqual(r_both["target_hyperfine"]["a_source"], "report_hfs_a_mhz_verified")
        self.assertEqual(r_both["target_hyperfine"]["b_source"], "report_hfs_b_mhz_verified")
        self.assertEqual(r_scaled["target_hyperfine"]["a_source"], "report_hfs_a_mhz_only")
        self.assertEqual(r_scaled["target_hyperfine"]["b_source"], "report_hfs_b_mhz_only")

        for res in (r_factors, r_both, r_scaled):
            self.assertAlmostEqual(res["target_hyperfine"]["a_mhz"], SR87_REF_A, places=9)
            self.assertAlmostEqual(res["target_hyperfine"]["b_mhz"], SR87_REF_B, places=9)

    def test_double_multiplied_or_mismatched_prescaled_report_raises(self):
        double_a = make_sr87_report(include_scaled=True)
        double_a["states"][2]["hfs_a_mhz"] *= SR87_GI
        with self.assertRaisesRegex(ValueError, "disagrees with g_I"):
            hfs.extract_report_hyperfine(double_a, nuclear_records=NUCLEAR_TABLE)

        double_b = make_sr87_report(include_scaled=True)
        double_b["states"][2]["hfs_b_mhz"] *= SR87_Q
        with self.assertRaisesRegex(ValueError, "disagrees with Q_barn"):
            hfs.extract_report_hyperfine(double_b, nuclear_records=NUCLEAR_TABLE)

    # --- 8. No invented numbers & real Sr.json integration ---

    def test_no_invented_numbers_missing_factors_and_invalid_inputs(self):
        missing_factors = make_sr87_report(a_per_gi=None, b_per_q=None, include_scaled=False)
        rows = [
            make_ref_row("a", value=SR87_REF_A, sigma=0.002),
            make_ref_row("b", value=SR87_REF_B, sigma=0.006, convention="electric quadrupole constant B"),
        ]
        result = hfs.validate_references(missing_factors, rows, nuclear_records=NUCLEAR_TABLE)
        self.assertIsNone(result["target_hyperfine"]["a_mhz"])
        self.assertIsNone(result["target_hyperfine"]["b_mhz"])
        self.assertEqual(result["summary"]["unavailable"], 2)
        self.assertEqual(result["summary"]["pass"], 0)

        ea_report = make_sr87_report()
        ea_report["sector_kind"] = "OneValenceEa"
        with self.assertRaisesRegex(ValueError, "ClosedShellEe"):
            hfs.extract_report_hyperfine(ea_report, nuclear_records=NUCLEAR_TABLE)

        nan_report = make_sr87_report(a_per_gi=math.nan)
        with self.assertRaisesRegex(ValueError, "finite"):
            hfs.extract_report_hyperfine(nan_report, nuclear_records=NUCLEAR_TABLE)

        no_mass = make_sr87_report(mass_number=None)
        with self.assertRaisesRegex(ValueError, "mass_number=null"):
            hfs.extract_report_hyperfine(no_mass, nuclear_records=NUCLEAR_TABLE)
        with_override = hfs.extract_report_hyperfine(
            no_mass, nuclear_records=NUCLEAR_TABLE, isotope="87Sr",
        )
        self.assertEqual(len(with_override["warnings"]), 1)
        self.assertIn("mass_number=null", with_override["warnings"][0])

    def test_real_sr_ground_truth_maps_only_5s5p_3p1_and_never_passes_unmapped(self):
        sr_db = json.loads(SR_GROUND_TRUTH.read_text(encoding="utf-8"))
        rows = sr_db["rows"]
        exclusions = hfs.load_exclusions(SR_GROUND_TRUTH.parent)
        report = make_sr87_report()

        result = hfs.validate_references(
            report, rows, nuclear_records=NUCLEAR_TABLE, exclusions=exclusions,
        )
        by_id = {v["id"]: v for v in result["validations"]}

        target_ids = {
            "sr87.hyperfine_constant.5s5p_3p1_a",
            "sr87.hyperfine_constant.5s5p_3p1_b",
        }
        self.assertEqual(result["summary"]["pass"], 2)
        self.assertEqual(result["summary"]["fail"], 0)
        self.assertEqual(result["summary"]["unmapped"], len(rows) - 2)
        for rid in target_ids:
            self.assertEqual(by_id[rid]["status"], "pass")
            self.assertTrue(by_id[rid]["judge"])

        other_hfs_rows = [
            r["id"] for r in rows
            if r["quantity"] == "hyperfine_constant" and r["id"] not in target_ids
        ]
        self.assertEqual(len(other_hfs_rows), 28)
        for item in result["validations"]:
            if item["id"] not in target_ids:
                self.assertEqual(item["status"], "unmapped", item["id"])
                self.assertIsNone(item["calc"], item["id"])
                self.assertFalse(item["judge"], item["id"])

    def test_ineligible_target_rows_marked_info_never_pass(self):
        report = make_sr87_report()
        rows = [
            make_ref_row("theory_row", kind="theory", value=SR87_REF_A, sigma=0.002),
            make_ref_row("derived_theory_input", kind="derived", theory_input=True, value=SR87_REF_A, sigma=0.002),
            make_ref_row("no_sigma", value=SR87_REF_A, sigma=None),
            make_ref_row("excluded_row", value=SR87_REF_A, sigma=0.002),
            make_ref_row("octupole_c", value=0.01, sigma=0.001, convention="magnetic octupole constant C"),
        ]
        result = hfs.validate_references(
            report,
            rows,
            nuclear_records=NUCLEAR_TABLE,
            exclusions={"excluded_row": "disputed measurement"},
        )
        by_id = {v["id"]: v for v in result["validations"]}
        self.assertEqual(result["summary"]["pass"], 0)
        for rid in ("theory_row", "derived_theory_input", "no_sigma", "excluded_row"):
            self.assertEqual(by_id[rid]["status"], "info")
            self.assertFalse(by_id[rid]["judge"])
        self.assertEqual(by_id["octupole_c"]["status"], "unmapped")
        self.assertIsNone(by_id["octupole_c"]["calc"])

    def test_cli_json_validation_and_recipe_subprocess(self):
        recipe = subprocess.run(
            [sys.executable, str(SCRIPT), "--recipe"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(recipe.returncode, 0, recipe.stderr)
        self.assertIn("sr87.hyperfine_constant.5s5p_3p1_a", recipe.stdout)
        self.assertIn("sr87.hyperfine_constant.5s5p_3p1_b", recipe.stdout)
        self.assertIn("--z 38 --mass-number 87 --cc", recipe.stdout)

        with tempfile.TemporaryDirectory(prefix="fugu-cc-hfs-") as tmpdir:
            report_path = Path(tmpdir) / "sr87_cc.json"
            report_path.write_text(json.dumps(make_sr87_report()), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    str(report_path),
                    "--ground-truth",
                    str(SR_GROUND_TRUTH),
                    "--row",
                    "sr87.hyperfine_constant.5s5p_3p1_a",
                    "--row",
                    "sr87.hyperfine_constant.5s5p_3p1_b",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(payload["summary"]["pass"], 2)
            self.assertEqual(len(payload["validations"]), 2)


if __name__ == "__main__":
    unittest.main()
