//! Roadmap validation benchmark contract and milestone target gates.
//!
//! - Active tests run in `make check` to guarantee that `benchmarks/roadmap.json`
//!   stays complete, literature-grounded, and covers every open milestone (M1-M4)
//!   and issue (#1-#8), and to verify every completed Milestone M1 acceptance gate
//!   and anti-lookup negative control.
//! - `#[ignore]` target gates encode the concrete acceptance thresholds for upcoming
//!   milestones (M2-M4). As each issue is resolved, its gate is un-ignored and
//!   promoted into `tests/benchmarks.rs` and `fugu verify --all`.

use std::collections::BTreeSet;
use std::path::PathBuf;

use fugu::angular::u_ls_to_fj_matrix;
use fugu::constants::CM_TO_GHZ;
use fugu::numerov::radial_e2_rydberg;
use fugu::{
    compute_pair_interaction, compute_pair_interaction_ext, compute_single_photon_drive,
    compute_zeeman_map, exact_hydrogen_e2_fedvr, load_atom, scan_forster_resonances, AlkaliAtom,
    DivalentAtom, HyperfineMqdtAtom, PairConfig, TweezerBeam,
};
use serde_json::Value;

fn rel_err(measured: f64, reference: f64) -> f64 {
    (measured - reference).abs() / reference.abs()
}

fn load_roadmap_json() -> Value {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("../../benchmarks/roadmap.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("benchmarks/roadmap.json must be valid JSON")
}

#[test]
fn roadmap_benchmark_manifest_is_complete_and_grounded() {
    let doc = load_roadmap_json();
    let guards = &doc["program_goal"]["global_guards"];
    assert!(guards["exact_operator_rel_err_max"].as_f64().unwrap() <= 1.0e-10);
    assert!(guards["gauge_and_trk_residual_max"].as_f64().unwrap() <= 1.0e-11);
    assert!(guards["exp_interaction_chi2_red_max"].as_f64().unwrap() <= 1.5);
    assert_eq!(guards["autoresearch_wall_clock_budget_s"].as_u64().unwrap(), 300);
    assert!(guards["forbidden_runtime_dependencies"].as_array().unwrap().len() >= 5);

    let milestones = doc["milestones"].as_array().expect("milestones array");
    assert_eq!(milestones.len(), 4);
    let m_ids: Vec<&str> = milestones.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(m_ids, vec!["M1", "M2", "M3", "M4"]);

    let benchmarks = doc["benchmarks"].as_array().expect("benchmarks array");
    assert!(benchmarks.len() >= 24, "expected >= 24 roadmap benchmarks, got {}", benchmarks.len());

    let mut covered_milestones = BTreeSet::new();
    let mut covered_issues = BTreeSet::new();
    let mut seen_ids = BTreeSet::new();

    for b in benchmarks {
        let id = b["id"].as_str().expect("benchmark id");
        assert!(seen_ids.insert(id.to_string()), "duplicate benchmark id: {id}");

        let ms = b["milestone"].as_str().expect("milestone");
        let issue = b["issue"].as_u64().expect("issue");
        let provenance = b["provenance"].as_str().expect("provenance");
        let gate = b["acceptance_gate"].as_str().expect("acceptance_gate");
        let neg = b["negative_control"].as_str().expect("negative_control");
        let unc = b["reference_uncertainty"].as_f64().expect("reference_uncertainty");

        assert!(!provenance.trim().is_empty(), "{id}: missing provenance");
        assert!(!gate.trim().is_empty(), "{id}: missing acceptance_gate");
        assert!(!neg.trim().is_empty(), "{id}: missing negative_control");
        assert!(unc > 0.0 && unc.is_finite(), "{id}: reference_uncertainty must be positive");

        covered_milestones.insert(ms.to_string());
        covered_issues.insert(issue);
    }

    assert_eq!(
        covered_milestones,
        ["M1", "M2", "M3", "M4"].into_iter().map(String::from).collect::<BTreeSet<_>>()
    );
    assert_eq!(covered_issues, (1..=8).collect::<BTreeSet<_>>());
}

#[test]
fn m1_exact_hydrogenic_rydberg_e2_primitive_matches_analytic_formula() {
    // Exact hydrogenic same-n quadrupole integral:
    //   <n, l=0 | r^2 | n, l=2> = (5/2) * n^2 * sqrt((n^2 - 1) * (n^2 - 4))
    for n in [20usize, 50usize] {
        let nf = n as f64;
        let exact = 2.5 * nf * nf * ((nf * nf - 1.0) * (nf * nf - 4.0)).sqrt();
        let num = radial_e2_rydberg(nf, 0, nf, 2, 0.0).abs();
        let err = (num - exact).abs() / exact;
        assert!(
            err < 1.0e-4,
            "hydrogenic <{n}s|r^2|{n}d> Numerov={num:.6} vs exact={exact:.6} (rel_err={err:.2e})"
        );
    }
}

#[test]
fn target_m1_issue_2_external_field_and_heteronuclear_pair_gate() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
    let cs = AlkaliAtom::new(load_atom("133Cs").unwrap()).unwrap();

    // 1. Ravets 2014 electric-field Forster tuning of 87Rb 59D3/2 (E_res = 32 +/- 4 mV/cm)
    let f59 = scan_forster_resonances(
        &rb,
        (59, 2, 1.5, 1.5),
        &rb,
        (59, 2, 1.5, 1.5),
        0.0,
        100.0,
        4,
        0.2,
        5,
    );
    let top = &f59.candidates[0];
    let e_res_v = top.e_res_v_cm.expect("59D3/2 must have electric Forster resonance");
    let e_res_mv = top.e_res_mv_cm.unwrap();
    assert!((e_res_mv - 32.0).abs() <= 4.0, "59D3/2 E_res={e_res_mv:.2} mV/cm vs 32 +/- 4");
    assert!(rel_err(top.c3_ghz_um3, 2.54) < 0.03, "59D3/2 C3={:.4}", top.c3_ghz_um3);

    // At E = E_res, the pair diagonalizer exhibits resonant C3/R^3 splitting
    let p59_res = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (59, 2, 1.5, 1.5),
        atom2: &rb,
        state2: (59, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: e_res_v,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: 5.0,
        r_max_um: 10.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 4,
    });
    let v5_res = p59_res.curve[0].energy_shift_mhz.abs();
    // Bose-enhanced symmetric splitting sqrt(2) * C3 / 5^3 * 1000 ~ 28.8 MHz (+ background channels)
    assert!(
        v5_res > 24.0 && v5_res < 42.0 && p59_res.curve[0].target_overlap_sq < 0.65,
        "resonant |V(5um)|={v5_res:.2} MHz, overlap={:.3}",
        p59_res.curve[0].target_overlap_sq
    );

    // Negative control: E = 0 recovers zero-field homonuclear pair identically to < 1e-9
    let p70_base = compute_pair_interaction(&rb, 70, 0, 0.5, 0.5, 0.0, 5.0, 10.0, 3, 2.0, 5);
    let p70_ext = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (70, 0, 0.5, 0.5),
        atom2: &rb,
        state2: (70, 0, 0.5, 0.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: 5.0,
        r_max_um: 10.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    assert!(rel_err(p70_ext.c6_ghz_um6, p70_base.c6_ghz_um6) < 1.0e-9);

    // 2. Magnetic field B = +/-10 G asymptotic separability and Zeeman parity negative control
    let p70_bp = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (70, 0, 0.5, 0.5),
        atom2: &rb,
        state2: (70, 0, 0.5, 0.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 10.0,
        multipole_order: 3,
        r_min_um: 10.0,
        r_max_um: 50.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    let p70_bm = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (70, 0, 0.5, 0.5),
        atom2: &rb,
        state2: (70, 0, 0.5, 0.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: -10.0,
        multipole_order: 3,
        r_min_um: 10.0,
        r_max_um: 50.0,
        steps: 3,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    let zm10 = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 10.0, 2, 1);
    let single_tot = zm10.points.last().unwrap().total_shift_mhz;
    let single_dia = zm10.points.last().unwrap().diamagnetic_shift_mhz;
    assert!(rel_err(p70_bp.asymptotic_field_shift_mhz, 2.0 * single_tot) < 5.0e-4);
    // Sum of +B and -B asymptotic shifts isolates 2x diamagnetic shift (linear term cancels)
    let dia_sum = 0.5 * (p70_bp.asymptotic_field_shift_mhz + p70_bm.asymptotic_field_shift_mhz);
    assert!(
        rel_err(dia_sum, 2.0 * single_dia) < 1.0e-3,
        "diamagnetic parity: got {dia_sum:.4} vs {:.4}",
        2.0 * single_dia
    );

    // 3. Heteronuclear 87Rb + 133Cs interspecies C6:
    //    - Beterov & Saffman (2015, PRA 92, 042710, Sec. II): Rb 77S + Cs 81S (+105900 GHz um^6)
    //      and Rb 84S + Cs 89S (+54300 GHz um^6) at theta=0, m_a=m_b=1/2
    //    - Plus sign-change / cross-code checks on Rb 70S+Cs 70S (repulsive) & Rb 68S+Cs 71S (attractive)
    for (n_rb, n_cs, ref_c6, tol) in [
        (77, 81, 105_900.0, 0.03),
        (84, 89, 54_300.0, 0.05),
        (70, 70, 1127.4, 0.03),
        (68, 71, -1787.8, 0.03),
    ] {
        let pr = compute_pair_interaction_ext(&PairConfig {
            atom1: &rb,
            state1: (n_rb, 0, 0.5, 0.5),
            atom2: &cs,
            state2: (n_cs, 0, 0.5, 0.5),
            theta_deg: 0.0,
            e_field_v_cm: 0.0,
            b_field_gauss: 0.0,
            multipole_order: 3,
            r_min_um: 10.0,
            r_max_um: 25.0,
            steps: 3,
            omega_mhz: 2.0,
            dn_cut: 5,
        });
        assert!(
            rel_err(pr.c6_ghz_um6, ref_c6) < tol,
            "Rb {n_rb}S + Cs {n_cs}S C6={:.2} vs {ref_c6:.2}",
            pr.c6_ghz_um6
        );
    }

    // 4. Higher multipoles C5 (R^-5) and C8 (R^-4 -> R^-8) on 87Rb 53D3/2
    let p53_m3 = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (53, 2, 1.5, 1.5),
        atom2: &rb,
        state2: (53, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: 4.0,
        r_max_um: 20.0,
        steps: 2,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    let p53_m5 = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (53, 2, 1.5, 1.5),
        atom2: &rb,
        state2: (53, 2, 1.5, 1.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 5,
        r_min_um: 4.0,
        r_max_um: 20.0,
        steps: 2,
        omega_mhz: 2.0,
        dn_cut: 5,
    });
    assert!(p53_m5.c5_ghz_um5 > 0.15 && p53_m5.c5_ghz_um5 < 0.25);
    // Complete order-5 C8 = C8^(dq) + C8^(dd-do) (~ -0.65 GHz um^8); order-4 dq-only is ~ -3.0 GHz um^8
    assert!(p53_m5.c8_ghz_um8 < -0.2 && p53_m5.c8_ghz_um8 > -5.0);
    // At R = 4.0 um, matches PairInteraction v2 order-5 (-3.476 MHz) within 5%
    assert!(rel_err(p53_m5.curve[0].energy_shift_mhz, -3.476) < 0.05);
    // Negative control: at R = 20 um, C8/R^8 is negligible (< 0.1% of C6/R^6)
    let c8_at_20 = (p53_m5.c8_ghz_um8 * 1e3) / 20.0_f64.powi(8);
    let c6_at_20 = (p53_m3.c6_ghz_um6 * 1e3) / 20.0_f64.powi(6);
    assert!(c8_at_20.abs() / c6_at_20.abs() < 1.0e-3);
}

#[test]
fn target_m1_issue_3_forster_microwave_and_e2_gate() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();

    // 1. Forster scanner ranks 61P1/2 + 57F5/2 #1 for 87Rb 59D3/2
    let scan = scan_forster_resonances(
        &rb,
        (59, 2, 1.5, 1.5),
        &rb,
        (59, 2, 1.5, 1.5),
        0.0,
        150.0,
        4,
        0.2,
        5,
    );
    assert!(!scan.candidates.is_empty());
    let top = &scan.candidates[0];
    let pair_set = [top.state_a.as_str(), top.state_b.as_str()];
    assert!(pair_set.contains(&"61P1/2") && pair_set.contains(&"57F5/2"));
    assert!((top.defect_zero_field_mhz - 8.5).abs() <= 1.0);
    assert!(rel_err(top.c3_ghz_um3, 2.54) < 0.03);

    // Negative control: perturbing nuclear mass shifts Forster defect via R_mu scaling
    let mut rb_heavy_data = load_atom("87Rb").unwrap();
    rb_heavy_data.r_mu_cm.value *= 1.001;
    let rb_heavy = AlkaliAtom::new(rb_heavy_data).unwrap();
    let scan_heavy = scan_forster_resonances(
        &rb_heavy,
        (59, 2, 1.5, 1.5),
        &rb_heavy,
        (59, 2, 1.5, 1.5),
        0.0,
        150.0,
        4,
        0.0,
        3,
    );
    assert!(
        (scan_heavy.candidates[0].defect_zero_field_mhz - top.defect_zero_field_mhz).abs() > 0.005
    );

    // 2. Exact cutoff-free FE-DVR hydrogenic E2 <1s|r^2|3d> = 81*sqrt(30)/256 to < 1e-6
    let (rad_1s3d, red_1s3d) = exact_hydrogen_e2_fedvr(1, 0, 0.5, 3, 2, 2.5);
    let exact_1s3d = 81.0 * 30.0_f64.sqrt() / 256.0;
    assert!(
        rel_err(rad_1s3d.abs(), exact_1s3d) < 1.0e-6,
        "FE-DVR 1H <1s|r^2|3d>={:.9} vs exact={:.9}",
        rad_1s3d.abs(),
        exact_1s3d
    );
    assert!(red_1s3d.abs() > 0.0);
    // Selection-rule negative controls
    assert_eq!(exact_hydrogen_e2_fedvr(1, 0, 0.5, 2, 1, 1.5).1, 0.0); // parity forbidden
    assert_eq!(rb.reduced_e2(5, 0, 0.5, 6, 0, 0.5), 0.0); // J=1/2 -> J=1/2 forbidden

    // 3. 87Rb 5S1/2 -> 4D5/2 and 4D3/2 E2 reduced matrix elements vs Safronova 2004
    let q_5s4d5 = rb.reduced_e2(5, 0, 0.5, 4, 2, 2.5).abs();
    let q_5s4d3 = rb.reduced_e2(5, 0, 0.5, 4, 2, 1.5).abs();
    assert!(rel_err(q_5s4d5, 40.37) < 0.03, "5S->4D5/2 E2={q_5s4d5:.3} vs 40.37");
    assert!(rel_err(q_5s4d3, 32.94) < 0.03, "5S->4D3/2 E2={q_5s4d3:.3} vs 32.94");

    // 4. Microwave single-photon drive linearity check on 87Rb 70S1/2 <-> 70P3/2
    let mw1 = compute_single_photon_drive(&rb, (70, 0, 0.5), (70, 1, 1.5), "e1", Some(1.0));
    let mw2 = compute_single_photon_drive(&rb, (70, 0, 0.5), (70, 1, 1.5), "e1", Some(2.0));
    assert!((mw1.frequency_ghz - 10.654).abs() < 0.005);
    assert!(rel_err(mw2.omega_rabi_mhz.unwrap(), 2.0 * mw1.omega_rabi_mhz.unwrap()) < 1.0e-12);
}

#[test]
fn target_m1_issue_4_finite_waist_ponderomotive_gate() {
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();

    // 1. Large-waist limit w0 = 1000 um converges to Patenotte point-dipole polarizability within 0.01%
    let tw_inf = rb.ponderomotive_polarizability(
        70,
        0,
        0.5,
        0.5,
        1064.0,
        1000.0,
        TweezerBeam::Gaussian,
        None,
    );
    assert!(
        rel_err(tw_inf.alpha_eff_center_au, tw_inf.point_dipole_alpha_au) < 1.0e-4,
        "w0=1000um alpha={:.4} vs point-dipole {:.4}",
        tw_inf.alpha_eff_center_au,
        tw_inf.point_dipole_alpha_au
    );
    assert!((tw_inf.eta_pond_center - 1.0).abs() < 1.0e-4);

    // 2. Monotonic decrease in |alpha_eff| as Gaussian waist shrinks 5.0 -> 2.0 -> 1.0 -> 0.8 um
    let mut prev = tw_inf.alpha_eff_center_au.abs();
    for w0 in [5.0_f64, 2.0, 1.0, 0.8] {
        let tw = rb.ponderomotive_polarizability(
            70,
            0,
            0.5,
            0.5,
            1064.0,
            w0,
            TweezerBeam::Gaussian,
            Some(5.0),
        );
        let cur = tw.alpha_eff_center_au.abs();
        assert!(cur < prev, "expected monotonic decrease at w0={w0}: {cur} >= {prev}");
        prev = cur;
    }

    // 3. Tight 0.8 um Gaussian tweezer shows > 15% reduction (repulsive) vs LG01 bottle beam (attractive)
    let tw_g = rb.ponderomotive_polarizability(
        70,
        0,
        0.5,
        0.5,
        1064.0,
        0.8,
        TweezerBeam::Gaussian,
        Some(5.0),
    );
    let tw_b = rb.ponderomotive_polarizability(
        70,
        0,
        0.5,
        0.5,
        1064.0,
        0.8,
        TweezerBeam::Bottle,
        Some(5.0),
    );
    let reduction = 1.0 - tw_g.alpha_eff_center_au.abs() / tw_g.point_dipole_alpha_au.abs();
    assert!(
        reduction > 0.15,
        "expected > 15% ponderomotive reduction, got {:.1}%",
        100.0 * reduction
    );
    assert_eq!(tw_g.trap_character, "repulsive");
    assert!(tw_g.trap_depth_mhz.unwrap() < 0.0);
    assert_eq!(tw_b.trap_character, "attractive");
    assert!(tw_b.trap_depth_mhz.unwrap() > 0.5);
}

#[test]
fn target_m2_divalent_parity_and_fj_hyperfine_gate() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();

    // === Issue #5: Divalent parity (88Sr & 174Yb) ===
    // 1. 88Sr 61 3S1 300 K lifetime (Madjarov 2020 ~96.5 us) + T = 0 K negative control
    let lf0 = sr.compute_lifetime(61, 0, 1, 1.0, 0.0).unwrap();
    assert_eq!(lf0.rate_bbr_s_inv, 0.0, "T=0 K BBR rate must be strictly zero");
    assert!((lf0.tau_total_us - lf0.tau_radiative_us).abs() < 1.0e-12);
    let lf300 = sr.compute_lifetime(61, 0, 1, 1.0, 300.0).unwrap();
    assert!(
        rel_err(lf300.tau_total_us, 96.5) < 0.08,
        "88Sr 61 3S1 tau(300K)={:.2} us vs 96.5 us",
        lf300.tau_total_us
    );

    // 2. Perturbed Lande g_J across 4d6s avoided crossing + exact g_J = 0 for 1S0
    let zm_16_1d2 = sr.compute_zeeman_map(16, 2, 0, 2.0, 2.0, 0.0, 50.0, 3, 1).unwrap();
    let zm_16_3d2 = sr.compute_zeeman_map(16, 2, 1, 2.0, 2.0, 0.0, 50.0, 3, 1).unwrap();
    let zm_60_1s0 = sr.compute_zeeman_map(60, 0, 0, 0.0, 0.0, 0.0, 50.0, 3, 1).unwrap();
    assert!(
        (zm_16_1d2.lande_gj - 1.05).abs() <= 0.05 && zm_16_1d2.lande_gj > 1.02,
        "88Sr 16 1D2 g_J={:.4}",
        zm_16_1d2.lande_gj
    );
    assert!(
        zm_16_3d2.lande_gj < 1.15 && zm_16_3d2.lande_gj > 1.07,
        "88Sr 16 3D2 g_J={:.4}",
        zm_16_3d2.lande_gj
    );
    assert_eq!(zm_60_1s0.lande_gj, 0.0, "1S0 Lande g_J must vanish identically");

    // 174Yb 30 1D2 / 30 3D2 perturbed g_J vs PairInteraction v2 (1.0230 / 1.1436)
    let yb30_1d = yb.level(30, 2, 0, 2.0).unwrap();
    let yb30_3d = yb.level(30, 2, 1, 2.0).unwrap();
    assert!((yb30_1d.lande_gj - 1.023).abs() < 0.015, "174Yb 30 1D2 g_J={:.4}", yb30_1d.lande_gj);
    assert!((yb30_3d.lande_gj - 1.144).abs() < 0.015, "174Yb 30 3D2 g_J={:.4}", yb30_3d.lande_gj);

    // 3. Channel-weighted dipoles and non-perturbative pair curves V(R) for 88Sr 60 1S0, 61 3S1, and 50 D2
    let lv_61_3s1 = sr.level(61, 0, 1, 1.0).unwrap();
    let lv_60_3p2 = sr.level(60, 1, 1, 2.0).unwrap();
    let d_61s_60p2_m0 = sr.reduced_e1(&lv_61_3s1, &lv_60_3p2).abs() * (2.0_f64 / 15.0).sqrt();
    assert!(
        rel_err(d_61s_60p2_m0, 1677.72) < 0.025,
        "88Sr <61 3S1 m=0|d0|60 3P2 m=0>={d_61s_60p2_m0:.2} vs PairInt v2 1677.72 ea0"
    );

    let p_sr60 =
        sr.compute_pair_interaction((60, 0, 0, 0.0, 0.0), 0.0, 0.0, 4.0, 10.0, 4, 2.0, 5).unwrap();
    assert!(
        p_sr60.c6_ghz_um6 < -70.0 && p_sr60.c6_ghz_um6 > -110.0,
        "88Sr 60 1S0 C6={:.2}",
        p_sr60.c6_ghz_um6
    );
    let far60 = p_sr60.curve.last().unwrap();
    assert!(rel_err(far60.energy_shift_mhz, far60.perturbative_c6_mhz) < 0.05);

    // Vaillant 2024 Table III 5snp 3P2 (mu=2.8724) gives repulsive C6 ~ +254 GHz um^6 (R_b ~ 7.09 um)
    let p_sr61 =
        sr.compute_pair_interaction((61, 0, 1, 1.0, 1.0), 0.0, 0.0, 4.0, 10.0, 4, 2.0, 5).unwrap();
    assert!(
        p_sr61.c6_ghz_um6 > 220.0 && p_sr61.c6_ghz_um6 < 290.0,
        "88Sr 61 3S1 C6={:.2} (Vaillant 2024 Table III repulsive 3S1)",
        p_sr61.c6_ghz_um6
    );
    let far61 = p_sr61.curve.last().unwrap();
    assert!(rel_err(far61.energy_shift_mhz, far61.perturbative_c6_mhz) < 0.02);

    // Perturbed 50 1D2 (repulsive) vs 50 3D2 (attractive) opposite-sign channel-weighted C6
    let p_sr50_1d =
        sr.compute_pair_interaction((50, 2, 0, 2.0, 2.0), 0.0, 0.0, 4.0, 10.0, 3, 2.0, 4).unwrap();
    let p_sr50_3d =
        sr.compute_pair_interaction((50, 2, 1, 2.0, 2.0), 0.0, 0.0, 4.0, 10.0, 3, 2.0, 4).unwrap();
    assert!(
        p_sr50_1d.c6_ghz_um6 > 2.0,
        "88Sr 50 1D2 should be repulsive: {:.2}",
        p_sr50_1d.c6_ghz_um6
    );
    assert!(
        p_sr50_3d.c6_ghz_um6 < -1.0,
        "88Sr 50 3D2 should be attractive: {:.2}",
        p_sr50_3d.c6_ghz_um6
    );

    // Divalent Stark and two-photon Rabi check on 88Sr (Vaillant 2024 3P2 gives ~140 MHz/(V/cm)^2)
    let st_sr61 = sr.compute_stark_map(61, 0, 1, 1.0, 1.0, 0.0, 0.1, 3, 2, 3).unwrap();
    assert!(
        st_sr61.alpha_dc_mhz_per_vcm2 > 120.0 && st_sr61.alpha_dc_mhz_per_vcm2 < 185.0,
        "88Sr 61 3S1 alpha_DC={:.2}",
        st_sr61.alpha_dc_mhz_per_vcm2
    );
    let st_pt = &st_sr61.points[1]; // E = 0.05 V/cm weak-field quadratic check
    let quad_pred = -0.5 * st_sr61.alpha_dc_mhz_per_vcm2 * st_pt.e_field_v_cm.powi(2);
    assert!(
        rel_err(st_pt.energy_shift_mhz, quad_pred) < 0.01,
        "88Sr 61 3S1 Stark shift={:.4} vs -0.5*alpha*E^2={quad_pred:.4}",
        st_pt.energy_shift_mhz
    );
    let lv_5s = sr.level(5, 0, 0, 0.0).unwrap();
    let lv_3p1 = sr.level(5, 1, 1, 1.0).unwrap();
    let lv_61s = sr.level(61, 0, 1, 1.0).unwrap();
    let tr1_sr = sr.compute_single_photon_drive(&lv_5s, &lv_3p1, "e1", None);
    let tr2_sr = sr.compute_single_photon_drive(&lv_3p1, &lv_61s, "e1", None);
    assert!((tr1_sr.wavelength_nm - 689.449).abs() < 0.02);
    assert!((tr2_sr.wavelength_nm - 318.52).abs() < 0.1);

    // === Issue #6: Nuclear-spin FJ hyperfine frame transformations (171Yb & 87Sr) ===
    // 4. Exact unitarity U^T U = I < 1e-13 across I = 1/2 (171Yb) and I = 9/2 (87Sr)
    for (i_nuc, l, f) in [
        (0.5, 0, 0.5),
        (0.5, 1, 0.5),
        (0.5, 1, 1.5),
        (0.5, 2, 1.5),
        (4.5, 0, 4.5),
        (4.5, 1, 4.5),
        (4.5, 2, 4.5),
    ] {
        let (_, _, u) = u_ls_to_fj_matrix(l, i_nuc, f);
        let id = fugu::Mat::<f64>::identity(u.ncols(), u.ncols());
        let err = (u.transpose() * &u - id).norm_max();
        assert!(err < 1.0e-13, "U^T U != I for I={i_nuc}, L={l}, F={f}: err={err:.2e}");
    }

    // 5. 171Yb S F=1/2 energies & Lande g_F vs Peper 2025 Tables S25 & S26 (median <= 5 MHz)
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let s12_50_54 = yb171.series_nu(0, 0.5, 50.0, 54.0).unwrap();
    let peper_s25 = [
        (50.3436170_f64, 50399.91975_f64),
        (50.6942249, 50400.51661),
        (51.3295870, 50401.56726),
        (51.6932679, 50402.15123),
        (52.6923175, 50403.69368),
        (53.6913712, 50405.15097),
    ];
    let mut errs_mhz = Vec::new();
    for &(nu_ref, e_exp) in &peper_s25 {
        let lv = s12_50_54
            .iter()
            .min_by(|a, b| (a.nu - nu_ref).abs().total_cmp(&(b.nu - nu_ref).abs()))
            .unwrap();
        errs_mhz.push((lv.energy_cm - e_exp).abs() * CM_TO_GHZ * 1.0e3);
    }
    errs_mhz.sort_by(|a, b| a.total_cmp(b));
    let med_err = errs_mhz[errs_mhz.len() / 2];
    assert!(med_err <= 5.0, "171Yb S F=1/2 median residual={med_err:.2} MHz > 5 MHz");

    // Check Lande g_F with radial overlap at nu = 50.3436 (2.42), 50.6942 (0.25), 75.6425 (0.88)
    let lv_75 = yb171.find_level(0, 0.5, Some(75.6425), 75).unwrap();
    assert!(
        (lv_75.lande_gf - 0.88).abs() < 0.03,
        "171Yb nu=75.64 g_F={:.3} vs 0.88",
        lv_75.lande_gf
    );

    // 6. Peper 2025 Fig. 6: 171Yb |nu=54.28, L=0, F=1/2, mF=-1/2>^2 C6 = 34.0 +/- 3.0 GHz um^6 (theta=90)
    let lv_5428 = yb171.find_level(0, 0.5, Some(54.284), 54).unwrap();
    let p_yb_90 =
        yb171.compute_pair_interaction(&lv_5428, -0.5, 90.0, 4.88, 3.5, 10.0, 4, 2.0, 4).unwrap();
    let p_yb_0 =
        yb171.compute_pair_interaction(&lv_5428, -0.5, 0.0, 4.88, 3.5, 10.0, 4, 2.0, 4).unwrap();
    assert!(
        (p_yb_90.c6_ghz_um6 - 34.0).abs() <= 4.5,
        "171Yb 54.28 C6(90deg)={:.2} vs 34.0 +/- 3.0",
        p_yb_90.c6_ghz_um6
    );
    // Anisotropy: theta=90 deg is significantly larger than theta=0 deg (Peper 2025 Sec. IV)
    assert!(
        p_yb_90.c6_ghz_um6 / p_yb_0.c6_ghz_um6 > 1.20,
        "171Yb 54.28 anisotropy ratio={:.3}",
        p_yb_90.c6_ghz_um6 / p_yb_0.c6_ghz_um6
    );

    // 7. Peper 2025 Fig. 7: 171Yb |nu=54.56, L=0, F=3/2>^2 zero-field Forster defect = 3.0 +/- 2.0 MHz
    let lv_5456 = yb171.find_level(0, 1.5, Some(54.561), 54).unwrap();
    let scan_32 = yb171.scan_forster_resonances(&lv_5456, 1.5, 90.0, 50.0, 2, 5).unwrap();
    let top_d = scan_32.candidates[0].defect_zero_field_mhz.abs();
    assert!(
        (top_d - 3.0).abs() <= 3.0,
        "171Yb 54.56 F=3/2 Forster |Delta|={top_d:.2} MHz vs 3 +/- 2"
    );

    // 8. Negative control: setting A_core = 0 reduces 171Yb F=1/2 to pure unmixed singlet/triplet (< 1e-10)
    let yb171_zero = HyperfineMqdtAtom::with_core_hfs(load_atom("171Yb").unwrap(), 0.0).unwrap();
    let zero_lvs = yb171_zero.series_nu(0, 0.5, 50.0, 52.0).unwrap();
    assert!(zero_lvs.len() >= 4);
    for lv in &zero_lvs {
        // With A_core = 0, thresholds I_Fc0 == I_Fc1 so singlet and triplet decouple cleanly:
        // either pure singlet (singlet > 0.99, triplet < 1e-10) or pure triplet (triplet > 0.99, singlet < 1e-10)
        assert!(
            lv.singlet_fraction < 1.0e-10 || lv.triplet_fraction < 1.0e-10,
            "A_core=0 should decouple singlet/triplet: s={:.2e}, t={:.2e}",
            lv.singlet_fraction,
            lv.triplet_fraction
        );
    }

    // 9. 87Sr (I = 9/2) 5sns hyperfine mixing + low-n perturbative Lande interval rule (11/9) + A_core = 0
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();
    let lv15_11 = sr87.series_nu(0, 5.5, 11.4, 11.9).unwrap();
    let lv15_7 = sr87.series_nu(0, 3.5, 11.4, 11.9).unwrap();
    let lv15_9 = sr87.series_nu(0, 4.5, 11.4, 11.9).unwrap();
    let e11 = lv15_11[0].energy_cm;
    let e7 = lv15_7[0].energy_cm;
    let e9 = lv15_9.iter().find(|lv| lv.triplet_fraction > 0.8).unwrap().energy_cm;
    let lande_ratio = (e9 - e11) / (e7 - e9);
    assert!(
        (lande_ratio - 11.0 / 9.0).abs() < 0.03,
        "87Sr n=15 Lande ratio={lande_ratio:.4} vs 11/9={:.4}",
        11.0 / 9.0
    );

    // At n = 50 (Ding 2018), strong singlet-triplet mixing lowers E(9/2)-E(11/2) from 2.75 GHz to ~1.89 GHz
    let lv50_11 = sr87.series_nu(0, 5.5, 46.2, 47.0).unwrap();
    let lv50_9 = sr87.series_nu(0, 4.5, 46.2, 47.0).unwrap();
    let e50_11 = lv50_11[0].energy_cm;
    let e50_9 = lv50_9.iter().find(|lv| lv.triplet_fraction > 0.5).unwrap().energy_cm;
    let split50_ghz = (e50_9 - e50_11) * CM_TO_GHZ;
    assert!(
        (split50_ghz - 1.891).abs() < 0.05,
        "87Sr 5s50s F=9/2 - F=11/2 split={split50_ghz:.4} GHz vs ~1.89 GHz"
    );

    // Negative control: 87Sr A_core = 0 decouples singlet and triplet identically to < 1e-10
    let sr87_zero = HyperfineMqdtAtom::with_core_hfs(load_atom("87Sr").unwrap(), 0.0).unwrap();
    for lv in sr87_zero.series_nu(0, 4.5, 46.0, 48.0).unwrap() {
        assert!(
            lv.singlet_fraction < 1.0e-10 || lv.triplet_fraction < 1.0e-10,
            "87Sr A_core=0 should decouple singlet/triplet: s={:.2e}, t={:.2e}",
            lv.singlet_fraction,
            lv.triplet_fraction
        );
    }
}

#[test]
fn target_m3_issue_1_expanded_catalog_and_trapped_ions_gate() {
    use fugu::constants::reduced_rydberg_cm;
    use fugu::fedvr::FeDvr;
    use fugu::seaton::SeatonInterpolator;
    use fugu::{list_atoms, AtomData, DivalentAtom};

    // 1. Expanded built-in catalog includes all 27 neutral alkalis, divalent atoms, and Z_net=2 ions
    let all = list_atoms().unwrap();
    assert!(all.len() >= 27, "expected >= 27 built-in isotopes, got {}", all.len());
    for sp in [
        "1H", "40K", "84Sr", "86Sr", "172Yb", "24Mg", "40Ca", "138Ba", "9Be+", "24Mg+", "40Ca+",
        "88Sr+", "138Ba+", "171Yb+",
    ] {
        assert!(all.iter().any(|a| a.species == sp), "missing built-in species {sp}");
    }
    // Check new divalent species 24Mg, 40Ca, 138Ba instantiate and solve cleanly with zero hardcoded clock dipoles
    for sp in ["24Mg", "40Ca", "138Ba"] {
        let d = DivalentAtom::new(load_atom(sp).unwrap()).unwrap();
        let lv = d.level(20, 0, 0, 0.0).unwrap();
        assert!(lv.binding_energy_cm > 200.0 && lv.binding_energy_cm < 600.0);
        assert!(
            d.clock_magic_wavelength_nm().is_err(),
            "{sp} must not carry hardcoded magic tables"
        );
    }

    // 2. Exact hydrogen 1H: static alpha_0 = 4.50000000 a0^3 (< 1e-8) & E(150S) (< 1e-9)
    let h_data = load_atom("1H").unwrap();
    let h = AlkaliAtom::new_with_cache(h_data.clone(), None).unwrap();
    let pol_h = h.polarizability(1, 0, 0.5, None, 0.0);
    assert!(
        (pol_h.alpha_scalar_au - 4.5).abs() < 1.0e-8,
        "1H 1S1/2 static alpha_0={:.12} vs exact 4.5",
        pol_h.alpha_scalar_au
    );
    let lv150 = h.level(150, 0, 0.5);
    let eb150_exact = h_data.r_mu_cm.value / (150.0 * 150.0);
    assert!(
        rel_err(lv150.binding_energy_cm, eb150_exact) < 1.0e-9,
        "1H 150S E_b={:.10} vs exact {eb150_exact:.10}",
        lv150.binding_energy_cm
    );
    // Negative control: perturbing proton mass shifts reduced mass R_mu and 1S-2P wavelength linearly
    let mut h_heavy = h_data.clone();
    h_heavy.mass_amu.value = 2.014101778; // deuterium mass
    h_heavy.r_mu_cm.value = reduced_rydberg_cm(h_heavy.mass_amu.value, 1);
    let d_atom = AlkaliAtom::new_with_cache(h_heavy, None).unwrap();
    let w_h = 1.0e7 / (h.binding_energy_cm(1, 0, 0.5) - h.binding_energy_cm(2, 1, 1.5));
    let w_d = 1.0e7 / (d_atom.binding_energy_cm(1, 0, 0.5) - d_atom.binding_energy_cm(2, 1, 1.5));
    assert!(
        ((w_h - w_d) - 0.03307).abs() < 0.001,
        "H-D Lyman-alpha isotope shift={:.5} nm vs 0.03307 nm",
        w_h - w_d
    );

    // 3. Z_net = 2 Seaton R-matrix negative control: exact He+ E(100S) = -2 / 100^2 Ha (< 1e-9)
    let r0 = 20.0;
    let edges = FeDvr::graded_edges(r0, 12, 12, 0.002, 5.0, 1.3);
    let grid = FeDvr::new(edges, 8, false);
    let ng = grid.n();
    let mut h_he = grid.t_kin.clone();
    for i in 0..ng {
        h_he[(i, i)] += -2.0 / grid.r[i];
    }
    let (eig_vals, eig_vecs) = FeDvr::checked_symmetric_eigen(&h_he);
    let w_end = grid.w[ng - 1].sqrt();
    let surf: Vec<f64> = (0..ng).map(|k| eig_vecs[(ng - 1, k)] / w_end).collect();
    let seaton_z2 = SeatonInterpolator::new_znet(r0, 1, 2.0);
    let e100_he = seaton_z2.verify_exact_hydrogenic_ion(100, 0, 2.0, |e| {
        let mut rm = 0.0;
        for (k, &sk) in surf.iter().enumerate() {
            rm += 0.5 * sk * sk / (eig_vals[k] - e);
        }
        rm
    });
    let e100_exact = -2.0 / (100.0 * 100.0);
    assert!(
        rel_err(e100_he, e100_exact) < 1.0e-9,
        "He+ (Z_net=2) Seaton E(100S)={e100_he:.14} vs exact {e100_exact:.14}"
    );

    // 4. 40Ca+ (Z_net = 2): vacuum D1 = 396.959 nm (air 396.847), D2 = 393.478 nm (air 393.366) & alpha_0 within 2% of 76.1
    let ca_p = AlkaliAtom::new(load_atom("40Ca+").unwrap()).unwrap();
    let d1_ca_vac = 1.0e7 / (ca_p.binding_energy_cm(4, 0, 0.5) - ca_p.binding_energy_cm(4, 1, 0.5));
    let d2_ca_vac = 1.0e7 / (ca_p.binding_energy_cm(4, 0, 0.5) - ca_p.binding_energy_cm(4, 1, 1.5));
    assert!((d1_ca_vac - 396.9591).abs() < 0.02, "40Ca+ D1 vac={d1_ca_vac:.4} nm");
    assert!((d2_ca_vac - 393.4777).abs() < 0.02, "40Ca+ D2 vac={d2_ca_vac:.4} nm");
    let pol_ca = ca_p.polarizability(4, 0, 0.5, None, 0.0);
    assert!(
        rel_err(pol_ca.alpha_scalar_au, 76.1) < 0.02,
        "40Ca+ 4S1/2 alpha_0={:.3} vs 76.1 +/- 0.5 a0^3 (Safronova 2011)",
        pol_ca.alpha_scalar_au
    );

    // 5. 88Sr+ (Z_net = 2): vacuum D1 = 421.671 nm (air 421.552), D2 = 407.886 nm (air 407.771), alpha_0 within 2% of 91.3, Sr2+ RPA ~ 5.8
    let sr_p = AlkaliAtom::new(load_atom("88Sr+").unwrap()).unwrap();
    let d1_sr_vac = 1.0e7 / (sr_p.binding_energy_cm(5, 0, 0.5) - sr_p.binding_energy_cm(5, 1, 0.5));
    let d2_sr_vac = 1.0e7 / (sr_p.binding_energy_cm(5, 0, 0.5) - sr_p.binding_energy_cm(5, 1, 1.5));
    assert!((d1_sr_vac - 421.6707).abs() < 0.02, "88Sr+ D1 vac={d1_sr_vac:.4} nm");
    assert!((d2_sr_vac - 407.8861).abs() < 0.02, "88Sr+ D2 vac={d2_sr_vac:.4} nm");
    assert!(
        (sr_p.core.alpha_d_rpa_0 - 5.81).abs() < 0.35,
        "Sr2+ ab initio RPA alpha_d={:.3} vs ~5.81 a0^3",
        sr_p.core.alpha_d_rpa_0
    );
    let pol_sr = sr_p.polarizability(5, 0, 0.5, None, 0.0);
    assert!(
        rel_err(pol_sr.alpha_scalar_au, 91.3) < 0.02,
        "88Sr+ 5S1/2 alpha_0={:.3} vs 91.3 +/- 0.9 a0^3 (Safronova 2010)",
        pol_sr.alpha_scalar_au
    );

    // 6. Arbitrary-Z --ab-initio-z fallback: zero catalog lookup matches built-in 87Rb 15G9/2 to < 1e-6
    let rb87 = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
    let z37_data = AtomData::ab_initio(37, 86.909180531, 0).unwrap();
    let z37 = AlkaliAtom::new(z37_data).unwrap();
    let lv_rb_15g = rb87.level(15, 4, 4.5);
    let lv_z37_15g = z37.level(15, 4, 4.5);
    assert!(
        rel_err(lv_z37_15g.binding_energy_cm, lv_rb_15g.binding_energy_cm) < 1.0e-6,
        "--ab-initio-z 37 15G9/2={:.7} vs built-in 87Rb {:.7}",
        lv_z37_15g.binding_energy_cm,
        lv_rb_15g.binding_energy_cm
    );
    // Penetrating 5S1/2 in --ab-initio-z uses pure ab initio ZORA DF + Brueckner Sigma_1 (~1.0% unc)
    let lv_z37_5s = z37.level(5, 0, 0.5);
    assert_eq!(lv_z37_5s.method, "ab_initio_zora_dfcp");
    assert!(
        rel_err(lv_z37_5s.binding_energy_cm, 33690.805) < 0.012,
        "--ab-initio-z 37 5S1/2={:.2} vs 33690.81 cm^-1",
        lv_z37_5s.binding_energy_cm
    );
    let u_z37_5s = fugu::uncertainty::alkali_level_unc(&z37.data, &lv_z37_5s);
    assert!((u_z37_5s.rel_unc - 0.010).abs() < 0.002);
    // Negative control: changing Z or mass changes core RPA alpha_d and energy smoothly
    let z19 = AlkaliAtom::new(AtomData::ab_initio(19, 38.9637, 0).unwrap()).unwrap();
    assert!((z19.core.alpha_d_rpa_0 - 5.46).abs() < 0.15);
    assert!((z19.core.alpha_d_rpa_0 - z37.core.alpha_d_rpa_0).abs() > 3.0);
}

#[test]
fn target_m4_two_electron_research_frontier_gate() {
    use fugu::{
        build_builtin_mqdt_fit_input, fit_mqdt_pole_safe, solve_divalent_ci_rpa,
        solve_divalent_ci_rpa_cached,
    };

    // === Issue #8: Pole-safe, cross-validated Lu-Fano MQDT fitter ===
    let sr_data = load_atom("88Sr").unwrap();
    let sr = DivalentAtom::new(sr_data.clone()).unwrap();
    let sr_in = build_builtin_mqdt_fit_input(&sr_data, "1D2,3D2").unwrap();
    let sr_fit = fit_mqdt_pole_safe(&sr_in);
    assert_eq!(sr_fit.status, "ok");
    assert_eq!(sr_fit.stray_poles_detected, 0, "88Sr stray poles={}", sr_fit.stray_poles_detected);
    assert_eq!(sr_fit.branch_swaps_detected, 0, "88Sr swaps={}", sr_fit.branch_swaps_detected);
    let mut sr_errs: Vec<f64> = sr_in
        .query_levels
        .iter()
        .map(|q| {
            let ep = sr_fit.query_energies_cm[&q.id];
            let lv = sr.level(q.n, 2, q.s, 2.0).unwrap();
            (ep - lv.energy_cm).abs() / (sr_data.ip_cm.value - lv.energy_cm)
        })
        .collect();
    sr_errs.sort_by(|a, b| a.total_cmp(b));
    let sr_p95 = sr_errs[(0.95 * (sr_errs.len() - 1) as f64).round() as usize];
    assert!(sr_p95 < 1.5e-3, "88Sr pole-safe fit p95_rel={sr_p95:.3e}");

    let yb_data = load_atom("174Yb").unwrap();
    let yb = DivalentAtom::new(yb_data.clone()).unwrap();
    let yb_in = build_builtin_mqdt_fit_input(&yb_data, "1D2,3D2").unwrap();
    let yb_fit = fit_mqdt_pole_safe(&yb_in);
    assert_eq!(yb_fit.status, "ok");
    assert_eq!(yb_fit.stray_poles_detected, 0);
    assert_eq!(yb_fit.branch_swaps_detected, 0);
    let mut yb_errs: Vec<f64> = yb_in
        .query_levels
        .iter()
        .map(|q| {
            let ep = yb_fit.query_energies_cm[&q.id];
            let lv = yb.level(q.n, 2, q.s, 2.0).unwrap();
            (ep - lv.energy_cm).abs() / (yb_data.ip_cm.value - lv.energy_cm)
        })
        .collect();
    yb_errs.sort_by(|a, b| a.total_cmp(b));
    let yb_p95 = yb_errs[(0.95 * (yb_errs.len() - 1) as f64).round() as usize];
    assert!(yb_p95 < 2.0e-5, "174Yb pole-safe fit p95_rel={yb_p95:.3e}");

    // Negative control: rank-deficient input refused with finite SVD diagnostics
    let mut bad_in = sr_in;
    bad_in.train_levels.truncate(4);
    let bad_fit = fit_mqdt_pole_safe(&bad_in);
    assert_eq!(bad_fit.status, "refused_ill_conditioned");
    assert!(bad_fit.condition_number.is_finite());
    assert!(bad_fit.effective_rank.is_finite());

    // === Issue #7: Generic first-principles two-electron CI+MBPT(GW)+TDHF-RPA ===
    let cache = fugu::core_df::default_cache_dir();
    // 1. Exact He negative control (E_1S0 < 1.5e-4, alpha_0 < 1e-3)
    let he = solve_divalent_ci_rpa_cached(2.0, false, None, cache.as_deref()).unwrap();
    assert!(rel_err(he.ground_energy_ha, -2.903724377) < 1.5e-4);
    assert!(rel_err(he.alpha0_1s0_au, 1.383192) < 1.0e-3);

    // 2. 9Be (Z=4) out-of-sample static polarizability (< 1.5%)
    let be = solve_divalent_ci_rpa_cached(4.0, false, None, cache.as_deref()).unwrap();
    assert!(rel_err(be.alpha0_1s0_au, 37.74) < 0.015, "9Be alpha0={:.3}", be.alpha0_1s0_au);

    // 3. 24Mg (Z=12) zero-shot (< 0.5%) and calibrated (< 0.3 nm) + Z = 12.05 shift negative control
    let mg_data = load_atom("24Mg").unwrap();
    let mg = solve_divalent_ci_rpa_cached(
        12.0,
        true,
        mg_data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
        cache.as_deref(),
    )
    .unwrap();
    let mg_zs = mg.magic_wavelength_zero_shot_nm.unwrap();
    let mg_cal = mg.magic_wavelength_calibrated_nm.unwrap();
    assert!(rel_err(mg_zs, 468.46) < 0.005, "24Mg zs={mg_zs:.3} nm");
    assert!((mg_cal - 468.46).abs() < 0.30, "24Mg cal={mg_cal:.3} nm");
    assert!(rel_err(mg.alpha0_1s0_au, 71.22) < 0.015, "24Mg alpha0={:.3}", mg.alpha0_1s0_au);

    let mg_shift = solve_divalent_ci_rpa(12.05, true, None);
    let d_mag = mg_shift.magic_wavelength_zero_shot_nm.unwrap() - mg_zs;
    let d_1p1 = mg_shift.e_1p1_cm - mg.e_1p1_cm;
    assert!(
        (-45.0..=-1.5).contains(&d_mag) && d_1p1 > 500.0,
        "Z=12.05 shift control: d_magic={d_mag:.2} nm, d_1P1={d_1p1:.1} cm^-1"
    );

    // 4. 40Ca (Z=20) out-of-sample zero-shot (< 1.5%) and static alpha_0 (< 2%)
    let ca_data = load_atom("40Ca").unwrap();
    let ca = solve_divalent_ci_rpa_cached(
        20.0,
        true,
        ca_data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
        cache.as_deref(),
    )
    .unwrap();
    let ca_zs = ca.magic_wavelength_zero_shot_nm.unwrap();
    assert!(rel_err(ca_zs, 735.5) < 0.015, "40Ca zs={ca_zs:.3} nm");
    assert!(rel_err(ca.alpha0_1s0_au, 157.1) < 0.02, "40Ca alpha0={:.3}", ca.alpha0_1s0_au);

    // 5. 88Sr (Z=38) zero-shot (< 0.5%) and calibrated (< 2.0 nm)
    let sr_ci = solve_divalent_ci_rpa_cached(
        38.0,
        true,
        sr_data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
        cache.as_deref(),
    )
    .unwrap();
    let sr_zs = sr_ci.magic_wavelength_zero_shot_nm.unwrap();
    let sr_cal = sr_ci.magic_wavelength_calibrated_nm.unwrap();
    assert!(rel_err(sr_zs, 813.428) < 0.005, "88Sr zs={sr_zs:.3} nm");
    assert!((sr_cal - 813.428).abs() < 2.0, "88Sr cal={sr_cal:.3} nm");
    assert!(rel_err(sr_ci.alpha0_1s0_au, 197.2) < 0.02, "88Sr alpha0={:.3}", sr_ci.alpha0_1s0_au);
}
