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

use fugu::numerov::radial_e2_rydberg;
use fugu::{
    compute_pair_interaction, compute_pair_interaction_ext, compute_single_photon_drive,
    compute_zeeman_map, exact_hydrogen_e2_fedvr, load_atom, scan_forster_resonances, AlkaliAtom,
    PairConfig, TweezerBeam,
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

    // 3. Heteronuclear 87Rb + 133Cs interspecies C6 (Beterov & Saffman 2015 / ARC)
    for (n_rb, n_cs, ref_c6) in [(70, 70, 1127.3), (68, 71, -1788.4), (81, 84, 6075.9)] {
        let pr = compute_pair_interaction_ext(&PairConfig {
            atom1: &rb,
            state1: (n_rb, 0, 0.5, 0.5),
            atom2: &cs,
            state2: (n_cs, 0, 0.5, 0.5),
            theta_deg: 0.0,
            e_field_v_cm: 0.0,
            b_field_gauss: 0.0,
            multipole_order: 3,
            r_min_um: 6.0,
            r_max_um: 12.0,
            steps: 3,
            omega_mhz: 2.0,
            dn_cut: 5,
        });
        assert!(
            rel_err(pr.c6_ghz_um6, ref_c6) < 0.03,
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
    assert!(p53_m5.c8_ghz_um8 < -2.0 && p53_m5.c8_ghz_um8 > -5.0);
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
#[ignore = "Milestone M2 #5 and #6: divalent parity and nuclear-spin FJ hyperfine frame transformations"]
fn target_m2_divalent_parity_and_fj_hyperfine_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - 88Sr 61 3S1 lifetime and channel-weighted 1S0/D2 pair curves within 5% of PairInteraction v2
    // - 171Yb |nu=54.28, L=0, F=1/2>^2 C6 = 34.0 +/- 3.0 GHz um^6 (Peper 2025 Fig. 6, chi2_red <= 1.5)
    // - 171Yb |nu=54.56, L=0, F=3/2>^2 zero-field Forster defect = 3.0 +/- 2.0 MHz (Peper 2025 Fig. 7)
    // - 87Sr 5sns hyperfine-mixed energies median error <= 5 MHz (Ding 2018)
    unimplemented!("Un-ignore when implementing M2 #5 and #6")
}

#[test]
#[ignore = "Milestone M3 #1: expanded isotope catalog, Z_net=2 trapped ions, and --ab-initio-z"]
fn target_m3_issue_1_expanded_catalog_and_trapped_ions_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - 1H static polarizability = 4.500000 a0^3 to < 1e-8
    // - 40Ca+ D1/D2 within 0.02 nm and alpha_0 within 2% of 76.1 +/- 0.5 a0^3 (Safronova 2011)
    // - 88Sr+ D1/D2 within 0.02 nm and alpha_0 within 2% of 91.3 +/- 0.9 a0^3 (Safronova 2010)
    unimplemented!("Un-ignore when implementing M3 #1")
}

#[test]
#[ignore = "Milestone M4 #7 and #8: Lab-to-Foundry promoted pole-safe MQDT fitter and two-electron CI+RPA"]
fn target_m4_two_electron_research_frontier_gate() {
    // Acceptance targets (benchmarks/roadmap.json):
    // - 0 stray poles, 0 branch swaps on sparse structural splits of 88Sr and 174Yb
    // - Zero-shot two-electron CI+RPA clock magic wavelengths within 0.5% for 24Mg, 40Ca, 88Sr, 174Yb
    unimplemented!("Un-ignore after Promotion Gate from rydberg-autoresearch")
}
