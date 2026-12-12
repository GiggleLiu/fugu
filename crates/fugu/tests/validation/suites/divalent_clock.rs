use super::rel_err;
use fugu::{
    load_atom, solve_divalent_clock_4c, DcbConfig, DiracFockAtom, DivalentAtom,
    DivalentClock4cConfig, SigmaInfConfig, SigmaInfEngine,
};
use std::collections::BTreeMap;

#[test]
fn test_mg24_4c_clock_polarizability_and_magic_wavelength() {
    let mut dcfg = DcbConfig::standard(12, Some(24), 2);
    dcfg.r_max = 26.0;
    dcfg.n_spans = 32;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 5;
    let df = DiracFockAtom::solve(dcfg);
    let scfg = SigmaInfConfig {
        l_max: 5,
        n_virt_per_kappa: 24,
        n_omega: 12,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: 14,
        extrapolate_l_max: true,
        ..SigmaInfConfig::default()
    };
    let eng = SigmaInfEngine::build(&df, scfg);
    let cfg = DivalentClock4cConfig::default();
    let res = solve_divalent_clock_4c(&df, &eng, &cfg);

    eprintln!(
        "[24Mg 4c clock] IP={:.1} 3P0={:.1} 1P1={:.1} d(1P1)={:.4} a0(1S0)={:.2} a0(3P0)={:.2} dA={:.2} lam_zs={:?}",
        res.ip_cm,
        res.e_3p0_cm,
        res.e_1p1_cm,
        res.d_1s0_1p1_au,
        res.alpha0_1s0_au,
        res.alpha0_3p0_au,
        res.delta_alpha0_au,
        res.magic_wavelength_zero_shot_nm,
    );

    // NIST / literature: IP=61671 cm^-1, 1P1=35051 cm^-1, a0(1S0)=71.2 a0^3, a0(3P0)=101.2 a0^3,
    // lambda_magic ~ 468.46 nm
    assert!((res.ip_cm - 61671.0).abs() < 600.0, "Mg IP: {}", res.ip_cm);
    assert!((res.alpha0_1s0_au - 71.2).abs() < 4.0, "Mg alpha0(1S0): {}", res.alpha0_1s0_au);
    assert!((res.alpha0_3p0_au - 101.2).abs() < 6.0, "Mg alpha0(3P0): {}", res.alpha0_3p0_au);
    let lam = res.magic_wavelength_zero_shot_nm.expect("Mg magic wavelength");
    assert!((lam - 468.46).abs() < 8.0, "Mg magic wavelength: {lam}");
}

#[test]
#[ignore]
fn test_4c_clock_and_open_core_catalog() {
    struct Spec {
        name: &'static str,
        z: u32,
        a: u32,
        open_shells: Vec<(usize, usize)>,
        exp_1p1_cm: f64,
        exp_d_1p1: f64,
        exp_a0_1s0: f64,
        exp_da0: f64,
        exp_magic_nm: f64,
        /// Optional NIST `[3P0, 3P1, 1P1, 3S1, 3D1]` cm^-1 for calibrated magic wavelength
        cal_levels: Option<[f64; 5]>,
    }

    let specs = vec![
        Spec {
            name: "88Sr",
            z: 38,
            a: 88,
            open_shells: vec![],
            exp_1p1_cm: 21698.45,
            exp_d_1p1: 5.248,
            exp_a0_1s0: 197.14,
            exp_da0: 247.379,
            exp_magic_nm: 813.428,
            cal_levels: Some([14317.51, 14504.33, 21698.45, 29038.77, 18159.04]),
        },
        Spec {
            name: "174Yb",
            z: 70,
            a: 174,
            open_shells: vec![(4, 3)],
            exp_1p1_cm: 25068.22,
            exp_d_1p1: 4.148,
            exp_a0_1s0: 141.0,
            exp_da0: 145.726,
            exp_magic_nm: 759.354,
            cal_levels: Some([17288.44, 17992.01, 25068.22, 32694.69, 24489.10]),
        },
        Spec {
            name: "64Zn",
            z: 30,
            a: 64,
            open_shells: vec![(3, 2)],
            exp_1p1_cm: 46745.40,
            exp_d_1p1: 3.35,
            exp_a0_1s0: 38.67,
            exp_da0: 27.95,
            exp_magic_nm: 416.2,
            cal_levels: Some([32311.35, 32501.42, 46745.40, 53672.28, 62768.75]),
        },
        Spec {
            name: "114Cd",
            z: 48,
            a: 114,
            open_shells: vec![(4, 2)],
            exp_1p1_cm: 43692.38,
            exp_d_1p1: 3.44,
            exp_a0_1s0: 46.53,
            exp_da0: 29.67,
            exp_magic_nm: 419.88,
            cal_levels: Some([30113.99, 30656.09, 43692.38, 51483.98, 59485.77]),
        },
        Spec {
            name: "200Hg",
            z: 80,
            a: 200,
            open_shells: vec![(5, 2)],
            exp_1p1_cm: 54068.78,
            exp_d_1p1: 2.80,
            exp_a0_1s0: 33.91,
            exp_da0: 20.75,
            exp_magic_nm: 362.57,
            cal_levels: Some([37644.98, 39412.24, 54068.78, 62350.32, 71333.18]),
        },
    ];

    for sp in &specs {
        let t_df = std::time::Instant::now();
        let mut dcfg = DcbConfig::standard(sp.z, Some(sp.a), 2);
        dcfg.r_max = 26.0;
        dcfg.n_spans = 36;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 6;
        let df = DiracFockAtom::solve(dcfg);
        let scfg = SigmaInfConfig {
            l_max: 6,
            n_virt_per_kappa: 30,
            n_omega: 14,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 16,
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        };
        let eng = SigmaInfEngine::build(&df, scfg);
        let dt_build = t_df.elapsed().as_secs_f64();

        // Print core-hole DF vs Sigma^(inf) energies if open_shells is non-empty
        if !sp.open_shells.is_empty() {
            for &cid in &eng.cs.core_indices {
                let oc = &eng.cs.orbs[cid];
                if sp.open_shells.contains(&(oc.n, oc.l)) {
                    let e_corr = eng.solve_core_hole_energy(cid);
                    eprintln!(
                        "  [{} core-hole n={} l={} j={:.1}] e_DF={:.5} Ha -> e_corr={:.5} Ha (shift={:+.5} Ha)",
                        sp.name, oc.n, oc.l, oc.j, oc.energy_au, e_corr, e_corr - oc.energy_au
                    );
                }
            }
        }

        let cal_map = sp.cal_levels.map(|[e3p0, _e3p1, e1p1, e3s1, e3d1]| {
            let mut m = BTreeMap::new();
            m.insert("n_3P0".to_string(), e3p0);
            m.insert("n_1P1".to_string(), e1p1);
            m.insert("n_3S1".to_string(), e3s1);
            m.insert("n_3D1".to_string(), e3d1);
            m
        });

        // 1. Frozen core
        let t_frz = std::time::Instant::now();
        let cfg_frz = DivalentClock4cConfig {
            open_core_shells: vec![],
            low_n_levels_cm: cal_map.clone(),
            ..DivalentClock4cConfig::default()
        };
        let r_frz = solve_divalent_clock_4c(&df, &eng, &cfg_frz);
        let dt_frz = t_frz.elapsed().as_secs_f64();

        eprintln!(
            "\n=== {} (Z={}, build={:.1}s) === Expt: 1P1={:.1} d={:.3} a0={:.2} dA={:.2} lam={:.2} nm",
            sp.name, sp.z, dt_build, sp.exp_1p1_cm, sp.exp_d_1p1, sp.exp_a0_1s0, sp.exp_da0, sp.exp_magic_nm
        );
        eprintln!(
            "  [Frozen  {dt_frz:5.1}s] 1P1={:7.1} d={:.4} a0(1S0)={:6.2} a0(3P0)={:6.2} dA={:6.2} a_core={:5.2} lam_zs={:?} lam_cal={:?}",
            r_frz.e_1p1_cm,
            r_frz.d_1s0_1p1_au,
            r_frz.alpha0_1s0_au,
            r_frz.alpha0_3p0_au,
            r_frz.delta_alpha0_au,
            r_frz.alpha_core_0_au,
            r_frz.magic_wavelength_zero_shot_nm.map(|x| (x * 100.0).round() / 100.0),
            r_frz.magic_wavelength_cal_nm.map(|x| (x * 100.0).round() / 100.0),
        );

        // 2. Open core `2v + 3p1h / 4p1h` MR-RPA (if applicable)
        if !sp.open_shells.is_empty() {
            let t_op = std::time::Instant::now();
            let cfg_op = DivalentClock4cConfig {
                open_core_shells: sp.open_shells.clone(),
                low_n_levels_cm: cal_map.clone(),
                ..DivalentClock4cConfig::default()
            };
            let r_op = solve_divalent_clock_4c(&df, &eng, &cfg_op);
            let dt_op = t_op.elapsed().as_secs_f64();
            eprintln!(
                "  [OpenMR  {dt_op:5.1}s] 3P0={:7.1} FS={:+6.1} 1P1={:7.1} d={:.4} w_intr={:.3} E_intr={:?} a0(1S0)={:6.2} a0(3P0)={:6.2} dA={:6.2} lam_zs={:?} lam_cal={:?} (n_3p={}, n_4p={})",
                r_op.e_3p0_cm,
                r_op.e_3p1_cm - r_op.e_3p0_cm,
                r_op.e_1p1_cm,
                r_op.d_1s0_1p1_au,
                r_op.intruder_weight_in_1p1,
                r_op.dominant_intruder_cm.map(|x| x.round()),
                r_op.alpha0_1s0_au,
                r_op.alpha0_3p0_au,
                r_op.delta_alpha0_au,
                r_op.magic_wavelength_zero_shot_nm.map(|x| (x * 100.0).round() / 100.0),
                r_op.magic_wavelength_cal_nm.map(|x| (x * 100.0).round() / 100.0),
                r_op.n_csf_3p1h_1o,
                r_op.n_csf_4p1h_1e,
            );
        }
    }
}

#[test]
fn test_divalent_mqdt_fit_and_clock_observables() {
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

    // 5. 88Sr (Z=38) static ground-state polarizability.
    let sr_ci = solve_divalent_ci_rpa_cached(
        38.0,
        true,
        sr_data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
        cache.as_deref(),
    )
    .unwrap();
    assert!(rel_err(sr_ci.alpha0_1s0_au, 197.2) < 0.02, "88Sr alpha0={:.3}", sr_ci.alpha0_1s0_au);
}
