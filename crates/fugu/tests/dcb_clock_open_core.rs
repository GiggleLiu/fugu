//! Four-component relativistic divalent clock polarizability & open-core `2v + 3p1h` CI tests.
//!
//! Covers:
//! - Fast CI contract test (`24Mg` frozen-core 4c clock polarizabilities & magic wavelength).
//! - Live `#[ignore]` full-catalog physics benchmark (`88Sr`, `174Yb` frozen vs open-`4f^14`,
//!   `64Zn`, `114Cd`, `200Hg` frozen vs open-`d^10`), comparing directly against experimental
//!   `d(1S0-1P1)`, `alpha_0(1S0)`, `Delta alpha_0`, intruder energies, and `lambda_magic`.

use std::collections::BTreeMap;

use fugu::{
    solve_divalent_clock_4c, DcbConfig, DiracFockAtom, DivalentCiConfig, DivalentClock4cConfig,
    SigmaInfConfig, SigmaInfEngine,
};

#[test]
fn mg24_4c_clock_polarizability_and_magic_wavelength() {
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
fn benchmark_4c_clock_and_open_core_catalog() {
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
            exp_a0_1s0: 139.3,
            exp_da0: 144.8,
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
            exp_da0: 28.5,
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
            exp_a0_1s0: 46.0,
            exp_da0: 30.0,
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
            exp_da0: 20.7,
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
            ci_cfg: DivalentCiConfig::default(),
            open_core_shells: vec![],
            include_brueckner_z_norm: true,
            compute_magic: true,
            low_n_levels_cm: cal_map.clone(),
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

        // 2. Open core `2v + 3p1h` (if applicable)
        if !sp.open_shells.is_empty() {
            let t_op = std::time::Instant::now();
            let cfg_op = DivalentClock4cConfig {
                ci_cfg: DivalentCiConfig::default(),
                open_core_shells: sp.open_shells.clone(),
                include_brueckner_z_norm: true,
                compute_magic: true,
                low_n_levels_cm: cal_map.clone(),
            };
            let r_op = solve_divalent_clock_4c(&df, &eng, &cfg_op);
            let dt_op = t_op.elapsed().as_secs_f64();
            eprintln!(
                "  [Open3p1h{dt_op:5.1}s] 1P1={:7.1} d={:.4} w_intr={:.3} E_intr={:?} a0(1S0)={:6.2} a0(3P0)={:6.2} dA={:6.2} a_core={:5.2} lam_zs={:?} lam_cal={:?} (n_3p={})",
                r_op.e_1p1_cm,
                r_op.d_1s0_1p1_au,
                r_op.intruder_weight_in_1p1,
                r_op.dominant_intruder_cm.map(|x| x.round()),
                r_op.alpha0_1s0_au,
                r_op.alpha0_3p0_au,
                r_op.delta_alpha0_au,
                r_op.alpha_core_0_au,
                r_op.magic_wavelength_zero_shot_nm.map(|x| (x * 100.0).round() / 100.0),
                r_op.magic_wavelength_cal_nm.map(|x| (x * 100.0).round() / 100.0),
                r_op.n_csf_3p1h_1o,
            );
        }
    }
}
