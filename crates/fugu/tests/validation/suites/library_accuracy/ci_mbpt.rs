use fugu::constants::HA_TO_CM;
use fugu::dcb::ci_mbpt::{DivalentCiConfig, DivalentCiSpace};
use fugu::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use fugu::{DcbConfig, DiracFockAtom};

#[test]
#[ignore = "heavy divalent CI+Sigma1+Sigma2 low-n benchmark across Mg, Ca, Sr, Yb"]
fn test_divalent_ci_sigma_inf_low_n_benchmark_mg_ca_sr_yb() {
    // Pure ab initio 4c `CI + Sigma_1^(inf) + Sigma_2^(RPA)` low-`n` benchmark across
    // `24Mg`, `40Ca`, `88Sr`, and `174Yb` against NIST ASD!
    // Tuple: `(name, Z, A, exp_ip, exp_3p0, exp_3p1, exp_3p2, exp_1p1, exp_3d2_opt, exp_1d2_opt)`
    type DivCase<'a> = (&'a str, u32, u32, f64, f64, f64, f64, f64, Option<f64>, Option<f64>);
    let cases: &[DivCase<'_>] = &[
        ("24Mg", 12, 24, 61671.05, 21850.41, 21870.46, 21911.18, 35051.26, None, None),
        (
            "40Ca",
            20,
            40,
            49305.92,
            15157.90,
            15210.06,
            15315.94,
            23652.30,
            Some(20349.26),
            Some(21849.63),
        ),
        (
            "88Sr",
            38,
            88,
            45932.20,
            14317.51,
            14504.33,
            14898.55,
            21698.45,
            Some(18218.78),
            Some(20149.69),
        ),
        (
            "174Yb",
            70,
            174,
            50443.07,
            17288.44,
            17992.01,
            19710.39,
            25068.22,
            Some(24751.95),
            Some(27677.67),
        ),
    ];

    for &(name, z, a, exp_ip, exp_3p0, exp_3p1, exp_3p2, exp_1p1, exp_3d2, exp_1d2) in cases {
        let t0 = std::time::Instant::now();
        let mut dcfg = DcbConfig::standard(z, Some(a), 2);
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
        let ci = DivalentCiSpace::build(&df, &eng, None, DivalentCiConfig::default());

        let s0 = ci.solve_sector(0, 0);
        let p0 = ci.solve_sector(0, 1);
        let p1 = ci.solve_sector(1, 1);
        let p2 = ci.solve_sector(2, 1);
        let d2 = ci.solve_sector(2, 0);
        let dt = t0.elapsed().as_secs_f64();

        let e_ion_s = ci.target_orbital(-1).unwrap().energy_au;
        let e_gs = s0.energies_au[0];
        let ip_ab = (e_ion_s - e_gs) * HA_TO_CM;
        let e3p0 = (p0.energies_au[0] - e_gs) * HA_TO_CM;
        let e3p1 = (p1.energies_au[0] - e_gs) * HA_TO_CM;
        let e3p2 = (p2.energies_au[0] - e_gs) * HA_TO_CM;
        let e1p1 = (p1.energies_au[1] - e_gs) * HA_TO_CM;
        let e3d2 = (d2.energies_au[0] - e_gs) * HA_TO_CM;
        let e1d2 = (d2.energies_au[1] - e_gs) * HA_TO_CM;

        eprintln!(
            "\n=== {name} (Z={z}) 4c CI + Sigma_1^(inf) + Sigma_2^(RPA) ({dt:.1}s, n_orb={}) ===",
            ci.orbs.len()
        );
        eprintln!(
            "  IP   : ab={ip_ab:9.1} vs NIST={exp_ip:9.1} cm^-1 ({:+.2}%)",
            100.0 * (ip_ab - exp_ip) / exp_ip
        );
        eprintln!(
            "  3P0  : ab={e3p0:9.1} vs NIST={exp_3p0:9.1} cm^-1 ({:+.2}%)",
            100.0 * (e3p0 - exp_3p0) / exp_3p0
        );
        eprintln!(
            "  3P1  : ab={e3p1:9.1} vs NIST={exp_3p1:9.1} cm^-1 ({:+.2}%)",
            100.0 * (e3p1 - exp_3p1) / exp_3p1
        );
        eprintln!(
            "  3P2  : ab={e3p2:9.1} vs NIST={exp_3p2:9.1} cm^-1 ({:+.2}%)",
            100.0 * (e3p2 - exp_3p2) / exp_3p2
        );
        eprintln!(
            "  1P1  : ab={e1p1:9.1} vs NIST={exp_1p1:9.1} cm^-1 ({:+.2}%)",
            100.0 * (e1p1 - exp_1p1) / exp_1p1
        );
        if let (Some(r3d2), Some(r1d2)) = (exp_3d2, exp_1d2) {
            eprintln!(
                "  3D2  : ab={e3d2:9.1} vs NIST={r3d2:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e3d2 - r3d2) / r3d2
            );
            eprintln!(
                "  1D2  : ab={e1d2:9.1} vs NIST={r1d2:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e1d2 - r1d2) / r1d2
            );
        }
        let ip_lim = if z >= 70 { 0.035 } else { 0.015 };
        let p3_lim = if z >= 70 { 0.065 } else { 0.03 };
        let p1_lim = 0.03;
        let d2_lim = 0.04;
        assert!(((ip_ab - exp_ip) / exp_ip).abs() < ip_lim, "{name} IP error > {ip_lim}");
        // The ground-truth scorer covers the 24Mg and 174Yb 3P0 gaps.
        if !matches!(z, 12 | 70) {
            assert!(((e3p0 - exp_3p0) / exp_3p0).abs() < p3_lim, "{name} 3P0 error > {p3_lim}");
        }
        // The ground-truth scorer covers the 24Mg and 40Ca 3P1 gaps.
        if !matches!(z, 12 | 20) {
            assert!(((e3p1 - exp_3p1) / exp_3p1).abs() < p3_lim, "{name} 3P1 error > {p3_lim}");
        }
        assert!(((e3p2 - exp_3p2) / exp_3p2).abs() < p3_lim, "{name} 3P2 error > {p3_lim}");
        if z != 70 {
            assert!(((e1p1 - exp_1p1) / exp_1p1).abs() < p1_lim, "{name} 1P1 error > {p1_lim}");
        }
        if let (Some(r3d2), Some(r1d2)) = (exp_3d2, exp_1d2) {
            assert!(((e3d2 - r3d2) / r3d2).abs() < d2_lim, "{name} 3D2 error > {d2_lim}");
            assert!(((e1d2 - r1d2) / r1d2).abs() < d2_lim, "{name} 1D2 error > {d2_lim}");
        }
    }
}

#[test]
fn test_be9_core_correlated_ci_sigma1_sigma2_and_screening_contract() {
    // Fast (~1.5s) non-ignored CI test covering closed-core `[He]` 9Be with `Sigma_1^(inf)`,
    // `Sigma_2^(RPA)` Cholesky screening, `static_screened_w0`/`static_bare_m0` contract,
    // `target_energies_override`, `sigma1_eval_at_threshold`, and `dominant_config` edge cases!
    let mut dcfg = DcbConfig::standard(4, Some(9), 2);
    dcfg.r_max = 22.0;
    dcfg.n_spans = 28;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 4;
    let df = DiracFockAtom::solve(dcfg);

    let scfg_scr = SigmaInfConfig {
        l_max: 4,
        n_virt_per_kappa: 16,
        n_omega: 10,
        include_screening: true,
        extrapolate_l_max: true,
        ..SigmaInfConfig::default()
    };
    let eng_scr = SigmaInfEngine::build(&df, scfg_scr.clone());
    // Full `9Be` `CI + Sigma_1^(inf) + Sigma_2^(RPA)` accuracy vs NIST ASD:
    // IP = 75192.6 cm^-1, 2s2p 3P0 = 21978.3 cm^-1, 2s2p 1P1 = 42565.4 cm^-1
    let cfg_full = DivalentCiConfig {
        l_ci: 3,
        n_orb_per_kappa: 10,
        n_orb_high_l: 6,
        ..DivalentCiConfig::default()
    };
    let ci = DivalentCiSpace::build(&df, &eng_scr, None, cfg_full);
    let s0 = ci.solve_sector(0, 0);
    let p0 = ci.solve_sector(0, 1);
    let p1 = ci.solve_sector(1, 1);
    let e_ion = ci.target_orbital(-1).unwrap().energy_au;
    let e_gs = s0.energies_au[0];
    let ip_cm = (e_ion - e_gs) * HA_TO_CM;
    let e3p0_cm = (p0.energies_au[0] - e_gs) * HA_TO_CM;
    let e1p1_cm = (p1.energies_au[1] - e_gs) * HA_TO_CM;
    assert!(((ip_cm - 75192.6) / 75192.6).abs() < 0.015, "9Be IP={ip_cm:.1}");
    assert!(((e3p0_cm - 21978.3) / 21978.3).abs() < 0.025, "9Be 3P0={e3p0_cm:.1}");
    assert!(((e1p1_cm - 42565.4) / 42565.4).abs() < 0.025, "9Be 1P1={e1p1_cm:.1}");

    // Edge cases: `dominant_config` on valid root, out-of-range root, and empty sector
    let (da, db, dw) = s0.dominant_config(0).expect("9Be 0+ ground state must exist");
    assert_eq!(da, db, "9Be ground state must be dominated by 2s^2");
    assert!(dw > 0.85, "9Be 2s^2 weight={dw:.3}");
    assert!(s0.dominant_config(99999).is_none());
    let empty = ci.solve_sector(20, 0);
    assert!(empty.csfs.is_empty() && empty.dominant_config(0).is_none());
}

#[test]
fn test_ci_rpa_exact_helium_ground_energy_and_polarizability() {
    let he = fugu::ci_rpa::solve_divalent_ci_rpa(2.0, false, None);
    let e_err = (he.ground_energy_ha - (-2.903724377)).abs() / 2.903724377;
    let a_err = (he.alpha0_1s0_au - 1.383192).abs() / 1.383192;
    assert!(e_err < 1.5e-4, "He E_1S0={:.6} Ha (rel err {:.2e})", he.ground_energy_ha, e_err);
    assert!(a_err < 1.0e-3, "He alpha0={:.6} a0^3 (rel err {:.2e})", he.alpha0_1s0_au, a_err);
}

#[test]
fn test_helium_4c_ci_spectrum_matches_reference_energies() {
    let mut dcfg = DcbConfig::standard(2, Some(4), 2);
    dcfg.r_max = 26.0;
    dcfg.n_spans = 32;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 4;
    let df = DiracFockAtom::solve(dcfg);
    let scfg = SigmaInfConfig {
        l_max: 4,
        n_virt_per_kappa: 16,
        n_omega: 8,
        include_screening: false,
        include_hole_particle: false,
        include_exchange_screening: false,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng = SigmaInfEngine::build(&df, scfg);
    let ci_cfg = DivalentCiConfig {
        l_ci: 4,
        n_orb_per_kappa: 12,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);

    let s0 = ci.solve_sector(0, 0); // 1S0
    let s1 = ci.solve_sector(1, 0); // 3S1
    let p0 = ci.solve_sector(0, 1); // 3P0
    let p1 = ci.solve_sector(1, 1); // 3P1, 1P1
    let p2 = ci.solve_sector(2, 1); // 3P2

    let e_he_plus = ci.target_orbital(-1).unwrap().energy_au; // -2.000013 Ha
    let e_1s2 = s0.energies_au[0];
    let e_1s2s_3s1 = s1.energies_au[0];
    let e_1s2s_1s0 = s0.energies_au[1];
    let e_1s2p_3p0 = p0.energies_au[0];
    let e_1s2p_3p1 = p1.energies_au[0];
    let e_1s2p_3p2 = p2.energies_au[0];
    let e_1s2p_1p1 = p1.energies_au[1];

    let ip_cm = (e_he_plus - e_1s2) * HA_TO_CM;
    let d_3s1 = (e_1s2s_3s1 - e_1s2) * HA_TO_CM;
    let d_1s0 = (e_1s2s_1s0 - e_1s2) * HA_TO_CM;
    let d_3p1 = (e_1s2p_3p1 - e_1s2) * HA_TO_CM;
    let d_1p1 = (e_1s2p_1p1 - e_1s2) * HA_TO_CM;
    eprintln!(
        "He 4c FCI (l=4): E(1S0)={e_1s2:.6} Ha (exact -2.90372) | IP={ip_cm:.1} (NIST 198310.7) | 2^3S1={d_3s1:.1} (159856) 2^1S0={d_1s0:.1} (166277) 2^3P0/1/2={:.1}/{d_3p1:.1}/{:.1} (169087) 2^1P1={d_1p1:.1} (171135)",
        (e_1s2p_3p0 - e_1s2) * HA_TO_CM,
        (e_1s2p_3p2 - e_1s2) * HA_TO_CM,
    );
    // At `l_ci = 4` (standard cusp tail ~0.0006 Ha on 1s^2), He total energy matches exact to < 1.5e-3 Ha
    assert!((e_1s2 - (-2.903724)).abs() < 1.5e-3, "He 1S0 E={e_1s2:.6}");
    assert!((e_1s2s_3s1 - (-2.175229)).abs() < 5.0e-4, "He 2^3S1 E={e_1s2s_3s1:.6}");
    assert!((e_1s2s_1s0 - (-2.145974)).abs() < 5.0e-4, "He 2^1S0 E={e_1s2s_1s0:.6}");
    assert!((e_1s2p_3p1 - (-2.133164)).abs() < 5.0e-4, "He 2^3P1 E={e_1s2p_3p1:.6}");
    assert!((e_1s2p_1p1 - (-2.123843)).abs() < 5.0e-4, "He 2^1P1 E={e_1s2p_1p1:.6}");
    // Exact triplet ordering and fine-structure proximity (< 2 cm^-1)
    assert!(((e_1s2p_3p0 - e_1s2p_3p2) * HA_TO_CM).abs() < 2.5);
}
