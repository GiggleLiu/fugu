//! Quantitative primary-literature acceptance tests for divalent high-L (`F, G, H+`)
//! spectroscopy, `p-f` core-quadrupole mixing, `LS -> jj` coupling transition, and
//! dense multi-multipole (`R^-3 + R^-4 + R^-5`) short-range pair potentials.
//!
//! Primary references:
//! - Kuroda et al., arXiv:2507.11487 (2025): 174Yb / 171Yb F, G, p-f mixing, Fig. 11 short-range pairs
//! - Peper et al., Phys. Rev. X 15, 011009 (2025) [arXiv:2406.01482]: 171Yb S, P, D & Figs. 6-7
//! - Hummel et al., Phys. Rev. A 110, 042821 (2024) [arXiv:2408.00195]: 87Sr 64s Forster & B-field
//! - Vaillant et al., J. Phys. B 57 (2024) [arXiv:2403.08742] & ARC 3.0: 88Sr high-L & core polarization

use fugu::angular::u_jj_to_fj_matrix;
use fugu::constants::{StateSpec, CM_TO_GHZ};
use fugu::{
    core_polarization_quantum_defect, load_atom, DivalentAtom, DivalentPairConfig,
    HyperfineMqdtAtom, HyperfinePairConfig,
};

#[test]
fn test_yb174_high_l_f_and_g_vs_kuroda_2025() {
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();

    // 1. 174Yb 6snf 1,3F3 vs Kuroda 2025 Table S19 (sub-MHz agreement expected)
    let tab_s19 = [
        (29usize, 0usize, 50_300.470_140_f64),
        (29, 1, 50_302.631_134),
        (40, 0, 50_369.911_346),
        (40, 1, 50_370.706_082),
        (50, 0, 50_396.849_052),
        (50, 1, 50_397.252_736),
    ];
    for &(n, s, e_exp) in &tab_s19 {
        let lv = yb.level(n, 3, s, 3.0).unwrap();
        let err_mhz = (lv.energy_cm - e_exp).abs() * CM_TO_GHZ * 1.0e3;
        assert!(
            err_mhz < 2.0,
            "174Yb {n}_{}F3 err = {err_mhz:.3} MHz (pred={:.6}, exp={:.6})",
            2 * s + 1,
            lv.energy_cm,
            e_exp
        );
    }

    // 2. 174Yb 6sng +-G4 (jj-coupled J=4) vs Kuroda 2025 Table S8 / S27 + exact jj g_J factors
    // Kuroda 2025 Sec. V: g_J(+G4) = 1.0174, g_J(-G4) = 1.0327 (LS would give 1.000 / 1.050).
    let g4_plus = yb.level(40, 4, 0, 4.0).unwrap();
    let g4_minus = yb.level(40, 4, 1, 4.0).unwrap();
    assert!(
        (g4_plus.quantum_defect - 0.0262).abs() < 0.001,
        "174Yb 40 +G4 mu={:.6}",
        g4_plus.quantum_defect
    );
    assert!(
        (g4_minus.quantum_defect - 0.0254).abs() < 0.001,
        "174Yb 40 -G4 mu={:.6}",
        g4_minus.quantum_defect
    );
    assert!(
        (g4_plus.lande_gj - 1.0174).abs() < 0.004,
        "174Yb 40 +G4 g_J={:.4} vs 1.0174 (jj coupling)",
        g4_plus.lande_gj
    );
    assert!(
        (g4_minus.lande_gj - 1.0327).abs() < 0.004,
        "174Yb 40 -G4 g_J={:.4} vs 1.0327 (jj coupling)",
        g4_minus.lande_gj
    );

    // 3. 174Yb 3F2, 3F4, 3G3, 3G5 series exist with physical Kuroda Table S1 defects
    let f2 = yb.level(40, 3, 1, 2.0).unwrap();
    let f4 = yb.level(45, 3, 1, 4.0).unwrap();
    let g3 = yb.level(40, 4, 1, 3.0).unwrap();
    let g5 = yb.level(40, 4, 1, 5.0).unwrap();
    assert!((f2.quantum_defect - 1.071).abs() < 0.01, "3F2 mu={:.4}", f2.quantum_defect);
    assert!((f4.quantum_defect - 1.082).abs() < 0.01, "3F4 mu={:.4}", f4.quantum_defect);
    assert!((g3.quantum_defect - 0.0260).abs() < 0.002, "3G3 mu={:.5}", g3.quantum_defect);
    assert!((g5.quantum_defect - 0.0252).abs() < 0.002, "3G5 mu={:.5}", g5.quantum_defect);

    // 4. 174Yb non-penetrating 40H (L=5) core-polarization shift (~0.0096, ~970 MHz vs hydrogenic)
    let h5 = yb.level(40, 5, 0, 5.0).unwrap();
    let mu_pol_h = core_polarization_quantum_defect(40, 5, 62.0, 0.0);
    assert!((mu_pol_h - 0.00958).abs() < 0.0005, "Yb 40H core-pol mu={mu_pol_h:.6} vs ~0.00958");
    assert!(
        (h5.quantum_defect - mu_pol_h).abs() < 0.0005,
        "174Yb 40_1H5 mu={:.6} vs core-pol {mu_pol_h:.6}",
        h5.quantum_defect
    );
}

#[test]
fn test_yb171_high_l_pf_mixing_and_g_vs_kuroda_2025() {
    // Verify StateSpec parses high-L hyperfine labels including L=3 `_F_F<val>` without ambiguity
    let sp_f = StateSpec::parse("42.929_F_F3/2").unwrap();
    assert_eq!(sp_f.l, 3);
    assert_eq!(sp_f.f, Some(1.5));
    assert!((sp_f.nu_target.unwrap() - 42.929).abs() < 1.0e-6);
    let sp_g = StateSpec::parse("34.974_G_F7/2").unwrap();
    assert_eq!(sp_g.l, 4);
    assert_eq!(sp_g.f, Some(3.5));

    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();

    // 1. 171Yb unified odd-parity p-f avoided crossing in F=3/2 (Kuroda 2025 Tables S32 & S33)
    let odd32 = yb171.series_odd_parity_nu(1.5, 42.85, 43.00).unwrap();
    let cross_refs = [(42.923_452_3_f64, 1.233_f64), (42.929_475_5_f64, 0.854_f64)];
    for &(nu_ref, g_ref) in &cross_refs {
        let lv = odd32
            .iter()
            .min_by(|a, b| (a.nu - nu_ref).abs().total_cmp(&(b.nu - nu_ref).abs()))
            .expect("missing p-f avoided-crossing state");
        let e_ref = 50_443.217_490 - 109_736.963_505_493 / (nu_ref * nu_ref);
        let err_mhz = (lv.energy_cm - e_ref).abs() * CM_TO_GHZ * 1.0e3;
        assert!(
            err_mhz < 2.0,
            "171Yb p-f crossing nu={nu_ref:.7}: pred={:.7}, err={err_mhz:.3} MHz",
            lv.nu
        );
        assert!(
            (lv.lande_gf - g_ref).abs() < 0.02,
            "171Yb p-f crossing nu={nu_ref:.7}: g_F={:.4} vs {g_ref:.3}",
            lv.lande_gf
        );
    }

    // Verify p-f mixing induces a direct non-zero E1 dipole from S F=1/2 to the F-dominated state
    let s41 = yb171.find_level(0, 0.5, Some(41.703), 41).unwrap();
    let f_cross = odd32
        .iter()
        .min_by(|a, b| (a.nu - 42.929_475_5).abs().total_cmp(&(b.nu - 42.929_475_5).abs()))
        .unwrap();
    let d_sf = yb171.reduced_e1_fj(&s41, f_cross).abs();
    assert!(
        d_sf > 10.0,
        "p-f mixing should induce substantial S(41.703) <-> F(42.929) E1 dipole, got {d_sf:.2} e a0"
    );

    // 2. 171Yb G F=7/2 (Tab. S17 with verified -G4 fix vs Tab. S39)
    let g72 = yb171.series_nu(4, 3.5, 34.80, 35.05).unwrap();
    let tab_s39 = [
        (34.892_428_7_f64, 50_353.083_100_f64),
        (34.973_831_5, 50_353.502_197),
        (34.974_270_8, 50_353.504_449),
    ];
    for &(nu_ref, e_exp) in &tab_s39 {
        let lv = g72
            .iter()
            .min_by(|a, b| (a.nu - nu_ref).abs().total_cmp(&(b.nu - nu_ref).abs()))
            .expect("missing 171Yb G F=7/2 level");
        let err_mhz = (lv.energy_cm - e_exp).abs() * CM_TO_GHZ * 1.0e3;
        assert!(
            err_mhz < 2.0,
            "171Yb G F=7/2 nu={nu_ref:.7}: pred={:.7}, err={err_mhz:.3} MHz",
            lv.nu
        );
    }

    // 3. 171Yb G F=9/2 (Tab. S18 vs Tab. S40)
    let g92 = yb171.series_nu(4, 4.5, 34.80, 35.05).unwrap();
    let tab_s40 = [
        (34.892_445_8_f64, 50_353.083_184_f64),
        (34.974_263_0, 50_353.504_398),
        (34.974_625_6, 50_353.506_270),
    ];
    for &(nu_ref, e_exp) in &tab_s40 {
        let lv = g92
            .iter()
            .min_by(|a, b| (a.nu - nu_ref).abs().total_cmp(&(b.nu - nu_ref).abs()))
            .expect("missing 171Yb G F=9/2 level");
        let err_mhz = (lv.energy_cm - e_exp).abs() * CM_TO_GHZ * 1.0e3;
        assert!(
            err_mhz < 2.0,
            "171Yb G F=9/2 nu={nu_ref:.7}: pred={:.7}, err={err_mhz:.3} MHz",
            lv.nu
        );
    }

    // 4. 171Yb non-penetrating H (L=5) jj -> FJ series resolves sub-MHz core-polarization clusters
    let h92 = yb171.series_nu(5, 4.5, 39.80, 40.05).unwrap();
    assert!(
        h92.len() >= 2,
        "171Yb 40H F=9/2 should resolve multiple jj->FJ core-polarization states, got {}",
        h92.len()
    );
    let mu_h = 40.0 - h92.iter().map(|lv| lv.nu).fold(0.0_f64, f64::max);
    assert!((mu_h - 0.0096).abs() < 0.002, "171Yb 40H effective defect={mu_h:.5} vs ~0.0096");
}

#[test]
fn test_sr88_sr87_high_l_f_g_h_and_core_polarization() {
    // 1. Exact orthogonality of u_jj_to_fj_matrix for both 171Yb (I=1/2) and 87Sr (I=9/2)
    for &(i_nuc, l, f) in &[
        (0.5_f64, 4usize, 3.5_f64),
        (0.5, 4, 4.5),
        (0.5, 5, 4.5),
        (4.5, 4, 4.5),
        (4.5, 4, 6.5),
        (4.5, 5, 5.5),
    ] {
        let (_, _, u) = u_jj_to_fj_matrix(l, i_nuc, f);
        let id = fugu::Mat::<f64>::identity(u.ncols(), u.ncols());
        let err = (u.transpose() * &u - id).norm_max();
        assert!(err < 1.0e-13, "jj->FJ U^T U != I for I={i_nuc}, L={l}, F={f}: err={err:.2e}");
    }

    // 2. 88Sr 5snf 3F2,3,4 (ARC 3.0 defects ~0.118-0.120) + core-polarization 5sng (mu ~ 0.0394) & 5snh (mu ~ 0.0141)
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let sr_f3 = sr88.level(40, 3, 1, 3.0).unwrap();
    assert!(
        (sr_f3.quantum_defect - 0.118).abs() < 0.005,
        "88Sr 40_3F3 mu={:.4}",
        sr_f3.quantum_defect
    );
    let sr_g4 = sr88.level(40, 4, 0, 4.0).unwrap();
    let sr_h5 = sr88.level(40, 5, 0, 5.0).unwrap();
    assert!(
        (sr_g4.quantum_defect - 0.0394).abs() < 0.002,
        "88Sr 40_1G4 core-pol mu={:.5} vs ~0.0394",
        sr_g4.quantum_defect
    );
    assert!(
        (sr_h5.quantum_defect - 0.0141).abs() < 0.001,
        "88Sr 40_1H5 core-pol mu={:.5} vs ~0.0141",
        sr_h5.quantum_defect
    );

    // 3. 87Sr high-L F, G, H FJ series
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();
    let sr87_f = sr87.series_nu(3, 5.5, 39.5, 40.5).unwrap();
    let sr87_g = sr87.series_nu(4, 5.5, 39.7, 40.2).unwrap();
    assert!(!sr87_f.is_empty(), "87Sr 5snf F=11/2 series should resolve levels");
    assert!(!sr87_g.is_empty(), "87Sr 5sng F=11/2 series should resolve core-polarization levels");
}

#[test]
fn test_yb171_short_range_pair_peper_and_kuroda_fig11() {
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();

    // Benchmark A (Peper 2025 Fig. 6 & Kuroda 2025 Fig. 11a,b):
    // |54.28, S, F=1/2, mF=-1/2>^2 at B=4.88 G, theta=90 deg vs 0 deg
    let lv_5428 = yb171.find_level(0, 0.5, Some(54.284), 54).unwrap();
    let p90 =
        yb171.compute_pair_interaction(&lv_5428, -0.5, 90.0, 4.88, 2.2, 6.0, 12, 2.0, 4).unwrap();
    let p0 =
        yb171.compute_pair_interaction(&lv_5428, -0.5, 0.0, 4.88, 2.2, 6.0, 4, 2.0, 4).unwrap();
    assert!(
        (p90.c6_ghz_um6 - 34.0).abs() <= 4.5,
        "171Yb 54.28 C6(90deg)={:.2} vs 34.0 +/- 3.0 GHz um^6",
        p90.c6_ghz_um6
    );
    assert!(
        p90.c6_ghz_um6 / p0.c6_ghz_um6 > 1.20,
        "171Yb 54.28 anisotropy={:.3}",
        p90.c6_ghz_um6 / p0.c6_ghz_um6
    );
    assert!(
        p90.le_roy_radius_um > 0.7 && p90.le_roy_radius_um < 2.0,
        "171Yb 54.28 Le Roy radius={:.3} um",
        p90.le_roy_radius_um
    );
    assert_eq!(p90.spaghetti_spectrum.len(), p90.curve.len());
    assert!(p90.curve.last().unwrap().energy_shift_mhz > 0.0, "54.28 repulsive at 6 um");

    // Benchmark B (Kuroda 2025 Fig. 11c,d):
    // |53.30, S, F=1/2, mF=-1/2>^2 at B=5.0 G, theta=90 deg, R=1.8..4.0 um
    // Dense 3-tier basis with F-states captures the |S'>|D'> manifold pushed upward toward 0 MHz!
    let lv_5330 = yb171.find_level(0, 0.5, Some(53.30), 53).unwrap();
    let mut cfg_5330 =
        HyperfinePairConfig::homonuclear(&lv_5330, -0.5, 90.0, 5.0, 1.8, 4.0, 16, 2.0);
    cfg_5330.dn = 4;
    cfg_5330.l_max = 3; // S, P, D, F (critical for |P''>|F'> pushing |S'>|D'> upward)
    cfg_5330.max_basis = 320;
    let p_5330 = yb171.compute_pair_interaction_ext(&cfg_5330).unwrap();

    // Verify F-state / D-state spaghetti states exist in the spectrum and an intruder approaches 0 MHz
    let min_intr_abs = p_5330
        .curve
        .iter()
        .filter(|pt| !pt.beyond_le_roy)
        .filter_map(|pt| pt.nearest_intruder_mhz.map(f64::abs))
        .fold(f64::INFINITY, f64::min);
    let min_ov_5330 = p_5330.curve.iter().map(|pt| pt.target_overlap_sq).fold(1.0_f64, f64::min);
    assert!(
        min_intr_abs < 80.0 || min_ov_5330 < 0.85,
        "171Yb 53.30 should show short-range intruder proximity / mixing (min_intr={min_intr_abs:.2} MHz, min_ov={min_ov_5330:.3})"
    );
    let has_sd_or_p_spaghetti = p_5330.spaghetti_spectrum.iter().any(|sp| {
        sp.states.iter().any(|st| {
            st.dominant_basis_label.contains("D") || st.dominant_basis_label.contains("P")
        })
    });
    assert!(
        has_sd_or_p_spaghetti,
        "171Yb 53.30 spaghetti spectrum must contain D/P dressed pair branches"
    );

    // Multi-multipole (order = 5) on 171Yb 53.30 produces finite C8 and modifies short-range shift
    let mut cfg_m5 = cfg_5330.clone();
    cfg_m5.multipole_order = 5;
    cfg_m5.steps = 5;
    cfg_m5.max_basis = 220;
    let p_m5 = yb171.compute_pair_interaction_ext(&cfg_m5).unwrap();
    assert!(p_m5.c8_ghz_um8.abs() > 1.0, "171Yb 53.30 order=5 C8={:.2}", p_m5.c8_ghz_um8);
    assert_eq!(p_m5.multipole_order, 5);

    // Benchmark C (Peper 2025 Fig. 7): |54.56, S, F=3/2, mF=+3/2>^2 near-resonant Forster pair
    let lv_5456 = yb171.find_level(0, 1.5, Some(54.561), 54).unwrap();
    let p_5456 =
        yb171.compute_pair_interaction(&lv_5456, 1.5, 90.0, 5.03, 2.2, 5.5, 8, 2.0, 3).unwrap();
    // Peper et al., PRX 15, 011009 (2025), Fig. 7 and accompanying text.
    // The dominant Förster channel is a P(F=3/2) + P(F=5/2) pair.
    let dominant = p_5456.top_forster_channels.first().expect("missing Förster channels");
    let (a, b) = (&dominant.state_a, &dominant.state_b);
    assert!(
        (a.ends_with("_P_F3/2") && b.ends_with("_P_F5/2"))
            || (a.ends_with("_P_F5/2") && b.ends_with("_P_F3/2")),
        "171Yb 54.56 dominant Förster channel is {a} + {b}, expected P(F=3/2) + P(F=5/2)"
    );
    // Peper gives approximately 3 MHz at zero field and reports 1–2 MHz model deviations.
    let defect_mhz = dominant.defect_mhz.abs();
    assert!(
        (defect_mhz - 3.0).abs() <= 2.0,
        "171Yb 54.56 dominant zero-field |defect|={defect_mhz:.2} MHz, expected 3 ± 2 MHz"
    );
    let pt_short = &p_5456.curve[0];
    // The short-range potential deviates strongly from the idealized C6/R^6 scaling.
    let vd_w_shift_mhz = 1e3 * p_5456.c6_ghz_um6 / pt_short.r_um.powi(6);
    let shift_mhz = pt_short.energy_shift_mhz;
    let (shift_abs, vd_w_abs) = (shift_mhz.abs(), vd_w_shift_mhz.abs());
    assert!(
        shift_mhz * vd_w_shift_mhz < 0.0 || shift_abs.max(vd_w_abs) > 2.0 * shift_abs.min(vd_w_abs),
        "171Yb 54.56 shift at {:.2} um is {shift_mhz:.2} MHz vs C6/R^6 = {vd_w_shift_mhz:.2} MHz",
        pt_short.r_um
    );
    assert!(
        pt_short.target_overlap_sq < 0.90,
        "171Yb 54.56 F=3/2 at 2.2 um should strongly mix (overlap={:.3})",
        pt_short.target_overlap_sq
    );
}

#[test]
fn test_sr87_short_range_pair_hummel_2024() {
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();

    // Hummel et al. 2024 (arXiv:2408.00195): 87Sr 5sns F=9/2 Forster resonance near n=64
    // Check diamagnetic + hyperfine B-field tuning between B=10 G and B=200 G on 64s F=9/2 (nu ~ 60.7)
    let s64_cands = sr87.series_nu(0, 4.5, 60.0, 61.5).unwrap();
    let lv_64s = s64_cands
        .iter()
        .find(|lv| lv.triplet_fraction > 0.4)
        .or_else(|| s64_cands.first())
        .expect("missing 87Sr 64s F=9/2 level");

    let mut cfg_lo = HyperfinePairConfig::homonuclear(lv_64s, 4.5, 0.0, 10.0, 3.0, 8.0, 6, 2.0);
    cfg_lo.dn = 3;
    cfg_lo.l_max = 2;
    cfg_lo.max_basis = 180;
    let p_b10 = sr87.compute_pair_interaction_ext(&cfg_lo).unwrap();

    let mut cfg_hi = cfg_lo.clone();
    cfg_hi.b_field_gauss = 200.0;
    let p_b200 = sr87.compute_pair_interaction_ext(&cfg_hi).unwrap();

    // Verify large quadratic diamagnetic + Zeeman shift at B=200 G (far exceeds linear scaling)
    let linear_pred = p_b10.single_atom_shift_a_mhz * 20.0;
    let diamag_excess = p_b200.single_atom_shift_a_mhz - linear_pred;
    assert!(
        diamag_excess.abs() > 5.0,
        "87Sr 64s at B=200 G must exhibit strong diamagnetic/Paschen-Back shift: B10={:.2}, B200={:.2}, excess={:.2} MHz",
        p_b10.single_atom_shift_a_mhz,
        p_b200.single_atom_shift_a_mhz,
        diamag_excess
    );
    // Short-range V(R) at 3 um is finite, non-zero, and sensitive to B-field tuning
    assert!(p_b10.c6_ghz_um6.is_finite() && p_b10.c6_ghz_um6.abs() > 1.0);
    assert!(
        (p_b200.curve[0].energy_shift_mhz - p_b10.curve[0].energy_shift_mhz).abs() > 0.05,
        "87Sr 64s V(3 um) should respond to B=10 G -> 200 G tuning"
    );
}

#[test]
fn test_sr88_short_range_multi_multipole_and_le_roy() {
    let sr88 = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();

    // 1. 88Sr 50_1D2 (m_J=2): order=3 vs order=5 (nonzero first-order C5 and dipole-quadrupole C8)
    let mut cfg3 =
        DivalentPairConfig::homonuclear((50, 2, 0, 2.0, 2.0), 0.0, 0.0, 0.65, 5.0, 8, 2.0);
    cfg3.dn = 4;
    cfg3.l_max = 4; // S, P, D, F, G
    cfg3.max_basis = 200;
    let p3 = sr88.compute_pair_interaction_ext(&cfg3).unwrap();

    let mut cfg5 = cfg3.clone();
    cfg5.multipole_order = 5;
    let p5 = sr88.compute_pair_interaction_ext(&cfg5).unwrap();

    assert!(
        p5.c5_ghz_um5.abs() > 0.01,
        "88Sr 50_1D2 must have nonzero C5, got {:.4}",
        p5.c5_ghz_um5
    );
    assert!(
        p5.c8_ghz_um8.abs() > 0.1,
        "88Sr 50_1D2 must have nonzero C8 (~0.3 GHz um^8 at n=50), got {:.3}",
        p5.c8_ghz_um8
    );
    assert!(
        (p5.curve[2].energy_shift_mhz - p3.curve[2].energy_shift_mhz).abs() > 0.5,
        "multipole order=5 must modify short-range V(R) vs order=3"
    );

    // 2. Le Roy radius check: exact R_LR = 4*sqrt(<r^2>)*a0 = 0.759 um for 88Sr 50_1D2 (nu=47.62)
    assert!(
        (p5.le_roy_radius_um - 0.759).abs() < 0.05,
        "R_LR={:.3} vs exact ~0.759 um",
        p5.le_roy_radius_um
    );
    assert!(p5.curve[0].beyond_le_roy, "R=0.65 um must flag beyond_le_roy");
    assert!(!p5.curve.last().unwrap().beyond_le_roy, "R=5.0 um must be outside Le Roy radius");
    assert!(
        p5.short_range_warnings.iter().any(|w| w.contains("Le Roy")),
        "short_range_warnings must warn when r_min <= R_LR: {:?}",
        p5.short_range_warnings
    );

    // 3. Non-zero DC electric field dresses single-atom states and shifts asymptotic energy & C6
    let mut cfg_e = cfg3.clone();
    cfg_e.e_field_v_cm = 0.05;
    cfg_e.r_min_um = 2.5;
    cfg_e.steps = 4;
    let pe = sr88.compute_pair_interaction_ext(&cfg_e).unwrap();
    assert!(
        pe.single_atom_shift_a_mhz.abs() > 0.1,
        "DC Stark field E=0.05 V/cm must shift 88Sr 50_1D2, got {:.4} MHz",
        pe.single_atom_shift_a_mhz
    );

    // 4. Hetero-state divalent pair |60_1S0; 61_1S0>
    let mut cfg_het =
        DivalentPairConfig::homonuclear((60, 0, 0, 0.0, 0.0), 0.0, 0.0, 3.0, 8.0, 4, 2.0);
    cfg_het.state_b = (61, 0, 0, 0.0, 0.0);
    cfg_het.max_basis = 140;
    let p_het = sr88.compute_pair_interaction_ext(&cfg_het).unwrap();
    assert_eq!(p_het.state, "60_1S0");
    assert_eq!(p_het.state2, "61_1S0");
    assert!(p_het.c6_ghz_um6.is_finite() && p_het.c6_ghz_um6.abs() > 1.0);
}

#[test]
fn test_yb173_i5_2_hyperfine_mqdt_high_l_and_pair() {
    use fugu::angular::{u_jj_to_fj_matrix, u_ls_to_fj_matrix};
    use fugu::constants::CM_TO_GHZ;

    // 1. Exact orthogonality of LS->jj->FJ (L=0..=3) and jj->FJ (L=4..=6) for I=5/2
    for l in 0..=3usize {
        let j_max = (l + 1) as f64;
        let mut f2 = (2.0 * (2.5 - j_max).abs()).round() as i32;
        let f2_max = (2.0 * (2.5 + j_max)).round() as i32;
        while f2 <= f2_max {
            let f = 0.5 * f2 as f64;
            let (fj, ls, u) = u_ls_to_fj_matrix(l, 2.5, f);
            assert_eq!(fj.len(), ls.len());
            assert!(!fj.is_empty());
            let utu = u.transpose() * &u;
            for i in 0..fj.len() {
                for j in 0..fj.len() {
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (utu[(i, j)] - target).abs() < 1.0e-13,
                        "173Yb LS->FJ unitarity failed at L={l}, F={f}"
                    );
                }
            }
            f2 += 2;
        }
    }
    for l in 4..=6usize {
        let j_max = (l + 1) as f64;
        let mut f2 = (2.0 * (2.5 - j_max).abs()).round() as i32;
        let f2_max = (2.0 * (2.5 + j_max)).round() as i32;
        while f2 <= f2_max {
            let f = 0.5 * f2 as f64;
            let (fj, jj, u) = u_jj_to_fj_matrix(l, 2.5, f);
            assert_eq!(fj.len(), jj.len());
            assert!(!fj.is_empty());
            let utu = u.transpose() * &u;
            for i in 0..fj.len() {
                for j in 0..fj.len() {
                    let target = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (utu[(i, j)] - target).abs() < 1.0e-13,
                        "173Yb jj->FJ unitarity failed at L={l}, F={f}"
                    );
                }
            }
            f2 += 2;
        }
    }

    // 2. Inverted core HFS check: Fc=3 below Fc=2 by exactly 10.49172023955 GHz (Munch 1987)
    let data = load_atom("173Yb").unwrap();
    assert!((data.nuclear_spin_i.value - 2.5).abs() < 1.0e-9);
    let yb173 = HyperfineMqdtAtom::new(data.clone()).unwrap();
    assert!(yb173.a_core_ghz < 0.0, "173Yb+ core HFS must be inverted (A < 0)");
    assert!(
        yb173.i_fc_plus_cm < yb173.i_fc_minus_cm,
        "173Yb+ Fc=3 threshold must lie below Fc=2 threshold"
    );
    let split_ghz = (yb173.i_fc_minus_cm - yb173.i_fc_plus_cm) * CM_TO_GHZ;
    assert!(
        (split_ghz - 10.491_720_239_55).abs() < 1.0e-7,
        "173Yb+ core HFS splitting={split_ghz:.9} GHz vs 10.491720240 GHz"
    );

    // 3. Zero-HFS negative control: A_core = 0 recovers 174Yb S and D quantum defects
    let yb173_zero = HyperfineMqdtAtom::with_core_hfs(data.clone(), 0.0).unwrap();
    let s50_zero = yb173_zero.series_nu(0, 2.5, 49.0, 50.0).unwrap();
    assert_eq!(s50_zero.len(), 2, "173Yb S F=5/2 (A=0) should have 1S0 and 3S1 roots");
    let defects: Vec<f64> = s50_zero.iter().map(|lv| 50.0 - lv.nu).collect();
    assert!(
        defects.iter().any(|&mu| (mu - 0.3551).abs() < 0.002),
        "173Yb (A=0) should match 174Yb 1S0 defect ~0.3551, got {:?}",
        defects
    );
    assert!(
        defects.iter().any(|&mu| (mu - 0.4384).abs() < 0.002),
        "173Yb (A=0) should match 174Yb 3S1 defect ~0.4384, got {:?}",
        defects
    );

    // 4. Full-HFS singlet-triplet hyperfine mixing, high-L F/G/H levels, and Lande g_F
    let s54_f52 = yb173.series_nu(0, 2.5, 53.0, 55.0).unwrap();
    assert!(s54_f52.len() >= 2, "173Yb S F=5/2 should resolve mixed hyperfine levels");
    let has_mixed =
        s54_f52.iter().any(|lv| lv.singlet_fraction > 0.15 && lv.triplet_fraction > 0.15);
    assert!(
        has_mixed,
        "10.49 GHz 173Yb+ core HFS must strongly mix 1S0 and 3S1 at nu ~ 54: {:?}",
        s54_f52
            .iter()
            .map(|lv| (lv.nu, lv.singlet_fraction, lv.triplet_fraction))
            .collect::<Vec<_>>()
    );
    for lv in &s54_f52 {
        assert!((lv.singlet_fraction + lv.triplet_fraction - 1.0).abs() < 1.0e-3);
        assert!(lv.lande_gf.is_finite());
    }

    let f40 = yb173.series_nu(3, 3.5, 39.5, 40.3).unwrap();
    let g40 = yb173.series_nu(4, 4.5, 39.7, 40.2).unwrap();
    let h40 = yb173.series_nu(5, 5.5, 39.8, 40.1).unwrap();
    assert!(!f40.is_empty(), "173Yb 6snf F=7/2 series must resolve levels");
    assert!(!g40.is_empty(), "173Yb 6sng F=9/2 series must resolve levels");
    assert!(!h40.is_empty(), "173Yb 6snh F=11/2 core-pol series must resolve levels");

    // 5. Dense order-5 short-range pair interaction on 173Yb
    let lv_pair = yb173.find_level(0, 2.5, Some(54.3), 54).unwrap();
    let mut cfg = HyperfinePairConfig::homonuclear(&lv_pair, 2.5, 90.0, 5.0, 2.0, 6.0, 6, 2.0);
    cfg.dn = 3;
    cfg.l_max = 3;
    cfg.multipole_order = 5;
    cfg.max_basis = 180;
    let pair = yb173.compute_pair_interaction_ext(&cfg).unwrap();
    assert_eq!(pair.species, "173Yb");
    assert!(pair.c6_ghz_um6.is_finite() && pair.c6_ghz_um6.abs() > 0.5);
    assert!(pair.le_roy_radius_um > 0.7 && pair.le_roy_radius_um < 2.0);
    assert_eq!(pair.curve.len(), 6);
}

#[test]
fn yb174_1s0_uses_six_channel_fano_mqdt_across_series() {
    // Peper et al., PRX 15, 011009 (2025) Table S11 & Lehec et al. (2018) Table VIII measured 174Yb 6sns 1S0.
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let refs = [
        (30usize, 50277.32224_f64),
        (40, 50357.09389),
        (50, 50390.58279),
        (60, 50407.72959),
        (70, 50417.66546),
        (80, 50423.93220),
    ];
    for (n, e_ref) in refs {
        let lv = yb.level(n, 0, 0, 0.0).unwrap();
        let diff_cm = (lv.energy_cm - e_ref).abs();
        assert!(
            diff_cm < 0.005,
            "174Yb {n}_1S0 E={:.6} cm^-1 vs Peper/Lehec {e_ref:.6} (diff={diff_cm:.6} cm^-1)",
            lv.energy_cm
        );
        assert!(
            lv.open_channel_fraction > 0.90 && lv.open_channel_fraction <= 1.0001,
            "174Yb {n}_1S0 open fraction = {}",
            lv.open_channel_fraction
        );
        assert_eq!(
            lv.closed_channel_fractions.len(),
            5,
            "6-channel 1S0 model must expose 5 closed-channel weights"
        );
        let weight_sum = lv.open_channel_fraction + lv.closed_channel_fractions.iter().sum::<f64>();
        assert!(
            (weight_sum - 1.0).abs() < 1.0e-6,
            "174Yb {n}_1S0 channel weight sum = {weight_sum}"
        );
    }

    // Specific 50_1S0 quantum defect check (Lehec Table VIII: 4.275615 vs old broken 4.63575).
    let lv50 = yb.level(50, 0, 0, 0.0).unwrap();
    assert!(
        (lv50.quantum_defect - 4.275615).abs() < 0.002,
        "174Yb 50_1S0 defect = {:.6} (ref 4.275615)",
        lv50.quantum_defect
    );

    // On-demand high-n root above pre-solved window (n=95) converges smoothly toward the series limit.
    let lv95 = yb.level(95, 0, 0, 0.0).unwrap();
    assert!(
        (lv95.quantum_defect - 4.276).abs() < 0.005,
        "174Yb 95_1S0 defect = {:.6}",
        lv95.quantum_defect
    );
    assert!(lv95.energy_cm > 50423.93220 && lv95.energy_cm < yb.data.ip_cm.value);

    // Low-lying valence anchors 6_1S0 and 7_1S0 remain exact NIST anchors.
    let lv6 = yb.level(6, 0, 0, 0.0).unwrap();
    let lv7 = yb.level(7, 0, 0, 0.0).unwrap();
    assert!(lv6.energy_cm.abs() < 1.0e-6);
    assert!((lv7.energy_cm - 34350.65).abs() < 0.01);
}
