use fugu::angular::u_jj_to_fj_matrix;
use fugu::constants::{StateSpec, CM_TO_GHZ};
use fugu::{
    core_polarization_quantum_defect, load_atom, DivalentAtom, HyperfineMqdtAtom,
    HyperfinePairConfig,
};

#[test]
fn test_yb174_high_l_energies_defects_and_g_factors() {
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
fn test_yb171_high_l_energies_and_pf_mixing() {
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
fn test_sr_high_l_spectra_and_core_polarization() {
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
fn test_yb173_hyperfine_spectra_and_pair_interaction() {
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
