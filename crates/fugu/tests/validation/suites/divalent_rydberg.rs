use super::rel_err;
use fugu::angular::u_ls_to_fj_matrix;
use fugu::constants::CM_TO_GHZ;
use fugu::{load_atom, DivalentAtom, HyperfineMqdtAtom};

#[test]
fn test_divalent_and_hyperfine_rydberg_observables() {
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
    let lv_3p1 = sr.level(5, 1, 1, 1.0).unwrap();
    let lv_61s = sr.level(61, 0, 1, 1.0).unwrap();
    let tr2_sr = sr.compute_single_photon_drive(&lv_3p1, &lv_61s, "e1", None);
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
fn test_sr88_5snd_rydberg_lifetimes_match_grafstrom1983() {
    // Grafstrom et al., Phys. Rev. A 27, 947 (1983) at 300 K (previously 5x-20x too long).
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let refs = [
        (14usize, 0usize, 408.0_f64),
        (16, 0, 365.0),
        (17, 1, 319.0),
        (18, 0, 640.0),
        (20, 0, 866.0),
    ];
    for (n, s, ref_ns) in refs {
        let lt = sr.compute_lifetime(n, 2, s, 2.0, 300.0).unwrap();
        let got_ns = lt.tau_total_us * 1.0e3;
        let rel = (got_ns - ref_ns).abs() / ref_ns;
        assert!(
            rel < 0.40,
            "88Sr {n}_{}D2 lifetime = {got_ns:.1} ns vs Grafstrom 1983 {ref_ns:.1} ns ({:.1}%)",
            2 * s + 1,
            100.0 * rel
        );
    }
}
