use fugu::constants::{CM_TO_GHZ, C_SI};
use fugu::uncertainty::divalent_magic_unc;
use fugu::{load_atom, DivalentAtom, HyperfineMqdtAtom, StateSpec};

#[test]
fn test_sr88_5snd_perturber_amplitudes_and_4d_4f_decay() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();

    // 5s17d 3D2 and 5s20d 1D2 must carry nonzero signed closed-channel perturber amplitudes
    // so closed-channel decay suppresses their lifetimes from ~6-10 us down to ~0.2-1.1 us.
    for &(n, s) in &[(17, 1), (20, 0)] {
        let lv = sr.level(n, 2, s, 2.0).unwrap();
        assert!(
            !lv.closed_channel_amps.is_empty(),
            "88Sr {n}_{}D2 missing closed_channel_amps",
            2 * s + 1
        );
        let closed_sum: f64 = lv.closed_channel_fractions.iter().sum();
        assert!(
            closed_sum > 1.0e-3,
            "88Sr {n}_{}D2 expected nonzero closed-channel admixture, got {closed_sum:.3e}",
            2 * s + 1
        );
    }

    // 88Sr 5s4d 3D3 - 5s4f 3F4 decay rate vs NIST (3.8e7 s^-1; previously +471% off).
    let d3 = sr.level(4, 2, 1, 3.0).unwrap();
    let f4 = sr.level(4, 3, 1, 4.0).unwrap();
    let tr = sr.compute_single_photon_drive(&d3, &f4, "e1", None);
    let rel = (tr.einstein_a_s_inv - 3.8e7).abs() / 3.8e7;
    assert!(
        rel < 0.40,
        "88Sr 4_3D3-4_3F4 Einstein A = {:.3e} s^-1 vs NIST 3.8e7 ({:.1}%)",
        tr.einstein_a_s_inv,
        100.0 * rel
    );
}

#[test]
fn test_sr87_5snd_hyperfine_separations_match_ding2018() {
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();
    let resolve = |label: &str| {
        let spec = StateSpec::parse(label).unwrap();
        sr87.level_resolved(&spec)
            .unwrap_or_else(|e| panic!("failed to resolve 87Sr {label}: {e}"))
            .energy_cm
    };

    // Ding et al., Phys. Rev. A 98, 042505 (2018), Table II: all 5s50d and 5s60d splittings
    // plus high-n 5s97d/5s98d lines referenced to 5s98s 3S1 F=11/2.
    let checks: &[(&str, &str, f64, f64)] = &[
        ("50_3D1_F7/2", "50_3D1_F9/2", -295.60, 10.0),
        ("50_3D2_F11/2", "50_3D1_F9/2", 439.39, 10.0),
        ("50_3D2_F9/2", "50_3D2_F7/2", 118.91, 10.0),
        ("50_3D1_F11/2", "50_3D2_F7/2", 269.12, 15.0),
        ("50_3D3_F11/2", "50_3D3_F9/2", -890.64, 15.0),
        ("60_3D1_F7/2", "60_3D1_F9/2", -183.64, 15.0),
        ("60_3D2_F11/2", "60_3D1_F9/2", 277.34, 15.0),
        ("60_3D2_F7/2", "60_3D2_F9/2", -79.40, 15.0),
        ("60_3D3_F11/2", "60_3D2_F9/2", 71.37, 20.0),
        ("60_3D1_F11/2", "60_3D3_F9/2", -626.40, 25.0),
        ("60_3D3_F7/2", "60_3D3_F9/2", 526.18, 20.0),
        ("97_3D1_F11/2", "98_3S1_F11/2", 2707.6, 20.0),
        ("97_1D2_F11/2", "98_3S1_F11/2", 3785.0, 20.0),
        ("98_3D2_F11/2", "98_3S1_F11/2", 5512.0, 20.0),
        ("98_3D3_F13/2", "98_3S1_F11/2", 6756.0, 20.0),
    ];

    for &(upper, lower, ref_mhz, tol_mhz) in checks {
        let got_mhz = (resolve(upper) - resolve(lower)) * CM_TO_GHZ * 1000.0;
        assert!(
            got_mhz * ref_mhz > 0.0,
            "87Sr {upper} - {lower} sign flip: got {got_mhz:+.2} MHz vs exp {ref_mhz:+.2} MHz"
        );
        let diff = (got_mhz - ref_mhz).abs();
        assert!(
            diff < tol_mhz,
            "87Sr {upper} - {lower}: got {got_mhz:+.2} MHz vs exp {ref_mhz:+.2} MHz (diff {diff:.2} >= {tol_mhz:.1} MHz)"
        );
    }
}

#[test]
fn test_yb_stark_polarizabilities_preserve_sign_and_accuracy() {
    // 174Yb 6s31s and 6s32s 3S1 (mj=0) vs Peper et al., PRX 15, 011009 (2025)
    let yb174 = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    for &(n, exp_alpha) in &[(31usize, 29.90_f64), (32usize, 83.40_f64)] {
        let res = yb174.compute_stark_map(n, 0, 1, 1.0, 0.0, 0.0, 0.5, 4, 3, 2).unwrap();
        let got = res.alpha_dc_mhz_per_vcm2;
        assert!(
            got * exp_alpha > 0.0,
            "174Yb {n}_3S1 (mj=0) Stark sign flip: got {got:+.3} vs exp {exp_alpha:+.2}"
        );
        let rel = (got - exp_alpha).abs() / exp_alpha.abs();
        assert!(
            rel < 0.06,
            "174Yb {n}_3S1 (mj=0) Stark alpha = {got:+.3} vs exp {exp_alpha:+.2} ({:.1}%)",
            100.0 * rel
        );
    }

    // 171Yb S F=1/2 nu=31.5144948 and 31.7152997 vs Peper 2025 Table S27 MQDT (-63.5 and +31.8;
    // the printed exp column in Table S27 swapped those two rows).
    let yb171 = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    for &(nu, ref_mqdt) in &[(31.5144948_f64, -63.5_f64), (31.7152997_f64, 31.8_f64)] {
        let lv = yb171.find_level(0, 0.5, Some(nu), 31).unwrap();
        let res = yb171.compute_stark_map(&lv, 0.5, 0.0, 0.5, 4, 3).unwrap();
        let got = res.alpha_dc_mhz_per_vcm2;
        assert!(
            got * ref_mqdt > 0.0,
            "171Yb nu={nu} Stark sign flip: got {got:+.3} vs MQDT {ref_mqdt:+.2}"
        );
        let rel = (got - ref_mqdt).abs() / ref_mqdt.abs();
        assert!(
            rel < 0.02,
            "171Yb nu={nu} Stark alpha = {got:+.3} vs MQDT {ref_mqdt:+.2} ({:.2}%)",
            100.0 * rel
        );
    }
}

#[test]
fn test_yb171_clock_magic_wavelength_brackets_nemitz2019() {
    let yb = DivalentAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let (wl_nm, _) = yb.clock_magic_wavelength_nm().unwrap();
    let unc = divalent_magic_unc();

    // Nemitz et al., Metrologia 56, 045005 (2019): 394,798,261.06(1.37) MHz
    let nu_exp_mhz = 394_798_261.06_f64;
    let wl_exp_nm = (C_SI * 1.0e3) / nu_exp_mhz;
    let nu_calc_mhz = (C_SI * 1.0e3) / wl_nm;
    let diff_nm = (wl_nm - wl_exp_nm).abs();
    let diff_mhz = (nu_calc_mhz - nu_exp_mhz).abs();

    assert!(
        diff_nm < 0.5 * unc.wavelength_nm_unc,
        "171Yb magic wavelength {wl_nm:.6} nm vs Nemitz 2019 {wl_exp_nm:.6} nm (|dlambda|={diff_nm:.6} nm, unc={:.4} nm)",
        unc.wavelength_nm_unc
    );
    assert!(
        diff_mhz < 1500.0,
        "171Yb magic frequency {nu_calc_mhz:.2} MHz vs Nemitz 2019 {nu_exp_mhz:.2} MHz (|dnu|={diff_mhz:.1} MHz)"
    );
}
