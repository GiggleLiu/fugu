use fugu::hyperfine_mqdt::{FanoMqdtSpec, FjOpenChannel};
use fugu::{load_atom, DivalentAtom, HyperfineMqdtAtom, Mat, StateSpec};

#[test]
fn test_divalent_high_n_asymptotic_continuation_invariants() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let r_mu = sr.data.r_mu_cm.value;

    for &(s, j) in &[(0usize, 2.0_f64), (1, 1.0), (1, 2.0), (1, 3.0)] {
        let lv97 = sr.level(97, 2, s, j).unwrap();
        let lv98 = sr.level(98, 2, s, j).unwrap();
        assert!(
            lv98.energy_cm > lv97.energy_cm,
            "binding energy must decrease monotonically with n"
        );
        assert!(
            (lv98.nu - lv97.nu - 1.0).abs() < 1.0e-3,
            "asymptotic continuation should preserve Delta nu = 1: got {}",
            lv98.nu - lv97.nu
        );
        let eb_expected = r_mu / (lv98.nu * lv98.nu);
        assert!(
            (lv98.binding_energy_cm - eb_expected).abs() < 1.0e-10,
            "binding energy mismatch: {} vs {eb_expected}",
            lv98.binding_energy_cm
        );
        let norm = lv98.ls_singlet_amp.hypot(lv98.ls_triplet_amp);
        assert!((norm - 1.0).abs() < 1.0e-12, "open LS amplitudes must be unit-normalized: {norm}");
    }
}

#[test]
fn test_sr87_5snd_resolves_asymptotic_domain_and_rejects_perturber_domain() {
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();

    // Above the 4d6s perturber (nu >= 22, n >= 26), Ding (2018) asymptotic 5snd resolves uniquely.
    for label in [
        "26_1D2_F9/2",
        "26_3D1_F7/2",
        "26_3D2_F9/2",
        "26_3D3_F15/2",
        "35_3D2_F9/2",
        "50_3D2_F9/2",
        "60_3D3_F11/2",
        "97_1D2_F13/2",
        "98_3D3_F13/2",
    ] {
        let spec = StateSpec::parse(label).unwrap();
        let lv = sr87
            .level_resolved(&spec)
            .unwrap_or_else(|e| panic!("failed to resolve 87Sr {label}: {e}"));
        assert!(lv.energy_cm.is_finite() && lv.nu >= 22.0);
    }

    // Inside the 4d6s closed-channel perturber region (nu < 22), the open-channel asymptotic
    // model must refuse loudly instead of returning spurious roots or unphysical amplitudes.
    for label in ["11_3D3_F15/2", "13_3D3_F15/2", "16_3D2_F9/2"] {
        let spec = StateSpec::parse(label).unwrap();
        let err = sr87
            .level_resolved(&spec)
            .expect_err(&format!("expected perturber-domain rejection for 87Sr {label}"))
            .to_string();
        assert!(err.contains("4d6s perturber"), "unexpected error for {label}: {err}");
    }
}

#[test]
fn test_divalent_clock_magic_wavelength_zero_crossing_invariant() {
    for species in ["88Sr", "171Yb"] {
        let atom = DivalentAtom::new(load_atom(species).unwrap()).unwrap();
        let (wl_nm, _) = atom.clock_magic_wavelength_nm().unwrap();
        let (a_g, a_e) = atom.dynamic_polarizability_clock_au(wl_nm).unwrap();
        assert!(a_g > 0.0 && a_g.is_finite(), "{species} magic alpha_1S0={a_g}");
        assert!(
            (a_g - a_e).abs() < 1.0e-4,
            "{species} magic crossing residual |alpha_1S0 - alpha_3P0| = {:.3e} at {wl_nm:.6} nm",
            (a_g - a_e).abs()
        );
        // Polarizability difference must strictly change sign across the magic wavelength.
        let (g_lo, e_lo) = atom.dynamic_polarizability_clock_au(wl_nm - 1.0).unwrap();
        let (g_hi, e_hi) = atom.dynamic_polarizability_clock_au(wl_nm + 1.0).unwrap();
        assert!(
            (g_lo - e_lo) * (g_hi - e_hi) < 0.0,
            "{species} delta-alpha did not cross zero across {wl_nm:.4} nm"
        );
    }
}

#[test]
fn test_yb173_jj_g_manifold_labels_do_not_swap_under_zero_hfs() {
    let data = load_atom("173Yb").unwrap();
    let div = DivalentAtom::new(data.clone()).unwrap();
    let hfs = HyperfineMqdtAtom::with_core_hfs(data, 0.0).unwrap();

    let lv_1g4 = hfs.level_resolved(&StateSpec::parse("40_1G4_F7/2").unwrap()).unwrap();
    let lv_3g3 = hfs.level_resolved(&StateSpec::parse("40_3G3_F7/2").unwrap()).unwrap();
    let cog_1g4 = div.level(40, 4, 0, 4.0).unwrap();
    let cog_3g3 = div.level(40, 4, 1, 3.0).unwrap();

    assert!(
        (lv_1g4.nu - lv_3g3.nu).abs() > 1.0e-4,
        "173Yb 40_1G4_F7/2 and 40_3G3_F7/2 collapsed to the same root"
    );
    assert!(
        (lv_1g4.nu - cog_1g4.nu).abs() < 2.0e-3,
        "173Yb 40_1G4_F7/2 nu={:.6} drifted from G4 centroid {:.6} (3G3 is {:.6})",
        lv_1g4.nu,
        cog_1g4.nu,
        cog_3g3.nu
    );
    assert!(
        (lv_3g3.nu - cog_3g3.nu).abs() < 2.0e-3,
        "173Yb 40_3G3_F7/2 nu={:.6} drifted from 3G3 centroid {:.6} (1G4 is {:.6})",
        lv_3g3.nu,
        cog_3g3.nu,
        cog_1g4.nu
    );
}

#[test]
fn test_custom_fano_mqdt_spec_struct_literal_remains_constructible() {
    let spec = FanoMqdtSpec {
        l: 0,
        f: 0.5,
        i_nuc: 0.5,
        r_mu_cm: 109737.0,
        e_ref_cm: 50000.0,
        thresholds_cm: vec![50000.0],
        u_base: Mat::<f64>::identity(1, 1),
        open_channels: vec![FjOpenChannel { idx: 0, fc: 0.0, lr: 0, jr: 0.5 }],
        mu_polys: vec![vec![0.25]],
        rotations: vec![],
        singlet_alpha_indices: vec![0],
        triplet_alpha_indices: vec![],
    };
    let levels = spec.solve_range("custom", 19.5, 20.5, 0.01);
    assert_eq!(levels.len(), 1);
    assert!((levels[0].nu - 19.75).abs() < 1.0e-9, "got nu={}", levels[0].nu);
}
