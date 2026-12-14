use fugu::{load_atom, DivalentAtom, HyperfineMqdtAtom, StateSpec};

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
fn test_sr87_5snd_hyperfine_labels_resolve_uniquely_from_low_to_high_n() {
    let sr87_data = load_atom("87Sr").unwrap();
    let sr87_div = DivalentAtom::new(sr87_data.clone()).unwrap();
    let sr87 = HyperfineMqdtAtom::new(sr87_data).unwrap();

    // Low-n across the 4d6s perturber (including single-channel F=15/2 11_3D3 & 13_3D3),
    // through the K-matrix -> Ding (2018) blend window [25, 35], up to high-n 5s97d/5s98d.
    let labels = [
        "11_1D2_F9/2",
        "11_3D1_F7/2",
        "11_3D2_F9/2",
        "11_3D3_F15/2",
        "12_3D2_F9/2",
        "12_3D3_F15/2",
        "13_3D3_F15/2",
        "14_3D3_F15/2",
        "15_1D2_F9/2",
        "15_3D2_F9/2",
        "20_3D3_F15/2",
        "30_3D3_F15/2",
        "35_3D2_F9/2",
        "50_3D2_F9/2",
        "60_3D3_F11/2",
        "97_1D2_F13/2",
        "98_3D3_F13/2",
    ];

    for label in labels {
        let spec = StateSpec::parse(label).unwrap();
        let lv = sr87
            .level_resolved(&spec)
            .unwrap_or_else(|e| panic!("failed to resolve 87Sr {label}: {e}"));
        let centroid = sr87_div.level(spec.n, spec.l, spec.s as usize, spec.j).unwrap();
        assert!(lv.energy_cm.is_finite() && lv.nu > 8.0);
        // At low n (n <= 35), hyperfine shift is small compared to Rydberg spacing so the
        // resolved root must stay tightly anchored to the K-matrix centroid.
        if spec.n <= 35 {
            assert!(
                (lv.nu - centroid.nu).abs() < 0.08,
                "87Sr {label}: nu={:.5} drifted from K-matrix centroid {:.5}",
                lv.nu,
                centroid.nu
            );
        }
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
