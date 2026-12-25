use fugu::hyperfine_mqdt::{FanoMqdtSpec, FjOpenChannel};
use fugu::{load_atom, DivalentAtom, HyperfineMqdtAtom, Mat, Method, StateSpec};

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
        let open_norm2 = lv98.ls_singlet_amp.powi(2) + lv98.ls_triplet_amp.powi(2);
        let closed_sum: f64 = lv98.closed_channel_fractions.iter().sum();
        assert!(
            (open_norm2 - lv98.open_channel_fraction).abs() < 1.0e-12
                && (open_norm2 + closed_sum - 1.0).abs() < 1.0e-12,
            "MQDT channel amplitudes must conserve total probability: open={open_norm2}, Z_o^2={}, closed={closed_sum}",
            lv98.open_channel_fraction
        );
    }
}

#[test]
fn test_sr87_5snd_domain_bounds_and_downstream_error_propagation() {
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();

    // Above the 4d6s perturber (nu >= 22, including near-boundary n=25), Ding (2018) 5snd resolves cleanly.
    for label in ["25_3D3_F15/2", "26_1D2_F9/2", "50_3D2_F9/2", "97_1D2_F13/2"] {
        let spec = StateSpec::parse(label).unwrap();
        let lv = sr87
            .level_resolved(&spec)
            .unwrap_or_else(|e| panic!("failed to resolve 87Sr {label}: {e}"));
        assert!(lv.energy_cm.is_finite() && lv.nu >= 22.0);
    }

    // Valid near-boundary D root found by series_nu(22..23) must also resolve via find_level.
    let edge = sr87.series_nu(2, 4.5, 22.0, 23.0).unwrap();
    assert!(!edge.is_empty());
    let lv_edge = sr87.find_level(2, 4.5, Some(edge[0].nu), 22).unwrap();
    assert!((lv_edge.nu - edge[0].nu).abs() < 1.0e-9);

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

    // Direct solve_range on the built-in 87Sr D model must not expose spurious roots below nu = 22,
    // even if a caller mutates or appends a trailing zero coefficient to mu_polys.
    let mut d_model = sr87.build_model(2, 4.5).unwrap();
    assert_eq!(d_model.min_nu, Some(22.0));
    d_model.mu_polys[0].push(0.0);
    assert!(
        d_model.solve_range("87Sr", 8.0, 9.0, 0.004).is_empty(),
        "direct solve_range exposed spurious low-n 87Sr D roots after redundant poly edit"
    );

    // Downstream Stark solver must propagate the 87Sr D-series domain error rather than silently
    // dropping the D manifold when dn extends nu_lo below 22.
    let p_edge = sr87.series_nu(1, 4.5, 25.0, 25.3).unwrap().into_iter().next().unwrap();
    let stark_ok = sr87.compute_stark_map(&p_edge, 0.5, 0.0, 0.1, 2, 2).unwrap();
    assert!(stark_ok.alpha_dc_mhz_per_vcm2.is_finite());
    let stark_err = sr87
        .compute_stark_map(&p_edge, 0.5, 0.0, 0.1, 2, 3)
        .expect_err("expected Stark domain error when dn=3 reaches nu < 22 D states")
        .to_string();
    assert!(stark_err.contains("4d6s perturber"), "unexpected Stark error: {stark_err}");
    // When magnetic projection selection rules exclude the D manifold completely (F = m_F = 17/2
    // on an 87Sr F state, where every D state has F' <= 15/2), Stark must succeed even if nu_lo < 22.
    let f17_2 = sr87.series_nu(3, 8.5, 23.7, 24.0).unwrap().into_iter().next().unwrap();
    let stark_stretched = sr87.compute_stark_map(&f17_2, 8.5, 0.0, 0.1, 2, 2).unwrap();
    assert!(stark_stretched.alpha_dc_mhz_per_vcm2.is_finite());
}

#[test]
fn test_sr87_5snd_adjacent_n_windows_are_disjoint() {
    let sr87 = HyperfineMqdtAtom::new(load_atom("87Sr").unwrap()).unwrap();
    // Resolved adjacent principal quantum numbers must yield strictly distinct, ordered roots.
    let mut prev: Option<(usize, f64)> = None;
    for n in [97usize, 98, 105, 106] {
        let spec = StateSpec::parse(&format!("{n}_3D2_F7/2")).unwrap();
        let lv = sr87
            .level_resolved(&spec)
            .unwrap_or_else(|e| panic!("expected 87Sr {n}_3D2_F7/2 to resolve cleanly: {e}"));
        if let Some((prev_n, prev_nu)) = prev {
            assert!(
                lv.nu > prev_nu + 0.5,
                "87Sr {n}_3D2_F7/2 (nu={:.6}) did not advance past {prev_n}_3D2_F7/2 (nu={:.6})",
                lv.nu,
                prev_nu
            );
        }
        prev = Some((n, lv.nu));
    }

    // Where the 5 GHz ionic core HFS exceeds the Voronoi half-window (108/109 3D2 F7/2),
    // both labels must explicitly reject ambiguity rather than colliding on the same root.
    for n in [108usize, 109] {
        let spec = StateSpec::parse(&format!("{n}_3D2_F7/2")).unwrap();
        let err = sr87
            .level_resolved(&spec)
            .expect_err(&format!("expected threshold-window rejection for 87Sr {n}_3D2_F7/2"))
            .to_string();
        assert!(
            err.contains("isolated principal-n window") || err.contains("matching roots"),
            "unexpected rejection for {n}_3D2_F7/2: {err}"
        );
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

    // 173Yb D-series must NOT inherit 87Sr's nu >= 22 perturber cutoff.
    let yb173 = HyperfineMqdtAtom::new(load_atom("173Yb").unwrap()).unwrap();
    assert_eq!(yb173.build_model(2, 2.5).unwrap().min_nu, None);
    let yb173_d = yb173.series_nu(2, 2.5, 18.0, 21.0).unwrap();
    assert!(!yb173_d.is_empty(), "173Yb D-series below nu = 22 must remain populated");
}

fn assert_sr87_low_n_d_decay_channels(label: &str) {
    let data = load_atom("87Sr").unwrap();
    let sr87 = HyperfineMqdtAtom::new(data).unwrap();
    let lv = sr87.level_resolved(&StateSpec::parse(label).unwrap()).unwrap();
    let lt = sr87
        .compute_lifetime(&lv, 300.0)
        .unwrap_or_else(|e| panic!("87Sr {label} lifetime failed: {e}"));
    assert!(
        lt.tau_radiative_us > 1.0 && lt.tau_radiative_us.is_finite(),
        "87Sr {label} unexpected tau_rad = {}",
        lt.tau_radiative_us
    );
    assert!(
        lt.tau_total_us > 0.5 && lt.tau_total_us < lt.tau_radiative_us,
        "87Sr {label} 300K BBR should shorten lifetime: total={} vs rad={}",
        lt.tau_total_us,
        lt.tau_radiative_us
    );
    // Low-lying 4d anchors (> 700 THz) must contribute with StoredCatalog provenance and distinct labels.
    let d4_labels: Vec<&str> = lt
        .top_channels
        .iter()
        .filter(|c| {
            c.kind == "spontaneous"
                && c.final_state.starts_with("4_")
                && c.final_state.contains("D")
                && c.frequency_ghz > 700_000.0
                && c.energy_methods.contains(&Method::StoredCatalog)
        })
        .map(|c| c.final_state.as_str())
        .collect();
    assert!(
        !d4_labels.is_empty(),
        "87Sr {label} lifetime missing StoredCatalog 4d radiative decay channels (> 700 THz)"
    );
    let unique_d4: std::collections::BTreeSet<&str> = d4_labels.iter().copied().collect();
    assert_eq!(
        unique_d4.len(),
        d4_labels.len(),
        "87Sr {label} 4d decay channel labels must be distinct, got {d4_labels:?}"
    );
    // 5d coupled-MQDT channels (~300-340 THz) must also contribute with TwoElectronMqdt provenance.
    assert!(
        lt.top_channels.iter().any(|c| {
            c.kind == "spontaneous"
                && c.final_state.starts_with("5_")
                && c.final_state.contains("D")
                && (290_000.0..=360_000.0).contains(&c.frequency_ghz)
                && c.energy_methods.contains(&Method::TwoElectronMqdt)
        }),
        "87Sr {label} lifetime missing TwoElectronMqdt 5d radiative decay channels"
    );
}

#[test]
fn test_sr87_p_lifetime_includes_low_n_divalent_d_channels() {
    let data = load_atom("87Sr").unwrap();
    let div = DivalentAtom::new(data).unwrap();
    // Both 5s5d J=2 levels must resolve in the six-channel coupled D2 ladder (nu ~ 3.1-3.3).
    let d5_1d2 = div.level(5, 2, 0, 2.0).unwrap();
    let d5_3d2 = div.level(5, 2, 1, 2.0).unwrap();
    assert!(d5_1d2.nu > 2.8 && d5_1d2.nu < 3.5 && d5_3d2.nu > 2.8 && d5_3d2.nu < 3.5);
    assert_sr87_low_n_d_decay_channels("30_3P1_F9/2");
}

#[test]
fn test_sr87_f_lifetime_includes_low_n_divalent_d_channels() {
    assert_sr87_low_n_d_decay_channels("30_1F3_F9/2");
}

#[test]
fn test_sr87_lifetime_rejects_incomplete_low_n_d_manifold() {
    let mut data = load_atom("87Sr").unwrap();
    data.mqdt.as_mut().unwrap().single_series.remove("3D3");
    let sr87 = HyperfineMqdtAtom::new(data).unwrap();
    let lv = sr87.level_resolved(&StateSpec::parse("30_3P1_F9/2").unwrap()).unwrap();
    let err = sr87.compute_lifetime(&lv, 300.0).unwrap_err();
    assert!(
        err.to_string().contains("incomplete low-n D decay manifold"),
        "expected incomplete low-n D manifold error, got: {err}"
    );
}

#[test]
fn test_custom_fano_mqdt_spec_explicit_min_nu() {
    let mut spec = FanoMqdtSpec {
        l: 2,
        f: 7.5,
        i_nuc: 4.5,
        r_mu_cm: 109737.0,
        e_ref_cm: 50000.0,
        thresholds_cm: vec![50000.0],
        u_base: Mat::<f64>::identity(1, 1),
        open_channels: vec![FjOpenChannel { idx: 0, fc: 5.0, lr: 2, jr: 2.5 }],
        // Explicit min_nu: None must allow custom models to solve below nu = 22.
        mu_polys: vec![vec![0.25, 0.0, -1500.0]],
        rotations: vec![],
        singlet_alpha_indices: vec![],
        triplet_alpha_indices: vec![0],
        min_nu: None,
    };
    let levels = spec.solve_range("custom", 19.5, 20.5, 0.01);
    assert_eq!(levels.len(), 1);
    let mu_expected = 0.25 - 1500.0 / levels[0].nu.powi(4);
    assert!(((levels[0].nu + mu_expected) - 20.0).abs() < 1.0e-7, "got nu={}", levels[0].nu);

    spec.min_nu = Some(22.0);
    assert!(spec.solve_range("custom", 19.5, 20.5, 0.01).is_empty());
}
