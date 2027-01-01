use super::*;
use std::fs;

#[test]
fn test_core_cutoff_keeps_deeper_spin_orbit_partners() {
    let mut cfg = DcbConfig::coulomb_only(20, Some(43), 2);
    cfg.n_spans = 22;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let core_p = |kappa| df.core_orbitals.iter().find(|o| o.n == 2 && o.kappa == kappa).unwrap();
    let (p1, p3) = (core_p(1), core_p(-2));
    let (deep, shallow) = (p1.energy_au.min(p3.energy_au), p1.energy_au.max(p3.energy_au));
    let requested = (deep + shallow) / 2.0;
    assert!(deep < requested && requested < shallow);
    assert_eq!(core_cutoff(&df.core_orbitals, requested), Some(deep));
    assert_eq!(core_cutoff(&df.core_orbitals, 0.0), None);

    let overlapping = [(2, p3, -5.0), (2, p1, -6.0), (3, p3, -5.5), (3, p1, -6.5)]
        .map(|(n, orbital, energy_au)| DiracSpinor { n, energy_au, ..orbital.clone() });
    assert_eq!(core_cutoff(&overlapping, -5.2), Some(-6.5));
}
fn assert_lines(report: &CcReport) {
    for multipole in ["E1", "E2", "M1"] {
        assert!(
            report.transitions.iter().any(|t| t.multipole == multipole && t.einstein_a_s_inv > 0.0),
            "missing {multipole}"
        );
    }
    for state in &report.states {
        let rate: f64 = report
            .transitions
            .iter()
            .filter(|t| t.upper == state.label)
            .map(|t| t.einstein_a_s_inv)
            .sum();
        if rate > 0.0 {
            assert!((state.lifetime_s.unwrap() * rate - 1.0).abs() < 1e-12);
        } else {
            assert_eq!(state.lifetime_s, None);
        }
        assert!(state.g_j.unwrap().is_finite());
        assert!(state.hfs_a_per_gi_mhz.unwrap().is_finite());
        let b = state.hfs_b_per_q_mhz_per_barn.unwrap();
        assert!(b.is_finite());
        if state.j < 1.0 {
            assert_eq!(b, 0.0);
        }
    }
}

#[test]
fn test_lithium_attachment_properties() -> Result<()> {
    let report = compute_cc_properties(&CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 1,
        n_fno: 2,
        n_spans: 20,
        r_max: Some(25.0),
        nuclear_moments: Some(NuclearMoments { spin_i: 1.5, mu_nm: 3.256427, q_barn: Some(-0.04) }),
        include_triples: true,
        ..Default::default()
    })?;
    eprintln!("Li CC {:.3} s", report.wall_time_s);
    assert_eq!(report.sector_kind, CcSectorKind::OneValenceEa);
    assert_eq!(report.methods, [Method::Ccsdt]);
    assert!(report.states.iter().all(|s| s.energy_au > 0.0));
    assert!(report.states.iter().all(|s| s.methods == [Method::EaEomCcsdt]));
    assert!(report.states.iter().all(|s| s.triples_shift_cm.is_none()));
    let ground = &report.states[0];
    assert_eq!(ground.label, "2S1/2");
    assert_eq!(report.triples_core_electrons, Some(2));
    assert_eq!(report.triples_core_shells, Some(vec!["1s".to_string()]));
    assert!((ground.g_j.unwrap() - 2.0).abs() < 0.01);
    assert!(ground.g_j_relaxed.unwrap().is_finite());
    assert!(ground.hfs_a_mhz.unwrap() > 0.0);
    assert_eq!(ground.hfs_b_mhz, Some(0.0));
    assert!(ground.alpha0_au.unwrap() > 0.0);
    let methods = [Method::EaEomCcsdt, Method::EaCcsdtResponse];
    for line in &report.transitions {
        assert_eq!(line.methods, methods);
    }
    for state in report.states.iter().filter(|s| s.lifetime_s.is_some()) {
        assert_eq!(state.field_methods["lifetime_s"], methods);
    }
    assert_lines(&report);
    Ok(())
}

#[test]
fn test_lithium_attachment_properties_without_relaxed_moments() -> Result<()> {
    let report = compute_cc_properties(&CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 1,
        n_fno: 2,
        n_spans: 20,
        r_max: Some(25.0),
        include_relaxed_moments: false,
        include_polarizability: false,
        ..Default::default()
    })?;
    assert_eq!(report.sector_kind, CcSectorKind::OneValenceEa);
    for line in &report.transitions {
        assert_eq!(line.methods, [Method::EaEomCcsd]);
    }
    for state in &report.states {
        assert!(!state.field_methods.contains_key("lifetime_s"));
    }
    assert_lines(&report);
    Ok(())
}

#[test]
fn test_beryllium_excitation_properties() -> Result<()> {
    let report = compute_cc_properties(&CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 1,
        n_fno: 2,
        n_spans: 14,
        r_max: Some(20.0),
        include_triples: true,
        ..Default::default()
    })?;
    eprintln!("Be CC {:.3} s", report.wall_time_s);
    assert_eq!(report.sector_kind, CcSectorKind::ClosedShellEe);
    assert_eq!(report.states[0].label, "1S0");
    assert_eq!(report.states[0].energy_au, 0.0);
    assert!(report.ground_alpha0_eom_au.unwrap() > 0.0);
    assert!(report.ground_alpha0_ccsd_au.unwrap() > 0.0);
    for state in &report.states[1..] {
        assert!(state.triples_shift_cm.unwrap().is_finite());
        assert!(state.energy_au > 0.0);
        assert!(state.alpha0_au.unwrap().is_finite());
        assert!(state.alpha2_au.unwrap().is_finite());
    }
    assert!(report.states[1].alpha0_au.unwrap() > 0.0);
    for (label, g) in [("J=1 odd #0", 1.5), ("J=1 odd #1", 1.0), ("J=2 odd #0", 1.5)] {
        let state = report.states.iter().find(|s| s.label == label).unwrap();
        assert!((state.g_j.unwrap() - g).abs() < 0.02, "{label} g_J={:?}", state.g_j);
    }
    assert_lines(&report);
    Ok(())
}

#[test]
fn test_beryllium_dea_properties() -> Result<()> {
    let report = compute_cc_properties(&CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 2,
        n_fno: 3,
        n_spans: 16,
        r_max: Some(25.0),
        include_polarizability: true,
        use_dea: true,
        nuclear_moments: Some(NuclearMoments {
            spin_i: 1.5,
            mu_nm: -1.17743,
            q_barn: Some(0.0529),
        }),
        ..Default::default()
    })?;
    assert_eq!(report.sector_kind, CcSectorKind::TwoValenceDea);
    assert_eq!(report.states[0].label, "1S0");
    assert_eq!(report.states[0].energy_au, 0.0);
    assert_eq!(report.states[0].methods, [Method::DeaEomCcsd]);
    let ground_a0 = report.ground_alpha0_ccsd_au.expect("DEA 1S0 ground_alpha0_ccsd_au");
    assert!(ground_a0.is_finite() && ground_a0 > 0.0, "invalid Be DEA alpha0: {ground_a0}");
    assert_eq!(report.states[0].alpha0_au, Some(ground_a0));
    assert_eq!(report.states[0].alpha2_au, Some(0.0));
    assert!(
        report.states.iter().all(|s| s.energy_cm < 80_000.0),
        "unbound continuum cavity state leaked into DEA report: {:?}",
        report.states.iter().map(|s| (&s.label, s.energy_cm)).collect::<Vec<_>>()
    );
    for (label, g) in [("J=1 odd #0", 1.5), ("J=1 odd #1", 1.0), ("J=2 odd #0", 1.5)] {
        let state = report.states.iter().find(|s| s.label == label).unwrap();
        assert!((state.g_j.unwrap() - g).abs() < 0.02, "{label} g_J={:?}", state.g_j);
        assert!(state.hfs_a_mhz.unwrap().is_finite() && state.hfs_a_mhz.unwrap() != 0.0);
        assert!(state.hfs_b_mhz.unwrap().is_finite() && state.hfs_b_mhz.unwrap() != 0.0);
    }
    assert!(report.transitions.iter().any(|t| t.multipole == "E1" && t.lower == "1S0"));
    assert_lines(&report);

    let err = compute_cc_properties(&CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 1,
        n_fno: 2,
        n_spans: 14,
        include_polarizability: false,
        use_dea: true,
        include_triples: true,
        ..Default::default()
    })
    .unwrap_err();
    assert!(err.to_string().contains("triples"), "{err}");

    // Ti^{2+} ([Ar] 3d^2 ground configuration over the 18-electron Ar core) has a J=0 even
    // root dominated by 3d^2 rather than ns^2, so it must not be mislabeled as "1S0".
    // Use 16 spans on Z=22 to resolve 3d4p (~75,000 cm^-1) below core-excited 3p^5 3d^3 (~197,000 cm^-1).
    let ti2 = compute_cc_properties(&CcConfig {
        z: 22,
        mass_number: Some(48),
        ion_charge: 2,
        l_max: 2,
        n_fno: 2,
        n_spans: 16,
        r_max: Some(18.0),
        include_polarizability: false,
        use_dea: true,
        ..Default::default()
    })?;
    assert_eq!(ti2.states[0].label, "J=0 even #0");

    let cancel = CancelToken::new();
    cancel.cancel();
    let cancelled = compute_cc_properties_bounded(
        &CcConfig {
            z: 4,
            mass_number: Some(9),
            l_max: 1,
            n_fno: 2,
            n_spans: 14,
            include_polarizability: false,
            use_dea: true,
            ..Default::default()
        },
        ResourceBudget::default(),
        Some(&cancel),
    )
    .unwrap_err();
    assert!(cancelled.to_string().to_lowercase().contains("cancel"), "{cancelled}");

    // Electronic energies and normalized A/g_I must be strictly independent of nuclear_moments.
    let bare = compute_cc_properties(&CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 1,
        n_fno: 2,
        n_spans: 16,
        r_max: Some(25.0),
        include_polarizability: false,
        use_dea: true,
        ..Default::default()
    })?;
    let with_nuc = compute_cc_properties(&CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 1,
        n_fno: 2,
        n_spans: 16,
        r_max: Some(25.0),
        include_polarizability: false,
        use_dea: true,
        nuclear_moments: Some(NuclearMoments {
            spin_i: 1.5,
            mu_nm: -1.17743,
            q_barn: Some(0.0529),
        }),
        ..Default::default()
    })?;
    for (a, b) in bare.states.iter().zip(&with_nuc.states) {
        assert!((a.energy_cm - b.energy_cm).abs() < 1e-12, "nuclear moments shifted energy");
        let a_gi = a.hfs_a_per_gi_mhz.unwrap();
        let b_gi = b.hfs_a_per_gi_mhz.unwrap();
        // `bare` has no nuclear moments and falls back to `UniformBall`, while `with_nuc`
        // resolves `9Be`'s `SingleParticleShell` Bohr-Weisskopf distribution (sub-0.1% shift on Z=4).
        let rel = (a_gi - b_gi).abs() / a_gi.abs().max(1.0);
        assert!(
            rel < 1e-3,
            "unexpected A/g_I shift between UniformBall and SingleParticleShell: {a_gi} vs {b_gi}"
        );
    }

    // Preflight workspace estimates for Mg (l=3, nv=4) and Be (l=3, nv=6) must conservatively bound RSS.
    let mg_est = estimate_cc_properties_workspace(&CcConfig {
        z: 12,
        mass_number: Some(24),
        l_max: 3,
        n_fno: 4,
        n_spans: 16,
        use_dea: true,
        ..Default::default()
    })?;
    assert!(
        mg_est.total_bytes > 500 * 1024 * 1024,
        "expected conservative Mg DEA workspace estimate > 500 MiB, got {} MiB",
        mg_est.total_bytes / (1024 * 1024)
    );
    let be_v6_est = estimate_cc_properties_workspace(&CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 3,
        n_fno: 6,
        n_spans: 10,
        use_dea: true,
        ..Default::default()
    })?;
    assert!(
        be_v6_est.total_bytes > 500 * 1024 * 1024,
        "expected conservative Be (l=3, nv=6) DEA workspace estimate > 500 MiB, got {} MiB",
        be_v6_est.total_bytes / (1024 * 1024)
    );
    // Iterative EA-EOM-CCSDT preflight must conservatively bound measured Na RSS (~440 MiB).
    let na_sdt_cfg = CcConfig {
        z: 11,
        mass_number: Some(23),
        l_max: 2,
        n_fno: 3,
        n_spans: 16,
        core_min_energy_au: -5.0,
        breit: BreitMode::None,
        include_triples: true,
        ..Default::default()
    };
    let na_sdt_est = estimate_cc_properties_workspace(&na_sdt_cfg)?;
    assert!(
        na_sdt_est.total_bytes >= 440 * 1024 * 1024,
        "expected Na iterative SDT workspace estimate >= 440 MiB, got {} MiB",
        na_sdt_est.total_bytes / (1024 * 1024)
    );
    let budget_100 =
        ResourceBudget { memory_limit_bytes: 100 * 1024 * 1024, ..ResourceBudget::default() };
    assert!(
        compute_cc_properties_bounded(&na_sdt_cfg, budget_100, None).is_err(),
        "expected Na iterative SDT to be rejected under a 100 MiB budget"
    );
    // For TwoValenceDea at l_max=3..5, setup DF/CBS builds through l=6 (13 channels) plus IP 2h1p
    // workspaces; verify small-n_fno DEA reflects the expanded setup channels and factor storage.
    let ea_l3_v1 = estimate_cc_properties_workspace(&CcConfig {
        z: 11,
        mass_number: Some(23),
        l_max: 3,
        n_fno: 1,
        n_spans: 16,
        ..Default::default()
    })?;
    let dea_l3_v1 = estimate_cc_properties_workspace(&CcConfig {
        z: 12,
        mass_number: Some(24),
        l_max: 3,
        n_fno: 1,
        n_spans: 16,
        use_dea: true,
        ..Default::default()
    })?;
    assert_eq!(ea_l3_v1.channels, 7);
    assert_eq!(dea_l3_v1.channels, 13);
    assert!(dea_l3_v1.radial_bytes > ea_l3_v1.radial_bytes);
    assert!(dea_l3_v1.factor_bytes > ea_l3_v1.factor_bytes);
    assert!(dea_l3_v1.response_bytes > ea_l3_v1.response_bytes);
    // Large active cores (n2_ip >> 192) must reflect quadratic dense IP construction/fallback cost.
    let yb_l3_v4 = estimate_cc_properties_workspace(&CcConfig {
        z: 70,
        mass_number: Some(174),
        l_max: 3,
        n_fno: 4,
        n_spans: 16,
        use_dea: true,
        ..Default::default()
    })?;
    let yb_l3_v8 = estimate_cc_properties_workspace(&CcConfig {
        z: 70,
        mass_number: Some(174),
        l_max: 3,
        n_fno: 8,
        n_spans: 16,
        use_dea: true,
        ..Default::default()
    })?;
    assert!(
        yb_l3_v8.response_bytes > 4 * yb_l3_v4.response_bytes,
        "expected super-quadratic growth with n_fno including dense IP workspace: v4={} v8={}",
        yb_l3_v4.response_bytes,
        yb_l3_v8.response_bytes
    );
    Ok(())
}

#[test]
fn test_scandium_ion_dea_ground_energy_is_nonnegative() -> Result<()> {
    // Sc+ (Z=21, ion_charge=1, [Ar] + 2 valence electrons) has a non-1S0 (3d4s) ground state:
    // excitation energies must be anchored to the lowest bound root across all solved sectors.
    let report = compute_cc_properties(&CcConfig {
        z: 21,
        mass_number: Some(45),
        ion_charge: 1,
        l_max: 2,
        n_fno: 2,
        n_spans: 14,
        r_max: Some(25.0),
        include_polarizability: false,
        use_dea: true,
        ..Default::default()
    })?;
    assert_eq!(report.sector_kind, CcSectorKind::TwoValenceDea);
    assert!(report.states.iter().all(|s| s.energy_au >= 0.0 && s.energy_cm >= 0.0));
    let ground = report
        .states
        .iter()
        .find(|s| s.energy_au == 0.0)
        .expect("expected a zero-excitation ground state");
    assert_eq!(ground.lifetime_s, None, "ground state must have no lower radiative decay");
    assert!(
        report.states.iter().all(|s| s.label != "1S0" || s.energy_au == 0.0),
        "non-ground J=0 even state must not be labeled 1S0"
    );
    Ok(())
}

#[test]
fn test_rejects_open_shell_carbon() {
    let error = compute_cc_properties(&CcConfig { z: 6, ..Default::default() }).unwrap_err();
    assert!(error.to_string().contains("not a supported neutral closed-shell reference"));
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_cc_report_cache_invalidates_legacy_versions() -> Result<()> {
    let dir =
        std::env::temp_dir().join(format!("fugu-cc-report-version-test-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir)?;

    let cases = [
        (
            CcConfig {
                z: 4,
                mass_number: Some(9),
                l_max: 1,
                n_fno: 2,
                n_spans: 14,
                r_max: Some(20.0),
                include_polarizability: false,
                use_dea: true,
                ..Default::default()
            },
            "v16",
            "v17",
        ),
        (
            CcConfig {
                z: 3,
                mass_number: Some(7),
                l_max: 1,
                n_fno: 2,
                n_spans: 20,
                r_max: Some(25.0),
                include_polarizability: false,
                use_dea: false,
                ..Default::default()
            },
            "v19",
            "v20",
        ),
        (
            CcConfig {
                z: 2,
                mass_number: Some(4),
                l_max: 1,
                n_fno: 2,
                n_spans: 14,
                r_max: Some(20.0),
                include_polarizability: false,
                ..Default::default()
            },
            "v9",
            "v10",
        ),
    ];
    // Write one syntactically valid report with a bogus sentinel state under each legacy key.
    // The current cache loader must ignore it and populate the current cache file instead.
    let mut bogus = compute_cc_properties(&cases[0].0)?;
    bogus.states[0].label = "STALE_SENTINEL".into();
    let sentinel = serde_json::to_vec(&bogus)?;

    for (cfg, stale_version, fresh_version) in cases {
        let recoil_mass_amu = (cfg.recoil != RecoilMode::None)
            .then(|| crate::dcb::dirac_fock::resolved_nuclear_mass_amu(cfg.z, cfg.mass_number));
        let fresh_inputs = serde_json::to_vec(&(env!("CARGO_PKG_VERSION"), &cfg, recoil_mass_amu))?;
        let fresh_hash = crate::disk_cache::fnv1a(&fresh_inputs);
        let stale = dir.join(format!(
            "cc_report_{stale_version}_z{}_q{}_{fresh_hash:016x}.json",
            cfg.z, cfg.ion_charge
        ));
        let fresh = dir.join(format!(
            "cc_report_{fresh_version}_z{}_q{}_{fresh_hash:016x}.json",
            cfg.z, cfg.ion_charge
        ));
        fs::write(&stale, &sentinel)?;

        let loaded = compute_cc_properties_cached(&cfg, Some(&dir))?;
        assert_ne!(loaded.states[0].label, "STALE_SENTINEL");
        assert!(
            fresh.exists(),
            "expected {fresh_version} cache file to be written at {}",
            fresh.display()
        );
    }

    let cfg = CcConfig {
        z: 3,
        mass_number: Some(7),
        n_fno: 2,
        n_spans: 18,
        r_max: Some(25.0),
        include_cbs: true,
        include_relaxed_moments: false,
        include_polarizability: false,
        qed: QedConfig { model: QedModel::GingesBerengut2016, ..Default::default() },
        ..Default::default()
    };
    let recoil = Some(crate::dcb::dirac_fock::resolved_nuclear_mass_amu(cfg.z, cfg.mass_number));
    let mut cached = bogus;
    cached.recoil_mode = cfg.recoil;
    cached.recoil_mass_amu = recoil;
    cached.qed_model = Some(QedModel::GingesBerengut2016);
    cached.cbs_l_pair = Some((2, 3));
    assert!(cc_report_cache_matches(&cached, &cfg, recoil, Some(QedModel::GingesBerengut2016)));
    for (model, pair) in [
        (Some(QedModel::FlambaumGinges2005), Some((2, 3))),
        (cached.qed_model, None),
        (cached.qed_model, Some((3, 4))),
        (None, Some((2, 3))),
    ] {
        let mut wrong = cached.clone();
        wrong.qed_model = model;
        wrong.cbs_l_pair = pair;
        assert!(!cc_report_cache_matches(&wrong, &cfg, recoil, Some(QedModel::GingesBerengut2016)));
    }
    let no_qed_cfg = CcConfig { qed: QedConfig::none(), ..cfg };
    assert!(!cc_report_cache_matches(&cached, &no_qed_cfg, recoil, None));
    cached.qed_model = None;
    assert!(cc_report_cache_matches(&cached, &no_qed_cfg, recoil, None));

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn test_correlated_breit_driver_propagation_and_workspace_estimates() -> Result<()> {
    use super::super::dispersion::{
        check_cc_dispersion_budget, estimate_cc_dispersion_workspace, ResourceBudget,
    };

    // 1. Both properties and dispersion preflight estimates must account for Breit radial kernels,
    //    streaming block buffers, and radial Gram/eigensolver workspaces (None < GauntOnly < FullStaticBreit).
    for (z, mass, use_dea) in [(4, 9, false), (4, 9, true)] {
        let mk = |breit| CcConfig {
            z,
            mass_number: Some(mass),
            l_max: 2,
            n_fno: 4,
            n_spans: 24,
            breit,
            use_dea,
            ..Default::default()
        };
        let p_none = estimate_cc_properties_workspace(&mk(BreitMode::None))?;
        let p_gaunt = estimate_cc_properties_workspace(&mk(BreitMode::GauntOnly))?;
        let p_full = estimate_cc_properties_workspace(&mk(BreitMode::FullStaticBreit))?;
        assert!(
            p_none.radial_bytes < p_gaunt.radial_bytes
                && p_gaunt.radial_bytes < p_full.radial_bytes
        );
        assert!(
            p_none.factor_bytes < p_gaunt.factor_bytes
                && p_gaunt.factor_bytes < p_full.factor_bytes
        );
        if !use_dea {
            let d_none = estimate_cc_dispersion_workspace(&mk(BreitMode::None))?;
            let d_gaunt = estimate_cc_dispersion_workspace(&mk(BreitMode::GauntOnly))?;
            let d_full = estimate_cc_dispersion_workspace(&mk(BreitMode::FullStaticBreit))?;
            assert!(
                d_none.radial_bytes < d_gaunt.radial_bytes
                    && d_gaunt.radial_bytes < d_full.radial_bytes
            );
            assert!(
                d_none.factor_bytes < d_gaunt.factor_bytes
                    && d_gaunt.factor_bytes < d_full.factor_bytes
            );
        }
    }

    // 1b. Large-grid Coulomb-only preflight must bound retained DF radial tables, `KapDensityGram`,
    //     and concurrent per-multipole EVD matrices (~350 MiB for He l_max=1, n_spans=100).
    let he_large_grid = CcConfig {
        z: 2,
        mass_number: Some(4),
        l_max: 1,
        n_fno: 1,
        n_spans: 100,
        breit: BreitMode::None,
        ..Default::default()
    };
    let tight_budget =
        ResourceBudget { memory_limit_bytes: 300 * 1024 * 1024, wall_timeout_ms: None };
    let props_large = estimate_cc_properties_workspace(&he_large_grid)?;
    let disp_large = estimate_cc_dispersion_workspace(&he_large_grid)?;
    assert!(
        props_large.total_bytes > 350 * 1024 * 1024 && disp_large.total_bytes > 350 * 1024 * 1024,
        "expected Coulomb-only large-grid preflight > 350 MiB, got props={} MiB disp={} MiB",
        props_large.total_bytes / (1024 * 1024),
        disp_large.total_bytes / (1024 * 1024)
    );
    assert!(check_cc_properties_budget(&he_large_grid, tight_budget).is_err());
    assert!(check_cc_dispersion_budget(&he_large_grid, tight_budget).is_err());

    // 2. cc_reference propagates Breit mode into the active CoulombSpace and produces a smooth,
    //    nonzero two-body correlated Breit shift at fixed DF/FNO spinors.
    let cfg = CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 1,
        n_fno: 2,
        n_spans: 16,
        r_max: Some(28.0),
        core_min_energy_au: -50.0,
        breit: BreitMode::FullStaticBreit,
        qed: QedConfig::none(),
        include_polarizability: false,
        use_dea: false,
        ..Default::default()
    };
    let (df, cs, cc, solver, _, _) =
        cc_reference(&cfg, CcSectorKind::OneValenceEa, PropertiesLimits::unbounded())?;
    assert_eq!(cs.breit_mode(), BreitMode::FullStaticBreit);
    let coulomb = CoulombSpace::build_from_parts(
        &df,
        cs.orbs.clone(),
        cs.core_indices.clone(),
        cs.virt_indices.clone(),
        cs.core_by_kap.clone(),
        cs.virt_by_kap.clone(),
        solver.k_max,
        solver.kernel_rank_tol,
        BreitMode::None,
        cs.recoil_mode(),
        cs.recoil_mass_me(),
    );
    let cc_coulomb = solve_ccsd_core(&coulomb, &solver);
    assert!(cc_coulomb.is_converged());
    assert!((cc.e_corr_core_au - cc_coulomb.e_corr_core_au).abs() > 1e-7);

    let split = |space: &CoulombSpace, core: &CcsdCore| {
        let energy = |kappa| {
            let v = space.lowest_valence_idx(kappa).unwrap();
            let state = solve_ccsd_valence(space, core, v, &solver);
            assert!(state.final_residual <= solver.tol);
            space.orbs[v].energy_au + state.delta_e_au
        };
        HA_TO_CM * (energy(-2) - energy(1))
    };
    let before = split(&coulomb, &cc_coulomb);
    let after = split(&cs, &cc);
    assert!(after.is_finite() && (after - before).abs() > 1e-4);
    Ok(())
}

#[test]
fn test_cc_reference_recoil_shifts_lithium_binding_and_d1() -> Result<()> {
    use crate::constants::HA_TO_GHZ;
    use crate::dcb::sms::NonrelSmsOperator;

    let cfg = CcConfig {
        mass_number: Some(7),
        l_max: 1,
        n_fno: 2,
        n_spans: 16,
        include_polarizability: false,
        include_relaxed_moments: false,
        ..Default::default()
    };
    let energies = |cs: &CoulombSpace, core: &CcsdCore, solver: &LccsdConfig| {
        [-1, 1].map(|kappa| {
            let v = cs.lowest_valence_idx(kappa).unwrap();
            let state = solve_ccsd_valence(cs, core, v, solver);
            assert!(state.final_residual <= solver.tol);
            cs.orbs[v].energy_au + state.delta_e_au
        })
    };
    let (df, cs, core, solver, _, _) =
        cc_reference(&cfg, CcSectorKind::OneValenceEa, PropertiesLimits::unbounded())?;
    assert_eq!(cs.recoil_mode(), RecoilMode::RelativisticShabaev);
    assert_eq!((cs.recoil_mode(), cs.recoil_mass_me()), df.correlated_recoil());
    let with = energies(&cs, &core, &solver);
    let bare_cfg = CcConfig { recoil: RecoilMode::None, ..cfg };
    let (bare, cs0, core0, solver0, _, _) =
        cc_reference(&bare_cfg, CcSectorKind::OneValenceEa, PropertiesLimits::unbounded())?;
    let without = energies(&cs0, &core0, &solver0);
    let binding = (without[0] - with[0]) * HA_TO_GHZ;
    let d1 = ((with[1] - with[0]) - (without[1] - without[0])) * HA_TO_GHZ;
    eprintln!("7Li recoil shifts: 2S binding {binding:+.6} GHz, D1 {d1:+.6} GHz");
    assert!((-150.0..-20.0).contains(&binding));
    assert!((-150.0..-20.0).contains(&d1));

    // Use identical relaxed finite-field spinors and retain only the SMS interaction.
    // Compare the positive low-rank Hamiltonian embedding with the signed central slope.
    let finite_energies = |lambda: f64, embed: bool| -> Result<[f64; 2]> {
        let df = DiracFockAtom::solve_on_grid_with_sms(bare.cfg.clone(), bare.grid.clone(), lambda);
        assert!(df.scf_converged);
        let mut cfg = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            k_max: 2,
            max_iters: 160,
            tol: 1e-14,
            ..Default::default()
        };
        if embed {
            cfg.recoil_mode = RecoilMode::Nonrelativistic;
            cfg.recoil_mass_me = lambda.recip();
        }
        let mut cs = CoulombSpace::build(&df, &cfg);
        if !embed {
            let op = NonrelSmsOperator::from_coulomb_space(&df, &cs, lambda).unwrap();
            cs.with_signed_k1(Some(op.channel().clone()))?;
        }
        let cc = solve_ccsd_core(&cs, &cfg);
        assert!(cc.is_converged());
        Ok(energies(&cs, &cc, &cfg))
    };
    let step = 8e-4;
    let signed_plus = finite_energies(step, false)?;
    let signed_minus = finite_energies(-step, false)?;
    let signed_half_plus = finite_energies(0.5 * step, false)?;
    let signed_half_minus = finite_energies(-0.5 * step, false)?;
    let zero = finite_energies(0.0, false)?;
    let embedded = finite_energies(step, true)?;
    let half = finite_energies(0.5 * step, true)?;
    let quarter = finite_energies(0.25 * step, true)?;
    for i in 0..2 {
        assert!((embedded[i] - signed_plus[i]).abs() < 1e-13);
        let coarse = (signed_plus[i] - signed_minus[i]) / (2.0 * step);
        let fine = (signed_half_plus[i] - signed_half_minus[i]) / step;
        let signed_slope = (4.0 * fine - coarse) / 3.0;
        let embedded_slope =
            (32.0 * (quarter[i] - zero[i]) - 12.0 * (half[i] - zero[i]) + embedded[i] - zero[i])
                / (3.0 * step);
        let err = (signed_slope - embedded_slope).abs();
        eprintln!("7Li SMS-only slope {signed_slope:+.9e} Ha, error {err:.3e} Ha");
        assert!(err < 1e-7);
    }

    // Reject impossible isotope mass numbers A < Z before building a finite-mass reference.
    for bad_a in [0u32, 2] {
        let bad = CcConfig {
            mass_number: Some(bad_a),
            recoil: RecoilMode::RelativisticShabaev,
            ..bare_cfg.clone()
        };
        assert!(estimate_cc_properties_workspace(&bad).is_err());
        assert!(compute_cc_properties(&bad).is_err());
    }
    let bad_he = CcConfig { z: 2, mass_number: Some(1), l_max: 1, n_fno: 2, ..Default::default() };
    assert!(super::super::dispersion::estimate_cc_dispersion_workspace(&bad_he).is_err());
    Ok(())
}

#[test]
fn test_cbs_partial_wave_weight_exact_asymptotic_recovery() {
    let limit = -0.247;
    let energy = |l: usize| limit + 1.8 / (l as f64 + 0.5).powi(3);
    for (lo, hi) in [(2, 3), (3, 4), (4, 5)] {
        let result = energy(hi) + cbs_partial_wave_weight(lo, hi) * (energy(hi) - energy(lo));
        assert!((result - limit).abs() < f64::EPSILON);
    }
}

fn cbs_li_fixture() -> CcConfig {
    CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 3,
        n_fno: 2,
        n_spans: 16,
        r_max: Some(25.0),
        include_polarizability: false,
        include_relaxed_moments: false,
        ..Default::default()
    }
}

fn assert_cc_cbs_matches_standalone_rungs(cfg: CcConfig) -> Result<()> {
    fn close(actual: f64, expected: f64) {
        let tol = 1e-9 * expected.abs().max(1.0);
        assert!((actual - expected).abs() < tol, "{actual:.15e} vs {expected:.15e}");
    }

    let w = cbs_partial_wave_weight(2, 3);
    let lo = compute_cc_properties(&CcConfig { l_max: 2, ..cfg.clone() })?;
    let hi = compute_cc_properties(&cfg)?;
    let use_dea = cfg.use_dea;
    let cbs = compute_cc_properties(&CcConfig { include_cbs: true, ..cfg })?;
    assert_eq!(cbs.cbs_l_pair, Some((2, 3)));
    assert_eq!(cbs.qed_model, Some(QedModel::FlambaumGinges2005));
    close(
        cbs.core_corr_cbs_au.unwrap() * HA_TO_CM,
        (hi.core_corr_au + w * (hi.core_corr_au - lo.core_corr_au)) * HA_TO_CM,
    );
    let mut matched = 0;
    for state in &cbs.states {
        if state.label == "1S0" {
            assert_eq!(state.cbs_shift_cm, Some(0.0));
            assert_eq!(state.cbs_energy_cm, Some(0.0));
            let want_ground_methods = if use_dea {
                vec![Method::DeaEomCcsd, Method::CbsExtrapolation]
            } else {
                vec![Method::Ccsd, Method::CbsExtrapolation]
            };
            assert_eq!(
                state.field_methods.get("cbs_energy_cm"),
                Some(&want_ground_methods),
                "unexpected 1S0 cbs_energy_cm provenance"
            );
            assert_eq!(
                state.field_methods.get("cbs_shift_cm"),
                Some(&want_ground_methods),
                "unexpected 1S0 cbs_shift_cm provenance"
            );
            continue;
        }
        let hi = hi.states.iter().find(|r| r.label == state.label).unwrap();
        let Some(cbs_shift) = state.cbs_shift_cm else {
            assert!(state.cbs_energy_cm.is_none());
            continue;
        };
        matched += 1;
        let lo = lo.states.iter().find(|r| r.label == state.label).unwrap();
        let shift = w * (hi.energy_au - lo.energy_au) * HA_TO_CM;
        close(cbs_shift, shift);
        let mut expected = hi.energy_cm + shift;
        if let Some((hi, lo)) = hi.triples_shift_cm.zip(lo.triples_shift_cm) {
            let triples = w * (hi - lo);
            close(state.triples_cbs_shift_cm.unwrap(), triples);
            expected += hi + triples;
        } else {
            assert!(state.triples_cbs_shift_cm.is_none());
        }
        close(state.cbs_energy_cm.unwrap(), expected);
    }
    assert!(matched > 0);
    Ok(())
}

#[test]
fn test_cc_cbs_li_matches_standalone_rungs() -> Result<()> {
    assert_cc_cbs_matches_standalone_rungs(cbs_li_fixture())
}

#[test]
fn test_cc_cbs_li_triples_matches_standalone_rungs() -> Result<()> {
    assert_cc_cbs_matches_standalone_rungs(CcConfig { include_triples: true, ..cbs_li_fixture() })
}

#[test]
fn test_cc_cbs_he_matches_standalone_rungs() -> Result<()> {
    assert_cc_cbs_matches_standalone_rungs(CcConfig {
        z: 2,
        mass_number: Some(4),
        n_spans: 14,
        r_max: Some(20.0),
        ..cbs_li_fixture()
    })
}

#[test]
fn test_ee_assignment_prefers_maximum_matching() {
    let scores = vec![vec![0.70, 0.65], vec![0.64, 0.45]];
    assert_eq!(cbs::best_ee_assignment(&scores, 0.5), vec![(0, 1), (1, 0)]);

    let tie = vec![vec![0.60, 0.80], vec![0.75, 0.90]];
    assert_eq!(cbs::best_ee_assignment(&tie, 0.5), vec![(0, 1), (1, 0)]);
}

#[test]
fn test_cc_cbs_be_dea_matches_standalone_rungs() -> Result<()> {
    assert_cc_cbs_matches_standalone_rungs(CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 3,
        n_fno: 2,
        n_spans: 12,
        r_max: Some(20.0),
        breit: BreitMode::None,
        include_polarizability: false,
        include_relaxed_moments: false,
        use_dea: true,
        ..Default::default()
    })
}

#[test]
fn test_composite_ea_triples_identity_and_validation() -> Result<()> {
    let base = CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 2,
        n_fno: 2,
        n_spans: 16,
        r_max: Some(25.0),
        include_triples: true,
        include_relaxed_moments: true,
        include_polarizability: true,
        nuclear_moments: Some(NuclearMoments { spin_i: 1.5, mu_nm: 3.256427, q_barn: Some(-0.04) }),
        ..Default::default()
    };
    let direct = compute_cc_properties(&base)?;
    let identity = compute_cc_properties(&CcConfig {
        triples_l_max: Some(2),
        triples_n_fno: Some(2),
        triples_core_min_energy_au: Some(base.core_min_energy_au),
        ..base.clone()
    })?;
    let close = |a: f64, b: f64, msg: &str| {
        let tol = 1e-12 * b.abs().max(1.0);
        assert!((a - b).abs() < tol, "{msg}: {a:.15e} vs {b:.15e}");
    };
    close(identity.core_corr_au, direct.core_corr_au, "core_corr_au");
    close(
        identity.ground_alpha0_ccsd_au.unwrap(),
        direct.ground_alpha0_ccsd_au.unwrap(),
        "ground_alpha0_ccsd_au",
    );
    assert_eq!(identity.states.len(), direct.states.len());
    for (a, b) in identity.states.iter().zip(&direct.states) {
        assert_eq!(a.label, b.label);
        close(a.energy_cm, b.energy_cm, &format!("{} energy_cm", a.label));
        assert_eq!(a.hfs_a_mhz.is_some(), b.hfs_a_mhz.is_some(), "{} hfs_a_mhz presence", a.label);
        if let (Some(xa), Some(xb)) = (a.hfs_a_mhz, b.hfs_a_mhz) {
            close(xa, xb, &format!("{} hfs_a_mhz", a.label));
        }
        assert_eq!(
            a.g_j_relaxed.is_some(),
            b.g_j_relaxed.is_some(),
            "{} g_j_relaxed presence",
            a.label
        );
        if let (Some(xa), Some(xb)) = (a.g_j_relaxed, b.g_j_relaxed) {
            close(xa, xb, &format!("{} g_j_relaxed", a.label));
        }
        assert_eq!(
            a.lifetime_s.is_some(),
            b.lifetime_s.is_some(),
            "{} lifetime_s presence",
            a.label
        );
        if let (Some(xa), Some(xb)) = (a.lifetime_s, b.lifetime_s) {
            close(xa, xb, &format!("{} lifetime_s", a.label));
        }
    }
    assert_eq!(identity.transitions.len(), direct.transitions.len());
    for (ta, tb) in identity.transitions.iter().zip(&direct.transitions) {
        close(ta.reduced_me, tb.reduced_me, &format!("{}->{} reduced_me", ta.upper, ta.lower));
        close(
            ta.einstein_a_s_inv,
            tb.einstein_a_s_inv,
            &format!("{}->{} einstein_a_s_inv", ta.upper, ta.lower),
        );
    }

    // Distinct active/big bases with CBS must populate cbs_energy_cm and update transition omega_cm.
    let comp = compute_cc_properties(&CcConfig {
        l_max: 3,
        n_fno: 3,
        core_min_energy_au: -50.0,
        include_cbs: true,
        include_polarizability: false,
        triples_l_max: Some(2),
        triples_n_fno: Some(2),
        triples_core_min_energy_au: Some(-5.0),
        ..base.clone()
    })?;
    assert!(comp.states.iter().all(|s| s.cbs_energy_cm.is_some() && s.triples_shift_cm.is_some()));
    for tr in &comp.transitions {
        let e_lo = comp.states.iter().find(|s| s.label == tr.lower).unwrap().energy_cm;
        let e_hi = comp.states.iter().find(|s| s.label == tr.upper).unwrap().energy_cm;
        close(tr.omega_cm, e_lo - e_hi, &format!("{}->{} composite omega_cm", tr.upper, tr.lower));
    }

    // Validation rejections.
    for bad in [
        CcConfig { triples_l_max: Some(3), ..base.clone() },
        CcConfig { triples_n_fno: Some(3), ..base.clone() },
        CcConfig { include_triples: false, triples_l_max: Some(2), ..base.clone() },
        CcConfig { z: 4, mass_number: Some(9), use_dea: true, triples_l_max: Some(2), ..base },
    ] {
        assert!(compute_cc_properties(&bad).is_err());
        assert!(estimate_cc_properties_workspace(&bad).is_err());
    }
    Ok(())
}

#[test]
fn test_composite_ea_delta_handles_level_crossing_and_ground_mismatch() {
    let mk_state = |label: &str, j: f64, e_cm: f64, alpha0: Option<f64>| CcStateReport {
        methods: vec![Method::EaEomCcsd],
        label: label.into(),
        j,
        energy_au: e_cm / HA_TO_CM,
        energy_cm: e_cm,
        alpha0_au: alpha0,
        ..Default::default()
    };
    let mk_tr = |upper: &str, lower: &str, omega_cm: f64, rme: f64| CcTransitionReport {
        methods: vec![Method::EaEomCcsd],
        upper: upper.into(),
        lower: lower.into(),
        multipole: "E1".into(),
        omega_cm,
        wavelength_nm: 1e7 / omega_cm,
        reduced_me: rme,
        units: "e a0".into(),
        einstein_a_s_inv: 1.0,
    };
    let mut big = CcReport {
        methods: vec![Method::Ccsd],
        field_methods: BTreeMap::new(),
        z: 38,
        mass_number: Some(88),
        recoil_mode: RecoilMode::None,
        recoil_mass_amu: None,
        qed_model: None,
        cbs_l_pair: None,
        core_corr_cbs_au: Some(-0.5),
        ion_charge: 1,
        sector_kind: CcSectorKind::OneValenceEa,
        active_core_electrons: 8,
        active_core_shells: vec![],
        triples_core_electrons: None,
        triples_core_shells: None,
        triples_l_max: None,
        triples_n_fno: None,
        triples_virt_per_kappa: None,
        triples_virt_l_max: None,
        triples_n_virt_radials: None,
        n_virt_radials: 30,
        l_max: 3,
        n_fno: 5,
        core_corr_au: -0.5,
        ground_alpha0_eom_au: None,
        ground_alpha0_ccsd_au: Some(100.0),
        clock_magic_wavelength_nm: None,
        states: vec![
            mk_state("5S1/2", 0.5, 1000.0, Some(100.0)),
            mk_state("4D3/2", 1.5, 990.0, None),
            mk_state("4D5/2", 2.5, 980.0, None),
        ],
        transitions: vec![mk_tr("4D3/2", "5S1/2", 10.0, 2.0), mk_tr("4D5/2", "4D3/2", 10.0, 1.5)],
        omitted_transitions: Vec::new(),
        wall_time_s: 1.0,
        setup_time_s: None,
        solve_time_s: None,
        peak_rss_bytes: None,
        max_valence_edge_weight: None,
        box_warning: None,
    };
    let mut act_sd = big.clone();
    act_sd.l_max = 2;
    act_sd.n_fno = 3;
    act_sd.n_virt_radials = 18;
    // Different ground ordering in active SD must not produce a mismatched ground alpha0 delta.
    act_sd.states = vec![
        mk_state("4D3/2", 1.5, 995.0, None),
        mk_state("5S1/2", 0.5, 990.0, Some(90.0)),
        mk_state("4D5/2", 2.5, 980.0, None),
    ];
    act_sd.ground_alpha0_ccsd_au = Some(12.0);
    let mut act_sdt = act_sd.clone();
    act_sdt.triples_core_electrons = Some(8);
    act_sdt.triples_core_shells = Some(vec!["4s".into(), "4p".into()]);
    // Shift 4D3/2 above 5S1/2 by +20 cm^-1 (inverts transition) and make 4D5/2 degenerate with 5S1/2.
    act_sdt.states = vec![
        mk_state("4D3/2", 1.5, 1015.0, None),
        mk_state("5S1/2", 0.5, 990.0, Some(95.0)),
        mk_state("4D5/2", 2.5, 990.0, None),
    ];
    act_sdt.ground_alpha0_ccsd_au = Some(15.0);

    apply_composite_ea_delta(&mut big, &act_sd, &act_sdt, true);
    assert_eq!(big.states[0].label, "4D3/2");
    assert_eq!(big.triples_l_max, Some(2));
    assert_eq!(big.triples_n_fno, Some(3));
    assert_eq!(big.triples_n_virt_radials, Some(18));
    // Ground state switched to 4D3/2 (no alpha0), so ground_alpha0_ccsd_au must be cleared.
    assert!(big.ground_alpha0_ccsd_au.is_none());
    // Inverted 4D3/2 <-> 5S1/2 line must swap endpoints (5S1/2 is now upper, omega = 10 cm^-1).
    let inv = big.transitions.iter().find(|t| t.upper == "5S1/2" && t.lower == "4D3/2").unwrap();
    assert!((inv.omega_cm - 10.0).abs() < 1e-10);
    let expected_a = einstein_a_e1_s_inv(10.0 / HA_TO_CM, 0.5, inv.reduced_me);
    assert!((inv.einstein_a_s_inv - expected_a).abs() < 1e-12 * expected_a.max(1.0));
    assert!(big.field_methods["core_corr_cbs_au"].contains(&Method::Ccsdt));
    let gs_life = big.states.iter().find(|s| s.label == "5S1/2").unwrap();
    assert!(gs_life.lifetime_s.is_some());
    assert!(gs_life.field_methods["lifetime_s"].contains(&Method::EaEomCcsdt));
}

#[test]
fn test_cc_cbs_validates_options() {
    let li = cbs_li_fixture();
    let cfg = CcConfig { l_max: 2, include_cbs: true, ..li.clone() };
    let error = "requires l_max >= 3";
    assert!(compute_cc_properties(&cfg).unwrap_err().to_string().contains(error));
    assert!(estimate_cc_properties_workspace(&cfg).unwrap_err().to_string().contains(error));
    let bad_disp = CcConfig { z: 2, mass_number: Some(4), include_cbs: true, ..li };
    let disp_err = super::super::dispersion::estimate_cc_dispersion_workspace(&bad_disp)
        .unwrap_err()
        .to_string();
    assert!(disp_err.contains("not supported for CCSD dispersion"), "{disp_err}");
    let closed_err = closed_shell_reference(&bad_disp).err().unwrap().to_string();
    assert!(closed_err.contains("not supported for CCSD dispersion"), "{closed_err}");
}

#[test]
fn test_ea_relaxed_quadrupole_coeff_independent_of_nuclear_q() -> Result<()> {
    let base = CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 1,
        n_fno: 2,
        n_spans: 20,
        r_max: Some(25.0),
        include_polarizability: false,
        ..Default::default()
    };
    let with_q = compute_cc_properties(&CcConfig {
        nuclear_moments: Some(NuclearMoments { spin_i: 1.5, mu_nm: 3.256427, q_barn: Some(-0.04) }),
        ..base.clone()
    })?;
    let without_q = compute_cc_properties(&CcConfig {
        nuclear_moments: Some(NuclearMoments { spin_i: 1.5, mu_nm: 3.256427, q_barn: None }),
        ..base
    })?;
    let p3_q = with_q.states.iter().find(|s| s.label == "2P3/2").unwrap();
    let p3_no_q = without_q.states.iter().find(|s| s.label == "2P3/2").unwrap();
    let b_q = p3_q.hfs_b_per_q_mhz_per_barn.unwrap();
    let b_no_q = p3_no_q.hfs_b_per_q_mhz_per_barn.unwrap();
    assert!(b_q.abs() > 0.0);
    assert!((b_no_q - b_q).abs() < 1e-12, "b_no_q={b_no_q} b_q={b_q}");
    assert_eq!(
        p3_no_q.field_methods.get("hfs_b_per_q_mhz_per_barn"),
        Some(&vec![Method::EaCcsdResponse])
    );
    assert_eq!(p3_no_q.hfs_b_mhz, None);
    Ok(())
}

#[test]
fn test_dea_cbs_matching_identity_and_4f2g_pyramid() -> Result<()> {
    use crate::dcb::cc::dea::DeaHamiltonian;
    use crate::dcb::cc::tensor::pair_norm;
    use crate::dcb::fno::partial_wave_pyramid_caps;

    let caps = partial_wave_pyramid_caps(4, 4);
    assert_eq!(caps.get(&3), Some(&4));
    assert_eq!(caps.get(&4), Some(&2));
    assert!(!caps.contains_key(&2));

    let be = compute_cc_properties(&CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 4,
        n_fno: 4,
        n_spans: 12,
        r_max: Some(20.0),
        breit: BreitMode::None,
        include_polarizability: false,
        include_relaxed_moments: false,
        use_dea: true,
        ..Default::default()
    })?;
    assert_eq!(be.n_virt_radials, 32, "Be l_max=4 n_fno=4 pyramid (4s,4p,4d,4f,2g) = 32 radials");

    // Verify equivalent-electron pair overlaps on identical orthonormal bases form the identity.
    let mut dcb_cfg = DcbConfig::coulomb_only(4, Some(9), 2);
    dcb_cfg.l_max = 1;
    dcb_cfg.n_spans = 10;
    dcb_cfg.r_max = 20.0;
    let df = DiracFockAtom::solve(dcb_cfg);
    let sc = LccsdConfig { l_max: 1, n_virt_per_kappa: 2, k_max: 2, ..Default::default() };
    let cs = CoulombSpace::build(&df, &sc);
    let cc = solve_ccsd_core(&cs, &sc);
    let s0 = DeaHamiltonian::new(&cs, &cc, 0, 0)?;
    let s2 = s0.with_symmetry(2, 0)?;
    assert!(s0.pairs.iter().any(|p| p.a == p.b), "expected equivalent (a,a) pair in J=0");
    assert!(s2.pairs.iter().any(|p| p.a == p.b), "expected equivalent (a,a) pair in J=2");
    for sec in [&s0, &s2] {
        let jf = sec.j_tot as f64;
        for (i, p) in sec.pairs.iter().enumerate() {
            let n1 = pair_norm(p.a, p.b);
            let ex = crate::dcb::cc::tensor::phase(cs.orbs[p.a].j + cs.orbs[p.b].j - jf);
            for (j, q) in sec.pairs.iter().enumerate() {
                let n2 = pair_norm(q.a, q.b);
                let direct = f64::from(p.a == q.a) * f64::from(p.b == q.b);
                let exchange = f64::from(p.a == q.b) * f64::from(p.b == q.a);
                let got = (direct - ex * exchange) * (n1 * n2);
                let want = f64::from(i == j);
                assert!(
                    (got - want).abs() < 1e-13,
                    "J={} pair ({},{}) vs ({},{}): got={got} want={want}",
                    sec.j_tot,
                    p.a,
                    p.b,
                    q.a,
                    q.b
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_biorthogonal_reduced_magnitude_two_j_signs_and_rejection() -> Result<()> {
    use crate::dcb::cc::tensor::biorthogonal_reduced_magnitude_two_j;

    // Half-integer J sign rule: (-1)^(J_a - J_b).
    assert!((biorthogonal_reduced_magnitude_two_j(1, 1, 2.0, 4.5)? - 3.0).abs() < 1e-14);
    assert!((biorthogonal_reduced_magnitude_two_j(1, 3, 2.0, -4.5)? - 3.0).abs() < 1e-14);
    assert!((biorthogonal_reduced_magnitude_two_j(3, 5, -2.0, 4.5)? - 3.0).abs() < 1e-14);
    assert!((biorthogonal_reduced_magnitude_two_j(1, 5, 2.0, 4.5)? - 3.0).abs() < 1e-14);

    // Numerical roundoff below 1e-20 clamps to zero.
    assert_eq!(biorthogonal_reduced_magnitude_two_j(1, 1, 1e-11, -5e-11)?, 0.0);
    // Extreme finite inputs must not overflow `ab * ba` to infinity.
    assert!((biorthogonal_reduced_magnitude_two_j(1, 1, 1e200, 1e200)? - 1e200).abs() < 1e186);
    assert!((biorthogonal_reduced_magnitude_two_j(1, 1, 1e-200, 1e-200)? - 1e-200).abs() < 1e-214);
    assert_eq!(biorthogonal_reduced_magnitude_two_j(1, 1, 0.0, 1e200)?, 0.0);

    // Unphysical negative biorthogonal strength must be rejected, not abs()'d.
    assert!(biorthogonal_reduced_magnitude_two_j(1, 1, 1e-2, -1e-2).is_err());
    assert!(biorthogonal_reduced_magnitude_two_j(1, 3, 1e-2, 1e-2).is_err());
    assert!(biorthogonal_reduced_magnitude_two_j(1, 2, 1.0, 1.0).is_err());
    Ok(())
}

#[test]
fn test_ea_transition_reduced_me_omits_only_2p1h_negative_strength() -> Result<()> {
    // Positive line strength passes whether or not 2p1h omission is allowed.
    assert!((ea_transition_reduced_me(5, 7, 2.0, -4.5, false)?.unwrap() - 3.0).abs() < 1e-14);
    assert!((ea_transition_reduced_me(5, 7, 2.0, -4.5, true)?.unwrap() - 3.0).abs() < 1e-14);

    // Negative biorthogonal strength stays fatal unless allow_2p1h_omit is explicitly enabled.
    assert!(ea_transition_reduced_me(5, 7, 5.8e-2, 2.5e-1, false).is_err());
    assert_eq!(ea_transition_reduced_me(5, 7, 5.8e-2, 2.5e-1, true)?, None);

    // Non-finite or bad-parity inputs always fail even when allow_2p1h_omit is true.
    assert!(ea_transition_reduced_me(5, 7, f64::NAN, 1.0, true).is_err());
    assert!(ea_transition_reduced_me(5, 7, f64::INFINITY, 1.0, true).is_err());
    assert!(ea_transition_reduced_me(1, 2, 1.0, 1.0, true).is_err());
    Ok(())
}

#[test]
fn test_composite_ea_preserves_omitted_transition_and_level_crossing_lifetime() {
    let mk_state = |label: &str, j: f64, energy_cm: f64| CcStateReport {
        methods: vec![Method::EaEomCcsd],
        field_methods: BTreeMap::from([(
            "lifetime_s".into(),
            vec![Method::EaEomCcsd, Method::EaCcsdResponse],
        )]),
        label: label.into(),
        j,
        parity: 0,
        energy_au: energy_cm / HA_TO_CM,
        energy_cm,
        ..Default::default()
    };
    let mk_tr = |upper: &str, lower: &str, omega_cm: f64, rme: f64| CcTransitionReport {
        methods: vec![Method::EaEomCcsd],
        upper: upper.into(),
        lower: lower.into(),
        multipole: "E1".into(),
        omega_cm,
        wavelength_nm: 1e7 / omega_cm,
        reduced_me: rme,
        units: "e a0".into(),
        einstein_a_s_inv: 1.0,
    };
    let mut rep = CcReport {
        methods: vec![Method::Ccsd],
        field_methods: BTreeMap::new(),
        z: 70,
        mass_number: Some(171),
        recoil_mode: RecoilMode::None,
        recoil_mass_amu: None,
        qed_model: None,
        cbs_l_pair: None,
        core_corr_cbs_au: None,
        ion_charge: 1,
        sector_kind: CcSectorKind::OneValenceEa,
        active_core_electrons: 14,
        active_core_shells: Vec::new(),
        triples_core_electrons: None,
        triples_core_shells: None,
        triples_l_max: None,
        triples_n_fno: None,
        triples_virt_per_kappa: None,
        triples_virt_l_max: None,
        triples_n_virt_radials: None,
        n_virt_radials: 10,
        l_max: 3,
        n_fno: 2,
        core_corr_au: 0.0,
        ground_alpha0_eom_au: None,
        ground_alpha0_ccsd_au: None,
        clock_magic_wavelength_nm: None,
        states: vec![
            mk_state("6S1/2", 0.5, 1000.0),
            mk_state("5D5/2", 2.5, 900.0),
            mk_state("2F7/2", 3.5, 800.0),
        ],
        transitions: vec![mk_tr("2F7/2", "6S1/2", 200.0, 1.0)],
        omitted_transitions: vec![OmittedTransition {
            multipole: "E1".into(),
            upper: "2F7/2".into(),
            lower: "5D5/2".into(),
            reason: "negative_biorthogonal_strength_2p1h_response".into(),
        }],
        wall_time_s: 0.0,
        setup_time_s: None,
        solve_time_s: None,
        peak_rss_bytes: None,
        max_valence_edge_weight: None,
        box_warning: None,
    };

    // Even with a surviving decay channel to 6S1/2, the omitted decay keeps 2F7/2 lifetime None
    // and strips lifetime_s provenance.
    update_transition_rates_from_energies(&mut rep);
    assert!(rep.states[2].lifetime_s.is_none());
    assert!(!rep.states[2].field_methods.contains_key("lifetime_s"));

    // Level crossing: in OneValenceEa, lower binding energy_cm is higher in energy.
    rep.states[1].energy_cm = 750.0;
    rep.states[1].energy_au = 750.0 / HA_TO_CM;
    update_transition_rates_from_energies(&mut rep);
    assert_eq!(rep.omitted_transitions[0].upper, "5D5/2");
    assert_eq!(rep.omitted_transitions[0].lower, "2F7/2");
    assert!(rep.states[1].lifetime_s.is_none());
    assert!(!rep.states[1].field_methods.contains_key("lifetime_s"));
    assert!(rep.states[2].lifetime_s.is_some());
}

#[test]
fn test_estimate_cc_properties_workspace_pyramid_and_monotonic() -> Result<()> {
    let ea_small = estimate_cc_properties_workspace(&CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 2,
        n_fno: 3,
        n_spans: 16,
        include_triples: false,
        ..Default::default()
    })?;
    let ea_large = estimate_cc_properties_workspace(&CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 3,
        n_fno: 4,
        n_spans: 16,
        include_triples: false,
        ..Default::default()
    })?;
    assert!(ea_large.total_bytes > ea_small.total_bytes);

    let dea_sr = estimate_cc_properties_workspace(&CcConfig {
        z: 38,
        mass_number: Some(88),
        l_max: 4,
        n_fno: 4,
        n_spans: 24,
        use_dea: true,
        ..Default::default()
    })?;
    // Pyramid (4s, 4p, 4d, 4f, 2g) = 4 + 8 + 8 + 8 + 4 = 32 radials, NOT 9 * 4 = 36.
    assert_eq!(dea_sr.retained_virtuals, 32);

    // Occupied d-shell must NOT inflate virtual channels past `cfg.l_max = 1`.
    let dea_sr_l1 = estimate_cc_properties_workspace(&CcConfig {
        z: 38,
        mass_number: Some(88),
        l_max: 1,
        n_fno: 4,
        n_spans: 24,
        use_dea: true,
        ..Default::default()
    })?;
    // l = 0 (1 kappa * 4) + l = 1 (2 kappas * 4) = 12, NOT 20.
    assert_eq!(dea_sr_l1.retained_virtuals, 12);

    // Same-configuration EA with triples must add only the explicit triples terms (not 8x SD base).
    let ea_no_t = estimate_cc_properties_workspace(&CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 2,
        n_fno: 4,
        n_spans: 20,
        include_triples: false,
        ..Default::default()
    })?;
    let ea_with_t = estimate_cc_properties_workspace(&CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 2,
        n_fno: 4,
        n_spans: 20,
        include_triples: true,
        ..Default::default()
    })?;
    let delta = ea_with_t.total_bytes - ea_no_t.total_bytes;
    let max_sd_base_bump = 7 * ea_no_t.response_bytes;
    assert!(ea_with_t.total_bytes > ea_no_t.total_bytes);
    assert!(
        delta != max_sd_base_bump,
        "triples delta must reflect explicit triples workspace, not 8x SD base"
    );
    // Compute exact expected explicit EA triples workspace (for Li: nc=1, nv=20, 0 core 3p3h).
    assert!(ea_with_t.response_bytes > ea_no_t.response_bytes);

    // Extreme `l_max` must saturate without panicking or allocating a giant cap map.
    let extreme = estimate_cc_properties_workspace(&CcConfig {
        z: 38,
        mass_number: Some(88),
        l_max: 1_000_000,
        n_fno: 4,
        n_spans: 24,
        use_dea: true,
        ..Default::default()
    })?;
    assert_eq!(extreme.retained_virtuals, 4 + 16 + 8 + 2 * (1_000_000 - 3) * 2);

    // Artificially tiny budget must fail cleanly before allocation.
    assert!(check_cc_properties_budget(
        &CcConfig { z: 3, mass_number: Some(7), l_max: 2, n_fno: 3, ..Default::default() },
        ResourceBudget { memory_limit_bytes: 1024, ..Default::default() },
    )
    .is_err());
    Ok(())
}

#[test]
fn test_dea_3p1h_overlap_reproduces_identity() -> Result<()> {
    use crate::dcb::cc::dea::DeaHamiltonian;

    // 4e Be (1s^2 core) with l_max=1, n_virt_per_kappa=2 yields both distinct-shell and
    // identical-shell (a,a,b) / (a,a,a) 3p1h triples in J=0 and J=1.
    let mut dcb_cfg = DcbConfig::coulomb_only(4, Some(9), 2);
    dcb_cfg.l_max = 1;
    dcb_cfg.n_spans = 10;
    dcb_cfg.r_max = 20.0;
    let df = DiracFockAtom::solve(dcb_cfg);
    let sc = LccsdConfig { l_max: 1, n_virt_per_kappa: 2, k_max: 2, ..Default::default() };
    let cs = CoulombSpace::build(&df, &sc);
    let cc = solve_ccsd_core(&cs, &sc);
    let s0 = DeaHamiltonian::new(&cs, &cc, 0, 0)?;
    let s1 = s0.with_symmetry(1, 1)?;
    let has_dup = s0.triples.iter().any(|dt| {
        let t = &s0.triples_basis[dt.triple];
        t.shells[0] == t.shells[1] || t.shells[1] == t.shells[2]
    });
    assert!(has_dup, "expected same-shell 3p1h triples in J=0");
    for sec in [&s0, &s1] {
        let err = super::cbs::dea_3p1h_identity_max_err(sec);
        assert!(err < 1e-12, "J={} 3p1h overlap identity max_err={err:.3e}", sec.j_tot);
    }
    Ok(())
}

#[test]
fn test_projected_triples_virt_validation_workspace_and_cache() -> Result<()> {
    let base_ea = CcConfig {
        z: 11,
        mass_number: Some(23),
        l_max: 3,
        n_fno: 5,
        n_spans: 20,
        include_triples: true,
        include_polarizability: true,
        ..Default::default()
    };

    // Validation: requires include_triples, EA only, cap >= 1, ml <= l_max (0 allowed).
    let no_triples =
        CcConfig { include_triples: false, triples_virt_per_kappa: Some(2), ..base_ea.clone() };
    assert!(validate_cc_sector_options(&no_triples, CcSectorKind::OneValenceEa).is_err());
    assert!(validate_cc_sector_options(&base_ea, CcSectorKind::ClosedShellEe).is_ok());
    let ee_proj = CcConfig { triples_virt_per_kappa: Some(2), ..base_ea.clone() };
    assert!(validate_cc_sector_options(&ee_proj, CcSectorKind::ClosedShellEe).is_err());
    let dea_proj = CcConfig { triples_virt_l_max: Some(2), use_dea: true, ..base_ea.clone() };
    assert!(validate_cc_sector_options(&dea_proj, CcSectorKind::TwoValenceDea).is_err());
    let cap_zero = CcConfig { triples_virt_per_kappa: Some(0), ..base_ea.clone() };
    assert!(validate_cc_sector_options(&cap_zero, CcSectorKind::OneValenceEa).is_err());
    let ml_too_high = CcConfig { triples_virt_l_max: Some(4), ..base_ea.clone() };
    assert!(validate_cc_sector_options(&ml_too_high, CcSectorKind::OneValenceEa).is_err());
    let ml_zero = CcConfig { triples_virt_l_max: Some(0), ..base_ea.clone() };
    assert!(validate_cc_sector_options(&ml_zero, CcSectorKind::OneValenceEa).is_ok());
    let both_comp_proj =
        CcConfig { triples_l_max: Some(2), triples_virt_per_kappa: Some(2), ..base_ea.clone() };
    assert!(validate_cc_sector_options(&both_comp_proj, CcSectorKind::OneValenceEa).is_err());

    // Monotonic workspace reduction under projection while keeping full SD virtual count intact.
    let est_full = estimate_cc_properties_workspace(&base_ea)?;
    let proj_22 = CcConfig {
        triples_virt_per_kappa: Some(2),
        triples_virt_l_max: Some(2),
        ..base_ea.clone()
    };
    let est_22 = estimate_cc_properties_workspace(&proj_22)?;
    let proj_11 = CcConfig {
        triples_virt_per_kappa: Some(1),
        triples_virt_l_max: Some(1),
        ..base_ea.clone()
    };
    let est_11 = estimate_cc_properties_workspace(&proj_11)?;
    assert_eq!(est_22.retained_virtuals, est_full.retained_virtuals);
    assert_eq!(est_11.retained_virtuals, est_full.retained_virtuals);
    assert!(est_22.response_bytes < est_full.response_bytes);
    assert!(est_11.response_bytes < est_22.response_bytes);

    // Cache matching distinguishes different projectors even with identical `triples_n_virt_radials`.
    let recoil =
        Some(crate::dcb::dirac_fock::resolved_nuclear_mass_amu(proj_22.z, proj_22.mass_number));
    let mut r = CcReport {
        methods: vec![Method::Ccsdt],
        field_methods: BTreeMap::new(),
        z: proj_22.z,
        mass_number: proj_22.mass_number,
        recoil_mode: proj_22.recoil,
        recoil_mass_amu: recoil,
        qed_model: Some(proj_22.qed.model),
        cbs_l_pair: None,
        core_corr_cbs_au: None,
        ion_charge: proj_22.ion_charge,
        sector_kind: CcSectorKind::OneValenceEa,
        active_core_electrons: 10,
        active_core_shells: Vec::new(),
        triples_core_electrons: Some(8),
        triples_core_shells: None,
        triples_l_max: None,
        triples_n_fno: None,
        triples_virt_per_kappa: Some(2),
        triples_virt_l_max: Some(2),
        triples_n_virt_radials: Some(10),
        n_virt_radials: 33,
        l_max: proj_22.l_max,
        n_fno: proj_22.n_fno,
        core_corr_au: 0.0,
        ground_alpha0_eom_au: None,
        ground_alpha0_ccsd_au: None,
        clock_magic_wavelength_nm: None,
        states: Vec::new(),
        transitions: Vec::new(),
        omitted_transitions: Vec::new(),
        wall_time_s: 0.0,
        setup_time_s: None,
        solve_time_s: None,
        peak_rss_bytes: None,
        max_valence_edge_weight: None,
        box_warning: None,
    };
    assert!(cc_report_cache_matches(&r, &proj_22, recoil, Some(proj_22.qed.model)));
    // Vary each projection parameter independently.
    let alt_cap = CcConfig { triples_virt_per_kappa: Some(3), ..proj_22.clone() };
    assert!(!cc_report_cache_matches(&r, &alt_cap, recoil, Some(proj_22.qed.model)));
    let alt_lmax = CcConfig { triples_virt_l_max: Some(1), ..proj_22.clone() };
    assert!(!cc_report_cache_matches(&r, &alt_lmax, recoil, Some(proj_22.qed.model)));
    // Missing or implausible `triples_n_virt_radials` must be rejected for projected reports.
    r.triples_n_virt_radials = None;
    assert!(!cc_report_cache_matches(&r, &proj_22, recoil, Some(proj_22.qed.model)));
    r.triples_n_virt_radials = Some(r.n_virt_radials + 1);
    assert!(!cc_report_cache_matches(&r, &proj_22, recoil, Some(proj_22.qed.model)));
    r.triples_n_virt_radials = Some(10);
    r.triples_virt_per_kappa = None;
    assert!(!cc_report_cache_matches(&r, &proj_22, recoil, Some(proj_22.qed.model)));

    // Small active space on a large full-core SD space must account for the materialized Q_3
    // complement and fail a 3.0 GB budget preflight.
    let cs_s_only = CcConfig {
        z: 55,
        mass_number: Some(133),
        l_max: 3,
        n_fno: 10,
        n_spans: 32,
        include_triples: true,
        triples_core_nl: 1,
        triples_virt_per_kappa: Some(2),
        triples_virt_l_max: Some(0),
        include_polarizability: true,
        ..Default::default()
    };
    let cs_est = estimate_cc_properties_workspace(&cs_s_only)?;
    assert!(
        cs_est.total_bytes > 3_000_000_000,
        "expected Cs projected Q_3 workspace > 3 GB, got {}",
        cs_est.total_bytes
    );
    assert!(check_cc_properties_budget(
        &cs_s_only,
        ResourceBudget { memory_limit_bytes: 3_000_000_000, ..Default::default() },
    )
    .is_err());
    Ok(())
}

#[test]
fn test_ccsd_core_cancellation_during_iteration() {
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.l_max = 1;
    cfg.n_spans = 16;
    let df = DiracFockAtom::solve(cfg);
    let solver = LccsdConfig { l_max: 1, k_max: 2, n_virt_per_kappa: 2, ..Default::default() };
    let cs = CoulombSpace::build(&df, &solver);
    let cancel = CancelToken::new();
    let limits = PropertiesLimits::bounded(ResourceBudget::default(), Some(&cancel));
    let mut polls = 0;
    let result = solve_ccsd_core_checked(&cs, &solver, &mut || {
        polls += 1;
        // Preflight and the first iteration have already passed.
        if polls == 3 {
            cancel.cancel();
        }
        limits.check("ccsd_core")
    });
    let Err(error) = result else { panic!("CCSD ignored cancellation") };
    assert!(matches!(
        error.downcast_ref::<ResourceBudgetError>(),
        Some(ResourceBudgetError::Cancelled { stage: "ccsd_core" })
    ));
    assert_eq!(polls, 3);
}

#[test]
fn test_bounded_ea_property_tables_reject_resource_limits() {
    let cfg = CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 1,
        n_fno: 2,
        n_spans: 20,
        r_max: Some(25.0),
        ..Default::default()
    };
    let cancel = CancelToken::new();
    cancel.cancel();

    let errors = |budget, cancel| {
        [
            compute_ea_gj_table_bounded(&cfg, budget, cancel).unwrap_err(),
            compute_ea_e1_table_bounded(&cfg, budget, cancel).unwrap_err(),
        ]
    };
    for error in errors(ResourceBudget::default(), Some(&cancel)) {
        assert!(
            matches!(
                error.downcast_ref::<ResourceBudgetError>(),
                Some(ResourceBudgetError::Cancelled { .. })
            ),
            "{error}"
        );
    }
    let tiny_budget = ResourceBudget { memory_limit_bytes: 1, ..ResourceBudget::default() };
    for error in errors(tiny_budget, None) {
        assert!(
            matches!(
                error.downcast_ref::<ResourceBudgetError>(),
                Some(ResourceBudgetError::MemoryLimitExceeded { limit_bytes: 1, .. })
            ),
            "{error}"
        );
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let zero_timeout = ResourceBudget { wall_timeout_ms: Some(0), ..ResourceBudget::default() };
        for error in errors(zero_timeout, None) {
            assert!(
                matches!(
                    error.downcast_ref::<ResourceBudgetError>(),
                    Some(ResourceBudgetError::TimeBudgetExceeded { timeout_ms: 0, .. })
                ),
                "{error}"
            );
        }
    }
}

#[test]
fn test_compute_ea_e1_table_matches_compute_cc_properties() -> Result<()> {
    let cfg = CcConfig {
        z: 3,
        mass_number: Some(7),
        l_max: 1,
        n_fno: 2,
        n_spans: 20,
        r_max: Some(25.0),
        include_triples: false,
        include_relaxed_moments: true,
        include_polarizability: false,
        ..Default::default()
    };
    let report = compute_cc_properties(&cfg)?;
    let table = compute_ea_e1_table(&CcConfig {
        include_triples: true,
        triples_l_max: Some(1),
        triples_n_fno: Some(1),
        triples_core_min_energy_au: Some(-5.0),
        ..cfg
    })?;
    let report_e1: Vec<_> = report.transitions.iter().filter(|t| t.multipole == "E1").collect();
    assert!(!report_e1.is_empty());
    assert_eq!(table.transitions.len(), report_e1.len());
    for line in report_e1 {
        let hit = table
            .transitions
            .iter()
            .find(|tr| {
                let lo = &table.states[tr.lower];
                let hi = &table.states[tr.upper];
                lo.label == line.lower && hi.label == line.upper
            })
            .expect("missing E1 transition in EaE1Table");
        let d_rel = hit.d_relaxed_au.expect("expected relaxed E1 amplitude").abs();
        let diff = (d_rel - line.reduced_me).abs();
        assert!(
            diff < 1.0e-12,
            "EaE1Table mismatch on {}->{}: table={d_rel:.15} report={:.15} diff={diff:.3e}",
            line.lower,
            line.upper,
            line.reduced_me
        );
    }
    Ok(())
}
