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
    assert!(report.states.iter().all(|s| s.energy_au > 0.0));
    assert!(report.states.iter().all(|s| s.triples_shift_cm.unwrap().abs() > 0.));
    let ground = &report.states[0];
    assert_eq!(ground.label, "2S1/2");
    assert!((ground.g_j.unwrap() - 2.0).abs() < 0.01);
    assert!(ground.g_j_relaxed.unwrap().is_finite());
    assert!(ground.hfs_a_mhz.unwrap() > 0.0);
    assert_eq!(ground.hfs_b_mhz, Some(0.0));
    assert!(ground.alpha0_au.unwrap() > 0.0);
    let methods = [Method::EaEomCcsd, Method::EaCcsdResponse];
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
        include_polarizability: false,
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

    let pol_err = compute_cc_properties(&CcConfig {
        z: 4,
        mass_number: Some(9),
        l_max: 1,
        n_fno: 2,
        n_spans: 14,
        include_polarizability: true,
        use_dea: true,
        ..Default::default()
    })
    .unwrap_err();
    assert!(pol_err.to_string().contains("polarizabilit"), "{pol_err}");

    // Ti^{2+} ([Ar] 3d^2 ground configuration over the 18-electron Ar core) has a J=0 even
    // root dominated by 3d^2 rather than ns^2, so it must not be mislabeled as "1S0".
    let ti2 = compute_cc_properties(&CcConfig {
        z: 22,
        mass_number: Some(48),
        ion_charge: 2,
        l_max: 2,
        n_fno: 2,
        n_spans: 12,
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
        assert!(
            (a.hfs_a_per_gi_mhz.unwrap() - b.hfs_a_per_gi_mhz.unwrap()).abs() < 1e-12,
            "nuclear moments shifted A/g_I"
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
fn test_cc_report_cache_ignores_stale_sector_versions() -> Result<()> {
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
            "v7",
            "v8",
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
            "v7",
            "v8",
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
            "v5",
            "v6",
        ),
    ];
    // Write one syntactically valid report with a bogus sentinel state under each legacy key.
    // The current cache loader must ignore it and populate the current cache file instead.
    let mut bogus = compute_cc_properties(&cases[0].0)?;
    bogus.states[0].label = "STALE_SENTINEL".into();
    let sentinel = serde_json::to_vec(&bogus)?;

    for (cfg, stale_version, fresh_version) in cases {
        let inputs = serde_json::to_vec(&(env!("CARGO_PKG_VERSION"), &cfg))?;
        let hash = crate::disk_cache::fnv1a(&inputs);
        let stale = dir.join(format!(
            "cc_report_{stale_version}_z{}_q{}_{hash:016x}.json",
            cfg.z, cfg.ion_charge
        ));
        let fresh = dir.join(format!(
            "cc_report_{fresh_version}_z{}_q{}_{hash:016x}.json",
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

    let _ = fs::remove_dir_all(&dir);
    Ok(())
}

fn fine_structure_config(z: u32, mass: u32, use_dea: bool) -> CcConfig {
    CcConfig {
        z,
        mass_number: Some(mass),
        l_max: 2,
        n_fno: 6,
        n_spans: 28,
        r_max: Some(32.0),
        core_min_energy_au: -50.0,
        breit: BreitMode::FullStaticBreit,
        qed: QedConfig::none(),
        include_polarizability: false,
        use_dea,
        ..Default::default()
    }
}

// The ablation keeps the Dirac–Fock and FNO spinors and Fock energies fixed.
fn without_correlated_breit(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
) -> (CoulombSpace, CcsdCore) {
    let coulomb = CoulombSpace::build_from_parts(
        df,
        cs.orbs.clone(),
        cs.core_indices.clone(),
        cs.virt_indices.clone(),
        cs.core_by_kap.clone(),
        cs.virt_by_kap.clone(),
        cfg.k_max,
        cfg.kernel_rank_tol,
        BreitMode::None,
    );
    let cc = solve_ccsd_core(&coulomb, cfg);
    assert!(cc.is_converged());
    (coulomb, cc)
}

#[test]
fn test_correlated_breit_lithium_fine_structure() -> Result<()> {
    let cfg = fine_structure_config(3, 7, false);
    let (df, cs, cc, solver, _) = cc_reference(&cfg, CcSectorKind::OneValenceEa)?;
    let (coulomb, cc_coulomb) = without_correlated_breit(&df, &cs, &solver);
    let split = |cs: &CoulombSpace, cc: &CcsdCore| {
        let energy = |kappa| {
            let v = cs.lowest_valence_idx(kappa).unwrap();
            let state = solve_ccsd_valence(cs, cc, v, &solver);
            assert!(state.final_residual <= solver.tol);
            cs.orbs[v].energy_au + state.delta_e_au
        };
        HA_TO_CM * (energy(-2) - energy(1))
    };
    let (before, after) = (split(&coulomb, &cc_coulomb), split(&cs, &cc));
    // Sansonetti et al., Phys. Rev. Lett. 107, 023001 (2011).
    let experiment = 0.33534;
    eprintln!("Li 2P interval (cm^-1): {before:.8} -> {after:.8}, experiment {experiment}");
    assert!(0.0 < after && after < before);
    Ok(())
}

#[test]
fn test_correlated_breit_beryllium_fine_structure() -> Result<()> {
    let cfg = fine_structure_config(4, 9, true);
    let (df, cs, cc, solver, cbs) = cc_reference(&cfg, CcSectorKind::TwoValenceDea)?;
    let (coulomb, cc_coulomb) = without_correlated_breit(&df, &cs, &solver);
    let full_coulomb = CoulombSpace::build(
        &df,
        &LccsdConfig { breit_mode: BreitMode::None, n_virt_per_kappa: 24, ..solver.clone() },
    );
    let cbs_coulomb = CoreHoleMp2CbsRemainder::compute(&full_coulomb, &coulomb);
    let split =
        |cs: &CoulombSpace, cc: &CcsdCore, cbs: CoreHoleMp2CbsRemainder| -> Result<[f64; 2]> {
            let sector = DeaHamiltonian::new(cs, cc, 0, 1)?;
            let ip = Arc::new(
                cs.core_by_kap
                    .iter()
                    .map(|(&kap, ids)| {
                        IpHoleSelfEnergy::build(cs, cc, ids[0])
                            .map(|table| (kap, table))
                            .map_err(anyhow::Error::msg)
                    })
                    .collect::<Result<_>>()?,
            );
            let cbs = Arc::new(cbs);
            let threshold = sector.first_ionization_threshold()?;
            let mut e = [0.0; 3];
            for (j, energy) in e.iter_mut().enumerate() {
                let mut sec = sector.with_symmetry(j, 1)?;
                sec.set_ip_hole_self_energy(Arc::clone(&ip), Some(Arc::clone(&cbs)), threshold)?;
                let roots = sec.solve_right(1, 1e-10)?;
                *energy = sec.solve_roots_consistent(&[0], &roots, 1e-10)?[0].energy;
            }
            Ok([HA_TO_CM * (e[1] - e[0]), HA_TO_CM * (e[2] - e[1])])
        };
    let before = split(&coulomb, &cc_coulomb, cbs_coulomb)?;
    let after = split(&cs, &cc, cbs.unwrap())?;
    // NIST Be I 2s2p 3P levels (https://physics.nist.gov/PhysRefData/Handbook/Tables/berylliumtable5_a.htm).
    let experiment = [0.645, 2.345];
    eprintln!("Be 2s2p 3P intervals (cm^-1): {before:?} -> {after:?}, experiment {experiment:?}");
    for i in 0..2 {
        assert!(after[i] < before[i]);
        assert!((after[i] - experiment[i]).abs() < (before[i] - experiment[i]).abs());
    }
    Ok(())
}
