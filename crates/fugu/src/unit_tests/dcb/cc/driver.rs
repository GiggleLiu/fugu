use super::*;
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
fn test_rejects_open_shell_carbon() {
    let error = compute_cc_properties(&CcConfig { z: 6, ..Default::default() }).unwrap_err();
    assert!(error.to_string().contains("not a supported neutral closed-shell reference"));
}
