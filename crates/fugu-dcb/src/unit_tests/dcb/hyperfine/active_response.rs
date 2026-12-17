use super::*;
use crate::dcb::dirac_fock::DcbConfig;
use crate::dcb::hyperfine::{a_mhz, Rpa4cM1Solution};
use crate::dcb::sigma_inf::SigmaInfConfig;

// A semicanonical secondary virtual spanning two canonical eigenvectors.
// Within the one-dimensional retained secondary space F is diagonal and
// its eigenvalue is the average of the two canonical eigenvalues.
fn mixed_virtual(a: &DiracSpinor, b: &DiracSpinor) -> DiracSpinor {
    let mix = |x: &[f64], y: &[f64]| {
        x.iter().zip(y).map(|(x, y)| (x - y) * std::f64::consts::FRAC_1_SQRT_2).collect()
    };
    DiracSpinor {
        energy_au: 0.5 * (a.energy_au + b.energy_au),
        p: mix(&a.p, &b.p),
        q: mix(&a.q, &b.q),
        dp_plus: mix(&a.dp_plus, &b.dp_plus),
        dq_minus: mix(&a.dq_minus, &b.dq_minus),
        coeffs: mix(&a.coeffs, &b.coeffs),
        ..a.clone()
    }
}

#[test]
fn test_active_reference_matches_explicit_rotated_spectrum_and_outer_core() {
    let mut cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    cfg.n_spans = 24;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);

    // Construct the reference independently from known canonical coefficients.
    // Keep the 2s and 2p holes, the lowest virtual and one mixed virtual per κ.
    let mut reference = df.clone();
    reference.core_orbitals.retain(|c| c.n == 2);
    for (&kappa, shell) in &mut reference.spectrum {
        let n_occ = df.n_core_by_kappa.get(&kappa).copied().unwrap_or(0);
        let mut kept: Vec<_> = shell[..n_occ].iter().filter(|c| c.n == 2).cloned().collect();
        reference.n_core_by_kappa.insert(kappa, kept.len());
        kept.push(shell[n_occ].clone());
        kept.push(mixed_virtual(&shell[n_occ + 1], &shell[n_occ + 2]));
        *shell = kept;
    }
    let eng = SigmaInfEngine::build(
        &reference,
        SigmaInfConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            n_brueckner_orbs: 2,
            n_omega: 8,
            extrapolate_l_max: false,
            ..Default::default()
        },
    );
    let model = NuclearMagnetizationModel::Point;
    let calc = |atom| compute_hfs_a_4c(atom, &eng, -1, 0, 1.5, 2.217522, model).unwrap();
    let expected = calc(&reference);
    let actual = compute_hfs_a_active(&df, &eng, -1, 0, 1.5, 2.217522, model).unwrap();
    assert!(expected.rpa_converged && actual.rpa_converged);
    // `SigmaInfEngine::solve_brueckner_state` now reconstructs directly from `eng.cs.orbs`,
    // so bare Brueckner legs match `expected` even when called with canonical `df`, whereas
    // full-DF M1 RPA still differs from active-space M1 RPA due to omitted core/virtuals.
    let canonical_legs = calc(&df);
    assert!(
        (canonical_legs.a_brueckner_bare_mhz - expected.a_brueckner_bare_mhz).abs() < 1e-9,
        "bare Brueckner should reconstruct on rotated eng.cs spinors: {} vs {}",
        canonical_legs.a_brueckner_bare_mhz,
        expected.a_brueckner_bare_mhz
    );
    assert!((canonical_legs.a_rpa_mhz - expected.a_rpa_mhz).abs() > 1e-5);
    // Restore just the 1s hole to check that the M1 response resolves its omission.
    reference.core_orbitals = df.core_orbitals.clone();
    let full_core = Rpa4cM1Solution::solve(&reference, model);
    let v = df.lowest_valence(0, 0.5).unwrap();
    let with_1s = a_mhz(full_core.reduced_matrix_element(&reference, v, v), v.j, 1.5, 2.217522);
    assert!((expected.a_rpa_mhz - with_1s).abs() > 1e-5);
    for (value, target) in [
        (actual.a_df_mhz, expected.a_df_mhz),
        (actual.a_rpa_mhz, expected.a_rpa_mhz),
        (actual.a_brueckner_bare_mhz, expected.a_brueckner_bare_mhz),
        (actual.a_brueckner_rpa_mhz, expected.a_brueckner_rpa_mhz),
        (actual.z_v, expected.z_v),
        (actual.a_brueckner_rpa_znorm_mhz, expected.a_brueckner_rpa_znorm_mhz),
    ] {
        assert!((value - target).abs() < 1e-9, "actual={value}, explicit={target}");
    }
}

#[test]
fn test_full_retention_fno_recovers_batch_one_reference() {
    use crate::dcb::fno::{build_fno_coulomb_space_from_full, FnoConfig};
    use crate::dcb::hyperfine::UniformBall;

    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.n_spans = 22;
    cfg.l_max = 1;
    let mut df = DiracFockAtom::solve(cfg);
    let n_full = 6;
    for (&kappa, shell) in &mut df.spectrum {
        shell.truncate(df.n_core_by_kappa.get(&kappa).copied().unwrap_or(0) + n_full);
    }
    let sigma = SigmaInfConfig {
        l_max: 1,
        n_virt_per_kappa: n_full,
        n_brueckner_orbs: n_full,
        n_omega: 10,
        extrapolate_l_max: false,
        ..Default::default()
    };
    let canonical = SigmaInfEngine::build(&df, sigma.clone());
    let mut fno = FnoConfig::for_valence_states(&[(-1, 0)], 1, n_full, None);
    fno.kernel_rank_tol = sigma.kernel_rank_tol;
    fno.compute_fno_mp2_diagnostics = false;
    let basis = build_fno_coulomb_space_from_full(&df, &canonical.cs, &fno);
    let active = SigmaInfEngine::build_from_cs(&df, basis.cs_fno, sigma);
    let model = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let full = compute_hfs_a_4c(&df, &canonical, -1, 0, 1.5, 3.256427, model).unwrap();
    let kept = compute_hfs_a_active(&df, &active, -1, 0, 1.5, 3.256427, model).unwrap();
    assert!(full.rpa_converged && kept.rpa_converged);
    for (value, expected) in [
        (kept.a_rpa_mhz, full.a_rpa_mhz),
        (kept.a_brueckner_bare_mhz, full.a_brueckner_bare_mhz),
        (kept.a_brueckner_rpa_znorm_mhz, full.a_brueckner_rpa_znorm_mhz),
        (kept.z_v, full.z_v),
        (kept.bohr_weisskopf_rel_shift, full.bohr_weisskopf_rel_shift),
    ] {
        assert!((value - expected).abs() < 1e-8, "retained={value}, full={expected}");
    }
}
