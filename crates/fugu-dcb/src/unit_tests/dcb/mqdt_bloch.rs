use super::*;

fn compact_workspace(
    z: u32,
    mass: u32,
    r0: f64,
    n_spans: usize,
    mut ci_cfg: DivalentCiConfig,
) -> DivalentBlochMqdtWorkspace {
    let mut cfg = DcbConfig::standard(z, Some(mass), 2);
    cfg.r_max = r0;
    cfg.n_spans = n_spans;
    cfg.l_max = ci_cfg.l_ci.max(3);
    let df = DiracFockAtom::solve(cfg);
    let rpa = Rpa4cSolution::solve(&df, 1, 0.0);
    let rpa2 = Rpa4cSolution::solve(&df, 2, 0.0);
    let (df_bloch, u_r0_map) = df.to_bloch_basis();
    let eng_bloch = SigmaInfEngine::build(
        &df_bloch,
        SigmaInfConfig {
            l_max: df_bloch.cfg.l_max,
            n_virt_per_kappa: 12,
            n_omega: 8,
            n_brueckner_orbs: 8,
            extrapolate_l_max: true,
            ..Default::default()
        },
    );
    ci_cfg.sigma1_eval_at_threshold = true;
    let ci = DivalentCiSpace::build(&df_bloch, &eng_bloch, Some(&u_r0_map), ci_cfg);
    let alpha_d_ion_au = compute_ion_plus_alpha_d(&df_bloch, &rpa, &ci);
    let (target_e1_me, target_e2_me) = compute_target_multipole_tables(&df_bloch, &rpa, &rpa2, &ci);
    DivalentBlochMqdtWorkspace {
        z,
        r0,
        df_bloch,
        u_r0_map,
        eng_bloch,
        ci,
        alpha_d_core_au: rpa.alpha_core_au,
        alpha_d_ion_au,
        target_e1_me,
        target_e2_me,
    }
}
#[test]
fn test_noninteracting_bloch_mqdt_matches_exact_1e_dirac_bloch_to_1e_12() {
    // Exact mathematical oracle: with `V_12 = 0` and `Sigma_1 = 0`, the multi-channel
    // 2-electron Dirac-Bloch R-matrix + Chebyshev Buttle completion MUST equal the exact
    // 1-electron Dirac-Bloch R-matrix `0.5 * u^T (H_Bloch - eps S)^{-1} u` on BOTH
    // single-channel `0+` (`s1/2`) AND multi-channel `1-` (`p1/2, p3/2`, zero off-diagonal),
    // including smoothly across removable `ci_dhf_e` poles!
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 8,
        n_orb_high_l: 4,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ws = compact_workspace(2, 4, 16.0, 36, ci_cfg);

    // 1. Single-channel `0+` (`s1/2`)
    let sec0 = ws.build_sector_with_options(0, 0, &[-1], false, false);
    assert_eq!(sec0.n_open, 1);
    let e_t = sec0.threshold0_au;
    let eval_1e_lu = |kap: i32, eps: f64| -> f64 {
        let bas = &ws.df_bloch.bases[&kap];
        let h_b = &ws.df_bloch.fock_mats[&kap];
        let u_vec = crate::linalg::col_from_slice(&ws.u_r0_map[&kap]);
        let l_mat = crate::linalg::cholesky_lower(&bas.overlap).unwrap();
        let eye = Mat::<f64>::identity(bas.n_dim, bas.n_dim);
        let l_inv = crate::linalg::solve_lower_triangular_mat(&l_mat, &eye).unwrap();
        let mut m = crate::linalg::matmul_tr_b(&crate::linalg::matmul(&l_inv, h_b), &l_inv);
        for i in 0..m.nrows() {
            m[(i, i)] -= eps;
        }
        let u_o = crate::linalg::matvec(&l_inv, &u_vec);
        let x = crate::linalg::lu_solve_vec(&m, &u_o).unwrap();
        0.5 * crate::linalg::dot(u_o.as_ref(), x.as_ref())
    };
    let eval_1e_spec = |kap: i32, eps: f64| -> f64 {
        let bas = &ws.df_bloch.bases[&kap];
        let h_b = &ws.df_bloch.fock_mats[&kap];
        let u_vec = crate::linalg::col_from_slice(&ws.u_r0_map[&kap]);
        let (evals, evecs) = bas.solve_eigen(h_b);
        let mut acc = 0.0;
        for (m, &em) in evals.iter().enumerate() {
            let um = crate::linalg::dot(u_vec.as_ref(), evecs.col(m));
            acc += 0.5 * um * um / (em - eps);
        }
        acc
    };
    for &eps in &[-0.05_f64, -0.04, -0.012, -0.001] {
        let r_2e = sec0.eval_r_rel_matrix(e_t + eps, true)[(0, 0)];
        let r_spec = eval_1e_spec(-1, eps);
        let r_lu = eval_1e_lu(-1, eps);
        let rel_spec = (r_2e - r_spec).abs() / (1.0 + r_spec.abs());
        let rel_lu = (r_2e - r_lu).abs() / (1.0 + r_lu.abs());
        assert!(
            rel_spec < 5.0e-12,
            "V12=0 0+ spectral mismatch at eps={eps}: 2e={r_2e:.14} vs spec={r_spec:.14} (rel={rel_spec:.3e})"
        );
        // Independent LU check: `||H_Dirac|| ~ 10^6` gives `~1e-10` LU conditioning near poles.
        assert!(
            rel_lu < 1.0e-8,
            "V12=0 0+ LU mismatch at eps={eps}: 2e={r_2e:.14} vs lu={r_lu:.14} (rel={rel_lu:.3e})"
        );
    }

    // 2. Multi-channel `1-` (`p1/2` and `p3/2` open channels)
    let sec1m = ws.build_sector_with_options(1, 1, &[-1], false, false);
    assert_eq!(sec1m.n_open, 2);
    for &eps in &[-0.04_f64, -0.012, -0.001] {
        let r_mat = sec1m.eval_r_rel_matrix(e_t + eps, true);
        for a in 0..2 {
            let kap = sec1m.channels[a].outer_kappa;
            let r_spec = eval_1e_spec(kap, eps);
            let r_lu = eval_1e_lu(kap, eps);
            let rel_spec = (r_mat[(a, a)] - r_spec).abs() / (1.0 + r_spec.abs());
            let rel_lu = (r_mat[(a, a)] - r_lu).abs() / (1.0 + r_lu.abs());
            assert!(
                rel_spec < 5.0e-12 && rel_lu < 1.0e-8,
                "V12=0 1- diag[{a}] (kap={kap}) mismatch at eps={eps}: rel_spec={rel_spec:.3e}, rel_lu={rel_lu:.3e}"
            );
        }
        assert!(
            r_mat[(0, 1)].abs() < 1.0e-13 && r_mat[(1, 0)].abs() < 1.0e-13,
            "V12=0 1- off-diagonal not zero at eps={eps}: {:.3e}",
            r_mat[(0, 1)]
        );
    }

    // 3. Verify exact C^infty Buttle evaluation directly across a removable `ci_dhf_e` pole
    let e_pole = sec0.buttle_data[0]
        .ci_dhf_e
        .iter()
        .copied()
        .find(|&eb| (-0.60..=0.05).contains(&eb))
        .expect("expected a DHF Bloch pole inside valence energy range");
    let b_m = sec0.buttle_correction(0, e_pole - 1.0e-5);
    let b_0 = sec0.buttle_correction(0, e_pole);
    let b_p = sec0.buttle_correction(0, e_pole + 1.0e-5);
    let interp_err = (b_0 - 0.5 * (b_m + b_p)).abs();
    assert!(
        b_0.is_finite() && interp_err < 1.0e-10,
        "Buttle correction not smooth at removable pole e={e_pole:.6}: b_m={b_m:.9}, b_0={b_0:.9}, b_p={b_p:.9}"
    );
}

fn interacting_helium_workspace() -> DivalentBlochMqdtWorkspace {
    let ci_cfg = DivalentCiConfig {
        l_ci: 3,
        n_orb_per_kappa: 9,
        n_orb_high_l: 6,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    compact_workspace(2, 4, 18.0, 22, ci_cfg)
}

#[test]
fn test_bloch_mqdt_helium_preserves_bound_channel_normalization() {
    let ws = interacting_helium_workspace();
    let targets = [-1, 1, -2];
    let e30 = -0.5 / (30.0 * 30.0);
    let sec_1s0 = ws.build_sector(0, 0, &targets);
    let sec_p1 = ws.build_sector(1, 1, &targets);
    let ev_p1 = sec_p1.eval_open_mqdt(sec_p1.threshold0_au + e30).unwrap();

    assert!(ev_p1.k_asymmetry < 1.0e-8, "He 1- K_raw asymmetry = {:.3e}", ev_p1.k_asymmetry);
    assert!((ws.alpha_d_ion_au - 0.28125).abs() < 0.002, "He+ alpha_d = {}", ws.alpha_d_ion_au);

    // Inner-sphere Landé factors of the lowest triplet and singlet 1s2p states.
    let gj_ci_3p1 =
        1.0 + (G_S - 1.0) * sec_p1.inner_spin_expectation(&sec_p1.ci_eigvecs.col(0).to_owned());
    let gj_ci_1p1 =
        1.0 + (G_S - 1.0) * sec_p1.inner_spin_expectation(&sec_p1.ci_eigvecs.col(1).to_owned());
    assert!(
        (gj_ci_3p1 - 1.50116).abs() < 1.0e-3 && (gj_ci_1p1 - 1.0).abs() < 1.0e-3,
        "He inner-sphere 1- CI Lande g_J mismatch: 3P1={gj_ci_3p1:.6}, 1P1={gj_ci_1p1:.6}"
    );
    // Verify exact `jj -> LS` singlet/triplet recoupling sign and Landé `g_J` on He `1-` (`3P1 / 1P1`)!
    let z_3p1 = [ev_p1.eigen_vecs[(0, 0)], ev_p1.eigen_vecs[(1, 0)]];
    let z_1p1 = [ev_p1.eigen_vecs[(0, 1)], ev_p1.eigen_vecs[(1, 1)]];
    let (s_3p1, t_3p1, gj_3p1) = sec_p1.open_channel_ls_projection(&z_3p1);
    let (s_1p1, t_1p1, gj_1p1) = sec_p1.open_channel_ls_projection(&z_1p1);
    assert!(
        t_3p1 > 0.999 && s_3p1 < 0.001 && (gj_3p1 - 1.50116).abs() < 0.002,
        "He 3P1 LS projection wrong: S={s_3p1:.5}, T={t_3p1:.5}, g_J={gj_3p1:.5}"
    );
    assert!(
        s_1p1 > 0.999 && t_1p1 < 0.001 && (gj_1p1 - 1.0).abs() < 0.002,
        "He 1P1 LS projection wrong: S={s_1p1:.5}, T={t_1p1:.5}, g_J={gj_1p1:.5}"
    );

    // Exercise Lu-Fano bound-level finder `find_bound_levels` + exact channel normalization on He `1S0` & `1-`
    let he_levels = sec_1s0.find_bound_levels(9.0, 12.0, 0.05);
    assert_eq!(
        he_levels.len(),
        3,
        "Expected 3 He 1S0 levels in nu=[9, 12], got {}",
        he_levels.len()
    );
    for lv in &he_levels {
        assert!((lv.open_weights[0] - 1.0).abs() < 1.0e-12);
        assert!(
            lv.open_channel_fraction > 0.998 && lv.closed_channel_fraction < 0.002,
            "He 1S0 open_frac={:.5}",
            lv.open_channel_fraction
        );
        assert!(lv.ls_singlet_weight > 0.9999 && lv.lande_gj.abs() < 1.0e-12);
    }
    let he_p1 = sec_p1.find_bound_levels(9.5, 11.5, 0.05);
    assert!(he_p1.len() >= 4, "Expected >=4 He 1- (3P1, 1P1) levels in [9.5, 11.5]");
    for lv in &he_p1 {
        assert!(
            lv.open_channel_fraction > 0.995,
            "He 1- open_frac={:.5} at nu={:.4}",
            lv.open_channel_fraction,
            lv.nu
        );
        assert!(
            (lv.lande_gj - 1.0).abs() < 0.01 || (lv.lande_gj - 1.50116).abs() < 0.01,
            "He 1- unexpected Lande g_J={:.5}",
            lv.lande_gj
        );
    }

    // Verify `nu_min <= 0.0` safe clamping inside `find_bound_levels` (no NaN or panic)
    let clamped = sec_1s0.find_bound_levels(-1.0, 5.5, 0.05);
    assert!(
        clamped.len() >= 2 && clamped.iter().all(|lv| lv.nu >= 2.6 && lv.nu.is_finite()),
        "find_bound_levels failed safe clamping for nu_min=-1.0: got {} levels",
        clamped.len()
    );
}

#[test]
fn test_bloch_mqdt_helium_preserves_d_and_f_multiplets() {
    let ws = interacting_helium_workspace();
    let targets = [-1, 1, -2];
    let sec_d2 = ws.build_sector(2, 0, &targets);
    let sec_f3 = ws.build_sector(3, 1, &targets);

    // Low-n D levels test the inner-sphere spin contribution to g_J.
    let he_d2_low = sec_d2.find_bound_levels(2.8, 4.5, 0.04);
    let n_d2_singlet = he_d2_low.iter().filter(|lv| (lv.lande_gj - 1.0).abs() < 0.005).count();
    let n_d2_triplet = he_d2_low.iter().filter(|lv| (lv.lande_gj - 1.16705).abs() < 0.005).count();
    assert_eq!(
        (he_d2_low.len(), n_d2_singlet, n_d2_triplet),
        (4, 2, 2),
        "He low-n 2+ (3D2/1D2, inner-sphere dominated) Lande g_J mismatch: {:?}",
        he_d2_low
            .iter()
            .map(|lv| (lv.nu, lv.open_channel_fraction, lv.lande_gj))
            .collect::<Vec<_>>()
    );

    // Verify near-degenerate orthogonal doublet preservation on He `3-` (`10F3 / 11F3`, splitting < 1e-3):
    // in He `1s nf`, relativistic fine structure exceeds tiny `f`-wave exchange so both doublets sit in
    // intermediate/`jj` coupling (`g_J ~ 1.048, 1.035`), obeying the exact Zeeman trace rule
    // `g_J(a) + g_J(b) = g(1F3) + g(3F3) = 2 + (G_S - 1) / 12 = 2.08353`.
    let he_f3 = sec_f3.find_bound_levels(9.5, 11.5, 0.05);
    assert_eq!(
        he_f3.len(),
        4,
        "Expected 4 He 3- (10F3/11F3 near-degenerate doublets) in [9.5, 11.5], got {}",
        he_f3.len()
    );
    let expected_trace = 2.0 + (G_S - 1.0) / 12.0;
    for pair in he_f3.as_chunks::<2>().0 {
        let split = (pair[1].nu - pair[0].nu).abs();
        let trace = pair[0].lande_gj + pair[1].lande_gj;
        assert!(
            split < 2.0e-3 && (trace - expected_trace).abs() < 2.0e-3,
            "He 3- doublet mismatch: split={split:.5}, g_J=({:.5}, {:.5}), trace={trace:.5} vs {expected_trace:.5}",
            pair[0].lande_gj,
            pair[1].lande_gj
        );
    }
}

#[test]
fn test_bloch_mqdt_be_branches_wrap_without_missing_roots() {
    // Fast non-ignored core-correlated (`1s^2` core, `Sigma_1^(inf) + Sigma_2^(RPA)`) Bloch-MQDT
    // verification on `9Be` (`Z = 4`). Also exercises `find_bound_levels` right at the
    // `mu = +-0.5` branch cut (`9Be 3S1` has `mu ~ +-0.50`!).
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 10,
        n_orb_high_l: 6,
        include_sigma1: true,
        include_sigma2: true,
        include_l_extrap_sigma1: true,
        ..DivalentCiConfig::default()
    };
    let targets = DivalentBlochMqdtWorkspace::default_target_kappas(4);
    let ws = compact_workspace(4, 9, 20.0, 22, ci_cfg);
    let e30 = -0.5 / (30.0 * 30.0);
    let sec_0p = ws.build_sector(0, 0, targets);
    let sec_1p = ws.build_sector(1, 0, targets);
    let sec_1m = ws.build_sector(1, 1, targets);
    let ev_0p = sec_0p.eval_open_mqdt(sec_0p.threshold0_au + e30).unwrap();
    let ev_1p = sec_1p.eval_open_mqdt(sec_1p.threshold0_au + e30).unwrap();
    let ev_1m = sec_1m.eval_open_mqdt(sec_1m.threshold0_au + e30).unwrap();
    assert!(ev_1p.k_asymmetry < 1.0e-6, "9Be 1+ asym={:.3e}", ev_1p.k_asymmetry);
    assert!(ev_1m.k_asymmetry < 1.0e-6, "9Be 1- asym={:.3e}", ev_1m.k_asymmetry);
    assert!(
        ev_0p.eigen_mus[0].is_finite() && ev_1p.eigen_mus.len() == 2 && ev_1m.eigen_mus.len() == 2
    );

    // `9Be 1+` has `3S1` near `mu ~ +-0.5` and `3D1` near `mu ~ +0.03`: verify `find_bound_levels`
    // finds BOTH `3S1` and `3D1` cleanly across `nu in [8.2, 11.2]` (6 bound levels, 3 per series)
    // with zero missed levels across any `mu = +0.5 <-> -0.5` branch wrap!
    let levels_1p = sec_1p.find_bound_levels(8.2, 11.2, 0.04);
    assert_eq!(
        levels_1p.len(),
        6,
        "Expected 6 bound levels (3x 3S1 + 3x 3D1) in 9Be 1+ nu=[8.2, 11.2], got {}: {:?}",
        levels_1p.len(),
        levels_1p.iter().map(|lv| (lv.nu, lv.mu_mod1, lv.lande_gj)).collect::<Vec<_>>()
    );
    for lv in &levels_1p {
        assert!(lv.open_channel_fraction > 0.90 && lv.lande_gj.is_finite());
    }
}

#[test]
fn test_outer_multipole_matrix_symmetry_sign_and_polarizability_sum_rule() {
    // Verify symmetry, exact sign vs `DivalentCiSpace::v_dir_j`, and zero double-counting
    // in `alpha_d_rem_au` on both `He` (exact bare Coulomb) and `9Be` (RPA-screened core).
    let he_ci = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 8,
        n_orb_high_l: 4,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ws_he = compact_workspace(2, 4, 18.0, 22, he_ci);
    let sec_he_1m = ws_he.build_sector(1, 1, &[-1, 1, -2]);
    let n_ch = sec_he_1m.channels.len();
    for a in 0..n_ch {
        for b in 0..n_ch {
            assert!(
                (sec_he_1m.outer_dipole_mat[(a, b)] - sec_he_1m.outer_dipole_mat[(b, a)]).abs()
                    < 1.0e-14,
                "He dipole coupling asymmetry at ({a},{b})"
            );
            assert!(
                (sec_he_1m.outer_quadrupole_mat[(a, b)] - sec_he_1m.outer_quadrupole_mat[(b, a)])
                    .abs()
                    < 1.0e-14,
                "He quadrupole coupling asymmetry at ({a},{b})"
            );
        }
    }
    // Check sign and asymptotic magnitude of `a^(1)` directly against `DivalentCiSpace::v_dir_j`
    // on an outer `p <-> d` pair where the centrifugal barrier puts `r_2 >> r_1` so
    // `r_< / r_>^2 -> r_1 / r_2^2`, giving `v_dir_j ~ a^(1) * <oa | r^-2 | ob>`.
    let open_p = 0usize;
    let closed_d = (sec_he_1m.n_open..n_ch)
        .find(|&c| sec_he_1m.channels[c].outer_l == 2)
        .expect("expected closed (2p, nd) channel in He 1-");
    let a1_val = sec_he_1m.outer_dipole_mat[(open_p, closed_d)];
    assert!(a1_val.abs() > 1.0e-3, "expected nonzero He 1s<->2p outer dipole coupling");
    let ta = sec_he_1m.channels[open_p].target_orb_id;
    let tb = sec_he_1m.channels[closed_d].target_orb_id;
    let oa = *ws_he.ci.orbs_by_kap[&sec_he_1m.channels[open_p].outer_kappa].last().unwrap();
    let ob = *ws_he.ci.orbs_by_kap[&sec_he_1m.channels[closed_d].outer_kappa].last().unwrap();
    let v_ci = ws_he.ci.v_dir_j(ta, oa, tb, ob, sec_he_1m.j_tot);
    assert!(v_ci != 0.0, "expected nonzero bare CI v_dir_j for sign check");
    let sa = build_brueckner_spinor(&ws_he.df_bloch, &ws_he.ci.orbs[oa]).unwrap();
    let sb = build_brueckner_spinor(&ws_he.df_bloch, &ws_he.ci.orbs[ob]).unwrap();
    let rad_inv_r2: f64 = (0..ws_he.df_bloch.grid.n_quad())
        .map(|iq| {
            let r = ws_he.df_bloch.grid.r[iq];
            ws_he.df_bloch.grid.w[iq] * (sa.p[iq] * sb.p[iq] + sa.q[iq] * sb.q[iq]) / (r * r)
        })
        .sum();
    let v_asymp = a1_val * rad_inv_r2;
    assert!(
        v_ci * v_asymp > 0.0 && (v_ci - v_asymp).abs() / v_ci.abs() < 0.05,
        "a^(1) sign/magnitude mismatch vs DivalentCiSpace::v_dir_j: v_ci={v_ci:.6e}, a1*<r^-2>={v_asymp:.6e}"
    );

    // On 9Be, verify `2 * sum_{beta in 2p} a1[alpha, beta]^2 / dE` matches the exact RPA `2s -> 2p`
    // polarizability contribution to `< 1e-12`, ensuring zero double-counting in `alpha_d_rem_au`.
    let be_ci = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 8,
        n_orb_high_l: 4,
        include_sigma1: true,
        include_sigma2: true,
        include_l_extrap_sigma1: true,
        ..DivalentCiConfig::default()
    };
    let ws_be = compact_workspace(4, 9, 20.0, 22, be_ci);
    let sec_be_0p = ws_be.build_sector(0, 0, &[-1, 1, -2]);
    let mut alpha_explicit = 0.0_f64;
    for beta in 0..sec_be_0p.channels.len() {
        let de = sec_be_0p.channels[beta].threshold_au - sec_be_0p.channels[0].threshold_au;
        if de > 1.0e-6 {
            let a1 = sec_be_0p.outer_dipole_mat[(0, beta)];
            alpha_explicit += 2.0 * a1 * a1 / de;
        }
    }
    let s_orb = ws_be.ci.target_orbital(-1).unwrap();
    let mut alpha_2s_2p = 0.0_f64;
    for &pkap in &[1i32, -2i32] {
        let p_orb = ws_be.ci.target_orbital(pkap).unwrap();
        let d_red = ws_be.target_e1_me[&(s_orb.id, p_orb.id)];
        alpha_2s_2p += (d_red * d_red) / (3.0 * (p_orb.energy_au - s_orb.energy_au));
    }
    assert!(
        (alpha_explicit - alpha_2s_2p).abs() < 1.0e-12,
        "9Be 0+ dipole sum rule mismatch: explicit={alpha_explicit:.14} vs rpa_2s2p={alpha_2s_2p:.14}"
    );
    assert!(
        (sec_be_0p.alpha_d_rem_au[0]
            - (ws_be.alpha_d_ion_au - alpha_2s_2p).max(ws_be.alpha_d_core_au))
        .abs()
            < 1.0e-12,
        "9Be residual polarizability mismatch"
    );
}

#[test]
fn test_outer_propagator_zero_coupling_matches_r0_matching_to_1e_11() {
    let ws = interacting_helium_workspace();
    let targets = [-1, 1, -2];
    let e_test = -0.5 / (12.5 * 12.5);
    for (j, par, lbl) in [(1usize, 1usize, "1-"), (1usize, 0usize, "1+")] {
        let mut sec_off = ws.build_sector(j, par, &targets);
        sec_off.alpha_d_outer_au = 0.0;
        sec_off.alpha_d_rem_au.fill(0.0);
        sec_off.outer_dipole_mat.fill(0.0);
        sec_off.outer_quadrupole_mat.fill(0.0);
        sec_off.use_outer_channel_coupling = false;
        sec_off.outer_r_match = sec_off.r0;

        let mut sec_on = ws.build_sector(j, par, &targets);
        sec_on.alpha_d_outer_au = 0.0;
        sec_on.alpha_d_rem_au.fill(0.0);
        sec_on.outer_dipole_mat.fill(0.0);
        sec_on.outer_quadrupole_mat.fill(0.0);
        sec_on.use_outer_channel_coupling = true;
        sec_on.outer_r_match = 90.0;

        let ev_off = sec_off.eval_open_mqdt(sec_off.threshold0_au + e_test).unwrap();
        let ev_on = sec_on.eval_open_mqdt(sec_on.threshold0_au + e_test).unwrap();
        let mut max_diff = 0.0_f64;
        for r in 0..sec_on.n_open {
            for c in 0..sec_on.n_open {
                max_diff = max_diff.max((ev_on.k_eff[(r, c)] - ev_off.k_eff[(r, c)]).abs());
            }
        }
        assert!(
            max_diff < 1.0e-11,
            "He {lbl} zero-coupling K_eff mismatch vs r0 matching: max_diff={max_diff:.3e}"
        );
        assert!(
            ev_on.k_asymmetry < 1.0e-10,
            "He {lbl} zero-coupling K_raw asymmetry: {:.3e}",
            ev_on.k_asymmetry
        );
        assert!(
            ev_on.outer_match_residual < 1.0e-11,
            "He {lbl} zero-coupling outer match residual: {:.3e}",
            ev_on.outer_match_residual
        );
        // Verify coupled bound-state outer norms match exact uncoupled Green's identity.
        let z0 = [ev_off.eigen_vecs[(0, 0)], ev_off.eigen_vecs[(1, 0)]];
        let (of_off, cf_off, _, _, gj_off) = sec_off.eval_bound_observables(12.5, &z0);
        let (of_on, cf_on, _, _, gj_on) = sec_on.eval_bound_observables(12.5, &z0);
        assert!(
            (of_on - of_off).abs() < 1.0e-3
                && (cf_on - cf_off).abs() < 1.0e-3
                && (gj_on - gj_off).abs() < 1.0e-3,
            "He {lbl} zero-coupling norm mismatch: off=({of_off:.5},{cf_off:.5},{gj_off:.5}) vs on=({of_on:.5},{cf_on:.5},{gj_on:.5})"
        );
    }
}

#[test]
fn test_outer_propagator_coupled_dipole_recovers_adiabatic_polarization_limit() {
    // Synthetic 2-channel system: open s1/2 (l=0, E_th=0) coupled via a^(1) = 2.0 to
    // closed p1/2 (l=1, E_th=dE). In the adiabatic limit dE >> 1/r0^2, the exact coupled
    // problem must approach the single-channel polarization potential -alpha_eff / (2 r^4)
    // with alpha_eff = 2 * a1^2 / dE (attractive, mu > 0).
    let r0 = 20.0_f64;
    let r1 = 100.0_f64;
    let eps0 = -0.5 / (16.5 * 16.5);
    let a1_val = 2.0_f64;
    let seaton = SeatonInterpolator::new_znet(r0, 2, 1.0);
    let (f0, fp0, g0, gp0) = seaton.eval_fg(eps0, 0);
    let (u0, up0) = (f0, fp0); // exact pure-Coulomb inner boundary (mu_0 = 0)
    let p_mat = Mat::from_fn(2, 2, |i, j| {
        if i == 0 && j == 0 {
            u0
        } else if i == 1 && j == 1 {
            1.0
        } else {
            0.0
        }
    });
    let mut a1 = Mat::<f64>::zeros(2, 2);
    a1[(0, 1)] = a1_val;
    a1[(1, 0)] = a1_val;
    let a2 = Mat::<f64>::zeros(2, 2);
    let alpha_rem = [0.0_f64, 0.0_f64];

    let mut prev_rel = f64::INFINITY;
    for &de in &[0.5_f64, 2.0, 8.0] {
        // Use a non-resonant inner Neumann condition `u_c'(r0) = 0` (`dp[(1,1)] = 0`) so the
        // closed channel has no artificial Feshbach pole at `r0` (setting `u_c'(r0) = l_out u_c(r0)`
        // would match the outward decaying log-derivative and create a bogus bound-state pole!).
        let dp_mat = Mat::from_fn(2, 2, |i, j| if i == 0 && j == 0 { up0 } else { 0.0 });
        let res = propagate_outer_coupled(
            &seaton,
            r0,
            r1,
            eps0,
            0.0,
            &[0, 1],
            &[0.0, de],
            1,
            &a1,
            &a2,
            &alpha_rem,
            0.0,
            &p_mat,
            &dp_mat,
        )
        .expect("synthetic coupled dipole propagation failed");
        assert!(
            res.outer_match_residual < 1.0e-11,
            "synthetic dE={de} outer match residual={:.3e}",
            res.outer_match_residual
        );
        let mu_coupled = res.k_raw[(0, 0)].atan() / PI;

        // Independent 1D RK4 adiabatic reference on `[r0, r1]` starting from the same regular
        // wave `(f0, fp0)` under `-alpha_eff / (2 r^4)` (not `outer_logderiv_numerov_znet`, which
        // at half-integer `nu = 16.5` tracks the decaying `g` wave 90° out of phase with `f`).
        let alpha_eff = 2.0 * a1_val * a1_val / de;
        let rk4_1d = |mut u: f64, mut up: f64, alpha: f64| -> (f64, f64) {
            let n = 4000usize;
            let h = (r1 - r0) / (n as f64);
            let w_fn = |rv: f64| -2.0 / rv - 2.0 * eps0 - alpha / (rv * rv * rv * rv);
            let mut r = r0;
            for _ in 0..n {
                let (w0, wm, w1) = (w_fn(r), w_fn(r + 0.5 * h), w_fn(r + h));
                let (k1u, k1v) = (up, w0 * u);
                let (k2u, k2v) = (up + 0.5 * h * k1v, wm * (u + 0.5 * h * k1u));
                let (k3u, k3v) = (up + 0.5 * h * k2v, wm * (u + 0.5 * h * k2u));
                let (k4u, k4v) = (up + h * k3v, w1 * (u + h * k3u));
                u += h * (k1u + 2.0 * k2u + 2.0 * k3u + k4u) / 6.0;
                up += h * (k1v + 2.0 * k2v + 2.0 * k3v + k4v) / 6.0;
                r += h;
            }
            (u, up)
        };
        let (f1, fp1) = rk4_1d(f0, fp0, 0.0);
        let (g1, gp1) = rk4_1d(g0, gp0, 0.0);
        let (u1, up1) = rk4_1d(f0, fp0, alpha_eff);
        let m1 = g1 * up1 - gp1 * u1;
        let m2 = f1 * up1 - fp1 * u1;
        let mu_ad = (m2 / m1).atan() / PI;
        assert!(
            mu_coupled > 0.0 && mu_ad > 0.0,
            "expected attractive shift at dE={de}: mu_coupled={mu_coupled:+.6e}, mu_ad={mu_ad:+.6e}"
        );
        let rel = (mu_coupled - mu_ad).abs() / mu_ad;
        assert!(
            rel < prev_rel,
            "expected monotonic convergence to adiabatic limit at dE={de}: rel={rel:.4e} vs prev={prev_rel:.4e}"
        );
        prev_rel = rel;
    }
    assert!(prev_rel < 0.01, "dE=8.0 adiabatic limit error too large: {prev_rel:.4e}");
}

#[test]
fn test_outer_channel_coupling_be9_reciprocity_and_r0_stability() {
    let ci_cfg = DivalentCiConfig {
        l_ci: 2,
        n_orb_per_kappa: 8,
        n_orb_high_l: 4,
        include_sigma1: true,
        include_sigma2: true,
        include_l_extrap_sigma1: true,
        ..DivalentCiConfig::default()
    };
    let targets = DivalentBlochMqdtWorkspace::default_target_kappas(4);
    let e25 = -0.5 / (25.0 * 25.0);
    let ws14 = compact_workspace(4, 9, 14.0, 22, ci_cfg.clone());
    let ws20 = compact_workspace(4, 9, 20.0, 22, ci_cfg);

    for (j, par, lbl) in [(0usize, 0usize, "0+"), (1usize, 0usize, "1+"), (1usize, 1usize, "1-")] {
        let s14 = ws14.build_sector(j, par, targets);
        let s20 = ws20.build_sector(j, par, targets);
        assert!(s14.use_outer_channel_coupling && s20.use_outer_channel_coupling);
        let ev14 = s14.eval_open_mqdt(s14.threshold0_au + e25).unwrap();
        let ev20 = s20.eval_open_mqdt(s20.threshold0_au + e25).unwrap();
        assert!(
            ev14.k_asymmetry < 1.0e-6 && ev20.k_asymmetry < 1.0e-6,
            "9Be {lbl} K_raw asym: r14={:.3e}, r20={:.3e}",
            ev14.k_asymmetry,
            ev20.k_asymmetry
        );
        for (idx, (&m14, &m20)) in ev14.eigen_mus.iter().zip(ev20.eigen_mus.iter()).enumerate() {
            let drift = wrap_half(m14 - m20).abs();
            assert!(
                drift < 0.008,
                "9Be {lbl} ch {idx} r0=14 vs r0=20 drift={drift:.5} (m14={m14:+.5}, m20={m20:+.5})"
            );
        }
    }
    let s20_1p = ws20.build_sector(1, 0, targets);
    let lvs = s20_1p.find_bound_levels(8.2, 10.2, 0.05);
    assert!(
        lvs.len() >= 4
            && lvs.iter().all(|lv| lv.open_channel_fraction > 0.90 && lv.lande_gj.is_finite()),
        "9Be 1+ coupled bound levels unexpected: {:?}",
        lvs.iter().map(|lv| (lv.nu, lv.open_channel_fraction, lv.lande_gj)).collect::<Vec<_>>()
    );
}
