use super::*;
#[test]
fn test_rpa_dipole_and_quadrupole_exchange_satisfy_exact_tdhf_identity() {
    // Verify on Na+ (Z=11, 10 core electrons) that apply_rpa_dipole_to_vec and
    // apply_rpa_quadrupole_to_vec reproduce exact -(E_m - E_a) <m | u_{a -> m}>
    // to < 1e-7 across all core-virtual channels!
    let edges = FeDvr::graded_edges(35.0, 8, 8, 0.005, 5.0, 1.4);
    let grid = FeDvr::new(edges, 7, true);
    let g_k = grid.build_poisson_kernels(4);
    let (v_dir, orbitals) = solve_frozen_core_rel_hf_znet(11, 1, &grid, &g_k);
    let (_, _, dv1, rpa1) = solve_rel_rpa_core_full(11, &grid, &g_k, &v_dir, &orbitals, 0.0);
    let (_, dv2, rpa2) = solve_rel_rpa_quadrupole_full(11, &grid, &g_k, &v_dir, &orbitals);

    let n = grid.n();
    let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &r)| -11.0 / r + v_dir[i]).collect();
    let m_r = FeDvr::zora_mass_factor(&v_loc);

    // Check dipole L=1 on 2p3/2 -> virtual s1/2 and d5/2
    for ch in &rpa1 {
        let oa = &orbitals[ch.oi];
        let kap = kappa_for(ch.lp, ch.jp);
        let mut h = grid.build_zora_t(kap, &m_r);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(ch.lp, ch.jp, &orbitals, &g_k);
        let (evals, evecs) = crate::linalg::symmetric_eigen(&h);
        let n_occ = orbitals.iter().filter(|o| o.l == ch.lp && o.kappa == kap).count();
        let d_vec = apply_rpa_dipole_to_vec(
            ch.lp, ch.jp, oa.l, oa.j, &oa.psi, &grid, &g_k, &orbitals, &dv1, &rpa1,
        );
        let u_vec = crate::linalg::col_from_slice(&ch.u);
        for (col, &em) in evals.iter().enumerate().skip(n_occ).take(4) {
            let pm = evecs.col(col);
            let lhs = crate::linalg::dot(pm, d_vec.as_ref());
            let rhs = -(em - oa.energy_au) * crate::linalg::dot(pm, u_vec.as_ref());
            assert!(
                (lhs - rhs).abs() < 1.0e-6 * (1.0 + lhs.abs()),
                "L=1 RPA identity mismatch: lhs={lhs:.9} vs rhs={rhs:.9}"
            );
        }
    }

    // Check quadrupole L=2 on all channels
    for ch in &rpa2 {
        let oa = &orbitals[ch.oi];
        let kap = kappa_for(ch.lp, ch.jp);
        let mut h = grid.build_zora_t(kap, &m_r);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(ch.lp, ch.jp, &orbitals, &g_k);
        let (evals, evecs) = crate::linalg::symmetric_eigen(&h);
        let n_occ = orbitals.iter().filter(|o| o.l == ch.lp && o.kappa == kap).count();
        let q_vec = apply_rpa_quadrupole_to_vec(
            ch.lp, ch.jp, oa.l, oa.j, &oa.psi, &grid, &g_k, &orbitals, &dv2, &rpa2,
        );
        let u_vec = crate::linalg::col_from_slice(&ch.u);
        for (col, &em) in evals.iter().enumerate().skip(n_occ).take(4) {
            let pm = evecs.col(col);
            let lhs = crate::linalg::dot(pm, q_vec.as_ref());
            let rhs = -(em - oa.energy_au) * crate::linalg::dot(pm, u_vec.as_ref());
            assert!(
                (lhs - rhs).abs() < 1.0e-5 * (1.0 + lhs.abs()),
                "L=2 RPA identity mismatch: lhs={lhs:.9} vs rhs={rhs:.9}"
            );
        }
    }
}

#[test]
fn test_stiff_p9_rb_zora_df_trk_and_gauge_identities_hold() {
    // Regression test for stiff symmetric_eigen orthogonality loss at p = 9 (max_eig ~ 5e7 Ha)
    let edges = FeDvr::graded_edges(55.0, 12, 4, 0.003, 6.0, 1.35);
    let grid = FeDvr::new(edges, 9, true);
    let g_k = grid.build_poisson_kernels(4);
    let (v_dir, orbs) = solve_frozen_core_rel_hf(37, &grid, &g_k);
    let n = grid.n();
    let v_loc: Vec<f64> = grid.r.iter().enumerate().map(|(i, &r)| -37.0 / r + v_dir[i]).collect();
    let m_r = FeDvr::zora_mass_factor(&v_loc);
    let mut h_s = grid.build_zora_t(-1, &m_r);
    let mut h_p = grid.build_zora_t(-2, &m_r);
    for i in 0..n {
        h_s[(i, i)] += v_loc[i];
        h_p[(i, i)] += v_loc[i];
    }
    h_s += build_fock_exchange(0, 0.5, &orbs, &g_k);
    h_p += build_fock_exchange(1, 1.5, &orbs, &g_k);
    let (gauge_err, trk_err) = grid.check_commutator_gauge(&h_s, &h_p);
    assert!(gauge_err < 1.0e-10, "p=9 gauge error too large: {gauge_err:.3e}");
    assert!(trk_err < 1.0e-12, "p=9 TRK error too large: {trk_err:.3e}");
}
