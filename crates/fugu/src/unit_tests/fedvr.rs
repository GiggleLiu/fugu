use super::*;
use crate::core_df::{build_fock_exchange, solve_frozen_core_rel_hf};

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
