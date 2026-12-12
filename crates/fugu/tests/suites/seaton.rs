use super::rel_err;
use fugu::fedvr::FeDvr;
use fugu::seaton::SeatonInterpolator;
use fugu::{load_atom, AlkaliAtom};

#[test]
fn test_seaton_hydrogen_energies_and_trk_gauge() {
    let r0 = 35.0;
    let edges = FeDvr::graded_edges(r0, 10, 10, 0.005, 6.0, 1.25);
    let grid = FeDvr::new(edges, 8, false);
    let seaton = SeatonInterpolator::new(r0, 3);

    // Pure hydrogen s-wave inner R-matrix on [0, 35 a0]
    let n = grid.n();
    let mut h0 = grid.t_kin.clone();
    for i in 0..n {
        h0[(i, i)] += -1.0 / grid.r[i];
    }
    let (eig_vals, eig_vecs) = FeDvr::checked_symmetric_eigen(&h0);
    let b_amp = grid.boundary_amp;
    let eval_rmat = |e_au: f64| -> f64 {
        let mut r_mat = 0.0;
        for (k, &ev) in eig_vals.iter().enumerate() {
            let phi_r0 = eig_vecs[(n - 1, k)] * b_amp;
            r_mat += (phi_r0 * phi_r0) / (ev - e_au);
        }
        0.5 * r_mat
    };

    for &nq in &[20usize, 70, 150] {
        let e_pred = seaton.verify_exact_hydrogen(nq, 0, eval_rmat);
        let e_exact = -0.5 / ((nq * nq) as f64);
        let rel = (e_pred - e_exact).abs() / e_exact.abs();
        assert!(rel < 1.0e-9, "hydrogen n={nq} rel_err={rel:.3e}");
    }

    // Commutator TRK gauge check on Dirichlet cavity
    let g_dir = FeDvr::new(FeDvr::graded_edges(40.0, 10, 10, 0.01, 6.0, 1.3), 8, true);
    let nd = g_dir.n();
    let mut hs = g_dir.t_kin.clone();
    let mut hp = g_dir.t_kin.clone();
    for i in 0..nd {
        let r = g_dir.r[i];
        hs[(i, i)] += -1.0 / r;
        hp[(i, i)] += -1.0 / r + 1.0 / (r * r);
    }
    let (gauge_err, trk_err) = g_dir.check_commutator_gauge(&hs, &hp);
    assert!(gauge_err < 1.0e-11, "gauge_err={gauge_err:.3e}");
    assert!(trk_err < 1.0e-11, "trk_err={trk_err:.3e}");
}

#[test]
fn test_hydrogen_atom_and_helium_ion_analytic_limits() {
    // 2. Exact hydrogen 1H: static alpha_0 = 4.50000000 a0^3 (< 1e-8) & E(150S) (< 1e-9)
    let h_data = load_atom("1H").unwrap();
    let h = AlkaliAtom::new_with_cache(h_data.clone(), None).unwrap();
    let pol_h = h.polarizability(1, 0, 0.5, None, 0.0);
    assert!(
        (pol_h.alpha_scalar_au - 4.5).abs() < 1.0e-8,
        "1H 1S1/2 static alpha_0={:.12} vs exact 4.5",
        pol_h.alpha_scalar_au
    );
    let lv150 = h.level(150, 0, 0.5);
    let eb150_exact = h_data.r_mu_cm.value / (150.0 * 150.0);
    assert!(
        rel_err(lv150.binding_energy_cm, eb150_exact) < 1.0e-9,
        "1H 150S E_b={:.10} vs exact {eb150_exact:.10}",
        lv150.binding_energy_cm
    );
    // 3. Z_net = 2 Seaton R-matrix negative control: exact He+ E(100S) = -2 / 100^2 Ha (< 1e-9)
    let r0 = 20.0;
    let edges = FeDvr::graded_edges(r0, 12, 12, 0.002, 5.0, 1.3);
    let grid = FeDvr::new(edges, 8, false);
    let ng = grid.n();
    let mut h_he = grid.t_kin.clone();
    for i in 0..ng {
        h_he[(i, i)] += -2.0 / grid.r[i];
    }
    let (eig_vals, eig_vecs) = FeDvr::checked_symmetric_eigen(&h_he);
    let w_end = grid.w[ng - 1].sqrt();
    let surf: Vec<f64> = (0..ng).map(|k| eig_vecs[(ng - 1, k)] / w_end).collect();
    let seaton_z2 = SeatonInterpolator::new_znet(r0, 1, 2.0);
    let e100_he = seaton_z2.verify_exact_hydrogenic_ion(100, 0, 2.0, |e| {
        let mut rm = 0.0;
        for (k, &sk) in surf.iter().enumerate() {
            rm += 0.5 * sk * sk / (eig_vals[k] - e);
        }
        rm
    });
    let e100_exact = -2.0 / (100.0 * 100.0);
    assert!(
        rel_err(e100_he, e100_exact) < 1.0e-9,
        "He+ (Z_net=2) Seaton E(100S)={e100_he:.14} vs exact {e100_exact:.14}"
    );
}
