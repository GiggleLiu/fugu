use super::*;
#[test]
fn test_hydrogen_1s_threshold_bound_free_dipole_matches_exact_stobbe() {
    // Exact analytical hydrogen 1s -> E=0, p radial dipole squared: 2^8 / e^4 = 4.68879969...
    let exact = 256.0 / std::f64::consts::E.powi(4);
    let got = bound_free_radial_dipole_sq(1.0, 0, 0.0, 1.0e-5, 1.0, 1.0e-5, 1, 0.0);
    let rel = (got - exact).abs() / exact;
    assert!(
        rel < 1.5e-3,
        "H 1s->ep threshold dipole^2 mismatch: got={got:.6}, exact={exact:.6}, rel={rel:.4e}"
    );
}

#[test]
fn test_chawla_o6_numerov_matches_exact_hydrogen_e1_to_n150() {
    // Exact 250-digit analytical Gordon formula targets up to n=150 (including cancelled 150D->120F).
    let cases: [(f64, usize, f64, usize, f64); 9] = [
        (1.0, 0, 2.0, 1, 1.290_266_201_959_863_4),
        (5.0, 0, 6.0, 1, 12.213_854_774_553_93),
        (20.0, 1, 22.0, 2, 56.734_451_574_967_444),
        (50.0, 0, 50.0, 1, 3_749.249_924_984_996),
        (50.0, 1, 52.0, 2, 309.140_921_639_063_9),
        (100.0, 0, 101.0, 1, 3_328.267_986_793_752_2),
        (100.0, 2, 100.0, 3, 14_993.248_480_566_177),
        (150.0, 0, 150.0, 1, 33_749.249_991_666_48),
        (150.0, 2, 120.0, 3, 22.782_406_939_009_984),
    ];
    let mut cache = RydbergRadialCache::new(0.0, 1.0);
    for &(n1, l1, n2, l2, exact) in &cases {
        let direct = radial_e1_rydberg_znet(n1, l1, n2, l2, 0.0, 1.0).abs();
        let cached = cache.radial_rk(n1, l1, n2, l2, 1).abs();
        let rel = (direct - exact).abs() / exact;
        assert!(
            rel < 5.0e-11,
            "H ({n1},{l1})->({n2},{l2}) E1 rel_err={rel:.3e} (got={direct:.12}, exact={exact:.12})"
        );
        assert!(
            (direct - cached).abs() / exact < 1.0e-14,
            "RydbergRadialCache mismatch on ({n1},{l1})->({n2},{l2}): direct={direct:.12}, cached={cached:.12}"
        );
    }
}

#[test]
fn test_bound_free_radial_dipole_signed_matches_squared_and_phase_flip() {
    let signed = bound_free_radial_dipole(1.0, 0, 0.0, 1.0e-5, 1.0, 0.125, 1, 0.25);
    let sq = bound_free_radial_dipole_sq(1.0, 0, 0.0, 1.0e-5, 1.0, 0.125, 1, 0.25);
    assert_eq!((signed * signed).to_bits(), sq.to_bits());
    assert!(signed.abs() > 0.1);

    // Shifting continuum phase by +pi negates sin(phi_coul + pi * delta_p) identically.
    let flipped = bound_free_radial_dipole(1.0, 0, 0.0, 1.0e-5, 1.0, 0.125, 1, 1.25);
    assert!(
        (flipped + signed).abs() <= 1.0e-12 * signed.abs(),
        "expected pi phase shift to negate dipole: signed={signed:.12}, flipped={flipped:.12}"
    );
}

#[test]
fn test_outer_boundary_uv_and_fedvr_free_right_extension() {
    use crate::fedvr::FeDvr;

    // 1) Pure hydrogen 1s (`E = -0.5, l = 0`): u(r) = r e^-r => u'(r)/u(r) = 1/r - 1.
    let r0 = 20.0;
    let (u, up) = outer_boundary_uv_numerov_znet(-0.5, 0, r0, 0.0, 0.0, 1.0);
    assert!((u * u + up * up - 1.0).abs() < 1.0e-14);
    let expected_b = 1.0 / r0 - 1.0;
    assert!((up / u - expected_b).abs() < 1.0e-10, "1s log-deriv {} vs exact {expected_b}", up / u);

    // 2) Sweep across a node of the outer decaying solution (n = 8, l = 0 has nodes inside r0 = 55)
    // and verify unit-normalized `(u, up)` stays finite and unit-norm everywhere.
    for k in 0..=40 {
        let nu = 6.5 + 0.05 * (k as f64);
        let e = -0.5 / (nu * nu);
        let (uk, upk) = outer_boundary_uv_numerov_znet(e, 0, 55.0, 0.0, 0.0, 1.0);
        assert!(uk.is_finite() && upk.is_finite());
        assert!((uk * uk + upk * upk - 1.0).abs() < 1.0e-14);
    }

    // 3) Verify `FeDvr::extend_hamiltonian_free_right` matches full `FeDvr::new(..., false)` to < 1e-13
    // for both nonrelativistic `t_kin` and relativistic `build_zora_t`.
    let edges = FeDvr::graded_edges(30.0, 6, 4, 0.01, 4.0, 1.3);
    let g_dir = FeDvr::new(edges.clone(), 6, true);
    let g_free = FeDvr::new(edges, 6, false);
    let zf = 2.0_f64;

    // Nonrelativistic Coulomb (l = 1)
    let mut h_nr_dir = g_dir.t_kin.clone();
    for i in 0..g_dir.n() {
        let r = g_dir.r[i];
        h_nr_dir[(i, i)] += -zf / r + 1.0 / (r * r);
    }
    let mut h_nr_ref = g_free.t_kin.clone();
    for i in 0..g_free.n() {
        let r = g_free.r[i];
        h_nr_ref[(i, i)] += -zf / r + 1.0 / (r * r);
    }
    let (h_nr_ext, w_b, m_b) = g_dir.extend_hamiltonian_free_right(
        &h_nr_dir,
        None,
        -zf / g_dir.r_max + 1.0 / (g_dir.r_max * g_dir.r_max),
        |_, _| 0.0,
    );
    assert_eq!(m_b, 1.0);
    assert!((w_b - g_free.w[g_free.n() - 1]).abs() < 1.0e-15);
    let mut max_nr_err = 0.0_f64;
    for col in 0..g_free.n() {
        for row in 0..g_free.n() {
            max_nr_err = max_nr_err.max((h_nr_ext[(row, col)] - h_nr_ref[(row, col)]).abs());
        }
    }
    assert!(max_nr_err < 1.0e-13, "nonrel free-right max err = {max_nr_err:.3e}");

    // Relativistic ZORA (kappa = -2)
    let v_dir: Vec<f64> = g_dir.r.iter().map(|&r| -zf / r).collect();
    let v_free: Vec<f64> = g_free.r.iter().map(|&r| -zf / r).collect();
    let m_dir = FeDvr::zora_mass_factor(&v_dir);
    let m_free = FeDvr::zora_mass_factor(&v_free);
    let mut h_z_dir = g_dir.build_zora_t(-2, &m_dir);
    for i in 0..g_dir.n() {
        h_z_dir[(i, i)] += v_dir[i];
    }
    let mut h_z_ref = g_free.build_zora_t(-2, &m_free);
    for i in 0..g_free.n() {
        h_z_ref[(i, i)] += v_free[i];
    }
    let (h_z_ext, _, m_zb) =
        g_dir.extend_hamiltonian_free_right(&h_z_dir, Some(-2), -zf / g_dir.r_max, |_, r| -zf / r);
    assert!((m_zb - m_free[g_free.n() - 1]).abs() < 1.0e-15);
    let mut max_z_err = 0.0_f64;
    for col in 0..g_free.n() {
        for row in 0..g_free.n() {
            max_z_err = max_z_err.max((h_z_ext[(row, col)] - h_z_ref[(row, col)]).abs());
        }
    }
    assert!(max_z_err < 1.0e-13, "ZORA free-right max err = {max_z_err:.3e}");
}
