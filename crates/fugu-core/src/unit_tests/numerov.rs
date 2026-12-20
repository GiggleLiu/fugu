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

    // 3) Verify `FeDvr::extend_hamiltonian_outer` matches full `FeDvr::new(ext_edges, ...)` to < 1e-13
    // for both `extra_edges = &[]` and multi-element outer extensions (nonrel and ZORA).
    let edges = FeDvr::graded_edges(30.0, 6, 4, 0.01, 4.0, 1.3);
    let g_dir = FeDvr::new(edges.clone(), 6, true);
    let zf = 2.0_f64;

    let mut h_nr_dir = g_dir.t_kin.clone();
    for i in 0..g_dir.n() {
        let r = g_dir.r[i];
        h_nr_dir[(i, i)] += -zf / r + 1.0 / (r * r);
    }
    let v_dir: Vec<f64> = g_dir.r.iter().map(|&r| -zf / r).collect();
    let m_dir = FeDvr::zora_mass_factor(&v_dir);
    let mut h_z_dir = g_dir.build_zora_t(-2, &m_dir);
    for i in 0..g_dir.n() {
        h_z_dir[(i, i)] += v_dir[i];
    }

    for (extra, right_dir) in
        [(&[][..], false), (&[45.0, 65.0, 90.0][..], false), (&[45.0, 65.0, 90.0][..], true)]
    {
        let mut ext_edges = edges.clone();
        ext_edges.extend_from_slice(extra);
        let g_ref = FeDvr::new(ext_edges, 6, right_dir);

        let mut h_nr_ref = g_ref.t_kin.clone();
        for i in 0..g_ref.n() {
            let r = g_ref.r[i];
            h_nr_ref[(i, i)] += -zf / r + 1.0 / (r * r);
        }
        let (g_nr_ext, h_nr_ext, w_b, m_b) = g_dir.extend_hamiltonian_outer(
            &h_nr_dir,
            extra,
            right_dir,
            None,
            |r| -zf / r + 1.0 / (r * r),
            |_, _| 0.0,
        );
        assert_eq!(m_b, 1.0);
        assert_eq!(g_nr_ext.n(), g_ref.n());
        if !right_dir {
            assert!((w_b - g_ref.w[g_ref.n() - 1]).abs() < 1.0e-15);
        }
        let mut max_nr_err = 0.0_f64;
        for col in 0..g_ref.n() {
            for row in 0..g_ref.n() {
                max_nr_err = max_nr_err.max((h_nr_ext[(row, col)] - h_nr_ref[(row, col)]).abs());
            }
        }
        assert!(max_nr_err < 1.0e-13, "nonrel outer-ext max err = {max_nr_err:.3e}");

        let v_ref: Vec<f64> = g_ref.r.iter().map(|&r| -zf / r).collect();
        let m_ref = FeDvr::zora_mass_factor(&v_ref);
        let mut h_z_ref = g_ref.build_zora_t(-2, &m_ref);
        for i in 0..g_ref.n() {
            h_z_ref[(i, i)] += v_ref[i];
        }
        let (_, h_z_ext, _, m_zb) = g_dir.extend_hamiltonian_outer(
            &h_z_dir,
            extra,
            right_dir,
            Some(-2),
            |r| -zf / r,
            |_, r| -zf / r,
        );
        if !right_dir {
            assert!((m_zb - m_ref[g_ref.n() - 1]).abs() < 1.0e-15);
        }
        let mut max_z_err = 0.0_f64;
        for col in 0..g_ref.n() {
            for row in 0..g_ref.n() {
                max_z_err = max_z_err.max((h_z_ext[(row, col)] - h_z_ref[(row, col)]).abs());
            }
        }
        assert!(max_z_err < 1.0e-13, "ZORA outer-ext max err = {max_z_err:.3e}");
    }

    // Verify `outer_boundary_uv_norm_numerov_znet` exterior L^2 integral against exact analytic
    // hydrogen 1s (`u(r) = 2 r e^{-r}`, `int_{r0}^inf u^2 dr = (2 r0^2 + 2 r0 + 1) e^{-2 r0}`).
    let r0 = 3.5_f64;
    let (u_b, up_b, ext_l2) = outer_boundary_uv_norm_numerov_znet(-0.5, 0, r0, 0.0, 0.0, 1.0);
    let u_ex = 2.0 * r0 * (-r0).exp();
    let up_ex = 2.0 * (1.0 - r0) * (-r0).exp();
    let int_ex = (2.0 * r0 * r0 + 2.0 * r0 + 1.0) * (-2.0 * r0).exp();
    let ext_l2_ex = int_ex / (u_ex * u_ex + up_ex * up_ex);
    assert!(
        (u_b.hypot(up_b) - 1.0).abs() < 1.0e-14,
        "boundary pair not unit-normalized: ({u_b}, {up_b})"
    );
    assert!(
        (ext_l2 - ext_l2_ex).abs() <= 1.0e-7 * ext_l2_ex,
        "exterior L^2 norm {ext_l2:.10e} != exact {ext_l2_ex:.10e}"
    );
}
