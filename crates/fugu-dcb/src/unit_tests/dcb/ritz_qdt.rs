use super::*;
use crate::dcb::dirac_fock::DcbConfig;

#[test]
fn test_compact_box_qdt_matches_wide_cavity_dhf_exact() {
    // Compare compact Dirac-Bloch matching with a wide-cavity bare DHF
    // Ritz fit on all seven channels from S1/2 through F7/2.
    let mut dcfg_w = DcbConfig::coulomb_only(3, Some(7), 1);
    dcfg_w.r_max = 180.0;
    dcfg_w.n_spans = 56;
    dcfg_w.order_k = 9;
    dcfg_w.n_gauss = 11;
    dcfg_w.l_max = 3;
    let df_w = DiracFockAtom::solve(dcfg_w);

    let r0 = 20.0;
    let mut dcfg_b = DcbConfig::coulomb_only(3, Some(7), 1);
    dcfg_b.r_max = r0;
    dcfg_b.n_spans = 20;
    dcfg_b.order_k = 9;
    dcfg_b.n_gauss = 11;
    dcfg_b.l_max = 3;
    let df_b = DiracFockAtom::solve(dcfg_b);
    let seaton = SeatonInterpolator::new_znet(r0, 4, 1.0);
    eprintln!("  [Relativistic Dirac-Bloch R-matrix DHF oracle] r0 = {r0:.2} a0");
    for l in 0..=3 {
        let mut max_seaton_err = 0.0_f64;
        for &nu in &[4.3, 5.7, 8.2, 14.3, 30.7, 70.3] {
            let e = -0.5 / (nu * nu);
            let l_out = outer_logderiv_numerov_znet(e, l, r0, 0.0, 0.0, 1.0);
            let m_out = seaton_mu_from_p_dp(&seaton, e, l, 1.0, l_out, 1.0);
            let err = wrap_half(m_out + nu).abs();
            max_seaton_err = max_seaton_err.max(err);
        }
        eprintln!(
            "    [Seaton pure-Coulomb check at r0={r0:.2}] l={l}: max_err={max_seaton_err:.3e}"
        );
        assert!(max_seaton_err < 2.0e-4, "Seaton error at l={l}: {max_seaton_err:.3e}");
    }

    // 0. Pure-hydrogen (`Z = 1, z_net = 1`) Dirac-Bloch R-matrix exactness check at `r0 = 20 a0`!
    //    Exact relativistic quantum defect of H at threshold E -> 0 is `alpha^2 / (2 |kappa|)`:
    //    S1/2, P1/2 (|k|=1): +2.6626e-5; P3/2, D3/2 (|k|=2): +1.3313e-5; D5/2, F5/2 (|k|=3): +8.875e-6!
    {
        let mut dcfg_h = DcbConfig::standard(1, Some(1), 1);
        dcfg_h.r_max = r0;
        dcfg_h.n_spans = 24;
        dcfg_h.order_k = 9;
        dcfg_h.n_gauss = 11;
        dcfg_h.l_max = 3;
        dcfg_h.qed = crate::dcb::qed::QedConfig::none();
        let df_h = DiracFockAtom::solve(dcfg_h);
        for &kap in &[-1, 1, -2, 2, -3, 3, -4] {
            let l = l_from_kappa(kap);
            let (bas_b, h_b, u_r0) = df_h.build_bloch_fock_channel(kap);
            let u_vec = crate::linalg::col_from_slice(&u_r0);
            let e_au = -0.5 / (70.0 * 70.0);
            let a_mat = &h_b - Scale(e_au) * &bas_b.overlap;
            let x = crate::linalg::lu_solve_vec(&a_mat, &u_vec).unwrap();
            let r_rel = 0.5 * crate::linalg::dot(u_vec.as_ref(), x.as_ref());
            let rel_fac = 1.0 + (e_au + 1.0 / r0) / (2.0 * C_AU * C_AU);
            let dp0 = rel_fac - (kap as f64 / r0) * r_rel;
            let mu_got = seaton_mu_from_p_dp(&seaton, e_au, l, r_rel, dp0, 1.0);
            let mu_exact = 0.5 / (C_AU * C_AU * (kap.unsigned_abs() as f64));
            eprintln!(
                "    [Pure H Bloch r0={r0:.1}] {:5}: mu_got={:+.7e} vs exact_Dirac={:+.7e} (diff={:+.2e})",
                channel_label(kap), mu_got, mu_exact, mu_got - mu_exact
            );
            assert!(
                (mu_got - mu_exact).abs() < 5.0e-6,
                "Pure H Bloch mismatch for {}: {:+.3e}",
                channel_label(kap),
                mu_got - mu_exact
            );
        }
    }

    // Also check plateau stability `r0 = 20` vs `r0 = 24` on Li bare DHF across all 7 channels!
    let r0_2 = 24.0;
    let mut dcfg_b2 = DcbConfig::coulomb_only(3, Some(7), 1);
    dcfg_b2.r_max = r0_2;
    dcfg_b2.n_spans = 22;
    dcfg_b2.order_k = 9;
    dcfg_b2.n_gauss = 11;
    dcfg_b2.l_max = 3;
    let df_b2 = DiracFockAtom::solve(dcfg_b2);
    let seaton2 = SeatonInterpolator::new_znet(r0_2, 4, 1.0);

    for &kap in &[-1, 1, -2, 2, -3, 3, -4] {
        let l = l_from_kappa(kap);
        let (bas_b, h_b, u_r0) = df_b.build_bloch_fock_channel(kap);
        let u_vec = crate::linalg::col_from_slice(&u_r0);
        let eval_mu_bloch = |e_au: f64| -> f64 {
            let a_mat = &h_b - Scale(e_au) * &bas_b.overlap;
            let x = crate::linalg::lu_solve_vec(&a_mat, &u_vec).expect("Bloch linear solve failed");
            let r_rel = 0.5 * crate::linalg::dot(u_vec.as_ref(), x.as_ref());
            let rel_fac = 1.0 + (e_au + 1.0 / r0) / (2.0 * C_AU * C_AU);
            let dp0 = rel_fac - (kap as f64 / r0) * r_rel;
            seaton_mu_from_p_dp(&seaton, e_au, l, r_rel, dp0, 1.0)
        };
        let (bas_b2, h_b2, u_r0_2) = df_b2.build_bloch_fock_channel(kap);
        let u_vec2 = crate::linalg::col_from_slice(&u_r0_2);
        let eval_mu_bloch2 = |e_au: f64| -> f64 {
            let a_mat = &h_b2 - Scale(e_au) * &bas_b2.overlap;
            let x =
                crate::linalg::lu_solve_vec(&a_mat, &u_vec2).expect("Bloch linear solve failed");
            let r_rel = 0.5 * crate::linalg::dot(u_vec2.as_ref(), x.as_ref());
            let rel_fac = 1.0 + (e_au + 1.0 / r0_2) / (2.0 * C_AU * C_AU);
            let dp0 = rel_fac - (kap as f64 / r0_2) * r_rel;
            seaton_mu_from_p_dp(&seaton2, e_au, l, r_rel, dp0, 1.0)
        };

        // Reference wide-cavity bare DHF Ritz fit
        let n_occ = *df_w.n_core_by_kappa.get(&kap).unwrap_or(&0);
        let spec = &df_w.spectrum[&kap];
        let n_min = spec[n_occ].n;
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for (ord, sp) in spec.iter().skip(n_occ).take(6).enumerate() {
            if sp.energy_au >= -1.0e-5 {
                break;
            }
            let ns = 1.0 / (-2.0 * sp.energy_au).sqrt();
            // Leave radial margin beyond the estimated orbital extent.
            if 2.0 * ns * ns + 6.5 * ns > 145.0 && ord >= 1 {
                break;
            }
            let d = ((n_min + ord) as f64) - ns;
            xs.push(1.0 / (ns * ns));
            ys.push(d);
        }
        let ritz_w = if xs.len() >= 4 {
            try_fit_poly(&xs[1..], &ys[1..], 2).unwrap()
        } else {
            try_fit_poly(&xs, &ys, 2).unwrap()
        };

        // Evaluate Bloch R-matrix directly at 3 near-threshold energies (including n = 70!)
        let e_grid = [-0.5 / (70.0 * 70.0), -0.5 / (20.0 * 20.0), -0.5 / (10.0 * 10.0)];
        let mut xb = Vec::new();
        let mut yb = Vec::new();
        let mut yb2 = Vec::new();
        for &e_au in &e_grid {
            let mu_mod = eval_mu_bloch(e_au);
            let shift = (ritz_w[0] - mu_mod).round();
            xb.push(-2.0 * e_au);
            yb.push(mu_mod + shift);
            let mu_mod2 = eval_mu_bloch2(e_au);
            let shift2 = (ritz_w[0] - mu_mod2).round();
            yb2.push(mu_mod2 + shift2);
        }
        let ritz_b = try_fit_poly(&xb, &yb, 2).unwrap();
        let ritz_b2 = try_fit_poly(&xb, &yb2, 2).unwrap();
        let diff0 = ritz_b[0] - ritz_w[0];
        let diff0_2 = ritz_b2[0] - ritz_w[0];
        eprintln!(
            "    {:5}: Bloch(20)={:10.6} ({:+.2e}) | Bloch(24)={:10.6} ({:+.2e}) | wide={:10.6} | d2: B20={:7.4} B24={:7.4} W={:7.4}",
            channel_label(kap),
            ritz_b[0], diff0,
            ritz_b2[0], diff0_2,
            ritz_w[0],
            ritz_b[1], ritz_b2[1], ritz_w[1],
        );
        assert!(
            (ritz_b[0] - ritz_b2[0]).abs() < 5.0e-5,
            "Li bare DHF Bloch plateau mismatch (r0=20 vs 24) for {}: {:+.3e}",
            channel_label(kap),
            ritz_b[0] - ritz_b2[0]
        );
        let wide_tol = if l <= 2 { 1.2e-3 } else { 3.0e-3 };
        assert!(
            diff0.abs() < wide_tol,
            "Li bare DHF Bloch vs wide-cavity mismatch for {}: {:+.3e} >= {wide_tol:.1e}",
            channel_label(kap),
            diff0
        );
    }
}

#[test]
fn test_threshold_bloch_high_l_matrix_is_symmetric_and_bounded() {
    use crate::dcb::sigma_inf::{
        high_l_extrapolation_matrix_cs_2pt, high_l_extrapolation_shift_cs,
    };

    // 1. Verify `high_l_extrapolation_matrix_cs_2pt` stays strictly bounded by the 1-pt `l^{-4}`
    //    `high_l_extrapolation_shift_cs` tail with matching sign and symmetric off-diagonals!
    let mut dcfg = DcbConfig::standard(3, Some(7), 1);
    dcfg.r_max = 24.0;
    dcfg.n_spans = 28;
    dcfg.order_k = 8;
    dcfg.n_gauss = 9;
    dcfg.l_max = 5;
    let df = DiracFockAtom::solve(dcfg);
    let lcc = LccsdConfig {
        l_max: 5,
        n_virt_per_kappa: 14,
        k_max: 10,
        kernel_rank_tol: 1.0e-10,
        core_min_energy_au: None,
        ..LccsdConfig::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    for &kap in &[-1i32, 1, 2] {
        let br = &cs.virt_by_kap[&kap][..5];
        let m2 = high_l_extrapolation_matrix_cs_2pt(&cs, br, -0.01, 5);
        let s_ref = high_l_extrapolation_shift_cs(&cs, br[0], -0.01, 5);
        assert!(
            m2[(0, 0)].abs() <= s_ref.abs() + 1.0e-14 && m2[(0, 0)] * s_ref >= -1.0e-20,
            "2pt Richardson tail must stay bounded by 1pt l^-4 tail with same sign: kap={kap}"
        );
        for i in 0..br.len() {
            for j in (i + 1)..br.len() {
                assert!(
                    (m2[(i, j)] - m2[(j, i)]).abs() < 1.0e-14,
                    "2pt high-l matrix must be symmetric: kap={kap}"
                );
            }
        }
    }
}
