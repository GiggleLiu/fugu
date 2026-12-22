use colmat::Scale;

use super::*;
use crate::dcb::all_order::{CoulombSpace, LccsdConfig};
use crate::dcb::breit::{sigma_sms_matrix, sms_nuclear_mass_me};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

fn make_analytic_hydrogenic_1s(grid: &BSplineGrid, z: f64) -> DiracSpinor {
    let nq = grid.n_quad();
    let pref = 2.0 * z.powf(1.5);
    let mut p = Vec::with_capacity(nq);
    let mut dp_plus = Vec::with_capacity(nq);
    for &r in &grid.r {
        let e = (-z * r).exp();
        p.push(pref * r * e);
        // kappa = -1: D_{-1}^+ P = P' - P / r = -2 Z^{5/2} r exp(-Z r)
        dp_plus.push(-pref * z * r * e);
    }
    DiracSpinor {
        n: 1,
        kappa: -1,
        l: 0,
        j: 0.5,
        energy_au: -0.5 * z * z,
        p,
        q: vec![0.0; nq],
        dp_plus,
        dq_minus: vec![0.0; nq],
        coeffs: Vec::new(),
    }
}

fn make_analytic_hydrogenic_2p(grid: &BSplineGrid, z: f64, kappa: i32) -> DiracSpinor {
    let nq = grid.n_quad();
    let pref = z.powf(2.5) / 24.0_f64.sqrt();
    let kf = kappa as f64;
    let mut p = Vec::with_capacity(nq);
    let mut dp_plus = Vec::with_capacity(nq);
    for &r in &grid.r {
        let e = (-0.5 * z * r).exp();
        p.push(pref * r * r * e);
        // D_kappa^+ P = P' + (kappa / r) P = pref * ((2 + kappa) r - (Z / 2) r^2) exp(-Z r / 2)
        dp_plus.push(pref * ((2.0 + kf) * r - 0.5 * z * r * r) * e);
    }
    DiracSpinor {
        n: 2,
        kappa,
        l: 1,
        j: j_from_kappa(kappa),
        energy_au: -0.125 * z * z,
        p,
        q: vec![0.0; nq],
        dp_plus,
        dq_minus: vec![0.0; nq],
        coeffs: Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_coul_so(
    cs: &CoulombSpace,
    a: usize,
    ma2: i32,
    b: usize,
    mb2: i32,
    c: usize,
    mc2: i32,
    d: usize,
    md2: i32,
) -> f64 {
    if ma2 + mb2 != mc2 + md2 {
        return 0.0;
    }
    let mu = (mb2 - md2) / 2;
    let oa = &cs.orbs[a];
    let ob = &cs.orbs[b];
    let oc = &cs.orbs[c];
    let od = &cs.orbs[d];
    let ja2 = (2.0 * oa.j).round() as i32;
    let jb2 = (2.0 * ob.j).round() as i32;
    let ma = 0.5 * (ma2 as f64);
    let mb = 0.5 * (mb2 as f64);
    let mc = 0.5 * (mc2 as f64);
    let md = 0.5 * (md2 as f64);
    let mut acc = 0.0;
    for k in (mu.unsigned_abs() as usize)..=cs.k_max {
        let xk = cs.x_k(k, a, b, c, d);
        if xk == 0.0 {
            continue;
        }
        let w1 = wigner3j(oa.j, k as f64, oc.j, -ma, -(mu as f64), mc);
        let w2 = wigner3j(ob.j, k as f64, od.j, -mb, mu as f64, md);
        let ph = phase_i32((ja2 - ma2) / 2 + (jb2 - mb2) / 2 + k as i32 - mu);
        acc += ph * w1 * w2 * xk;
    }
    acc
}

#[test]
fn test_sms_analytic_hydrogenic_1s2p_exchange_and_two_electron_spectrum() {
    let grid = BSplineGrid::new_sinh(30.0, 32, 8, 10, 1.0e-3);
    let z = 2.0_f64;
    let s1 = make_analytic_hydrogenic_1s(&grid, z);
    let p1 = make_analytic_hydrogenic_2p(&grid, z, 1);
    let p3 = make_analytic_hydrogenic_2p(&grid, z, -2);

    // Exact analytic radial gradient integral <2p | d/dr - 1/r | 1s> = -32 / (27 sqrt(6)) Z.
    let i_rad_exact = -32.0 / (27.0 * 6.0_f64.sqrt()) * z;
    let c_p1 = ck_j(1, 0.5, 0, 0.5, 1);
    let c_p3 = ck_j(1, 1.5, 0, 0.5, 1);
    assert!((reduced_nabla_matrix_element(&grid, &p1, &s1) - c_p1 * i_rad_exact).abs() < 1.0e-11);
    assert!((reduced_nabla_matrix_element(&grid, &p3, &s1) - c_p3 * i_rad_exact).abs() < 1.0e-11);

    // Bethe-Salpeter (1957) exact hydrogenic 1s2p SMS magnitude: (512 / 6561) * lambda * Z^2.
    let bs_unit = (512.0 / 6561.0) * z * z;
    let spinors = [&s1, &p1, &p3];
    let is_core = [true, false, false];
    let sms_base = NonrelSmsOperator::from_spinors(&grid, &spinors, &is_core, 1.0);

    // Exact discrete anti-Hermiticity: <c || nabla || a> == -(-1)^{ja - jc} <a || nabla || c>.
    for a in 0..3 {
        for c in 0..3 {
            let ja2 = (2.0 * spinors[a].j).round() as i32;
            let jc2 = (2.0 * spinors[c].j).round() as i32;
            let ph = phase_i32((ja2 - jc2) / 2);
            let asym = sms_base.nabla_reduced(c, a) + ph * sms_base.nabla_reduced(a, c);
            assert!(asym.abs() < 1.0e-15, "nabla antisymmetry ({a},{c}): {asym:.3e}");
        }
    }

    // Zero coupling vanishes identically.
    let sms_zero = sms_base.with_lambda(0.0);
    assert_eq!(sms_zero.closed_shell_exchange_me(1, 1), 0.0);
    assert_eq!(sms_zero.jj_antisym_matrix_element(0, 0, 1, 0, 1), 0.0);
    assert_eq!(sms_zero.jj_antisym_matrix_element(2, 0, 2, 0, 2), 0.0);

    for lam in [-0.25_f64, 0.25_f64] {
        let sms = sms_base.with_lambda(lam);
        let delta = lam * bs_unit;

        // Closed-shell 1s^2 DF exchange: 0 for 1s (parity), -delta for both 2p1/2 and 2p3/2.
        assert_eq!(sms.closed_shell_exchange_me(0, 0), 0.0);
        assert!((sms.closed_shell_exchange_me(1, 1) + delta).abs() < 1.0e-11);
        assert!((sms.closed_shell_exchange_me(2, 2) + delta).abs() < 1.0e-11);

        // Two-electron (1s 2p) pure triplet sectors J=0 (^3P_0) and J=2 (^3P_2) equal -delta.
        assert!((sms.jj_antisym_matrix_element(0, 0, 1, 0, 1) + delta).abs() < 1.0e-11);
        assert!((sms.jj_antisym_matrix_element(2, 0, 2, 0, 2) + delta).abs() < 1.0e-11);

        // Two-electron (1s 2p) J=1 mixes ^3P_1 (-delta) and ^1P_1 (+delta) via off-diagonal coupling.
        let csfs = [(0usize, 1usize), (0usize, 2usize)];
        let mut mat = Mat::<f64>::zeros(2, 2);
        for (i, &(a, b)) in csfs.iter().enumerate() {
            for (j, &(c, d)) in csfs.iter().enumerate() {
                mat[(i, j)] = sms.jj_antisym_matrix_element(1, a, b, c, d);
            }
        }
        assert!((mat[(0, 1)] - mat[(1, 0)]).abs() < 1.0e-15, "J=1 SMS matrix not Hermitian");
        assert!(mat[(0, 1)].abs() > 1.0e-3, "expected nonzero J=1 off-diagonal coupling");

        let evals = crate::linalg::symmetric_eigenvalues(&mat);
        let lo_ref = -delta.abs();
        let hi_ref = delta.abs();
        assert!((evals[0] - lo_ref).abs() < 1.0e-11);
        assert!((evals[1] - hi_ref).abs() < 1.0e-11);
        // Diagonal (1s 2p1/2; J=1) has 2/3 triplet + 1/3 singlet => -(1/3) * delta, flipping with lam.
        assert!((mat[(0, 0)] + delta / 3.0).abs() < 1.0e-11);
        assert!((mat[(1, 1)] - delta / 3.0).abs() < 1.0e-11);
    }
}

#[test]
fn test_sms_substate_matches_cartesian_momentum_oracle_and_hermiticity() {
    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.r_max = 25.0;
    cfg.n_spans = 18;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);

    let spinors: Vec<&DiracSpinor> = vec![
        &df.core_orbitals[0], // 1s1/2
        &df.spectrum[&-1][1], // 2s1/2
        &df.spectrum[&1][0],  // 2p1/2
        &df.spectrum[&1][1],  // 3p1/2
        &df.spectrum[&-2][0], // 2p3/2
        &df.spectrum[&-2][1], // 3p3/2
    ];
    let is_core = [true, false, false, false, false, false];
    let sms_unit = NonrelSmsOperator::from_spinors(&df.grid, &spinors, &is_core, 1.0);

    // Expand all spin-orbitals (rad_idx, m2).
    let mut sos: Vec<(usize, i32)> = Vec::new();
    for (idx, s) in spinors.iter().enumerate() {
        let j2 = (2.0 * s.j).round() as i32;
        let mut m2 = -j2;
        while m2 <= j2 {
            sos.push((idx, m2));
            m2 += 2;
        }
    }
    let n_so = sos.len();

    // Independent complex Cartesian momentum matrices P_x, P_y, P_z from p = -i nabla.
    let nabla_so = |ia: usize, q: i32, ic: usize| -> f64 {
        let (a, ma2) = sos[ia];
        let (c, mc2) = sos[ic];
        if ma2 != mc2 + 2 * q {
            return 0.0;
        }
        let ja = spinors[a].j;
        let jc = spinors[c].j;
        let ja2 = (2.0 * ja).round() as i32;
        phase_i32((ja2 - ma2) / 2)
            * wigner3j(ja, 1.0, jc, -0.5 * (ma2 as f64), q as f64, 0.5 * (mc2 as f64))
            * sms_unit.nabla_reduced(a, c)
    };

    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut px = vec![(0.0_f64, 0.0_f64); n_so * n_so];
    let mut py = vec![(0.0_f64, 0.0_f64); n_so * n_so];
    let mut pz = vec![(0.0_f64, 0.0_f64); n_so * n_so];
    for i in 0..n_so {
        for j in 0..n_so {
            let nm1 = nabla_so(i, -1, j);
            let n0 = nabla_so(i, 0, j);
            let np1 = nabla_so(i, 1, j);
            // p_x = -i / sqrt(2) * (nabla_{-1} - nabla_{+1})
            px[i * n_so + j] = (0.0, -(nm1 - np1) * inv_sqrt2);
            // p_y = +1 / sqrt(2) * (nabla_{-1} + nabla_{+1})
            py[i * n_so + j] = ((nm1 + np1) * inv_sqrt2, 0.0);
            // p_z = -i * nabla_0
            pz[i * n_so + j] = (0.0, -n0);
        }
    }

    // Verify exact Hermiticity of P_x, P_y, P_z individually.
    for mat in [&px, &py, &pz] {
        for i in 0..n_so {
            for j in 0..n_so {
                let (re_ij, im_ij) = mat[i * n_so + j];
                let (re_ji, im_ji) = mat[j * n_so + i];
                assert!((re_ij - re_ji).abs() < 1.0e-14 && (im_ij + im_ji).abs() < 1.0e-14);
            }
        }
    }

    let cmul = |x: (f64, f64), y: (f64, f64)| (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
    let cart_dot = |ia: usize, ib: usize, ic: usize, id: usize| -> (f64, f64) {
        let tx = cmul(px[ia * n_so + ic], px[ib * n_so + id]);
        let ty = cmul(py[ia * n_so + ic], py[ib * n_so + id]);
        let tz = cmul(pz[ia * n_so + ic], pz[ib * n_so + id]);
        (tx.0 + ty.0 + tz.0, tx.1 + ty.1 + tz.1)
    };

    for lam in [-0.37_f64, 0.0_f64, 0.37_f64] {
        let sms = sms_unit.with_lambda(lam);
        let mut max_err = 0.0_f64;
        let mut max_val = 0.0_f64;
        for ia in 0..n_so {
            let (a, ma2) = sos[ia];
            for ib in 0..n_so {
                let (b, mb2) = sos[ib];
                for ic in 0..n_so {
                    let (c, mc2) = sos[ic];
                    for id in 0..n_so {
                        let (d, md2) = sos[id];
                        if ma2 + mb2 != mc2 + md2 {
                            continue;
                        }
                        let g = sms.substate_integral(a, ma2, b, mb2, c, mc2, d, md2);
                        let (re, im) = cart_dot(ia, ib, ic, id);
                        assert!(im.abs() < 1.0e-14, "nonzero imaginary part {im:.3e}");
                        let ref_val = lam * re;
                        max_err = max_err.max((g - ref_val).abs());
                        max_val = max_val.max(ref_val.abs());

                        // Two-body Hermiticity and particle interchange symmetry.
                        let g_adj = sms.substate_integral(c, mc2, d, md2, a, ma2, b, mb2);
                        let g_swap = sms.substate_integral(b, mb2, a, ma2, d, md2, c, mc2);
                        assert!((g - g_adj).abs() < 1.0e-14);
                        assert!((g - g_swap).abs() < 1.0e-14);
                    }
                }
            }
        }
        if lam == 0.0 {
            assert_eq!(max_val, 0.0);
            assert_eq!(max_err, 0.0);
        } else {
            assert!(max_val > 1.0e-2, "expected nonzero two-body SMS elements");
            assert!(max_err < 1.0e-13, "substate vs Cartesian oracle err={max_err:.3e}");
        }

        // Diagonal exchange sign: <w c | lambda p_1 . p_2 | c w> = lambda |<w|p|c>|^2.
        let mut ex_2p_1s = 0.0;
        for mc2 in [-1i32, 1] {
            let term = sms.substate_integral(4, 3, 0, mc2, 0, mc2, 4, 3);
            if lam > 0.0 {
                assert!(term >= -1.0e-15);
            } else if lam < 0.0 {
                assert!(term <= 1.0e-15);
            }
            ex_2p_1s += term;
        }
        if lam > 0.0 {
            assert!(ex_2p_1s > 1.0e-3);
        } else if lam < 0.0 {
            assert!(ex_2p_1s < -1.0e-3);
        } else {
            assert_eq!(ex_2p_1s, 0.0);
        }
    }

    // Verify x_tilde_k Wigner-Eckart expansion matches substate_antisym_integral to < 1e-13.
    let sms_neg = sms_unit.with_lambda(-0.29);
    let mut max_xt_err = 0.0_f64;
    for &(a, ma2) in &sos {
        let ja = spinors[a].j;
        let ja2 = (2.0 * ja).round() as i32;
        for &(b, mb2) in &sos {
            let jb = spinors[b].j;
            let jb2 = (2.0 * jb).round() as i32;
            for &(c, mc2) in &sos {
                let jc = spinors[c].j;
                for &(d, md2) in &sos {
                    if ma2 + mb2 != mc2 + md2 {
                        continue;
                    }
                    let jd = spinors[d].j;
                    let mu = (mb2 - md2) / 2;
                    let mut expanded = 0.0;
                    for k in (mu.unsigned_abs() as usize)..=3 {
                        let xt = sms_neg.x_tilde_k(k, a, b, c, d);
                        if xt == 0.0 {
                            continue;
                        }
                        let w1 = wigner3j(
                            ja,
                            k as f64,
                            jc,
                            -0.5 * (ma2 as f64),
                            -(mu as f64),
                            0.5 * (mc2 as f64),
                        );
                        let w2 = wigner3j(
                            jb,
                            k as f64,
                            jd,
                            -0.5 * (mb2 as f64),
                            mu as f64,
                            0.5 * (md2 as f64),
                        );
                        let ph = phase_i32((ja2 - ma2) / 2 + (jb2 - mb2) / 2 + k as i32 - mu);
                        expanded += ph * w1 * w2 * xt;
                    }
                    let direct = sms_neg.substate_antisym_integral(a, ma2, b, mb2, c, mc2, d, md2);
                    max_xt_err = max_xt_err.max((expanded - direct).abs());
                }
            }
        }
    }
    assert!(max_xt_err < 1.0e-13, "x_tilde_k expansion err={max_xt_err:.3e}");
}

#[test]
fn test_sms_dkb_exchange_matches_substate_oracle_one_electron_zero_and_no_double_counting() {
    for (z, mass_a, mass_u) in [(3u32, 7u32, 7.016003_f64), (11u32, 23u32, 22.989769_f64)] {
        let mut cfg = DcbConfig::coulomb_only(z, Some(mass_a), 1);
        cfg.r_max = 22.0;
        cfg.n_spans = 20;
        cfg.order_k = 7;
        cfg.n_gauss = 9;
        cfg.l_max = 1;
        let df = DiracFockAtom::solve(cfg);
        assert!(df.scf_converged);

        let lcc = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            k_max: 2,
            kernel_rank_tol: 1.0e-13,
            ..LccsdConfig::default()
        };
        let cs = CoulombSpace::build(&df, &lcc);
        let lam_test = 0.05_f64;
        let sms_pos = NonrelSmsOperator::from_coulomb_space(&df, &cs, lam_test).unwrap();

        for &kap in &[-1i32, 1, -2] {
            let basis = &df.bases[&kap];
            let f_zero = build_closed_shell_sms_exchange(&df.grid, basis, &df.core_orbitals, 0.0);
            assert_eq!(f_zero.norm_max(), 0.0);

            let f_pos =
                build_closed_shell_sms_exchange(&df.grid, basis, &df.core_orbitals, lam_test);
            let f_neg =
                build_closed_shell_sms_exchange(&df.grid, basis, &df.core_orbitals, -lam_test);
            assert!((&f_pos - f_pos.transpose()).norm_max() < 1.0e-14, "F_SMS not Hermitian");
            assert!((&f_pos + &f_neg).norm_max() < 1.0e-15, "F_SMS sign reversal failed");

            let mat_pos = nonrel_sms_exchange_matrix(&df, kap, 2, lam_test);
            let mat_neg = nonrel_sms_exchange_matrix(&df, kap, 2, -lam_test);
            assert!((&mat_pos + &mat_neg).norm_max() < 1.0e-15);

            let n_occ = df.n_core_by_kappa[&kap];
            let virts = &df.spectrum[&kap][n_occ..n_occ + 2];
            let cs_virts = &cs.virt_by_kap[&kap][..2];
            for iw in 0..2 {
                let cw = crate::linalg::col_from_slice(&virts[iw].coeffs);
                for iv in 0..2 {
                    let cv = crate::linalg::col_from_slice(&virts[iv].coeffs);
                    let fv = crate::linalg::matvec(&f_pos, &cv);
                    let dkb_proj = crate::linalg::dot(cw.as_ref(), fv.as_ref());
                    assert!(
                        (dkb_proj - mat_pos[(iw, iv)]).abs() < 1.0e-12,
                        "DKB vs channel SMS exchange mismatch z={z} kap={kap} ({iw},{iv})"
                    );

                    // Independent brute-force magnetic-substate direct + exchange sum.
                    let w_id = cs_virts[iw];
                    let v_id = cs_virts[iv];
                    let mut dir_sum = 0.0;
                    let mut ex_sum = 0.0;
                    for &c_id in &cs.core_indices {
                        let jc2 = (2.0 * cs.orbs[c_id].j).round() as i32;
                        let mut mc2 = -jc2;
                        while mc2 <= jc2 {
                            let d_el =
                                sms_pos.substate_integral(w_id, 1, c_id, mc2, v_id, 1, c_id, mc2);
                            let x_el =
                                sms_pos.substate_integral(w_id, 1, c_id, mc2, c_id, mc2, v_id, 1);
                            dir_sum += d_el;
                            ex_sum -= x_el;
                            mc2 += 2;
                        }
                    }
                    assert!(dir_sum.abs() < 1.0e-15, "closed-shell direct SMS must vanish");
                    assert!(
                        (ex_sum - sms_pos.closed_shell_exchange_me(w_id, v_id)).abs() < 1.0e-14
                    );
                    assert!((ex_sum - mat_pos[(iw, iv)]).abs() < 1.0e-10);
                }
            }

            // Verify m_v independence on p3/2 (mv2 = 1 vs mv2 = 3).
            if kap == -2 {
                let w_id = cs_virts[0];
                let v_id = cs_virts[1];
                let mut ex_m1 = 0.0;
                let mut ex_m3 = 0.0;
                for &c_id in &cs.core_indices {
                    let jc2 = (2.0 * cs.orbs[c_id].j).round() as i32;
                    let mut mc2 = -jc2;
                    while mc2 <= jc2 {
                        let e1 = sms_pos.substate_integral(w_id, 1, c_id, mc2, c_id, mc2, v_id, 1);
                        let e3 = sms_pos.substate_integral(w_id, 3, c_id, mc2, c_id, mc2, v_id, 3);
                        ex_m1 -= e1;
                        ex_m3 -= e3;
                        mc2 += 2;
                    }
                }
                assert!((ex_m1 - ex_m3).abs() < 1.0e-14);
                assert!(ex_m1.abs() > 1.0e-4, "expected nonzero off-diagonal p3/2 SMS exchange");
            }

            // No double counting with relativistic breit::sigma_sms_matrix.
            let lam_phys = 1.0 / sms_nuclear_mass_me(mass_u, z);
            let combined = sms_exchange_channel_matrix(
                &df,
                kap,
                2,
                SmsExchangeContribution::NonrelativisticPlusRelativisticResidual {
                    lambda: lam_phys,
                    mass_number_amu: mass_u,
                },
            );
            let full_rel = sigma_sms_matrix(&df, kap, 2, mass_u);
            assert!(
                (&combined - &full_rel).norm_max() < 1.0e-15,
                "nonrel SMS + rel residual must match sigma_sms_matrix exactly"
            );
            assert_eq!(
                sms_exchange_channel_matrix(&df, kap, 2, SmsExchangeContribution::None).norm_max(),
                0.0
            );
            assert_eq!(
                sms_exchange_channel_matrix(
                    &df,
                    kap,
                    2,
                    SmsExchangeContribution::Nonrelativistic { lambda: 0.0 },
                )
                .norm_max(),
                0.0
            );
        }
    }

    // One-electron limit (bare nucleus Z=3, zero core electrons): all SMS terms vanish identically.
    let mut bare_cfg = DcbConfig::coulomb_only(3, Some(7), 3);
    bare_cfg.r_max = 22.0;
    bare_cfg.n_spans = 18;
    bare_cfg.order_k = 7;
    bare_cfg.n_gauss = 9;
    bare_cfg.l_max = 1;
    let bare = DiracFockAtom::solve(bare_cfg);
    assert!(bare.core_orbitals.is_empty());
    let lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs_bare = CoulombSpace::build(&bare, &lcc);
    let sms_bare = NonrelSmsOperator::from_coulomb_space(&bare, &cs_bare, 0.1).unwrap();
    for &kap in &[-1i32, 1, -2] {
        let f_bare = build_closed_shell_sms_exchange(
            &bare.grid,
            &bare.bases[&kap],
            &bare.core_orbitals,
            0.1,
        );
        assert_eq!(f_bare.norm_max(), 0.0);
        assert_eq!(nonrel_sms_exchange_matrix(&bare, kap, 2, 0.1).norm_max(), 0.0);
        let vids = &cs_bare.virt_by_kap[&kap];
        assert_eq!(sms_bare.closed_shell_exchange_me(vids[0], vids[0]), 0.0);
        assert_eq!(sms_bare.closed_shell_exchange_me(vids[0], vids[1]), 0.0);
        assert_eq!(sigma_sms_mbpt2_delta_matrix(&cs_bare, &sms_bare, vids, -0.1).norm_max(), 0.0);
    }
}

#[test]
fn test_sms_two_electron_ci_helium_correlated_response_signs_and_fci_oracle() {
    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 2);
    cfg.r_max = 10.0;
    cfg.n_spans = 18;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 1;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.core_orbitals.is_empty());

    let lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 4,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let mut cs = CoulombSpace::build(&df, &lcc);
    let sms_unit = NonrelSmsOperator::from_coulomb_space(&df, &cs, 1.0).unwrap();
    let racah = crate::dcb::ip_ccsd::Recoupling::new(&cs);
    let pairs_for =
        |cs_ref: &CoulombSpace, j_tot: usize, parity: usize| -> Vec<crate::dcb::cc::dea::DeaPair> {
            let mut out = Vec::new();
            for (ia, &a) in cs_ref.virt_indices.iter().enumerate() {
                for &b in &cs_ref.virt_indices[ia..] {
                    let (oa, ob) = (&cs_ref.orbs[a], &cs_ref.orbs[b]);
                    if (oa.l + ob.l) % 2 != parity
                        || (oa.j - ob.j).abs() > j_tot as f64 + 1e-9
                        || oa.j + ob.j < j_tot as f64 - 1e-9
                    {
                        continue;
                    }
                    if a == b && !j_tot.is_multiple_of(2) {
                        continue;
                    }
                    out.push(crate::dcb::cc::dea::DeaPair { a, b });
                }
            }
            out
        };
    let pairs_0e = pairs_for(&cs, 0, 0);
    let pairs_1o = pairs_for(&cs, 1, 1);
    let solve_2e = |cs_ref: &mut CoulombSpace,
                    j_tot: usize,
                    parity: usize,
                    lam: f64|
     -> (Vec<f64>, Mat<f64>) {
        cs_ref.with_signed_k1((lam != 0.0).then(|| sms_unit.channel().with_coupling(lam))).unwrap();
        let pairs = if (j_tot, parity) == (0, 0) { &pairs_0e } else { &pairs_1o };
        let res = crate::dcb::cc::dea::bare_2p_ci_eigenstates_with(cs_ref, &racah, pairs, j_tot);
        cs_ref.with_signed_k1(None).unwrap();
        res
    };

    // Zero coupling leaves CoulombSpace and CI matrix bit-for-bit unchanged.
    let zero_ch = sms_unit.channel().with_coupling(0.0);
    for k in 0..=cs.k_max {
        for a in 0..cs.n_orb() {
            for b in 0..cs.n_orb() {
                let x_zero = cs.x_k_with_signed(Some(&zero_ch), k, a, b, b, a);
                assert_eq!(x_zero, cs.x_k(k, a, b, b, a));
            }
        }
    }

    // Independent unreduced Slater-determinant FCI oracle (M_tot = 0, even parity, zero 6j algebra).
    let mut sos: Vec<(usize, i32)> = Vec::new();
    for o in &cs.orbs {
        let j2 = (2.0 * o.j).round() as i32;
        let mut m2 = -j2;
        while m2 <= j2 {
            sos.push((o.idx, m2));
            m2 += 2;
        }
    }
    let mut dets: Vec<(usize, usize)> = Vec::new();
    for p in 0..sos.len() {
        for q in (p + 1)..sos.len() {
            let (rp, mp2) = sos[p];
            let (rq, mq2) = sos[q];
            if mp2 + mq2 == 0 && (cs.orbs[rp].l + cs.orbs[rq].l).is_multiple_of(2) {
                dets.push((p, q));
            }
        }
    }

    for lam in [-0.05_f64, 0.0_f64, 0.05_f64] {
        let (evals_ci, _) = solve_2e(&mut cs, 0, 0, lam);

        let sms_lam = sms_unit.with_lambda(lam);
        let nd = dets.len();
        let mut h_fci = Mat::<f64>::zeros(nd, nd);
        for (i, &(p, q)) in dets.iter().enumerate() {
            let (a, ma2) = sos[p];
            let (b, mb2) = sos[q];
            for (j, &(r, s)) in dets.iter().enumerate() {
                let (c, mc2) = sos[r];
                let (d, md2) = sos[s];
                let mut v = eval_coul_so(&cs, a, ma2, b, mb2, c, mc2, d, md2)
                    - eval_coul_so(&cs, a, ma2, b, mb2, d, md2, c, mc2)
                    + sms_lam.substate_antisym_integral(a, ma2, b, mb2, c, mc2, d, md2);
                if i == j {
                    v += cs.orbs[a].energy_au + cs.orbs[b].energy_au;
                }
                h_fci[(i, j)] = v;
            }
        }
        assert!((&h_fci - h_fci.transpose()).norm_max() < 1.0e-14);
        let evals_fci = crate::linalg::symmetric_eigenvalues(&h_fci);
        assert!(
            (evals_ci[0] - evals_fci[0]).abs() < 1.0e-11,
            "He J=0+ CI vs FCI oracle mismatch at lam={lam}: ci={:.12} fci={:.12}",
            evals_ci[0],
            evals_fci[0]
        );
    }

    // Nonzero two-electron correlated response on He 1s^2 ^1S_0 + signed response order & concavity.
    let (evals0, _) = solve_2e(&mut cs, 0, 0, 0.0);
    let delta = 1.0e-4_f64;
    let e_minus = solve_2e(&mut cs, 0, 0, -delta).0[0];
    let e_plus = solve_2e(&mut cs, 0, 0, delta).0[0];
    assert!(e_minus < evals0[0] && evals0[0] < e_plus, "signed response order failed");
    let fd_slope = (e_plus - e_minus) / (2.0 * delta);
    assert!(fd_slope > 0.05, "expected positive correlated He 1s^2 <p1.p2>, got {fd_slope}");
    let curvature = (e_plus + e_minus - 2.0 * evals0[0]) / (delta * delta);
    assert!(curvature < 0.0, "ground-state energy must be concave in lambda, got {curvature}");

    // Odd-parity J=1- (1s 2p ^3P_1 lower, ^1P_1 upper) responds with opposite signs.
    let e1_0 = solve_2e(&mut cs, 1, 1, 0.0).0;
    let e1_m = solve_2e(&mut cs, 1, 1, -delta).0;
    let e1_p = solve_2e(&mut cs, 1, 1, delta).0;
    assert!(e1_p[0] < e1_0[0] && e1_0[0] < e1_m[0], "1s2p ^3P_1 must decrease for lambda > 0");
    assert!(e1_m[1] < e1_0[1] && e1_0[1] < e1_p[1], "1s2p ^1P_1 must increase for lambda > 0");
}

#[test]
fn test_sms_coulomb_space_signed_hook_and_mbpt2_matches_spin_orbital_oracle() {
    let mut dcfg = DcbConfig::coulomb_only(11, Some(23), 1);
    dcfg.r_max = 20.0;
    dcfg.n_spans = 18;
    dcfg.order_k = 7;
    dcfg.n_gauss = 9;
    dcfg.l_max = 1;
    let df = DiracFockAtom::solve(dcfg);
    assert!(df.scf_converged);

    let lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        core_min_energy_au: Some(-2.5),
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let lam = 0.02_f64;
    let sms_pos = NonrelSmsOperator::from_coulomb_space(&df, &cs, lam).unwrap();
    let sms_neg = sms_pos.with_lambda(-lam);
    let sms_zero = sms_pos.with_lambda(0.0);

    // Zero coupling on CoulombSpace hooks is bit-for-bit identical to bare Coulomb.
    for k in 0..=cs.k_max {
        for a in 0..cs.n_orb() {
            for b in 0..cs.n_orb() {
                assert_eq!(
                    cs.x_k_with_signed(Some(sms_zero.channel()), k, a, b, b, a),
                    cs.x_k(k, a, b, b, a)
                );
                assert_eq!(
                    cs.x_tilde_k_with_signed(Some(sms_zero.channel()), k, a, b, b, a),
                    cs.x_tilde_k(k, a, b, b, a)
                );
                let dp = cs.x_tilde_k_with_signed(Some(sms_pos.channel()), k, a, b, b, a)
                    - cs.x_tilde_k(k, a, b, b, a);
                let dm = cs.x_tilde_k_with_signed(Some(sms_neg.channel()), k, a, b, b, a)
                    - cs.x_tilde_k(k, a, b, b, a);
                assert!((dp + dm).abs() < 1.0e-14);
            }
        }
    }

    // Build explicit spin-orbital lists for independent MBPT(2) oracle.
    let mut core_sos: Vec<(usize, i32)> = Vec::new();
    for &a in &cs.core_indices {
        let ja2 = (2.0 * cs.orbs[a].j).round() as i32;
        let mut m = -ja2;
        while m <= ja2 {
            core_sos.push((a, m));
            m += 2;
        }
    }
    let mut virt_sos: Vec<(usize, i32)> = Vec::new();
    for &v in &cs.virt_indices {
        let jv2 = (2.0 * cs.orbs[v].j).round() as i32;
        let mut m = -jv2;
        while m <= jv2 {
            virt_sos.push((v, m));
            m += 2;
        }
    }

    let e_probe = -0.05_f64;
    for &kap in &[-1i32, 1, -2] {
        let br_ids = &cs.virt_by_kap[&kap];
        let tot_none = sigma_mbpt2_with_signed_matrix(&cs, None, br_ids, e_probe);
        let tot_zero =
            sigma_mbpt2_with_signed_matrix(&cs, Some(sms_zero.channel()), br_ids, e_probe);
        assert_eq!((&tot_none - &tot_zero).norm_max(), 0.0);
        assert_eq!(sigma_sms_mbpt2_delta_matrix(&cs, &sms_zero, br_ids, e_probe).norm_max(), 0.0);

        let delta_pos = sigma_sms_mbpt2_delta_matrix(&cs, &sms_pos, br_ids, e_probe);
        let delta_neg = sigma_sms_mbpt2_delta_matrix(&cs, &sms_neg, br_ids, e_probe);
        let tot_pos = sigma_mbpt2_with_signed_matrix(&cs, Some(sms_pos.channel()), br_ids, e_probe);
        let tot_neg = sigma_mbpt2_with_signed_matrix(&cs, Some(sms_neg.channel()), br_ids, e_probe);
        let diff_pos = &tot_pos - &tot_none;
        let diff_neg = &tot_neg - &tot_none;
        assert!((&diff_pos - &delta_pos).norm_max() < 1.0e-13);
        assert!((&diff_neg - &delta_neg).norm_max() < 1.0e-13);

        // Verify raw Hermiticity and nonzero linear (odd in lam) + quadratic (even in lam) terms.
        assert!((delta_pos[(0, 1)] - delta_pos[(1, 0)]).abs() < 1.0e-14);
        assert!((delta_neg[(0, 1)] - delta_neg[(1, 0)]).abs() < 1.0e-14);
        let diff_pm = &delta_pos - &delta_neg;
        let sum_pm = &delta_pos + &delta_neg;
        let lin = Scale(0.5) * &diff_pm;
        let quad = Scale(0.5) * &sum_pm;
        assert!(lin.norm_max() > 1.0e-6, "expected nonzero linear Coulomb-SMS cross term");
        assert!(quad.norm_max() > 1.0e-8, "expected nonzero quadratic SMS-SMS term");
        let sms_p2 = sms_pos.with_lambda(2.0 * lam);
        let sms_m2 = sms_pos.with_lambda(-2.0 * lam);
        let delta_p2 = sigma_sms_mbpt2_delta_matrix(&cs, &sms_p2, br_ids, e_probe);
        let delta_m2 = sigma_sms_mbpt2_delta_matrix(&cs, &sms_m2, br_ids, e_probe);
        let sum_2x = &delta_p2 + &delta_m2;
        let quad_2x = Scale(0.5) * &sum_2x;
        let quad_4x = Scale(4.0) * &quad;
        assert!((&quad_2x - &quad_4x).norm_max() < 1.0e-13);

        // Compare both +lam and -lam against independent spin-orbital MBPT(2) oracle.
        for (sms, delta_fast) in [(&sms_pos, &delta_pos), (&sms_neg, &delta_neg)] {
            let mut max_err = 0.0_f64;
            for (iw, &w) in br_ids.iter().enumerate() {
                for (iv, &v) in br_ids.iter().enumerate() {
                    let mut ref_val = 0.0_f64;
                    // 2p1h
                    for &(a, ma) in &core_sos {
                        let ea = cs.orbs[a].energy_au;
                        for &(m, mm) in &virt_sos {
                            let em = cs.orbs[m].energy_au;
                            for &(n, mn) in &virt_sos {
                                if 1 + ma != mm + mn {
                                    continue;
                                }
                                let denom = e_probe + ea - em - cs.orbs[n].energy_au;
                                let cw = eval_coul_so(&cs, w, 1, a, ma, m, mm, n, mn)
                                    - eval_coul_so(&cs, w, 1, a, ma, n, mn, m, mm);
                                let sw = sms.substate_antisym_integral(w, 1, a, ma, m, mm, n, mn);
                                let cv = eval_coul_so(&cs, v, 1, a, ma, m, mm, n, mn)
                                    - eval_coul_so(&cs, v, 1, a, ma, n, mn, m, mm);
                                let sv = sms.substate_antisym_integral(v, 1, a, ma, m, mm, n, mn);
                                ref_val += 0.5 * (cw * sv + sw * cv + sw * sv) / denom;
                            }
                        }
                    }
                    // 1p2h
                    for &(m, mm) in &virt_sos {
                        let em = cs.orbs[m].energy_au;
                        for &(a, ma) in &core_sos {
                            let ea = cs.orbs[a].energy_au;
                            for &(b, mb) in &core_sos {
                                if 1 + mm != ma + mb {
                                    continue;
                                }
                                let denom = ea + cs.orbs[b].energy_au - em - e_probe;
                                let cw = eval_coul_so(&cs, w, 1, m, mm, a, ma, b, mb)
                                    - eval_coul_so(&cs, w, 1, m, mm, b, mb, a, ma);
                                let sw = sms.substate_antisym_integral(w, 1, m, mm, a, ma, b, mb);
                                let cv = eval_coul_so(&cs, v, 1, m, mm, a, ma, b, mb)
                                    - eval_coul_so(&cs, v, 1, m, mm, b, mb, a, ma);
                                let sv = sms.substate_antisym_integral(v, 1, m, mm, a, ma, b, mb);
                                ref_val -= 0.5 * (cw * sv + sw * cv + sw * sv) / denom;
                            }
                        }
                    }
                    max_err = max_err.max((delta_fast[(iw, iv)] - ref_val).abs());
                }
            }
            assert!(
                max_err < 1.0e-12,
                "MBPT(2) SMS oracle mismatch kap={kap} lam={}: err={max_err:.3e}",
                sms.lambda()
            );
        }
    }

    // Consistent tiny correlated valence effective Hamiltonian on s1/2 (1-body DF exchange + 2-body MBPT(2)).
    let s_ids = &cs.virt_by_kap[&-1];
    let build_heff = |l: f64| -> Mat<f64> {
        let sms_l = sms_pos.with_lambda(l);
        let mut h = sigma_mbpt2_with_signed_matrix(&cs, Some(sms_l.channel()), s_ids, e_probe);
        for (i, &wi) in s_ids.iter().enumerate() {
            h[(i, i)] += cs.orbs[wi].energy_au;
            for (j, &vj) in s_ids.iter().enumerate() {
                h[(i, j)] += sms_l.closed_shell_exchange_me(wi, vj);
            }
        }
        h
    };
    let h0 = build_heff(0.0);
    let (e0, u0) = crate::linalg::symmetric_eigen(&h0);
    let c0 = crate::linalg::col_from_slice(crate::linalg::mat_col_as_slice(&u0, 0));

    // Exact analytic first-order derivative matrix dH_eff/dlambda at lambda = 0.
    let sms_1 = sms_pos.with_lambda(1.0);
    let sms_m1 = sms_pos.with_lambda(-1.0);
    let sig_p1 = sigma_sms_mbpt2_delta_matrix(&cs, &sms_1, s_ids, e_probe);
    let sig_m1 = sigma_sms_mbpt2_delta_matrix(&cs, &sms_m1, s_ids, e_probe);
    let sig_diff = &sig_p1 - &sig_m1;
    let mut dh_dlam = Scale(0.5) * &sig_diff;
    for (i, &wi) in s_ids.iter().enumerate() {
        for (j, &vj) in s_ids.iter().enumerate() {
            dh_dlam[(i, j)] += sms_1.closed_shell_exchange_me(wi, vj);
        }
    }
    let dh_c0 = crate::linalg::matvec(&dh_dlam, &c0);
    let hf_slope = crate::linalg::dot(c0.as_ref(), dh_c0.as_ref());
    let delta = 1.0e-4_f64;
    let hm = build_heff(-delta);
    let hp = build_heff(delta);
    assert!((&hm - hm.transpose()).norm_max() < 1.0e-14);
    assert!((&hp - hp.transpose()).norm_max() < 1.0e-14);
    let em = crate::linalg::symmetric_eigenvalues(&hm)[0];
    let ep = crate::linalg::symmetric_eigenvalues(&hp)[0];
    let fd_slope = (ep - em) / (2.0 * delta);
    assert!(hf_slope.abs() > 1.0e-3, "expected nonzero correlated s1/2 SMS slope");
    assert!(
        (fd_slope - hf_slope).abs() < 1.0e-7,
        "valence H_eff finite-field slope {fd_slope:.10} != analytic {hf_slope:.10}"
    );
    assert!((em - e0[0]) * (ep - e0[0]) < 0.0, "signed perturbation must shift +-delta oppositely");
}

#[test]
fn test_recoil_exchange_matches_sigma_sms_matrix() {
    let mut cfg = DcbConfig::coulomb_only(11, Some(23), 1);
    cfg.n_spans = 16;
    cfg.l_max = 2;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    let mass = df.cfg.nuclear_mass_amu;
    let mass_me = sms_nuclear_mass_me(mass, df.cfg.z);
    let mut max_error = 0.0_f64;
    for (&kappa, basis) in &df.bases {
        let mat = build_closed_shell_recoil_exchange(
            &df.grid,
            basis,
            &df.core_orbitals,
            df.cfg.z,
            mass_me,
            RecoilMode::RelativisticShabaev,
        );
        let expected = sigma_sms_matrix(&df, kappa, 3, mass);
        let offset = df.n_core_by_kappa[&kappa];
        let spinors = &df.spectrum[&kappa][offset..offset + 3];
        let coeffs = Mat::from_fn(basis.n_dim, 3, |i, j| spinors[j].coeffs[i]);
        let actual = crate::linalg::matmul_tr_a(&coeffs, &crate::linalg::matmul(&mat, &coeffs));
        max_error = max_error.max((&actual - &expected).norm_max());
    }
    eprintln!("DKB Shabaev SMS exchange max error {max_error:.3e} Ha");
    assert!(max_error < 1e-13);
}

/// Point-Coulomb radial polynomials for n - |kappa| = 0 or 1, from the
/// two coupled first-order Dirac equations in x = lambda r.
fn point_coulomb_polynomials(z: f64, n: usize, kappa: i32, eps: f64) -> (f64, [[f64; 2]; 2]) {
    let k = f64::from(kappa);
    let az = z / C_AU;
    let gamma = (k * k - az * az).sqrt();
    let (p0, q0) = (az, gamma + k);
    let mut pq = [[p0, 0.0], [q0, 0.0]];
    if n > kappa.unsigned_abs() as usize {
        let lambda = (-eps * (2.0 + eps / C_AU.powi(2))).sqrt();
        let pq_coupling = (2.0 * C_AU.powi(2) + eps) / (C_AU * lambda);
        let p1 = (p0 + pq_coupling * q0) / (gamma + k + 1.0 + az / pq_coupling);
        pq[0][1] = p1;
        pq[1][1] = -p1 / pq_coupling;
    }
    (gamma, pq)
}

#[test]
fn test_nms_matches_exact_shabaev_one_electron_theorem() {
    use crate::dcb::bspline::exact_dirac_hydrogen_energy_au;
    use crate::linalg::symmetric_eigenvalues;

    let mut max_expectation = 0.0_f64;
    let mut max_difference = 0.0_f64;
    let mut max_nr = 0.0_f64;
    for (z, a) in [(1, 1), (20, 40), (55, 133), (92, 238)] {
        let mass = sms_nuclear_mass_me(DcbConfig::standard(z, Some(a), z).nuclear_mass_amu, z);
        let zf = f64::from(z);
        let coordinate_grid = BSplineGrid::new_with_eta(1.9, 24, 6, 20, 1.0);
        let mut grid = coordinate_grid.clone();
        // r = u^8/Z resolves the integrable Coulomb singularity in the separate p²
        // and relativistic contributions, including the uranium s1/2 states.
        for (r, w) in grid.r.iter_mut().zip(&mut grid.w) {
            *w *= 8.0 * r.powi(7) / zf;
            *r = r.powi(8) / zf;
        }

        for (kappa, states) in [(-1, &[1, 2][..]), (1, &[2][..]), (-2, &[2][..])] {
            let mut basis = DkbChannelBasis::build(&coordinate_grid, kappa);
            // Supply the exact Dirac eigenfunctions as columns to test the operator
            // independently of the polynomial basis error at a point nucleus.
            basis.n_dim = states.len();
            for cols in &mut basis.span_active_cols {
                *cols = (0..states.len()).collect();
            }
            let k = f64::from(kappa);
            let mut energies = Vec::new();
            let mut expected_nr = Vec::new();
            for (i, &n) in states.iter().enumerate() {
                let eps = exact_dirac_hydrogen_energy_au(zf, n, kappa);
                let lambda = (-eps * (2.0 + eps / C_AU.powi(2))).sqrt();
                energies.push(eps);
                let (gamma, [[p0, p1], [q0, q1]]) = point_coulomb_polynomials(zf, n, kappa, eps);
                let ratio = |shift| match shift {
                    -2 => 2.0 / (gamma * (2.0 * gamma - 1.0)),
                    -1 => gamma.recip(),
                    0 => 1.0,
                    1 => gamma + 0.5,
                    2 => (gamma + 0.5) * (gamma + 1.0),
                    _ => unreachable!(),
                };
                let moment = |p: &[f64], offset| {
                    p.iter()
                        .enumerate()
                        .map(|(i, &a)| {
                            p.iter()
                                .enumerate()
                                .map(|(j, &b)| a * b * ratio((i + j) as i32 + offset))
                                .sum::<f64>()
                        })
                        .sum::<f64>()
                };
                let norm = moment(&[p0, p1], 0) + moment(&[q0, q1], 0);
                let dp = [(gamma + k) * p0, (gamma + k + 1.0) * p1 - p0, -p1];
                let dq = [(gamma - k) * q0, (gamma - k + 1.0) * q1 - q0, -q1];
                expected_nr.push(
                    lambda * lambda * (moment(&dp, -2) + moment(&dq, -2)) / (2.0 * mass * norm),
                );

                let mut norm_quad = 0.0;
                for (iq, (&r, &w)) in grid.r.iter().zip(&grid.w).enumerate() {
                    let x = lambda * r;
                    let envelope = x.powf(gamma) * (-x).exp();
                    let p = envelope * (p0 + p1 * x);
                    let q = envelope * (q0 + q1 * x);
                    basis.p_col[i][iq] = p;
                    basis.q_col[i][iq] = q;
                    basis.dp_plus_col[i][iq] = lambda * envelope * (dp[0] / x + dp[1] + dp[2] * x);
                    basis.dq_minus_col[i][iq] = lambda * envelope * (dq[0] / x + dq[1] + dq[2] * x);
                    norm_quad += w * (p * p + q * q);
                }
                let inv_norm = norm_quad.sqrt().recip();
                for col in [
                    &mut basis.p_col[i],
                    &mut basis.q_col[i],
                    &mut basis.dp_plus_col[i],
                    &mut basis.dq_minus_col[i],
                ] {
                    for value in col {
                        *value *= inv_norm;
                    }
                }
            }
            let rel =
                build_nms_channel_matrix(&grid, &basis, z, mass, RecoilMode::RelativisticShabaev);
            let nr = build_nms_channel_matrix(&grid, &basis, z, mass, RecoilMode::Nonrelativistic);
            for (i, &eps) in energies.iter().enumerate() {
                let exact = -eps / mass * (1.0 + eps / (2.0 * C_AU * C_AU));
                let err = (rel[(i, i)] / exact - 1.0).abs();
                let nr_err = (nr[(i, i)] / expected_nr[i] - 1.0).abs();
                max_expectation = max_expectation.max(err);
                max_nr = max_nr.max(nr_err);

                // Center the Hamiltonian at the target energy and extrapolate the
                // finite-mass eigenvalue differences to first order in 1/M.
                let difference = |step: f64| {
                    let h = Mat::from_fn(rel.nrows(), rel.ncols(), |a, b| {
                        step * rel[(a, b)] + if a == b { energies[a] - eps } else { 0.0 }
                    });
                    symmetric_eigenvalues(&h)[i] / step
                };
                let slope =
                    (8.0 * difference(0.25) - 6.0 * difference(0.5) + difference(1.0)) / 3.0;
                let diff_err = (slope / exact - 1.0).abs();
                max_difference = max_difference.max(diff_err);
                eprintln!("Z={z} n={} kappa={kappa} NMS expectation={err:.3e}, finite difference={diff_err:.3e}, p² excess={:.3e}", states[i], nr[(i, i)] / exact - 1.0);
                assert!(err < 1e-8 && diff_err < 1e-8 && nr_err < 1e-8);
                if z == 92 {
                    let correction = expected_nr[i] - exact;
                    assert!(correction > 0.1 * exact);
                    assert!(((nr[(i, i)] - rel[(i, i)]) / correction - 1.0).abs() < 1e-8);
                }
            }
        }
    }
    eprintln!("Shabaev NMS max relative errors {max_expectation:.3e}, {max_difference:.3e}, p² {max_nr:.3e}");
}

#[test]
fn test_recoil_preserves_dkb_electron_branch_on_fine_grid() {
    let mut cfg = DcbConfig::coulomb_only(1, Some(1), 1);
    cfg.nuclear = crate::dcb::nucleus::NuclearModel::Point;
    cfg.l_max = 1;
    let grid = BSplineGrid::new_sinh(40.0, 32, 8, 14, 2e-7);
    let bare = DiracFockAtom::solve_on_grid(cfg.clone(), grid.clone());
    cfg.recoil_mode = RecoilMode::RelativisticShabaev;
    cfg.recoil_in_scf = true;
    let finite = DiracFockAtom::solve_on_grid(cfg, grid);
    for (&kappa, spectrum) in &bare.spectrum {
        assert_eq!(finite.spectrum[&kappa].len(), spectrum.len());
        assert!(finite.spectrum[&kappa][0].energy_au > spectrum[0].energy_au);
        let (basis_bare, h_bare, _) = bare.build_bloch_fock_channel(kappa);
        let (basis_finite, h_finite, _) = finite.build_bloch_fock_channel(kappa);
        let count = |basis: &DkbChannelBasis, h: &Mat<f64>| {
            basis.solve_eigen(h).0.into_iter().filter(|&e| e > -C_AU * C_AU).count()
        };
        assert_eq!(count(&basis_finite, &h_finite), count(&basis_bare, &h_bare));
    }
}

#[test]
fn test_signed_relativistic_shabaev_recoil_matches_positive_mass_space() {
    use crate::dcb::all_order::{solve_ccsd_core, solve_ccsd_valence};
    use crate::dcb::cc::ea::EaHamiltonian;

    // 1. Positive-mass equivalence at exact nuclear mass `lambda = 1 / M_nuc_me`.
    let mut cfg_pos = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg_pos.r_max = 24.0;
    cfg_pos.n_spans = 16;
    cfg_pos.l_max = 1;
    cfg_pos.recoil_mode = RecoilMode::RelativisticShabaev;
    cfg_pos.recoil_in_scf = true;
    let m_me = sms_nuclear_mass_me(cfg_pos.nuclear_mass_amu, cfg_pos.z);
    let lam = 1.0 / m_me;

    let mut cfg_base = cfg_pos.clone();
    cfg_base.recoil_mode = RecoilMode::None;
    cfg_base.recoil_in_scf = false;

    let first_knot = (0.3 * cfg_pos.nuclear.radius_scale_bohr()).clamp(1.0e-6, 1.0e-3);
    let grid = BSplineGrid::new_sinh(
        cfg_pos.r_max,
        cfg_pos.n_spans,
        cfg_pos.order_k,
        cfg_pos.n_gauss,
        first_knot,
    );
    let df_pos = DiracFockAtom::solve_on_grid(cfg_pos, grid.clone());
    let df_sgn = DiracFockAtom::solve_on_grid_with_recoil(
        cfg_base.clone(),
        grid.clone(),
        RecoilMode::RelativisticShabaev,
        lam,
    );
    assert!(df_pos.scf_converged && df_sgn.scf_converged);

    for (a, b) in df_pos.core_orbitals.iter().zip(&df_sgn.core_orbitals) {
        assert!((a.energy_au - b.energy_au).abs() < 1e-13, "core DF eps mismatch");
    }
    for (&kap, sp_pos) in &df_pos.spectrum {
        let sp_sgn = &df_sgn.spectrum[&kap];
        for (a, b) in sp_pos.iter().zip(sp_sgn).take(6) {
            assert!((a.energy_au - b.energy_au).abs() < 1e-12, "virt DF eps mismatch kap={kap}");
        }
    }

    let lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 4,
        k_max: 2,
        kernel_rank_tol: 1e-12,
        max_iters: 120,
        tol: 1e-12,
        ..Default::default()
    };
    let lcc_pos = LccsdConfig {
        recoil_mode: RecoilMode::RelativisticShabaev,
        recoil_mass_me: m_me,
        ..lcc.clone()
    };
    let cs_pos = CoulombSpace::build(&df_pos, &lcc_pos);
    let cs_sgn = CoulombSpace::build(&df_sgn, &lcc)
        .with_recoil(&df_sgn, RecoilMode::RelativisticShabaev, lam)
        .unwrap();

    // Check reduced two-body integrals X_1 match identically.
    let n_orb = cs_pos.n_orb();
    let mut max_x1 = 0.0_f64;
    for a in 0..n_orb {
        for b in 0..n_orb {
            for c in 0..n_orb {
                for d in 0..n_orb {
                    let diff = (cs_pos.x_k(1, a, b, c, d) - cs_sgn.x_k(1, a, b, c, d)).abs();
                    max_x1 = max_x1.max(diff);
                }
            }
        }
    }
    assert!(max_x1 < 1e-12, "Shabaev X_1 mismatch {max_x1:e}");

    let cc_pos = solve_ccsd_core(&cs_pos, &lcc);
    let cc_sgn = solve_ccsd_core(&cs_sgn, &lcc);
    assert!(cc_pos.is_converged() && cc_sgn.is_converged());
    assert!(
        (cc_pos.e_corr_core_au - cc_sgn.e_corr_core_au).abs() < 1e-11,
        "core corr mismatch: {} vs {}",
        cc_pos.e_corr_core_au,
        cc_sgn.e_corr_core_au
    );

    let ea_pos = EaHamiltonian::new(&cs_pos, &cc_pos, -1).unwrap();
    let ea_sgn = EaHamiltonian::new(&cs_sgn, &cc_sgn, -1).unwrap();
    for kap in [-1i32, 1] {
        let i_pos = cs_pos.lowest_valence_idx(kap).unwrap();
        let i_sgn = cs_sgn.lowest_valence_idx(kap).unwrap();
        let v_pos = solve_ccsd_valence(&cs_pos, &cc_pos, i_pos, &lcc);
        let v_sgn = solve_ccsd_valence(&cs_sgn, &cc_sgn, i_sgn, &lcc);
        let r_pos = ea_pos.with_symmetry(kap).unwrap().root(&v_pos).unwrap();
        let r_sgn = ea_sgn.with_symmetry(kap).unwrap().root(&v_sgn).unwrap();
        assert!(
            (r_pos.energy - r_sgn.energy).abs() < 1e-11,
            "EA root kap={kap} mismatch: {} vs {}",
            r_pos.energy,
            r_sgn.energy
        );
    }

    // 2. Central finite-field smoothness across ±h and ±h/2.
    let eval_2s_2p = |l_val: f64| -> f64 {
        let df = DiracFockAtom::solve_on_grid_with_recoil(
            cfg_base.clone(),
            grid.clone(),
            RecoilMode::RelativisticShabaev,
            l_val,
        );
        let cs = CoulombSpace::build(&df, &lcc)
            .with_recoil(&df, RecoilMode::RelativisticShabaev, l_val)
            .unwrap();
        let cc = solve_ccsd_core(&cs, &lcc);
        let i_s = cs.lowest_valence_idx(-1).unwrap();
        let i_p = cs.lowest_valence_idx(1).unwrap();
        let vs = solve_ccsd_valence(&cs, &cc, i_s, &lcc);
        let vp = solve_ccsd_valence(&cs, &cc, i_p, &lcc);
        let ea = EaHamiltonian::new(&cs, &cc, -1).unwrap();
        let es = ea.root(&vs).unwrap().energy;
        let ep = ea.with_symmetry(1).unwrap().root(&vp).unwrap().energy;
        ep - es
    };
    let h = 1.0e-4;
    let e0 = eval_2s_2p(0.0);
    let ep = eval_2s_2p(h);
    let em = eval_2s_2p(-h);
    let ehp = eval_2s_2p(0.5 * h);
    let ehm = eval_2s_2p(-0.5 * h);
    let slope_full = (ep - em) / (2.0 * h);
    let slope_half = (ehp - ehm) / h;
    let rel_step = (slope_full - slope_half).abs() / slope_full.abs();
    // Direct eigenvalue subtraction with `kernel_rank_tol = 1e-12` introduces ~5e-5 step noise
    // at `h = 1e-4`, well below `isotope_shift::check_step_halving`'s 1e-2 gate.
    assert!(rel_step < 1e-4, "central FF slope mismatch {rel_step:e}");
    let parity_err = ((ep + em - 2.0 * e0).abs()) / (ep - em).abs();
    assert!(parity_err < 1e-4, "unexpected quadratic/parity asymmetry {parity_err:e}");
    assert!(slope_full < 0.0, "expected negative d(E_2p - E_2s)/d(lambda), got {slope_full}");
}
