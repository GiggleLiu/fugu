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
    let cs = CoulombSpace::build(&df, &lcc);
    let sms_unit = NonrelSmsOperator::from_coulomb_space(&df, &cs, 1.0).unwrap();
    let ci = TwoElectronSmsCi::new(&cs, sms_unit.clone());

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

    // Raw Hermiticity of H(lambda) and off-diagonal-only structure of H_SMS in J=0+.
    let (csfs_0p, h_sms_0p) = ci.sms_matrix(0, 0, 1.0);
    assert!((&h_sms_0p - h_sms_0p.transpose()).norm_max() < 1.0e-14);
    for (i, &(a, b)) in csfs_0p.iter().enumerate() {
        if a == b {
            assert!(h_sms_0p[(i, i)].abs() < 1.0e-15, "diagonal (a^2|p1.p2|a^2) must vanish");
        }
    }
    let max_offdiag = (0..csfs_0p.len())
        .flat_map(|i| (i + 1..csfs_0p.len()).map(move |j| (i, j)))
        .map(|ij| h_sms_0p[ij].abs())
        .fold(0.0_f64, f64::max);
    assert!(max_offdiag > 1.0e-2, "expected nonzero off-diagonal (s^2|p1.p2|p^2) coupling");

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
        let (_, h_ci) = ci.hamiltonian_matrix(0, 0, lam);
        assert!((&h_ci - h_ci.transpose()).norm_max() < 1.0e-14, "CI H({lam}) not Hermitian");
        let (_, evals_ci, _) = ci.solve_sector(0, 0, lam);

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

    // Nonzero two-electron correlated response on He 1s^2 ^1S_0 + Hellmann-Feynman consistency.
    let (_, evals0, evecs0) = ci.solve_sector(0, 0, 0.0);
    let c0 = crate::linalg::col_from_slice(crate::linalg::mat_col_as_slice(&evecs0, 0));
    let hc0 = crate::linalg::matvec(&h_sms_0p, &c0);
    let k_sms_hf = crate::linalg::dot(c0.as_ref(), hc0.as_ref());
    assert!(k_sms_hf > 0.05, "expected positive correlated He 1s^2 <p1.p2>, got {k_sms_hf}");

    let delta = 1.0e-4_f64;
    let e_minus = ci.solve_sector(0, 0, -delta).1[0];
    let e_plus = ci.solve_sector(0, 0, delta).1[0];
    assert!(e_minus < evals0[0] && evals0[0] < e_plus, "signed response order failed");
    let fd_slope = (e_plus - e_minus) / (2.0 * delta);
    assert!(
        (fd_slope - k_sms_hf).abs() < 1.0e-7,
        "finite-field slope {fd_slope:.10} != Hellmann-Feynman {k_sms_hf:.10}"
    );
    let curvature = (e_plus + e_minus - 2.0 * evals0[0]) / (delta * delta);
    assert!(curvature < 0.0, "ground-state energy must be concave in lambda, got {curvature}");

    // Odd-parity J=1- (1s 2p ^3P_1 lower, ^1P_1 upper) responds with opposite signs.
    let e1_0 = ci.solve_sector(1, 1, 0.0).1;
    let e1_m = ci.solve_sector(1, 1, -delta).1;
    let e1_p = ci.solve_sector(1, 1, delta).1;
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

fn build_small_he_bare_ci_fixture() -> (DiracFockAtom, CoulombSpace, NonrelSmsOperator) {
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
    let cs = CoulombSpace::build(&df, &lcc);
    let sms = NonrelSmsOperator::from_coulomb_space(&df, &cs, 1.0).unwrap();
    (df, cs, sms)
}

#[test]
fn test_two_electron_sms_derivative_agrees_with_hellmann_feynman_and_preserves_sign() {
    let (_df, cs, sms_unit) = build_small_he_bare_ci_fixture();
    // Pass a non-unit negative initial coupling to verify unit operator normalization is preserved.
    let ci = TwoElectronSmsCi::try_new(&cs, sms_unit.with_lambda(-0.25)).unwrap();

    let cfg = TwoElectronSmsDerivativeConfig::with_step(1.0e-4);
    let res_even = ci.lowest_bound_sms_derivative(0, 0, cfg).unwrap();
    assert!(res_even.energy_0_au < -2.0);
    assert!(res_even.spectral_gap_au.unwrap() > 0.1);
    assert!(res_even.derivative_fine > 0.05, "expected positive He 1s^2 SMS slope");
    assert!(res_even.hellmann_feynman > 0.05);
    assert!(res_even.step_halving_diff < 1.0e-7);
    assert!(res_even.hf_discrepancy < 1.0e-7);
    assert!(res_even.min_root_overlap > 0.9999);

    // Independent direct check of Hellmann-Feynman and fine central difference.
    let (_, _, evecs0) = ci.solve_sector(0, 0, 0.0);
    let (_, h_sms) = ci.sms_matrix(0, 0, 1.0);
    let c0 = crate::linalg::col_from_slice(crate::linalg::mat_col_as_slice(&evecs0, 0));
    let hc0 = crate::linalg::matvec(&h_sms, &c0);
    let hf_direct = crate::linalg::dot(c0.as_ref(), hc0.as_ref());
    assert!((res_even.hellmann_feynman - hf_direct).abs() < 1.0e-14);
    let e_m = ci.solve_sector(0, 0, -0.5 * cfg.step).1[0];
    let e_p = ci.solve_sector(0, 0, 0.5 * cfg.step).1[0];
    let fd_direct = (e_p - e_m) / cfg.step;
    assert!((res_even.derivative_fine - fd_direct).abs() < 1.0e-14);

    // Odd-parity J=1- lowest bound state (1s 2p ^3P_1) has opposite (negative) SMS derivative.
    let res_odd = ci.lowest_bound_sms_derivative(1, 1, cfg).unwrap();
    assert!(res_odd.energy_0_au < -2.0);
    assert!(res_odd.derivative_fine < -0.01, "expected negative He 1s2p ^3P_1 SMS slope");
    assert!(res_odd.hellmann_feynman < -0.01);
    assert!(res_odd.step_halving_diff < 1.0e-6);
    assert!(res_odd.hf_discrepancy < 1.0e-6);
    assert!(res_odd.min_root_overlap > 0.999);
    assert!(res_even.derivative_fine * res_odd.derivative_fine < 0.0);
}

#[test]
fn test_two_electron_sms_derivative_rejects_invalid_inputs_and_edge_cases() {
    let (df_he, cs, sms_unit) = build_small_he_bare_ci_fixture();
    let ci = TwoElectronSmsCi::try_new(&cs, sms_unit).unwrap();

    // Invalid and non-finite steps.
    for bad_step in [0.0, -1.0e-4, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MIN_POSITIVE] {
        assert!(matches!(
            ci.lowest_bound_sms_derivative(
                0,
                0,
                TwoElectronSmsDerivativeConfig::with_step(bad_step)
            ),
            Err(TwoElectronSmsDerivativeError::InvalidStep { .. })
        ));
    }
    let bad_cfg = TwoElectronSmsDerivativeConfig { min_overlap: 0.2, ..Default::default() };
    assert_eq!(
        ci.lowest_bound_sms_derivative(0, 0, bad_cfg),
        Err(TwoElectronSmsDerivativeError::InvalidConfig)
    );

    // Empty sectors (l_max = 1 cannot form J=4 even or J=3 odd).
    for (j_tot, parity) in [(4, 0), (3, 1)] {
        assert_eq!(
            ci.lowest_bound_sms_derivative(j_tot, parity, Default::default()),
            Err(TwoElectronSmsDerivativeError::EmptySector { j_tot, parity })
        );
    }

    // Unbound autoionizing sector (J=2+ is p^2, strictly above the He+ 1s threshold).
    assert!(matches!(
        ci.lowest_bound_sms_derivative(2, 0, Default::default()),
        Err(TwoElectronSmsDerivativeError::UnboundLowestState { .. })
    ));

    // Non-isolated / degenerate lowest state rejection.
    let tight_gap_cfg = TwoElectronSmsDerivativeConfig { min_gap_au: 1.0, ..Default::default() };
    assert!(matches!(
        ci.lowest_bound_sms_derivative(1, 1, tight_gap_cfg),
        Err(TwoElectronSmsDerivativeError::DegenerateLowestState { lambda, .. }) if lambda == 0.0
    ));

    // Root ambiguity: large step swaps He 1s2p ^3P_1 and ^1P_1 at lambda = -0.5.
    assert!(matches!(
        ci.lowest_bound_sms_derivative(1, 1, TwoElectronSmsDerivativeConfig::with_step(0.5)),
        Err(TwoElectronSmsDerivativeError::RootAmbiguity { .. })
    ));

    // Catastrophic cancellation at tiny step fails step-halving or Hellmann-Feynman check.
    assert!(matches!(
        ci.lowest_bound_sms_derivative(0, 0, TwoElectronSmsDerivativeConfig::with_step(1.0e-15)),
        Err(TwoElectronSmsDerivativeError::StepHalvingNotConverged { .. }
            | TwoElectronSmsDerivativeError::HellmannFeynmanMismatch { .. })
    ));

    // Unsupported frozen-core space and orbital-space mismatch.
    let mut li_cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    li_cfg.r_max = 20.0;
    li_cfg.n_spans = 16;
    li_cfg.order_k = 7;
    li_cfg.n_gauss = 9;
    li_cfg.l_max = 1;
    let df_li = DiracFockAtom::solve(li_cfg);
    assert!(!df_li.core_orbitals.is_empty());
    let lcc_li = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs_li = CoulombSpace::build(&df_li, &lcc_li);
    let sms_li = NonrelSmsOperator::from_coulomb_space(&df_li, &cs_li, 1.0).unwrap();
    assert!(matches!(
        TwoElectronSmsCi::try_new(&cs_li, sms_li.clone()),
        Err(TwoElectronSmsDerivativeError::UnsupportedCore { n_core: 1 })
    ));
    assert!(matches!(
        TwoElectronSmsCi::try_new(&cs, sms_li),
        Err(TwoElectronSmsDerivativeError::UnsupportedCore { n_core: 1 })
    ));
    let he_small_lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        k_max: 2,
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs_he_small = CoulombSpace::build(&df_he, &he_small_lcc);
    let sms_he_small = NonrelSmsOperator::from_coulomb_space(&df_he, &cs_he_small, 1.0).unwrap();
    assert!(matches!(
        TwoElectronSmsCi::try_new(&cs, sms_he_small),
        Err(TwoElectronSmsDerivativeError::OrbitalSpaceMismatch { .. })
    ));
}
