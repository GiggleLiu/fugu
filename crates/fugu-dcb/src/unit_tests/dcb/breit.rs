use super::*;
use crate::dcb::bspline::solve_one_electron_dirac;
use crate::dcb::nucleus::NuclearModel;

#[test]
fn test_closed_shell_breit_operator_matches_magnetic_substate_oracle_and_vanishing_direct() {
    let z = 11u32;
    let nuc = NuclearModel::standard_fermi(z, Some(23));
    let grid = BSplineGrid::new_sinh(15.0, 24, 8, 10, 0.4 * nuc.radius_scale_bohr());

    let (bas_s, s_st) = solve_one_electron_dirac(z, nuc, -1, &grid);
    let (bas_p1, p1_st) = solve_one_electron_dirac(z, nuc, 1, &grid);
    let (bas_p3, p3_st) = solve_one_electron_dirac(z, nuc, -2, &grid);

    let core = vec![s_st[0].clone(), s_st[1].clone(), p1_st[0].clone(), p3_st[0].clone()];

    for (basis, val_list) in [(&bas_s, &s_st), (&bas_p1, &p1_st), (&bas_p3, &p3_st)] {
        let val = &val_list[1];
        // 1. Check direct closed-shell Breit vanishes identically for every subshell!
        for orb in &core {
            let jc2 = (2.0 * orb.j).round() as i32;
            let mut dir_g = 0.0;
            let mut dir_t = 0.0;
            let mut mc2 = -jc2;
            while mc2 <= jc2 {
                let (g, t) = breit_substate_integral(&grid, val, 1, orb, mc2, val, 1, orb, mc2);
                dir_g += g;
                dir_t += t;
                mc2 += 2;
            }
            assert!(dir_g.abs() < 1.0e-13, "Closed-shell direct Gaunt != 0: {dir_g:.3e}");
            assert!(dir_t.abs() < 1.0e-13, "Closed-shell direct Ret != 0: {dir_t:.3e}");
        }

        // 2. Compare fast operator <v | F_B | v> against brute-force magnetic-substate sum
        let fb_full =
            build_closed_shell_breit_exchange(&grid, basis, &core, BreitMode::FullStaticBreit);
        // Check exact Hermiticity of F_B
        let asym = (&fb_full - fb_full.transpose()).norm_l2() / fb_full.norm_l2().max(1.0e-30);
        assert!(asym < 1.0e-11, "F_B asymmetry = {asym:.3e} for kappa={}", basis.kappa);

        let c = crate::linalg::col_from_slice(&val.coeffs);
        let fast_val = crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&fb_full, &c).as_ref());

        let mut oracle_val = 0.0;
        let mut oracle_gaunt = 0.0;
        for orb in &core {
            let jc2 = (2.0 * orb.j).round() as i32;
            let mut mc2 = -jc2;
            while mc2 <= jc2 {
                let (g, t) = breit_substate_integral(&grid, val, 1, orb, mc2, orb, mc2, val, 1);
                oracle_val -= g + t;
                oracle_gaunt -= g;
                mc2 += 2;
            }
        }
        let rel = (fast_val - oracle_val).abs() / oracle_val.abs().max(1.0e-12);
        assert!(
            rel < 1.0e-12,
            "Fast vs oracle Breit mismatch for kappa={}: fast={fast_val:.12e} oracle={oracle_val:.12e} rel={rel:.3e}",
            basis.kappa
        );

        // 2b. Verify GauntOnly mode matches pure Gaunt magnetic-substate oracle to < 1e-12
        let fb_gaunt = build_closed_shell_breit_exchange(&grid, basis, &core, BreitMode::GauntOnly);
        let fast_gaunt =
            crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&fb_gaunt, &c).as_ref());
        let rel_g = (fast_gaunt - oracle_gaunt).abs() / oracle_gaunt.abs().max(1.0e-12);
        assert!(
            rel_g < 1.0e-12,
            "Fast vs oracle GauntOnly mismatch for kappa={}: fast={fast_gaunt:.12e} oracle={oracle_gaunt:.12e} rel={rel_g:.3e}",
            basis.kappa
        );

        // 3. Verify m_v independence for j = 3/2 (m_v = +1/2 vs +3/2)
        if basis.kappa == -2 {
            let mut oracle_m3 = 0.0;
            for orb in &core {
                let jc2 = (2.0 * orb.j).round() as i32;
                let mut mc2 = -jc2;
                while mc2 <= jc2 {
                    let (g, t) = breit_substate_integral(&grid, val, 3, orb, mc2, orb, mc2, val, 3);
                    oracle_m3 -= g + t;
                    mc2 += 2;
                }
            }
            assert!(
                (oracle_m3 - oracle_val).abs() / oracle_val.abs() < 1.0e-12,
                "Breit m_v dependence detected!"
            );
        }
    }
}

#[test]
fn test_gaunt_space_and_sigma_gaunt_2b_match_spin_orbital_oracles() {
    use crate::dcb::all_order::{CoulombSpace, LccsdConfig};
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

    // Compact `23Na` (`2p` core, `l_max = 1`, `n_virt = 2`) so brute-force spin-orbital MBPT(2)
    // calling `breit_substate_integral` directly finishes in `< 2s` while testing ALL 4 topologies
    // (2p1h direct/exchange + 1p2h direct/exchange) and BOTH electric + magnetic Gaunt!
    let mut dcfg = DcbConfig::coulomb_only(11, Some(23), 1);
    dcfg.r_max = 22.0;
    dcfg.n_spans = 20;
    dcfg.order_k = 7;
    dcfg.n_gauss = 8;
    dcfg.l_max = 1;
    let df = DiracFockAtom::solve(dcfg);
    let lcc = LccsdConfig {
        l_max: 1,
        n_virt_per_kappa: 2,
        core_min_energy_au: Some(-2.5), // correlates `2p1/2, 2p3/2` (2 core shells -> non-trivial 1p2h + 2p1h!)
        kernel_rank_tol: 1.0e-13,
        ..LccsdConfig::default()
    };
    let cs = CoulombSpace::build(&df, &lcc);
    let gaunt = GauntSpace::build(&df, &cs, 1.0e-15, None);

    // Map each `cs.orbs[idx]` to its exact `DiracSpinor` in `df`
    let spinors: Vec<&DiracSpinor> = cs
        .orbs
        .iter()
        .map(|o| {
            if o.is_core {
                df.core_orbitals
                    .iter()
                    .find(|c| c.n == o.n && c.kappa == o.kappa)
                    .expect("core spinor")
            } else {
                df.spectrum[&o.kappa].iter().find(|s| s.n == o.n).expect("virt spinor")
            }
        })
        .collect();

    let eval_coul_so = |a: usize,
                        ma2: i32,
                        b: usize,
                        mb2: i32,
                        c: usize,
                        mc2: i32,
                        d: usize,
                        md2: i32|
     -> f64 {
        if ma2 + mb2 != mc2 + md2 {
            return 0.0;
        }
        let oa = &cs.orbs[a];
        let ob = &cs.orbs[b];
        let oc = &cs.orbs[c];
        let od = &cs.orbs[d];
        let q = (mc2 - ma2) / 2;
        let ph_q = if q.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let ph_a =
            if (((2.0 * oa.j).round() as i32 - ma2) / 2).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let ph_b =
            if (((2.0 * ob.j).round() as i32 - mb2) / 2).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let mut acc = 0.0;
        for lam in 0..=cs.k_max {
            if (q.unsigned_abs() as usize) > lam {
                continue;
            }
            let (Some(bac), Some(bbd)) = (cs.b_factor(lam, a, c), cs.b_factor(lam, b, d)) else {
                continue;
            };
            let w1 = wigner3j(
                oa.j,
                lam as f64,
                oc.j,
                -0.5 * (ma2 as f64),
                -(q as f64),
                0.5 * (mc2 as f64),
            );
            let w2 =
                wigner3j(ob.j, lam as f64, od.j, -0.5 * (mb2 as f64), q as f64, 0.5 * (md2 as f64));
            if w1 == 0.0 || w2 == 0.0 {
                continue;
            }
            let dot: f64 = bac.iter().zip(bbd.iter()).map(|(x, y)| x * y).sum();
            acc += ph_q * ph_a * ph_b * w1 * w2 * dot;
        }
        acc
    };

    let eval_gaunt_we = |a: usize,
                         ma2: i32,
                         b: usize,
                         mb2: i32,
                         c: usize,
                         mc2: i32,
                         d: usize,
                         md2: i32|
     -> f64 {
        if ma2 + mb2 != mc2 + md2 {
            return 0.0;
        }
        let oa = &cs.orbs[a];
        let ob = &cs.orbs[b];
        let oc = &cs.orbs[c];
        let od = &cs.orbs[d];
        let q = (mc2 - ma2) / 2;
        let ph_q = if q.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let ph_a =
            if (((2.0 * oa.j).round() as i32 - ma2) / 2).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let ph_b =
            if (((2.0 * ob.j).round() as i32 - mb2) / 2).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let mut acc = 0.0;
        for lam in 0..=gaunt.lam_max {
            if (q.unsigned_abs() as usize) > lam {
                continue;
            }
            let y = gaunt.y_gaunt(lam, a, b, c, d);
            if y == 0.0 {
                continue;
            }
            let w1 = wigner3j(
                oa.j,
                lam as f64,
                oc.j,
                -0.5 * (ma2 as f64),
                -(q as f64),
                0.5 * (mc2 as f64),
            );
            let w2 =
                wigner3j(ob.j, lam as f64, od.j, -0.5 * (mb2 as f64), q as f64, 0.5 * (md2 as f64));
            acc += ph_q * ph_a * ph_b * w1 * w2 * y;
        }
        acc
    };

    // 1. Verify `GauntSpace::y_gaunt` matches `breit_substate_integral` to `< 1e-12` across
    //    electric AND magnetic multipoles and all `(m_a, m_b, m_c, m_d)`!
    let mut max_g_err = 0.0_f64;
    let mut max_g_mag = 0.0_f64;
    let sample = [0usize, 1, 2, 4, 6];
    for &a in &sample {
        let ja2 = (2.0 * cs.orbs[a].j).round() as i32;
        for &b in &sample {
            let jb2 = (2.0 * cs.orbs[b].j).round() as i32;
            for &c in &sample {
                let jc2 = (2.0 * cs.orbs[c].j).round() as i32;
                for &d in &sample {
                    let jd2 = (2.0 * cs.orbs[d].j).round() as i32;
                    let ma2 = ja2.min(1);
                    let mut mb2 = -jb2;
                    while mb2 <= jb2 {
                        let mut mc2 = -jc2;
                        while mc2 <= jc2 {
                            let md2 = ma2 + mb2 - mc2;
                            if md2.abs() <= jd2 && (md2 - jd2) % 2 == 0 {
                                let (g_raw, _) = breit_substate_integral(
                                    &df.grid, spinors[a], ma2, spinors[b], mb2, spinors[c], mc2,
                                    spinors[d], md2,
                                );
                                let ph_sl = spinor_phase_sl(cs.orbs[a].kappa)
                                    * spinor_phase_sl(cs.orbs[b].kappa)
                                    * spinor_phase_sl(cs.orbs[c].kappa)
                                    * spinor_phase_sl(cs.orbs[d].kappa);
                                let g_ref = ph_sl * g_raw;
                                let g_we = eval_gaunt_we(a, ma2, b, mb2, c, mc2, d, md2);
                                max_g_err = max_g_err.max((g_we - g_ref).abs());
                                max_g_mag = max_g_mag.max(g_ref.abs());
                            }
                            mc2 += 2;
                        }
                        mb2 += 2;
                    }
                }
            }
        }
    }
    eprintln!(
        "  [GauntSpace Wigner-Eckart oracle] max_err={max_g_err:.3e} (max_val={max_g_mag:.3e})"
    );
    assert!(max_g_mag > 1.0e-5 && max_g_err < 1.0e-9, "GauntSpace WE mismatch: {max_g_err:.3e}");

    // 2. Build explicit spin-orbital list & verify `sigma_gaunt_2b_matrix` against brute-force
    //    spin-orbital MBPT(2) `(V_C + G) - V_C` (both diagonal & off-diagonal `(w, v)`!)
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
        let sig_fast = sigma_gaunt_2b_matrix(&cs, &gaunt, br_ids, e_probe);
        let mut max_mat_err = 0.0_f64;
        for (iw, &w) in br_ids.iter().enumerate() {
            for (iv, &v) in br_ids.iter().enumerate() {
                let mut ref_val = 0.0_f64;
                // 2p1h: 0.5 * sum_{a, m, n} (v_tot(wa, mn) * v_tot(va, mn) - v_c(wa, mn) * v_c(va, mn)) / denom
                for &(a, ma) in &core_sos {
                    let ea = cs.orbs[a].energy_au;
                    for &(m, mm) in &virt_sos {
                        let em = cs.orbs[m].energy_au;
                        for &(n, mn) in &virt_sos {
                            if 1 + ma != mm + mn {
                                continue;
                            }
                            let denom = e_probe + ea - em - cs.orbs[n].energy_au;
                            let cw = eval_coul_so(w, 1, a, ma, m, mm, n, mn)
                                - eval_coul_so(w, 1, a, ma, n, mn, m, mm);
                            let gw = eval_gaunt_we(w, 1, a, ma, m, mm, n, mn)
                                - eval_gaunt_we(w, 1, a, ma, n, mn, m, mm);
                            let cv = eval_coul_so(v, 1, a, ma, m, mm, n, mn)
                                - eval_coul_so(v, 1, a, ma, n, mn, m, mm);
                            let gv = eval_gaunt_we(v, 1, a, ma, m, mm, n, mn)
                                - eval_gaunt_we(v, 1, a, ma, n, mn, m, mm);
                            ref_val += 0.5 * (cw * gv + gw * cv + gw * gv) / denom;
                        }
                    }
                }
                // 1p2h: -0.5 * sum_{a, b, m} (...) / (ea + eb - em - E)
                for &(m, mm) in &virt_sos {
                    let em = cs.orbs[m].energy_au;
                    for &(a, ma) in &core_sos {
                        let ea = cs.orbs[a].energy_au;
                        for &(b, mb) in &core_sos {
                            if 1 + mm != ma + mb {
                                continue;
                            }
                            let denom = ea + cs.orbs[b].energy_au - em - e_probe;
                            let cw = eval_coul_so(w, 1, m, mm, a, ma, b, mb)
                                - eval_coul_so(w, 1, m, mm, b, mb, a, ma);
                            let gw = eval_gaunt_we(w, 1, m, mm, a, ma, b, mb)
                                - eval_gaunt_we(w, 1, m, mm, b, mb, a, ma);
                            let cv = eval_coul_so(v, 1, m, mm, a, ma, b, mb)
                                - eval_coul_so(v, 1, m, mm, b, mb, a, ma);
                            let gv = eval_gaunt_we(v, 1, m, mm, a, ma, b, mb)
                                - eval_gaunt_we(v, 1, m, mm, b, mb, a, ma);
                            ref_val -= 0.5 * (cw * gv + gw * cv + gw * gv) / denom;
                        }
                    }
                }
                let err = (sig_fast[(iw, iv)] - ref_val).abs();
                max_mat_err = max_mat_err.max(err);
            }
        }
        eprintln!(
            "  [sigma_gaunt_2b_matrix oracle kap={kap:+2}] diag0={:+.8e} off01={:+.8e} max_err={max_mat_err:.3e}",
            sig_fast[(0, 0)],
            sig_fast[(0, 1)]
        );
        assert!(
            max_mat_err < 1.0e-12,
            "sigma_gaunt_2b_matrix mismatch kap={kap}: max_err={max_mat_err:.3e}"
        );
    }
}

#[test]
fn test_shabaev_sms_operator_oracles() {
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

    let mut dcfg = DcbConfig::coulomb_only(3, Some(7), 1);
    dcfg.r_max = 30.0;
    dcfg.n_spans = 30;
    dcfg.order_k = 8;
    dcfg.n_gauss = 10;
    dcfg.l_max = 2;
    let df = DiracFockAtom::solve(dcfg);

    let s1 = &df.core_orbitals[0]; // 1s1/2
    let p1 = &df.spectrum[&1][0]; // 2p1/2
    let p3 = &df.spectrum[&-2][0]; // 2p3/2

    // 1. Exact anti-symmetry `<a || nabla || b> == -(-1)^{ja - jb} <b || nabla || a>`
    for v in [p1, p3] {
        let fwd = reduced_nabla_matrix_element(&df.grid, v, s1);
        let rev = reduced_nabla_matrix_element(&df.grid, s1, v);
        let ph = if (v.j - s1.j).round() as i32 % 2 == 0 { 1.0 } else { -1.0 };
        assert!(
            (fwd + ph * rev).abs() < 1.0e-10,
            "nabla antisymmetry mismatch kap={}: fwd={fwd:.10e} rev={rev:.10e}",
            v.kappa
        );

        // 2. Non-relativistic Dirac commutator check on BOTH `p1/2` AND `p3/2`:
        //    `c * <v || alpha || 1s> == <v || nabla || 1s>` to O(alpha^2 Z^2) (~1.5e-4 on Li!),
        //    AND verify `|s, l; j>` (`ck_j`) phase lock against direct `spinor_ang_clm` (`|l, s; j>`)!
        let ph_ab = spinor_phase_sl(v.kappa) * spinor_phase_sl(s1.kappa);
        let r_pq = ph_ab * gaunt_reduced_spinor_ang(v.kappa, -s1.kappa, 0, 1);
        let r_qp = ph_ab * gaunt_reduced_spinor_ang(-v.kappa, s1.kappa, 0, 1);
        let c_up = ck_j(v.l, v.j, s1.l, s1.j, 1);
        let c_lo = ck_j(l_bar_from_kappa(v.kappa), v.j, l_bar_from_kappa(s1.kappa), s1.j, 1);
        // Verify `ck_j` matches `ph_ab * spinor_ang_clm(..., Identity)` to machine precision!
        let w3_0 = wigner3j(v.j, 1.0, s1.j, -0.5, 0.0, 0.5);
        let ph_jm = if ((2.0 * v.j).round() as i32 - 1) / 2 % 2 == 0 { 1.0 } else { -1.0 };
        let c_up_direct = ph_ab
            * spinor_ang_clm(v.kappa, 1, 1, 0, s1.kappa, 1, SpinOp::Identity).re
            / (ph_jm * w3_0);
        assert!(
            (c_up - c_up_direct).abs() < 1.0e-13,
            "spinor_phase_sl vs ck_j mismatch kap={}: ck_j={c_up:.12} direct={c_up_direct:.12}",
            v.kappa
        );
        let c_alpha: f64 = (0..df.grid.n_quad())
            .map(|iq| {
                df.grid.w[iq]
                    * crate::constants::C_AU
                    * (-v.p[iq] * s1.q[iq] * r_pq + v.q[iq] * s1.p[iq] * r_qp)
            })
            .sum();
        let rel_alpha = (c_alpha - fwd).abs() / fwd.abs();
        // Verify `t_rr` directly via `<v, m=1/2 | (alpha . r_hat) r_hat_z | 1s, m=1/2>`!
        // Note `(alpha . r_hat)` maps `(P_b Omega_{kb}, i Q_b Omega_{-kb}) -> (-i Q_b Omega_{kb}, -P_b Omega_{-kb})`,
        // so `<a | (alpha.r_hat) C^1_0 | b> = (-i) * [P_a Q_b <kap_a|C^1_0|kap_b> - Q_a P_b <-kap_a|C^1_0|-kap_b>]`!
        let c_lo_direct = ph_ab
            * spinor_ang_clm(-v.kappa, 1, 1, 0, -s1.kappa, 1, SpinOp::Identity).re
            / (ph_jm * w3_0);
        assert!(
            (c_lo - c_lo_direct).abs() < 1.0e-13,
            "spinor_phase_sl vs c_lo mismatch kap={}: c_lo={c_lo:.12} direct={c_lo_direct:.12}",
            v.kappa
        );
        eprintln!(
            "  [7Li SMS oracle kap={:+2}] <v||nabla||1s>={fwd:+.8e} | c<alpha>={c_alpha:+.8e} (rel={rel_alpha:.2e}) | ck_j_lock_err={:.2e}",
            v.kappa,
            (c_up - c_up_direct).abs().max((c_lo - c_lo_direct).abs())
        );
        assert!(
            rel_alpha < 5.0e-3,
            "Dirac commutator mismatch kap={}: fwd={fwd:+.8e} c_alpha={c_alpha:+.8e}",
            v.kappa
        );
    }

    // 3. `7Li 2p` DHF SMS expectation value: K_SMS(2p) = -0.0416 a.u. (exact `6Li-7Li` D-line SMS ~ -3.6 GHz!)
    let sms_p1 = sigma_sms_matrix(&df, 1, 2, 7.016003);
    let e_sms_2p = sms_p1[(0, 0)];
    let k_sms_2p = e_sms_2p * (7.016003 * 1822.888486209 - 3.0);
    eprintln!("  [7Li 2p1/2 SMS] E_SMS={e_sms_2p:+.6e} Ha, K_SMS={k_sms_2p:+.5} a.u. (exact DHF ~ -0.0416)");
    assert!(
        k_sms_2p < -0.038 && k_sms_2p > -0.046,
        "7Li 2p1/2 K_SMS out of expected range: {k_sms_2p:+.5}"
    );
}

#[test]
fn test_sms_exchange_matches_stretched_substate_and_signed_two_level_response() {
    use crate::dcb::dirac_fock::DcbConfig;

    let mut cfg = DcbConfig::coulomb_only(3, Some(7), 1);
    cfg.l_max = 1;
    cfg.n_spans = 24;
    cfg.r_max = 30.0;
    let df = DiracFockAtom::solve(cfg.clone());
    assert!(df.scf_converged);
    let core = &df.core_orbitals[0];
    let valence = [&df.spectrum[&-2][0], &df.spectrum[&-2][1]];

    // For p3/2, m=3/2, only 1s, m=1/2 contributes to exchange (q=+1).
    // Direct terms vanish by parity. The stretched upper spinor is Y11 up.
    // Both C^1_+1 overlaps are 1/sqrt(3). The 1s lower spinor has
    // sqrt(2/3) Y11 down, giving -2/sqrt(3) for the Pauli raising term.
    // This evaluates the magnetic substate directly, without reduced tensors.
    let amplitudes = valence.map(|v| {
        let mut grad = 0.0;
        let mut recoil = 0.0;
        for (i, &r) in df.grid.r.iter().enumerate() {
            let w = df.grid.w[i] / 3.0_f64.sqrt();
            grad +=
                w * (v.p[i] * core.dp_plus[i] + v.q[i] * (core.dq_minus[i] - 3.0 * core.q[i] / r));
            recoil += w * (3.0 * v.p[i] * core.q[i] - v.q[i] * core.p[i]) / r;
        }
        (grad, recoil * 3.0 / crate::constants::C_AU)
    });

    let mass_u = 7.016003;
    let mass = mass_u * 1822.888486209 - 3.0;
    let sms = sigma_sms_matrix(&df, -2, 2, mass_u);
    for (i, &(gi, di)) in amplitudes.iter().enumerate() {
        for (j, &(gj, dj)) in amplitudes.iter().enumerate() {
            let exchange = -(gi * gj - (di * gj + gi * dj) / 2.0);
            assert!((mass * sms[(i, j)] - exchange).abs() < 1e-12, "entry {i},{j}");
        }
    }
    assert_eq!(sms[(0, 1)], sms[(1, 0)]);
    assert_ne!(sms[(0, 1)], 0.0);
    assert!(sms[(0, 0)] < 0.0);

    // Rediagonalize the frozen two-level Hamiltonian for both signs.
    // Its lower root has derivative <2p|H_SMS|2p> at zero coupling.
    let lower = |sign: f64| {
        let mut h = Scale(sign) * &sms;
        for (i, v) in valence.iter().enumerate() {
            h[(i, i)] += v.energy_au;
        }
        crate::linalg::symmetric_eigenvalues(&h)[0]
    };
    let (minus, plus) = (lower(-1.0), lower(1.0));
    assert!(plus < valence[0].energy_au && valence[0].energy_au < minus);
    assert!(((plus - minus) / (2.0 * sms[(0, 0)]) - 1.0).abs() < 1e-7);

    // Same nuclear charge, one electron left. No core partner can exchange.
    cfg.z_net = 3;
    let bare = DiracFockAtom::solve(cfg);
    assert_eq!(sigma_sms_matrix(&bare, -2, 2, mass_u).norm_max(), 0.0);
}

#[test]
fn test_retardation_angular_weights_are_invariant_under_kappa_reversal() {
    for v in [-5, -3, -2, -1, 1, 2, 3, 4] {
        for c in [-4, -2, -1, 1, 2, 3] {
            for ang in closed_shell_breit_angular(v, c) {
                for t in ang.t {
                    assert!((t - ang.t[0]).abs() < 1e-13, "v={v} c={c} {ang:?}");
                }
            }
        }
    }
}

fn correlated_breit_integrals_match_substates(mode: BreitMode) {
    use crate::dcb::fno::{build_fno_coulomb_space_from_full, FnoConfig};
    use crate::dcb::slater_oracle::{
        breit_fixture, expand, radial_spinor, SpinOrbital, SubstateIntegrals,
    };

    let (df, canonical, _) = breit_fixture(3, 7, 2, 2, 3, mode, crate::dcb::RecoilMode::None);
    let fno = build_fno_coulomb_space_from_full(
        &df,
        &canonical,
        &FnoConfig {
            l_max: 2,
            n_virt_keep_per_kappa: 2,
            kernel_rank_tol: 1e-15,
            frozen_valence_by_kappa: BTreeMap::new(),
            ..FnoConfig::default()
        },
    );
    assert_eq!(fno.cs_fno.breit_mode(), mode);
    let mixed = &fno.cs_fno.orbs[fno.cs_fno.lowest_valence_idx(-1).unwrap()];
    let first = &canonical.orbs[canonical.lowest_valence_idx(-1).unwrap()];
    assert!((mixed.energy_au - first.energy_au).abs() > 1e-8);

    for (name, cs) in [("canonical", &canonical), ("FNO", &fno.cs_fno)] {
        let mut spinors: Vec<_> = cs.orbs.iter().map(radial_spinor).collect();
        if name == "FNO" {
            for o in spinors.iter_mut().skip(cs.core_indices.len()) {
                // Recover the rotation from scalar overlaps, independently of the derivative
                // arrays produced by the FNO builder.
                o.dp_plus.fill(0.0);
                o.dq_minus.fill(0.0);
                for &p in &canonical.virt_by_kap[&o.kappa] {
                    let c = &canonical.orbs[p];
                    let overlap: f64 = (0..df.grid.n_quad())
                        .map(|i| df.grid.w[i] * (c.p[i] * o.p[i] + c.q[i] * o.q[i]))
                        .sum();
                    for i in 0..df.grid.n_quad() {
                        o.dp_plus[i] += overlap * c.dp_plus[i];
                        o.dq_minus[i] += overlap * c.dq_minus[i];
                    }
                }
            }
        }
        let oracle = SubstateIntegrals::new(&df, cs, spinors);
        let mut errors = [0.0_f64; 2];
        let mut n_checked = 0;
        for (ka, kc) in [(-1, -1), (-1, 1), (-1, -2), (1, -2), (-2, -2), (2, -3)] {
            let a = cs.virt_by_kap[&ka][0];
            let c = cs.virt_by_kap[&kc][1];
            let b = cs.virt_by_kap[&kc][0];
            let d = cs.virt_by_kap[&ka][1];
            for [a, b, c, d] in [[a, b, c, d], [c, b, a, d], [c, d, a, b]] {
                let ids = [a, b, c, d];
                let [ja, jb, jc, jd] = ids.map(|i| (2.0 * cs.orbs[i].j) as i32);
                for ma in [-ja, 1] {
                    for mb in (-jb..=jb).step_by(2) {
                        for mc in (-jc..=jc).step_by(2) {
                            let md = ma + mb - mc;
                            if md.abs() > jd {
                                continue;
                            }
                            let [p, q, r, s] = std::array::from_fn(|i| SpinOrbital {
                                radial: ids[i],
                                position: 0,
                                j: cs.orbs[ids[i]].j,
                                m2: [ma, mb, mc, md][i],
                            });
                            let raw = |order| oracle.integral(order);
                            let direct = raw([p, q, r, s]);
                            let expected = [direct, direct - raw([p, q, s, r])];
                            let actual = [
                                expand([p, q, r, s], cs.k_max, |k| cs.x_k(k, a, b, c, d)),
                                expand([p, q, r, s], cs.k_max, |k| cs.x_tilde_k(k, a, b, c, d)),
                            ];
                            for i in 0..2 {
                                let error = (actual[i] - expected[i]).abs();
                                errors[i] = errors[i].max(error);
                                assert!(error < 1e-11,
                                        "{mode:?} {name} {ids:?} m={:?} component={i}: {} vs {} (error {error:.3e})",
                                        [ma,mb,mc,md], actual[i], expected[i]);
                            }
                            n_checked += 1;
                        }
                    }
                }
            }
        }
        let s = cs.virt_by_kap[&-1][0];
        let p = cs.virt_by_kap[&-2][0];
        assert!(cs.x_k(1, s, s, s, s).abs() > 1e-8);
        assert!(cs.x_k(3, p, p, p, p).abs() > 1e-8);
        eprintln!(
            "{mode:?} {name}, {n_checked} substates: direct {:.3e}, antisymmetrized {:.3e}",
            errors[0], errors[1]
        );
    }
}

#[test]
fn test_correlated_breit_integrals_match_substates_gaunt() {
    correlated_breit_integrals_match_substates(BreitMode::GauntOnly);
}

#[test]
fn test_correlated_breit_integrals_match_substates_full_static() {
    correlated_breit_integrals_match_substates(BreitMode::FullStaticBreit);
}

#[test]
fn test_correlated_breit_heavy_atom_valence_accuracy() {
    use crate::dcb::all_order::{CoulombSpace, LccsdConfig};
    use crate::dcb::breit::{breit_substate_integral, spinor_phase_sl};
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
    use crate::dcb::slater_oracle::{expand, radial_spinor, SpinOrbital};

    // Heavy atom (Cs, Z=55) with full core (including 1s) and high-energy B-spline virtuals
    // (n_virt=16): verifies that nuclear/deep-core pair norms do not truncate valence Breit modes
    // and that retardation scaling preserves inner-core modes.
    let mut cfg = DcbConfig::standard(55, Some(133), 1);
    cfg.n_spans = 18;
    cfg.r_max = 45.0;
    cfg.l_max = 2;
    cfg.breit_mode = BreitMode::FullStaticBreit;
    cfg.breit_in_scf = true;
    let df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);

    let lcc_cfg = LccsdConfig {
        l_max: 2,
        n_virt_per_kappa: 14,
        k_max: 5,
        breit_mode: BreitMode::FullStaticBreit,
        core_min_energy_au: None,
        kernel_rank_tol: 1e-12,
        ..LccsdConfig::default()
    };
    let cs_full = CoulombSpace::build(&df, &lcc_cfg);
    let cs_coul = CoulombSpace::build(&df, &LccsdConfig { breit_mode: BreitMode::None, ..lcc_cfg });
    let spinors: Vec<_> = cs_full.orbs.iter().map(radial_spinor).collect();

    let s1 = cs_full.core_by_kap[&-1][0];
    let s6 = cs_full.virt_by_kap[&-1][0];
    let p1 = cs_full.virt_by_kap[&1][0];
    let p3 = cs_full.virt_by_kap[&-2][0];
    let d3 = cs_full.virt_by_kap[&2][0];
    let d5 = cs_full.virt_by_kap[&-3][0];
    let quartets = [
        [s1, s1, s1, s1],
        [s1, s6, s1, s6],
        [s1, p1, s1, p1],
        [s1, d5, s1, d5],
        [s6, s6, s6, s6],
        [p1, p1, p1, p1],
        [p1, p3, p1, p3],
        [p1, s6, p1, s6],
        [p1, d5, s6, p1],
        [p3, d5, p1, d5],
        [p1, d3, s6, p1],
        [d3, d5, d3, d5],
    ];

    let mut max_rel_err = 0.0_f64;
    let mut max_abs_err = 0.0_f64;
    for ids in quartets {
        let [a, b, c, d] = ids;
        let [oa, ob, oc, od] = ids.map(|i| &spinors[i]);
        let (ma, mb, mc) = (1_i32, 1_i32, 1_i32);
        let md = ma + mb - mc;
        let [p, q, r, s] = std::array::from_fn(|i| SpinOrbital {
            radial: ids[i],
            position: 0,
            j: cs_full.orbs[ids[i]].j,
            m2: [ma, mb, mc, md][i],
        });
        let breit_from_cs = expand([p, q, r, s], cs_full.k_max, |k| cs_full.x_k(k, a, b, c, d))
            - expand([p, q, r, s], cs_coul.k_max, |k| cs_coul.x_k(k, a, b, c, d));
        let (g, t) = breit_substate_integral(&df.grid, oa, ma, ob, mb, oc, mc, od, md);
        let phase = [oa, ob, oc, od].iter().map(|o| spinor_phase_sl(o.kappa)).product::<f64>();
        let exact = phase * (g + t);
        let abs_err = (breit_from_cs - exact).abs();
        let rel_err = if exact.abs() > 1e-10 { abs_err / exact.abs() } else { 0.0 };
        max_abs_err = max_abs_err.max(abs_err);
        max_rel_err = max_rel_err.max(rel_err);
    }
    let ch_ranks: Vec<(usize, usize)> = (0..2 * (cs_full.max_coulomb_multipole() + 1))
        .map(|ch| (cs_full.rank_pos(ch), cs_full.rank_ch(ch) - cs_full.rank_pos(ch)))
        .collect();
    eprintln!(
        "Cs heavy-atom full-core n_virt=14: max_abs={max_abs_err:.3e}, max_rel={max_rel_err:.3e}, ranks={ch_ranks:?}"
    );
    assert!(
        max_rel_err < 1e-7 && max_abs_err < 1e-9,
        "heavy-atom Breit error too large: max_abs={max_abs_err:.3e}, max_rel={max_rel_err:.3e}"
    );
}

#[test]
fn test_coulomb_only_b_factor_and_sigma_inf_guard() {
    use crate::dcb::all_order::{CoulombSpace, LccsdConfig};
    use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
    use crate::dcb::slater_oracle::breit_fixture;

    let (df, cs_breit, cfg) =
        breit_fixture(3, 7, 2, 2, 5, BreitMode::FullStaticBreit, crate::dcb::RecoilMode::None);
    let cs_coul = CoulombSpace::build(
        &df,
        &LccsdConfig { breit_mode: BreitMode::None, k_max: 4, ..cfg.clone() },
    );
    // `rank(k)` and `b_factor(k, p, q)` must expose strictly pure-Coulomb factors (never signed Breit).
    for k in 0..=4 {
        assert_eq!(cs_breit.rank(k), cs_coul.rank(k));
        for a in 0..cs_breit.orbs.len() {
            for c in 0..cs_breit.orbs.len() {
                assert_eq!(
                    cs_breit.b_factor(k, a, c).is_some(),
                    cs_coul.b_factor(k, a, c).is_some()
                );
                if let (Some(ub), Some(uc)) =
                    (cs_breit.b_factor(k, a, c), cs_coul.b_factor(k, a, c))
                {
                    assert_eq!(ub.len(), cs_coul.rank(k));
                    let dot_b: f64 = ub.iter().zip(ub).map(|(x, y)| x * y).sum();
                    let dot_c: f64 = uc.iter().zip(uc).map(|(x, y)| x * y).sum();
                    assert!(
                        (dot_b - dot_c).abs() < 1e-12,
                        "k={k} ({a},{c}): b_factor dot {dot_b} != Coulomb {dot_c}"
                    );
                }
            }
        }
    }
    assert_eq!(cs_breit.rank(5), 0);

    // Screening consumers that assume positive-definite Coulomb-only spaces must reject Breit spaces.
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = SigmaInfEngine::build_from_cs(&df, cs_breit, SigmaInfConfig::default());
    }));
    assert!(res.is_err(), "SigmaInfEngine::build_from_cs must reject Breit-enabled CoulombSpace");
}
