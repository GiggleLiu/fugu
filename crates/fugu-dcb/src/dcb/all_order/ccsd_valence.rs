//! Nonlinear valence EA-CCSD / CCSD(pT) amplitude solver and `B33` core-relaxation shift.

use super::*;

/// Solve the exact nonlinear valence $(0, 1)$ EA-CCSD / FS-CCSD equations
/// `(e^{-T} H_N e^T - E_corr) (1 + S_{1v} + S_{2v}) |v> = (eps_v + delta E_v) (1 + S_{1v} + S_{2v}) |v>`
/// for valence orbital `v_idx` given converged core CCSD `core`.
pub fn solve_ccsd_valence(
    cs: &CoulombSpace,
    core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
) -> LccsdValence {
    solve_ccsd_valence_inner(cs, core, v_idx, cfg, false, None)
}

#[doc(hidden)]
pub fn solve_ccsd_valence_with_guess(
    cs: &CoulombSpace,
    core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
    guess: Option<&LccsdValence>,
) -> LccsdValence {
    solve_ccsd_valence_inner(cs, core, v_idx, cfg, false, guess)
}

/// Solve the self-consistent nonlinear relativistic `CCSDvT` (`CCSDpT`) valence equations:
/// exact nonlinear $(0, 1)$ EA-CCSD (`e^{-T} H_N e^T`) plus self-consistent perturbative valence
/// triples `<m | W_N | S_3(v)>` fed into both `delta E_v` and valence singles `S_{1v}`.
///
/// The converged total `CCSDvT` correlation energy is `res.delta_e_au + res.delta_e_pt_au`.
pub fn solve_ccsdpt_valence(
    cs: &CoulombSpace,
    core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
) -> LccsdValence {
    solve_ccsd_valence_inner(cs, core, v_idx, cfg, true, None)
}

fn solve_ccsd_valence_inner(
    cs: &CoulombSpace,
    cc_core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
    include_pt_in_s1: bool,
    initial_guess: Option<&LccsdValence>,
) -> LccsdValence {
    let core = &cc_core.core;
    let hbar = &cc_core.hbar;
    let t1_coul = &hbar.t1_coul;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let k_coul_max = cs.max_coulomb_multipole();
    let v_pos = cs
        .virt_indices
        .iter()
        .position(|&id| id == v_idx)
        .expect("valence orbital must belong to active virtual space");
    let ov = &cs.orbs[v_idx];
    let ev = ov.energy_au;
    let two_jv_p1 = 2.0 * ov.j + 1.0;

    let warm = initial_guess.filter(|g| {
        g.v_pos == v_pos && g.s1.len() == nv && g.s2.data.len() == (cs.k_max + 1) * nc * nv * nv
    });
    let (mut s1, mut s2) = if let Some(base) = warm {
        (base.s1.clone(), base.s2.clone())
    } else {
        let mut s2 = DoublesTensor::zeros(cs.k_max, 1, nc, nv);
        for ia in 0..nc {
            let a = cs.core_indices[ia];
            let ea = cs.orbs[a].energy_au;
            for im in 0..nv {
                let m = cs.virt_indices[im];
                let em = cs.orbs[m].energy_au;
                for in_ in 0..nv {
                    let n = cs.virt_indices[in_];
                    let en = cs.orbs[n].energy_au;
                    let denom = ev + ea - em - en;
                    for k in 0..=cs.k_max {
                        let x = cs.x_k(k, m, n, v_idx, a);
                        if x != 0.0 {
                            s2.set(k, 0, ia, im, in_, x / denom);
                        }
                    }
                }
            }
        }
        (vec![0.0; nv], s2)
    };

    let x_tilde_ph = &core.x_tilde_ph;
    let v_rows_by_k = build_v_rows_by_k(cs, ov.l, ov.j);
    let t_ph_mats = build_t_ph_mats(cs, core);

    let vm_list_opt = cs.virt_pos_by_kap.get(&ov.kappa);
    let vm_slice: &[(usize, usize)] = vm_list_opt.map_or(&[], Vec::as_slice);
    let core_kap_v: Vec<(usize, usize)> = (0..nc)
        .filter_map(|ib| {
            let b = cs.core_indices[ib];
            (cs.orbs[b].kappa == ov.kappa).then_some((ib, b))
        })
        .collect();

    // Optional perturbative valence triples (`pT`) precomputation (identical to `solve_sdpt_valence`,
    // evaluated with converged nonlinear core `t1, t2` and valence `s2_tilde`).
    let hh_bare_by_a: Vec<Vec<f64>> = (0..nc)
        .into_par_iter()
        .map(|ia| compute_hh_ladder_for_hole_pair(cs, v_idx, cs.core_indices[ia], &core.t2))
        .collect();
    let ph1_bare_v = build_ph1_static_v(cs, core, v_idx, &v_rows_by_k, &t_ph_mats);

    let pt_cache = if include_pt_in_s1 {
        ValencePtCache::build(
            cs,
            core,
            vm_slice,
            &v_rows_by_k,
            &t_ph_mats,
            Some((v_pos, &hh_bare_by_a)),
        )
    } else {
        ValencePtCache::empty()
    };

    // Precompute exact fixed parity+triangle sparsity mask per core hole `ia` for compact valence DIIS
    let (val_active_masks, total_active_s2) =
        build_val_active_masks(cs, x_tilde_ph, ov.l, &v_rows_by_k);

    let mut s2_tilde = build_val_s2_tilde(cs, v_idx, &s2);
    let mut delta_e = warm.map_or(0.0, |base| base.delta_e_au);
    let mut delta_e_sd_out = 0.0_f64;
    let mut final_res = 1.0_f64;
    let mut iters_done = 0usize;
    let mut diis = DiisMixer::new(6);

    for iter in 0..cfg.max_iters {
        iters_done = iter + 1;

        // 1. Valence energy & singles RHS(m) + 3-body G_bv = 1/2 sum_{c,r,s} <bc||rs> s2_tilde_{rs}^{vc}
        let mut rhs_s1 = vec![0.0; nv];
        let mut g_bv = vec![0.0; nc];
        if let Some(vm_list) = vm_list_opt {
            // 1a. `sum_r F_mr_bar * r_r` (with `r_v = 1.0`, `r_r = s1[r]`) + `sum_{a,r} sqrt([ja]/[jv]) s2_tilde(0; va, mr) F_ar`
            for &(pm, _) in vm_list {
                let mut acc = 0.0;
                for &(pr, _) in vm_list {
                    let rr = if pr == v_pos { 1.0 } else { s1[pr] };
                    if rr != 0.0 {
                        acc += hbar.f_mr_bar[pm * nv + pr] * rr;
                    }
                }
                for ia in 0..nc {
                    let a = cs.core_indices[ia];
                    let oa = &cs.orbs[a];
                    let Some(vr_list) = cs.virt_pos_by_kap.get(&oa.kappa) else {
                        continue;
                    };
                    let fac = ((2.0 * oa.j + 1.0) / two_jv_p1).sqrt();
                    for &(ir, _) in vr_list {
                        let far = hbar.f_ar[ia * nv + ir];
                        if far != 0.0 {
                            acc += fac * s2_tilde.get(0, 0, ia, pm, ir) * far;
                        }
                    }
                }
                rhs_s1[pm] = acc;
            }

            // 1b. Factorized `1/2 sum_{a,r,s} <m_tilde a || r s> s2_tilde_{rs}^{va}` AND `G_bv` in one pass!
            let add_by_k: Vec<(Vec<f64>, Vec<f64>)> = (0..cs.b_tensors.len())
                .into_par_iter()
                .map(|ch| {
                    let k = ch / 2;
                    let rk = cs.rank_ch(ch);
                    let mut loc_rhs = vec![0.0; vm_list.len()];
                    let mut loc_g = vec![0.0; core_kap_v.len()];
                    if rk == 0 {
                        return (loc_rhs, loc_g);
                    }
                    let inv_dk = 1.0 / (two_jv_p1 * ((2 * k + 1) as f64));
                    let mut w_vec = vec![0.0; rk];
                    for ib in 0..nc {
                        let b = cs.core_indices[ib];
                        let jb = cs.orbs[b].j;
                        let s_active: Vec<(usize, f64, &[f64])> = (0..nv)
                            .filter_map(|is_| {
                                let s = cs.virt_indices[is_];
                                let bs = t1_coul.b_factor_ch(ch, b, s)?;
                                Some((is_, phase_f(cs.orbs[s].j - 0.5), bs))
                            })
                            .collect();
                        if s_active.is_empty() {
                            continue;
                        }
                        for ir in 0..nv {
                            let r = cs.virt_indices[ir];
                            if t1_coul.b_factor_ch(ch, vm_list[0].1, r).is_none() {
                                continue;
                            }
                            let jr = cs.orbs[r].j;
                            w_vec.fill(0.0);
                            let mut any_nz = false;
                            for &(is_, ph_s, bs) in &s_active {
                                let st = s2_tilde.get(k, 0, ib, ir, is_);
                                if st != 0.0 {
                                    any_nz = true;
                                    let coef = ph_s * st;
                                    for alpha in 0..rk {
                                        w_vec[alpha] += coef * bs[alpha];
                                    }
                                }
                            }
                            if !any_nz {
                                continue;
                            }
                            let pref = phase_f(ov.j + jb + jr + 0.5 + k as f64) * inv_dk;
                            for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                                let bmr = t1_coul.b_factor_ch(ch, m, r).unwrap();
                                let dot = signed_dot(cs.rank_pos(ch), bmr, &w_vec);
                                loc_rhs[loc_m] += pref * dot;
                            }
                            for (loc_b, &(_, c_orb)) in core_kap_v.iter().enumerate() {
                                let bcr = cs.b_factor_ch(ch, c_orb, r).unwrap();
                                let dot = signed_dot(cs.rank_pos(ch), bcr, &w_vec);
                                loc_g[loc_b] += pref * dot;
                            }
                        }
                    }
                    (loc_rhs, loc_g)
                })
                .collect();
            for (v_k, g_k) in add_by_k {
                for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                    rhs_s1[pm] += v_k[loc_m];
                }
                for (loc_b, &(ib, _)) in core_kap_v.iter().enumerate() {
                    g_bv[ib] += g_k[loc_b];
                }
            }
            if let Some(s1_t1) = &t1_coul.signed_k1 {
                let s1_bare = cs.signed_k1.as_ref().unwrap_or(s1_t1);
                let inv_d1 = 1.0 / (two_jv_p1 * 3.0);
                let n_orb = cs.n_orb();
                for ((coup, u_t1), (_, u_bare)) in s1_t1.terms().zip(s1_bare.terms()) {
                    if coup == 0.0 {
                        continue;
                    }
                    for ib in 0..nc {
                        let b = cs.core_indices[ib];
                        let jb = cs.orbs[b].j;
                        for ir in 0..nv {
                            let r = cs.virt_indices[ir];
                            let jr = cs.orbs[r].j;
                            let mut w_s = 0.0;
                            for is_ in 0..nv {
                                let s = cs.virt_indices[is_];
                                let ubs = u_t1[b * n_orb + s];
                                if ubs != 0.0 {
                                    let st = s2_tilde.get(1, 0, ib, ir, is_);
                                    if st != 0.0 {
                                        w_s += phase_f(cs.orbs[s].j - 0.5) * st * ubs;
                                    }
                                }
                            }
                            if w_s == 0.0 {
                                continue;
                            }
                            let pref = phase_f(ov.j + jb + jr + 1.5) * inv_d1 * (-coup) * w_s;
                            for &(pm, m) in vm_list {
                                let umr = u_t1[m * n_orb + r];
                                if umr != 0.0 {
                                    rhs_s1[pm] += pref * umr;
                                }
                            }
                            for &(ib_c, c_orb) in &core_kap_v {
                                let ucr = u_bare[c_orb * n_orb + r];
                                if ucr != 0.0 {
                                    g_bv[ib_c] += pref * ucr;
                                }
                            }
                        }
                    }
                }
            }
        }

        delta_e_sd_out = rhs_s1[v_pos];
        let mut rhs_s1_eff = rhs_s1;
        if include_pt_in_s1 {
            if let Some(vm_list) = vm_list_opt {
                let rhs_pt = pt_cache.eval_rhs_pt_all_m(
                    cs,
                    core,
                    vm_slice,
                    two_jv_p1,
                    &v_rows_by_k,
                    &s2_tilde,
                );
                for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                    rhs_s1_eff[pm] += rhs_pt[loc_m];
                }
            }
        }
        let delta_e_new = rhs_s1_eff[v_pos];
        let de_diff = (delta_e_new - delta_e).abs();
        delta_e = if iter == 0 {
            delta_e_new
        } else {
            (1.0 - cfg.mixing) * delta_e + cfg.mixing * delta_e_new
        };

        let mut s1_new = vec![0.0; nv];
        for im in 0..nv {
            if im == v_pos || cs.orbs[cs.virt_indices[im]].kappa != ov.kappa {
                continue;
            }
            let denom = ev - cs.orbs[cs.virt_indices[im]].energy_au + delta_e;
            s1_new[im] = rhs_s1_eff[im] / denom;
        }

        // 2. Build effective valence ket vector `r_eff = v + sum_{r != v} s1[r] * r` factors `b_r_eff[k][p]`
        let n_orb = cs.orbs.len();
        let active_r: Vec<(usize, f64)> = if let Some(vm_list) = vm_list_opt {
            vm_list
                .iter()
                .filter_map(|&(pr, r_orb)| {
                    let rr = if pr == v_pos { 1.0 } else { s1[pr] };
                    (rr.abs() > 1.0e-18).then_some((r_orb, rr))
                })
                .collect()
        } else {
            vec![(v_idx, 1.0)]
        };
        let b_r_eff: Vec<Vec<Option<Vec<f64>>>> = (0..cs.b_tensors.len())
            .into_par_iter()
            .map(|ch| {
                let rk = cs.rank_ch(ch);
                let mut vec_p: Vec<Option<Vec<f64>>> = vec![None; n_orb];
                if rk == 0 {
                    return vec_p;
                }
                for (p, slot) in vec_p.iter_mut().enumerate().take(n_orb) {
                    if t1_coul.b_factor_ch(ch, p, v_idx).is_none() {
                        continue;
                    }
                    let mut acc = vec![0.0; rk];
                    for &(r_orb, rr) in &active_r {
                        let bf = t1_coul.b_factor_ch(ch, p, r_orb).unwrap();
                        for alpha in 0..rk {
                            acc[alpha] += rr * bf[alpha];
                        }
                    }
                    *slot = Some(acc);
                }
                vec_p
            })
            .collect();

        type SignedTerm<'a> = (f64, Vec<f64>, &'a [f64]);
        let u_r_eff: Option<Vec<SignedTerm<'_>>> = t1_coul.signed_k1.as_ref().map(|s1| {
            s1.terms()
                .map(|(coup, u_s)| {
                    let ur = (0..n_orb)
                        .map(|p| {
                            active_r.iter().map(|&(r_orb, rr)| rr * u_s[p * n_orb + r_orb]).sum()
                        })
                        .collect();
                    (coup, ur, u_s)
                })
                .collect()
        });

        // Helper closure: X_k^{T1}(p, q; r_eff, s_ket)
        let x_k_reff = |k: usize, p: usize, q: usize, s_ket: usize| -> f64 {
            let ch = cs.pair_channel(k, p, v_idx);
            let mut val = match (
                b_r_eff.get(ch).and_then(|v| v[p].as_deref()),
                t1_coul.b_factor_ch(ch, q, s_ket),
            ) {
                (Some(u), Some(v)) => phase_int(k as i32) * signed_dot(cs.rank_pos(ch), u, v),
                _ => 0.0,
            };
            if k == 1 {
                if let Some(terms) = &u_r_eff {
                    for (coup, ur, u_s) in terms {
                        val += coup * ur[p] * u_s[q * n_orb + s_ket];
                    }
                }
            }
            val
        };
        let x_tilde_k_reff = |k: usize, p: usize, q: usize, s_ket: usize| -> f64 {
            let mut val = x_k_reff(k, p, q, s_ket);
            let op = &cs.orbs[p];
            let oq = &cs.orbs[q];
            let os = &cs.orbs[s_ket];
            let k_lim = k_coul_max.max(usize::from(t1_coul.signed_k1.is_some()));
            let two_k_p1 = (2 * k + 1) as f64;
            for kp in cs.two_leg_multipoles(p, q, s_ket, v_idx, k_lim) {
                let w6 = wigner6j(op.j, ov.j, k as f64, oq.j, os.j, kp as f64);
                if w6 == 0.0 {
                    continue;
                }
                // Exchange term: `X_{kp}^{T1}(p, q; s_ket, r_eff) = (-1)^{kp} b_t1(p, s_ket) . b_r_eff(q)`
                let ch = cs.pair_channel(kp, p, s_ket);
                let mut x_ex = match (
                    t1_coul.b_factor_ch(ch, p, s_ket),
                    b_r_eff.get(ch).and_then(|v| v[q].as_deref()),
                ) {
                    (Some(u), Some(v)) => phase_int(kp as i32) * signed_dot(cs.rank_pos(ch), u, v),
                    _ => 0.0,
                };
                if kp == 1 {
                    if let Some(terms) = &u_r_eff {
                        for (coup, ur, u_s) in terms {
                            x_ex += coup * u_s[p * n_orb + s_ket] * ur[q];
                        }
                    }
                }
                val += two_k_p1 * w6 * x_ex;
            }
            val
        };

        // 3. PH1 (`W_bar_{mn, r_eff, a}` PH part) AND PH2 (full `hbar.w_ph_bar`!) via compact GEMMs
        type PhByK = Vec<[Mat<f64>; 2]>;
        let (ph1_by_k, ph2_by_k): (PhByK, PhByK) = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
                let build_par = |par: usize| -> (Mat<f64>, Mat<f64>) {
                    let blk = &hbar.w_ph_bar[k][par];
                    let (v_rows, _) = &v_rows_by_k[k][par];
                    let nv_act = v_rows.len();
                    let nc_act = blk.rows.len();
                    if nv_act == 0 || nc_act == 0 {
                        return (
                            Mat::<f64>::zeros(nv_act, nc_act),
                            Mat::<f64>::zeros(nc_act, nv_act),
                        );
                    }
                    let mut x_v = Mat::<f64>::zeros(nv_act, nc_act);
                    for (r_idx, &im) in v_rows.iter().enumerate() {
                        let m = cs.virt_indices[im];
                        for (c_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                            let b = cs.core_indices[ib];
                            let r = cs.virt_indices[ir];
                            let xt = x_tilde_k_reff(k, m, b, r);
                            if xt != 0.0 {
                                let fac = phase_f(cs.orbs[b].j + cs.orbs[r].j + (k as f64) + 1.0)
                                    * inv_2k1;
                                x_v[(r_idx, c_idx)] = fac * xt;
                            }
                        }
                    }
                    let mut s_mat = Mat::<f64>::zeros(nc_act, nv_act);
                    for (r_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                        for (c_idx, &im) in v_rows.iter().enumerate() {
                            let val = s2_tilde.get(k, 0, ib, im, ir);
                            if val != 0.0 {
                                s_mat[(r_idx, c_idx)] = val;
                            }
                        }
                    }
                    (
                        crate::linalg::matmul(&x_v, &t_ph_mats[k][par]),
                        crate::linalg::matmul(&blk.mat, &s_mat),
                    )
                };
                let (p1_0, p2_0) = build_par(0);
                let (p1_1, p2_1) = build_par(1);
                ([p1_0, p1_1], [p2_0, p2_1])
            })
            .unzip();

        // Precompute scalar `c_b = F_{b, r_eff} + G_{bv}` for core orbitals `b` with `kappa_b == kappa_v`
        let c_b_vec: Vec<(usize, f64)> = core_kap_v
            .iter()
            .map(|&(ib, _)| {
                let mut f_br = 0.0;
                if let Some(vm_list) = vm_list_opt {
                    for &(pr, _) in vm_list {
                        let rr = if pr == v_pos { 1.0 } else { s1[pr] };
                        if rr != 0.0 {
                            f_br += hbar.f_ar[ib * nv + pr] * rr;
                        }
                    }
                }
                (ib, f_br + g_bv[ib])
            })
            .collect();

        // 4. Update valence doubles `s2_new[k, 0, ia, im, in_]` in parallel over `ia in 0..nc`
        let val_updates: Vec<(usize, Vec<f64>)> = (0..nc)
            .into_par_iter()
            .map(|ia| {
                let a = cs.core_indices[ia];
                let oa = &cs.orbs[a];
                let par_va = (ov.l + oa.l) % 2;

                // T1-dressed PP ladder on `s2` + 3-body `Z_bc_J(b, c; v, a)`
                let (pp_k, z_bc_by_j) =
                    compute_pp_ladder_and_z_cd(cs, t1_coul, v_idx, a, |k, ir, is_| {
                        s2.get(k, 0, ia, ir, is_)
                    });
                // Combined HH (`X_k^{T1}(b, c; r_eff, a)`) + 3-body `E2` (`z_bc_by_j`) on `core.t2`!
                let hh_k = compute_hh_ladder_general(
                    cs,
                    ov.j,
                    ov.l,
                    oa.j,
                    oa.l,
                    &core.t2,
                    |k, b, c| x_k_reff(k, b, c, a),
                    Some(&z_bc_by_j),
                );

                let mut blk = vec![0.0; (cs.k_max + 1) * nv * nv];
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let om = &cs.orbs[m];
                    let par_vm = (ov.l + om.l) % 2;
                    let vr_m = cs.virt_pos_by_kap.get(&om.kappa);
                    for in_ in 0..nv {
                        let n = cs.virt_indices[in_];
                        let on = &cs.orbs[n];
                        if (om.l + on.l) % 2 != par_va {
                            continue;
                        }
                        let vr_n = cs.virt_pos_by_kap.get(&on.kappa);
                        let denom = ev + oa.energy_au - om.energy_au - on.energy_au + delta_e;
                        let col_an = ia * nv + in_;
                        for k in 0..=cs.k_max {
                            let r_v = v_rows_by_k[k][par_vm].1[im];
                            let c_a = x_tilde_ph[k][par_vm].row_of[col_an];
                            if r_v == usize::MAX || c_a == usize::MAX {
                                continue;
                            }
                            let idx = (k * nv + im) * nv + in_;
                            let mut rhs = x_k_reff(k, m, n, a)
                                + pp_k[idx]
                                + hh_k[idx]
                                + ph1_by_k[k][par_vm][(r_v, c_a)]
                                + ph2_by_k[k][par_vm][(c_a, r_v)];

                            // External-leg 1-body F_bar insertions on `s2`
                            if let Some(list_m) = vr_m {
                                for &(ir, _) in list_m {
                                    let fmr = hbar.f_mr_bar[im * nv + ir];
                                    if fmr != 0.0 {
                                        rhs += fmr * s2.get(k, 0, ia, ir, in_);
                                    }
                                }
                            }
                            if let Some(list_n) = vr_n {
                                for &(ir, _) in list_n {
                                    let fnr = hbar.f_mr_bar[in_ * nv + ir];
                                    if fnr != 0.0 {
                                        rhs += fnr * s2.get(k, 0, ia, im, ir);
                                    }
                                }
                            }
                            for ib in 0..nc {
                                let fba = hbar.f_ca_bar[ib * nc + ia];
                                if fba != 0.0 {
                                    rhs -= fba * s2.get(k, 0, ib, im, in_);
                                }
                            }
                            // Combined `-sum_b (F_{b, r_eff} + G_{bv}) * core.t2(k, ib, ia, im, in_)`
                            for &(ib, cb) in &c_b_vec {
                                if cb != 0.0 {
                                    rhs -= cb * core.t2.get(k, ib, ia, im, in_);
                                }
                            }
                            blk[idx] = rhs / denom;
                        }
                    }
                }
                (ia, blk)
            })
            .collect();

        let ns1 = s1.len();
        let mut max_diff = if de_diff.is_finite() { de_diff } else { f64::NAN };
        for im in 0..nv {
            max_diff = nan_propagating_max(max_diff, (s1_new[im] - s1[im]).abs());
        }
        let mut x_old = Vec::with_capacity(ns1 + total_active_s2);
        let mut x_new = Vec::with_capacity(ns1 + total_active_s2);
        x_old.extend_from_slice(&s1);
        x_new.extend_from_slice(&s1_new);
        for (ia, blk) in &val_updates {
            for &(blk_idx, s2_idx) in &val_active_masks[*ia] {
                let old_val = s2.data[s2_idx];
                let new_val = blk[blk_idx];
                max_diff = nan_propagating_max(max_diff, (new_val - old_val).abs());
                x_old.push(old_val);
                x_new.push(new_val);
            }
        }
        if !max_diff.is_finite() {
            final_res = max_diff;
            break;
        }
        let x_next = diis.extrapolate(&x_old, &x_new, cfg.mixing);
        s1.copy_from_slice(&x_next[..ns1]);
        let mut off = ns1;
        for (ia, _) in &val_updates {
            for &(_, s2_idx) in &val_active_masks[*ia] {
                s2.data[s2_idx] = x_next[off];
                off += 1;
            }
        }

        s2_tilde = build_val_s2_tilde(cs, v_idx, &s2);
        final_res = max_diff;
        if residual_converged(max_diff, cfg.tol) {
            break;
        }
    }

    let delta_e_pt = compute_val_delta_e_pt(
        cs,
        core,
        v_idx,
        v_pos,
        two_jv_p1,
        &v_rows_by_k,
        &hh_bare_by_a,
        &ph1_bare_v,
        &s2_tilde,
    );
    let norm_n_v = compute_val_norm_n_v(cs, core, v_pos, two_jv_p1, &s1, &s2, &s2_tilde);

    LccsdValence {
        v_idx,
        v_pos,
        delta_e_au: if include_pt_in_s1 { delta_e_sd_out } else { delta_e },
        delta_e_pt_au: delta_e_pt,
        s1,
        s2,
        s2_tilde,
        norm_n_v,
        iterations: iters_done,
        final_residual: final_res,
    }
}

/// Evaluate the exact 3rd-order / all-order spectator core-correlation potential
/// `B33_spec(v) = <T_2 v | W_v | T_2 v>_{conn, Pauli-exact}` (both the unblocked 1-body
/// core-correlation density shift `V_core^{(T_2)}(v, v)` and the exact Pauli-exclusion
/// subtraction for `m = v` / `n = v` inside `T_2`).
///
/// Together with `solve_ccsd_valence` and `delta_e_pt` (`B32`), this restores 100% of exact
/// 3rd-order MBPT (`B22 + B33 + B23 + B32`) on top of full nonlinear `EA-CCSD`.
pub fn eval_b33_core_relaxation(cs: &CoulombSpace, core: &LccsdCore, v_idx: usize) -> (f64, f64) {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let v_pos = cs
        .virt_indices
        .iter()
        .position(|&id| id == v_idx)
        .expect("valence orbital must belong to active virtual space");
    let ov = &cs.orbs[v_idx];
    let jv = ov.j;
    let two_jv_p1 = 2.0 * jv + 1.0;
    let k_coul_max = cs.max_coulomb_multipole();

    // Helper: <v p || v q> summed over mu_p = mu_q for kappa_p == kappa_q (normalized per mu_v)
    let v_mat_el = |p: usize, q: usize| -> f64 {
        let op = &cs.orbs[p];
        let two_jp_p1 = 2.0 * op.j + 1.0;
        let mut c = (two_jp_p1 / two_jv_p1).sqrt() * cs.x_k(0, v_idx, p, v_idx, q);
        for k in cs.two_leg_multipoles(v_idx, p, q, v_idx, k_coul_max) {
            let x_ex = cs.x_k(k, v_idx, p, q, v_idx);
            if x_ex != 0.0 {
                c -= phase_f(jv + op.j + (k as f64) + 1.0) * x_ex / two_jv_p1;
            }
        }
        c
    };

    // Part 1: Unblocked 1-body core correlation density contraction (gamma_vv + gamma_cc)
    let mut b33_unb = 0.0_f64;
    // 1a. Virtual-virtual density: gamma_vv[m, r] = (1/[jm]) sum_{a,b,n,k} t2(k,ab,mn) t2_tilde(k,ab,rn) / [k]
    for (&kap, vm_list) in &cs.virt_pos_by_kap {
        let two_jm_p1 = 2.0 * j_from_kappa(kap) + 1.0;
        for &(pm, m) in vm_list {
            for &(pr, r) in vm_list {
                let mut gam = 0.0;
                for ia in 0..nc {
                    for ib in 0..nc {
                        for in_ in 0..nv {
                            for k in 0..=cs.k_max {
                                let t = core.t2.get(k, ia, ib, pm, in_);
                                if t != 0.0 {
                                    let tt = core.t2_tilde.get(k, ia, ib, pr, in_);
                                    if tt != 0.0 {
                                        gam += t * tt / ((2 * k + 1) as f64);
                                    }
                                }
                            }
                        }
                    }
                }
                if gam != 0.0 {
                    b33_unb += (gam / two_jm_p1) * v_mat_el(m, r);
                }
            }
        }
    }
    // 1b. Core-core density: gamma_cc[c, a] = -(1/[ja]) sum_{b,m,n,k} t2(k,cb,mn) t2_tilde(k,ab,mn) / [k]
    for ic in 0..nc {
        let c = cs.core_indices[ic];
        let oc = &cs.orbs[c];
        let two_jc_p1 = 2.0 * oc.j + 1.0;
        for ia in 0..nc {
            let a = cs.core_indices[ia];
            if cs.orbs[a].kappa != oc.kappa {
                continue;
            }
            let mut gam = 0.0;
            for ib in 0..nc {
                for im in 0..nv {
                    for in_ in 0..nv {
                        for k in 0..=cs.k_max {
                            let t = core.t2.get(k, ic, ib, im, in_);
                            if t != 0.0 {
                                let tt = core.t2_tilde.get(k, ia, ib, im, in_);
                                if tt != 0.0 {
                                    gam -= t * tt / ((2 * k + 1) as f64);
                                }
                            }
                        }
                    }
                }
            }
            if gam != 0.0 {
                b33_unb += (gam / two_jc_p1) * v_mat_el(c, a);
            }
        }
    }

    // Part 2: Exact Pauli-exclusion subtraction (`n = (v, mv)` in gamma_vv; `m = (v, mv)` or `n = (v, mv)` in gamma_cc)
    // evaluated directly at fixed `mv = +1/2` (exact by rotational invariance, `< 1 ms`, zero 6j phase ambiguity!).
    //   Term 2a: -1/2 sum_{a,ma,b,mb} sum_{m,r} t2_tilde_{v,+1/2; m,mm}^{a,ma; b,mb} <v,+1/2; m,mm || v,+1/2; r,mm> t2_tilde_{v,+1/2; r,mm}^{a,ma; b,mb}
    //   Term 2b: +1   sum_{b,mb,n,mn} sum_{c,a} t2_tilde_{v,+1/2; n,mn}^{c,ma; b,mb} <v,+1/2; c,ma || v,+1/2; a,ma> t2_tilde_{v,+1/2; n,mn}^{a,ma; b,mb}
    let l_v_max = ((2.0 * jv).round() as usize).min(cs.k_max);
    let mut wv_l = vec![0.0; l_v_max + 1];
    for (l_rank, slot) in wv_l.iter_mut().enumerate() {
        *slot = phase_f(jv - 0.5 + l_rank as f64)
            * crate::angular::wigner3j(jv, l_rank as f64, jv, -0.5, 0.0, 0.5);
    }

    // Exact spin-orbital `<v,+1/2; p, m2/2 || v,+1/2; q, m2/2>`
    let v_so_el = |p: usize, q: usize, m2: i32| -> f64 {
        let op = &cs.orbs[p];
        let oq = &cs.orbs[q];
        if !(op.l + oq.l).is_multiple_of(2) {
            return 0.0;
        }
        let mp = 0.5 * (m2 as f64);
        if mp.abs() > op.j + 1.0e-9 || mp.abs() > oq.j + 1.0e-9 {
            return 0.0;
        }
        let mut s = 0.0;
        for (l_rank, &wv) in wv_l.iter().enumerate() {
            if wv == 0.0 {
                continue;
            }
            let lf = l_rank as f64;
            if lf < (op.j - oq.j).abs() - 1.0e-9 || lf > op.j + oq.j + 1.0e-9 {
                continue;
            }
            let xl = cs.x_tilde_k(l_rank, v_idx, p, v_idx, q);
            if xl == 0.0 {
                continue;
            }
            let wpq = crate::angular::wigner3j(op.j, lf, oq.j, -mp, 0.0, mp);
            if wpq != 0.0 {
                s += wv * phase_f(op.j - mp) * wpq * xl;
            }
        }
        s
    };

    // Exact spin-orbital `t2_tilde(v,+1/2; n, m2_n/2; a, m2_a/2; b, m2_b/2)` (requires 1 + m2_n == m2_a + m2_b)
    let t2_v_so = |ia: usize, m2_a: i32, ib: usize, m2_b: i32, in_: usize, m2_n: i32| -> f64 {
        let oa = &cs.orbs[cs.core_indices[ia]];
        let ob = &cs.orbs[cs.core_indices[ib]];
        let on = &cs.orbs[cs.virt_indices[in_]];
        let ma = 0.5 * (m2_a as f64);
        let mb = 0.5 * (m2_b as f64);
        let mn = 0.5 * (m2_n as f64);
        if ma.abs() > oa.j + 1.0e-9 || mb.abs() > ob.j + 1.0e-9 || mn.abs() > on.j + 1.0e-9 {
            return 0.0;
        }
        let q = (m2_n - m2_b) / 2;
        let q_abs = q.unsigned_abs() as usize;
        let qf = q as f64;
        let k_lo =
            q_abs.max((jv - oa.j).abs().round() as usize).max((on.j - ob.j).abs().round() as usize);
        let k_hi = ((jv + oa.j).min(on.j + ob.j).round() as usize).min(cs.k_max);
        let mut s = 0.0;
        for k in k_lo..=k_hi {
            let tt = core.t2_tilde.get(k, ia, ib, v_pos, in_);
            if tt == 0.0 {
                continue;
            }
            let kf = k as f64;
            let w1 = crate::angular::wigner3j(jv, kf, oa.j, -0.5, -qf, ma);
            if w1 == 0.0 {
                continue;
            }
            let w2 = crate::angular::wigner3j(on.j, kf, ob.j, -mn, qf, mb);
            if w2 == 0.0 {
                continue;
            }
            s += phase_f(jv - 0.5 + on.j - mn + kf - qf) * w1 * w2 * tt;
        }
        s
    };

    // Precompute `V_virt[m2_m]` and `V_core[m2_a]` matrices across all possible m2 values
    let max_j2_v =
        cs.virt_indices.iter().map(|&id| (2.0 * cs.orbs[id].j).round() as i32).max().unwrap_or(1);
    let max_j2_c =
        cs.core_indices.iter().map(|&id| (2.0 * cs.orbs[id].j).round() as i32).max().unwrap_or(1);

    let mut v_virt_by_m2: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
    let mut m2 = -max_j2_v;
    while m2 <= max_j2_v {
        let mut mat = vec![0.0; nv * nv];
        for im in 0..nv {
            let m = cs.virt_indices[im];
            for ir in 0..nv {
                let r = cs.virt_indices[ir];
                mat[im * nv + ir] = v_so_el(m, r, m2);
            }
        }
        v_virt_by_m2.insert(m2, mat);
        m2 += 2;
    }

    let mut v_core_by_m2: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
    let mut m2c = -max_j2_c;
    while m2c <= max_j2_c {
        let mut mat = vec![0.0; nc * nc];
        for ic in 0..nc {
            let c = cs.core_indices[ic];
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                mat[ic * nc + ia] = v_so_el(c, a, m2c);
            }
        }
        v_core_by_m2.insert(m2c, mat);
        m2c += 2;
    }

    // Core spin-orbital list `(ia, m2_a)`
    let mut core_so: Vec<(usize, i32)> = Vec::new();
    for ia in 0..nc {
        let j2 = (2.0 * cs.orbs[cs.core_indices[ia]].j).round() as i32;
        let mut m2a = -j2;
        while m2a <= j2 {
            core_so.push((ia, m2a));
            m2a += 2;
        }
    }

    // 2a: -1/2 sum_{(a,ma), (b,mb)} t_vm^T * V_virt[ma+mb-1] * t_vm
    let mut pauli_2a = 0.0_f64;
    let mut t_vm = vec![0.0; nv];
    for &(ia, m2_a) in &core_so {
        for &(ib, m2_b) in &core_so {
            let m2_m = m2_a + m2_b - 1;
            let Some(v_mat) = v_virt_by_m2.get(&m2_m) else {
                continue;
            };
            let mut any_nz = false;
            for (im, slot) in t_vm.iter_mut().enumerate().take(nv) {
                let val = t2_v_so(ia, m2_a, ib, m2_b, im, m2_m);
                *slot = val;
                if val != 0.0 {
                    any_nz = true;
                }
            }
            if !any_nz {
                continue;
            }
            let mut qform = 0.0;
            for im in 0..nv {
                let tm = t_vm[im];
                if tm == 0.0 {
                    continue;
                }
                let row = im * nv;
                let mut s = 0.0;
                for ir in 0..nv {
                    let tr = t_vm[ir];
                    if tr != 0.0 {
                        s += v_mat[row + ir] * tr;
                    }
                }
                qform += tm * s;
            }
            pauli_2a -= 0.5 * qform;
        }
    }

    // 2b: +sum_{(b,mb), (n,mn)} t_va^T * V_core[1+mn-mb] * t_va
    let mut pauli_2b = 0.0_f64;
    let mut t_va = vec![0.0; nc];
    for &(ib, m2_b) in &core_so {
        for in_ in 0..nv {
            let j2n = (2.0 * cs.orbs[cs.virt_indices[in_]].j).round() as i32;
            let mut m2_n = -j2n;
            while m2_n <= j2n {
                let m2_a = 1 + m2_n - m2_b;
                if let Some(v_mat) = v_core_by_m2.get(&m2_a) {
                    let mut any_nz = false;
                    for (ia, slot) in t_va.iter_mut().enumerate().take(nc) {
                        let val = t2_v_so(ia, m2_a, ib, m2_b, in_, m2_n);
                        *slot = val;
                        if val != 0.0 {
                            any_nz = true;
                        }
                    }
                    if any_nz {
                        let mut qform = 0.0;
                        for ic in 0..nc {
                            let tc = t_va[ic];
                            if tc == 0.0 {
                                continue;
                            }
                            let row = ic * nc;
                            let mut s = 0.0;
                            for ia in 0..nc {
                                let ta = t_va[ia];
                                if ta != 0.0 {
                                    s += v_mat[row + ia] * ta;
                                }
                            }
                            qform += tc * s;
                        }
                        pauli_2b += qform;
                    }
                }
                m2_n += 2;
            }
        }
    }

    let pauli_sub = pauli_2a + pauli_2b;

    (b33_unb, b33_unb + pauli_sub)
}

pub(super) type VppBlockMap = BTreeMap<(usize, usize, usize, usize), Mat<f64>>;
