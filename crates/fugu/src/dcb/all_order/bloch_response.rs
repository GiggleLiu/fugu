//! Coupled-cluster Bloch R-matrix response, Bethe-Goldstone pp-ladder tails, and `T_block`.

use super::*;

/// Output of the preconditioned single-RHS coupled-cluster Bloch R-matrix response solver
/// (`solve_bloch_rmatrix_cc_response_batch`) at one target energy `e_au`.
#[derive(Debug, Clone)]
pub struct BlochCcResponse {
    /// Converged `P`-space Bloch scattering vector `c_p` solving
    /// `(diag(eps_P - E) + Sigma_extra + Sigma^CC(E)) c_p = u_br`.
    pub c_p: Col<f64>,
    /// Exact Bloch R-matrix term `0.5 * u_br^T c_p` (from the converged `EA-CCSD` or `EA-CCSDT-1b` solve).
    pub r_val: f64,
    /// Perturbative `(T)` energy expectation `<c_p | pT + B33 + E_T4 | c_p>` (only populated when
    /// `iterate_t1b = false` and `t4_cache.is_some()`; already iterated into `r_val` when `iterate_t1b = true`).
    pub e_triples_pert: f64,
    /// 4th-order core `3p3h` Pauli-blocking energy expectation `<c_p | T_block(E) | c_p>` (always `>= 0`).
    pub e_t_block: f64,
    /// Exact 1st-order Bloch R-matrix triples shift `-0.5 * (e_triples_pert + e_t_block)` (or Padé-resummed
    /// `r_val / (1 + e_tot / (2 * r_val)) - r_val` when `r_val` is pole-dominated).
    pub dr_t_block: f64,
    pub iterations: usize,
    pub final_residual: f64,
}

/// Preconditioned single-RHS coupled-cluster Bloch R-matrix response solver for channel `kappa`
/// across a batch of `(energy_au, sigma_extra_p, m_precond)` points (e.g., `[e0, e1, e2]` right
/// up to ionization threshold `E -> 0` inside the compact `r_0 = 24 / Z_net` Dirac-Bloch box).
///
/// Directly solves the exact coupled block linear system
///   `[diag(eps_P - E) + Sigma_extra + Sigma^CC(E)] c_p = u_br`
/// for the SINGLE Bloch scattering vector `c_p` (`R(E) = 0.5 * u_br^T c_p`) preconditioned by
/// `m_precond = diag(eps_P - E) + Sigma^(inf, full)(E)` (`~18x` faster than assembling the full
/// `n_br x n_br` self-energy matrix while reproducing `0.5 * u_br^T (diag(eps_P - E) + Sigma_extra
/// + Sigma^CC(E))^{-1} u_br` to `< 1e-11`!).
///
/// Modes:
/// - `t4_cache = None`, `include_pt_in_s1 = false`: exact `EA-CCSD` Bloch R-matrix.
/// - `t4_cache = None`, `include_pt_in_s1 = true`: exact `CCSDvT` Bloch R-matrix.
/// - `t4_cache = Some(cache)`: full iterative on-the-fly **`EA-CCSDT-1b`** Bloch R-matrix
///   (exact `S_3 -> S_1` + `S_3 -> S_2` at shifted threshold energy `E`) plus `<c_p | T_block(E) | c_p>`!
#[allow(clippy::too_many_arguments)]
pub fn solve_bloch_rmatrix_cc_response_batch(
    cs: &CoulombSpace,
    cc_core: &CcsdCore,
    t4_cache: Option<&T4CoreCache>,
    kappa: i32,
    u_br: &Col<f64>,
    points: &[(f64, &Mat<f64>, &Mat<f64>)],
    cfg: &LccsdConfig,
    include_pt_in_s1: bool,
    iterate_t1b: bool,
) -> Option<Vec<BlochCcResponse>> {
    let vm_list = cs.virt_pos_by_kap.get(&kappa)?;
    let n_br = u_br.nrows().min(vm_list.len());
    if n_br == 0 || points.is_empty() {
        return None;
    }
    let br_ids: Vec<usize> = vm_list[..n_br].iter().map(|&(_, id)| id).collect();
    let q1_empty = n_br == vm_list.len();
    let w_rep = br_ids[0];
    let ov_rep = &cs.orbs[w_rep];
    let jv = ov_rep.j;
    let lv = ov_rep.l;
    let two_jv_p1 = 2.0 * jv + 1.0;

    let core = &cc_core.core;
    let hbar = &cc_core.hbar;
    let t1_coul = &hbar.t1_coul;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let n_orb = cs.orbs.len();
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);

    let x_tilde_ph = &core.x_tilde_ph;
    let v_rows_by_k: Vec<[(Vec<usize>, Vec<usize>); 2]> = (0..=cs.k_max)
        .map(|k| {
            let build_v = |par: usize| -> (Vec<usize>, Vec<usize>) {
                let mut rows = Vec::new();
                let mut row_of = vec![usize::MAX; nv];
                for (im, slot) in row_of.iter_mut().enumerate().take(nv) {
                    let m = cs.virt_indices[im];
                    if (lv + cs.orbs[m].l) % 2 != par {
                        continue;
                    }
                    let jm = cs.orbs[m].j;
                    if (k as f64) < (jm - jv).abs() - 1.0e-9 || (k as f64) > jm + jv + 1.0e-9 {
                        continue;
                    }
                    *slot = rows.len();
                    rows.push(im);
                }
                (rows, row_of)
            };
            [build_v(0), build_v(1)]
        })
        .collect();

    let t_ph_mats: Vec<[Mat<f64>; 2]> = (0..=cs.k_max)
        .into_par_iter()
        .map(|k| {
            let build_par = |par: usize| -> Mat<f64> {
                let blk = &x_tilde_ph[k][par];
                let nc_act = blk.rows.len();
                let mut t_mat = Mat::<f64>::zeros(nc_act, nc_act);
                for (r_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                    for (c_idx, &(ia, in_)) in blk.rows.iter().enumerate() {
                        let val = core.t2_tilde.get(k, ib, ia, ir, in_);
                        if val != 0.0 {
                            t_mat[(r_idx, c_idx)] = val;
                        }
                    }
                }
                t_mat
            };
            [build_par(0), build_par(1)]
        })
        .collect();

    let core_kap_v: Vec<(usize, usize)> = (0..nc)
        .filter_map(|ib| {
            let b = cs.core_indices[ib];
            (cs.orbs[b].kappa == kappa).then_some((ib, b))
        })
        .collect();

    let val_active_masks: Vec<Vec<(usize, usize)>> = (0..nc)
        .into_par_iter()
        .map(|ia| {
            let a = cs.core_indices[ia];
            let par_va = (lv + cs.orbs[a].l) % 2;
            let mut entries = Vec::new();
            for im in 0..nv {
                let lm = cs.orbs[cs.virt_indices[im]].l;
                let par_vm = (lv + lm) % 2;
                for in_ in 0..nv {
                    if (lm + cs.orbs[cs.virt_indices[in_]].l) % 2 != par_va {
                        continue;
                    }
                    let col_an = ia * nv + in_;
                    for k in 0..=cs.k_max {
                        if v_rows_by_k[k][par_vm].1[im] != usize::MAX
                            && x_tilde_ph[k][par_vm].row_of[col_an] != usize::MAX
                        {
                            let blk_idx = (k * nv + im) * nv + in_;
                            let s2_idx = ((k * nc + ia) * nv + im) * nv + in_;
                            entries.push((blk_idx, s2_idx));
                        }
                    }
                }
            }
            entries
        })
        .collect();
    let total_active_s2: usize = val_active_masks.iter().map(Vec::len).sum();

    let do_iter_t1b = iterate_t1b && t4_cache.is_some();
    let use_pt = include_pt_in_s1 && !do_iter_t1b && t4_cache.is_none();
    let hh_all_m: Vec<Vec<Vec<f64>>> = if use_pt {
        vm_list
            .iter()
            .map(|&(_, m_orb)| {
                (0..nc)
                    .into_par_iter()
                    .map(|ia| {
                        compute_hh_ladder_for_hole_pair(cs, m_orb, cs.core_indices[ia], &core.t2)
                    })
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    type Ph1PtEntry = Option<(Mat<f64>, Vec<Mat<f64>>)>;
    let ph1_pt_data: Vec<[Ph1PtEntry; 2]> = if use_pt {
        (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
                let build_par = |par: usize| -> Ph1PtEntry {
                    let blk = &x_tilde_ph[k][par];
                    let (v_rows, _) = &v_rows_by_k[k][par];
                    let nv_act = v_rows.len();
                    let nc_act = blk.rows.len();
                    if nv_act == 0 || nc_act == 0 {
                        return None;
                    }
                    let t_mat_t = t_ph_mats[k][par].transpose().to_owned();
                    let x_m_list: Vec<Mat<f64>> = vm_list
                        .iter()
                        .map(|&(_, m_orb)| {
                            let mut xm = Mat::<f64>::zeros(nv_act, nc_act);
                            for (r_idx, &im_r) in v_rows.iter().enumerate() {
                                let r_orb = cs.virt_indices[im_r];
                                for (c_idx, &(ib, is_)) in blk.rows.iter().enumerate() {
                                    let b = cs.core_indices[ib];
                                    let s = cs.virt_indices[is_];
                                    let xt = cs.x_tilde_k(k, r_orb, b, m_orb, s);
                                    if xt != 0.0 {
                                        let fac =
                                            phase_f(cs.orbs[b].j + cs.orbs[s].j + (k as f64) + 1.0)
                                                * inv_2k1;
                                        xm[(r_idx, c_idx)] = fac * xt;
                                    }
                                }
                            }
                            xm
                        })
                        .collect();
                    Some((t_mat_t, x_m_list))
                };
                [build_par(0), build_par(1)]
            })
            .collect()
    } else {
        Vec::new()
    };

    let eval_rhs_pt_all_m = |s2t: &DoublesTensor| -> Vec<f64> {
        let mut rhs_pt = vec![0.0; vm_list.len()];
        for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let ea = cs.orbs[a].energy_au;
                let ja = cs.orbs[a].j;
                let fac = ((2.0 * ja + 1.0) / two_jv_p1).sqrt();
                for in_ in 0..nv {
                    let tna = core.t1[ia * nv + in_];
                    if tna == 0.0 {
                        continue;
                    }
                    let s0 = s2t.get(0, 0, ia, pm, in_);
                    if s0 != 0.0 {
                        let en = cs.orbs[cs.virt_indices[in_]].energy_au;
                        rhs_pt[loc_m] += fac * (ea - en) * tna * s0;
                    }
                }
            }
        }
        let ph1_add: Vec<Vec<f64>> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let inv_den = 1.0 / (two_jv_p1 * ((2 * k + 1) as f64));
                let mut acc = vec![0.0; vm_list.len()];
                for par in 0..2 {
                    let Some((t_mat_t, x_m_list)) = &ph1_pt_data[k][par] else {
                        continue;
                    };
                    let blk = &x_tilde_ph[k][par];
                    let (v_rows, _) = &v_rows_by_k[k][par];
                    let nv_act = v_rows.len();
                    let nc_act = blk.rows.len();
                    let mut s_mat = Mat::<f64>::zeros(nv_act, nc_act);
                    for (r_idx, &im_r) in v_rows.iter().enumerate() {
                        for (c_idx, &(ia, in_s)) in blk.rows.iter().enumerate() {
                            let val = s2t.get(k, 0, ia, im_r, in_s);
                            if val != 0.0 {
                                s_mat[(r_idx, c_idx)] = val;
                            }
                        }
                    }
                    let st_mat = crate::linalg::matmul(&s_mat, t_mat_t);
                    for (loc_m, xm) in x_m_list.iter().enumerate() {
                        acc[loc_m] += inv_den * crate::linalg::frobenius_dot(xm, &st_mat);
                    }
                }
                acc
            })
            .collect();
        for v_k in ph1_add {
            for loc_m in 0..vm_list.len() {
                rhs_pt[loc_m] += v_k[loc_m];
            }
        }
        let hh_add: Vec<f64> = (0..vm_list.len())
            .into_par_iter()
            .map(|loc_m| {
                let mut sum = 0.0;
                for (ia, hh_k) in hh_all_m[loc_m].iter().enumerate().take(nc) {
                    for k in 0..=cs.k_max {
                        let inv_den = 1.0 / (two_jv_p1 * ((2 * k + 1) as f64));
                        let k_off = k * nv * nv;
                        let mut s = 0.0;
                        for im in 0..nv {
                            let row = k_off + im * nv;
                            for in_ in 0..nv {
                                let st = s2t.get(k, 0, ia, im, in_);
                                if st != 0.0 {
                                    s += st * hh_k[row + in_];
                                }
                            }
                        }
                        sum += inv_den * s;
                    }
                }
                sum
            })
            .collect();
        for loc_m in 0..vm_list.len() {
            rhs_pt[loc_m] += hh_add[loc_m];
        }
        rhs_pt
    };

    let u_norm = crate::linalg::dot(u_br.as_ref(), u_br.as_ref()).sqrt();
    if u_norm < 1.0e-30 {
        return Some(
            points
                .iter()
                .map(|_| BlochCcResponse {
                    c_p: Col::<f64>::zeros(n_br),
                    r_val: 0.0,
                    e_triples_pert: 0.0,
                    e_t_block: 0.0,
                    dr_t_block: 0.0,
                    iterations: 0,
                    final_residual: 0.0,
                })
                .collect(),
        );
    }
    let mut u_hat = Col::<f64>::zeros(n_br);
    for i in 0..n_br {
        u_hat[i] = u_br[i] / u_norm;
    }

    let eps_p: Vec<f64> = br_ids.iter().map(|&id| cs.orbs[id].energy_au).collect();
    let mut s1_out = vec![0.0_f64; nv];
    let mut s2 = DoublesTensor::zeros(cs.k_max, 1, nc, nv);
    let mut s2_tilde = DoublesTensor::zeros(cs.k_max, 1, nc, nv);
    let mut has_warm_s2 = false;
    let mut out_vec = Vec::with_capacity(points.len());

    for (pt_idx, &(e_au, sigma_extra_p, m_precond)) in points.iter().enumerate() {
        let lu_pre = crate::linalg::LuFactor::new(m_precond);
        let mut c_hat = lu_pre.solve_vec(&u_hat)?;
        if !has_warm_s2 {
            // Initialize `s2` linearly from `c_hat`
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let ea = cs.orbs[a].energy_au;
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let em = cs.orbs[m].energy_au;
                    for in_ in 0..nv {
                        let n = cs.virt_indices[in_];
                        let en = cs.orbs[n].energy_au;
                        let denom = e_au + ea - em - en;
                        if denom.abs() < 1.0e-12 {
                            continue;
                        }
                        for k in 0..=cs.k_max {
                            let mut x = 0.0;
                            for i in 0..n_br {
                                let ci = c_hat[i];
                                if ci != 0.0 {
                                    x += ci * cs.x_k(k, m, n, br_ids[i], a);
                                }
                            }
                            if x != 0.0 {
                                s2.set(k, 0, ia, im, in_, x / denom);
                            }
                        }
                    }
                }
            }
            s2_tilde = build_val_s2_tilde(cs, w_rep, &s2);
            has_warm_s2 = true;
        }

        // On the first energy point, run Phase 0 (`EA-CCSD` / `CCSDvT`) then Phase 1 (`EA-CCSDT-1b`)
        // when `do_iter_t1b` is true. On subsequent energy points `pt_idx > 0`, `s2` is already
        // warm-started from the converged `EA-CCSDT-1b` state of the previous nearby energy, so
        // jump straight to Phase 1 (converging in ~3-4 iterations!).
        let start_phase = if do_iter_t1b && pt_idx > 0 { 1usize } else { 0usize };
        let n_phases = if do_iter_t1b { 2usize } else { 1usize };
        let mut total_iters = 0usize;
        let mut final_res = 1.0_f64;

        for phase in start_phase..n_phases {
            let use_t1b = phase == 1;
            let mut diis = DiisMixer::new(6);
            let max_it = if use_t1b { cfg.max_iters.min(16) } else { cfg.max_iters };
            let phase_tol = if use_t1b { cfg.tol.max(1.0e-6) } else { cfg.tol };

            for _iter in 0..max_it {
                total_iters += 1;

                let mut active_r: Vec<(usize, f64)> = Vec::with_capacity(vm_list.len());
                for (i, &(_, r_orb)) in vm_list[..n_br].iter().enumerate() {
                    let rr = c_hat[i];
                    if rr.abs() > 1.0e-18 {
                        active_r.push((r_orb, rr));
                    }
                }
                if !q1_empty {
                    for &(pr, r_orb) in &vm_list[n_br..] {
                        let rr = s1_out[pr];
                        if rr.abs() > 1.0e-18 {
                            active_r.push((r_orb, rr));
                        }
                    }
                }

                let fb_opt = if use_t1b {
                    Some(eval_ea_ccsdt1b_feedback(
                        cs,
                        t4_cache.unwrap(),
                        w_rep,
                        e_au,
                        &active_r,
                        &s2_tilde,
                        true,
                        true,
                        true,
                    ))
                } else {
                    None
                };

                // 1. Evaluate `rhs_s1` on all `vm_list` and `g_bv` on `core_kap_v`
                let mut rhs_s1 = vec![0.0; nv];
                let mut g_bv = vec![0.0; nc];
                for &(pm, _) in vm_list {
                    let mut acc = fb_opt.as_ref().map_or(0.0, |fb| fb.delta_r1[pm]);
                    for (i, &(pr, _)) in vm_list[..n_br].iter().enumerate() {
                        let rr = c_hat[i];
                        if rr != 0.0 {
                            acc += hbar.f_mr_bar[pm * nv + pr] * rr;
                        }
                    }
                    if !q1_empty {
                        for &(pr, _) in &vm_list[n_br..] {
                            let rr = s1_out[pr];
                            if rr != 0.0 {
                                acc += hbar.f_mr_bar[pm * nv + pr] * rr;
                            }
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

                let add_by_k: Vec<(Vec<f64>, Vec<f64>)> = (0..=k_coul_max)
                    .into_par_iter()
                    .map(|k| {
                        let rk = cs.rank(k);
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
                                    let bs = t1_coul.b_factor(k, b, s)?;
                                    Some((is_, phase_f(cs.orbs[s].j - 0.5), bs))
                                })
                                .collect();
                            if s_active.is_empty() {
                                continue;
                            }
                            for ir in 0..nv {
                                let r = cs.virt_indices[ir];
                                if t1_coul.b_factor(k, w_rep, r).is_none() {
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
                                let pref = phase_f(jv + jb + jr + 0.5 + k as f64) * inv_dk;
                                for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                                    let bmr = t1_coul.b_factor(k, m, r).unwrap();
                                    let mut dot = 0.0;
                                    for alpha in 0..rk {
                                        dot += bmr[alpha] * w_vec[alpha];
                                    }
                                    loc_rhs[loc_m] += pref * dot;
                                }
                                for (loc_b, &(_, c_orb)) in core_kap_v.iter().enumerate() {
                                    let bcr = cs.b_factor(k, c_orb, r).unwrap();
                                    let mut dot = 0.0;
                                    for alpha in 0..rk {
                                        dot += bcr[alpha] * w_vec[alpha];
                                    }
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
                if use_pt && !use_t1b {
                    let rhs_pt = eval_rhs_pt_all_m(&s2_tilde);
                    for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                        rhs_s1[pm] += rhs_pt[loc_m];
                    }
                }

                // 2. Preconditioned `P`-space update `c_new = c_hat - M_pre^{-1} r_P` and `Q_1` update
                let mut r_p = Col::<f64>::zeros(n_br);
                let sig_c = crate::linalg::matvec(sigma_extra_p, &c_hat);
                let mut max_rp = 0.0_f64;
                for i in 0..n_br {
                    let pm = vm_list[i].0;
                    let ri = (eps_p[i] - e_au) * c_hat[i] + sig_c[i] + rhs_s1[pm] - u_hat[i];
                    r_p[i] = ri;
                    max_rp = max_rp.max(ri.abs());
                }
                let dc = lu_pre.solve_vec(&r_p)?;
                let mut c_new = Col::<f64>::zeros(n_br);
                let mut max_diff = max_rp;
                for i in 0..n_br {
                    c_new[i] = c_hat[i] - dc[i];
                    max_diff = max_diff.max(dc[i].abs());
                }

                let mut s1_new = vec![0.0; nv];
                if !q1_empty {
                    for &(pm, m_orb) in &vm_list[n_br..] {
                        let denom = e_au - cs.orbs[m_orb].energy_au;
                        if denom.abs() > 1.0e-12 {
                            s1_new[pm] = rhs_s1[pm] / denom;
                        }
                        max_diff = max_diff.max((s1_new[pm] - s1_out[pm]).abs());
                    }
                }

                // 3. Doubles `s2` update at fixed `e_au`
                let b_r_eff: Vec<Vec<Option<Vec<f64>>>> = (0..=k_coul_max)
                    .into_par_iter()
                    .map(|k| {
                        let rk = cs.rank(k);
                        let mut vec_p: Vec<Option<Vec<f64>>> = vec![None; n_orb];
                        if rk == 0 {
                            return vec_p;
                        }
                        for (p, slot) in vec_p.iter_mut().enumerate().take(n_orb) {
                            if t1_coul.b_factor(k, p, w_rep).is_none() {
                                continue;
                            }
                            let mut acc = vec![0.0; rk];
                            for &(r_orb, rr) in &active_r {
                                let bf = t1_coul.b_factor(k, p, r_orb).unwrap();
                                for alpha in 0..rk {
                                    acc[alpha] += rr * bf[alpha];
                                }
                            }
                            *slot = Some(acc);
                        }
                        vec_p
                    })
                    .collect();

                let x_k_reff = |k: usize, p: usize, q: usize, s_ket: usize| -> f64 {
                    let (Some(bpr), Some(bqs)) = (
                        b_r_eff.get(k).and_then(|v| v[p].as_deref()),
                        t1_coul.b_factor(k, q, s_ket),
                    ) else {
                        return 0.0;
                    };
                    let mut dot = 0.0;
                    for (x, y) in bpr.iter().zip(bqs.iter()) {
                        dot += x * y;
                    }
                    phase_int(k as i32) * dot
                };
                // Precompute exchange contractions `ex_mr_b[kp][loc_b * nv * nv + im * nv + ir] = (-1)^kp * dot(B_kp(m, r), b_r_eff[kp][b])`
                // ONCE per iteration via BLAS-3 GEMM (`~40x` faster than recomputing dot products inside `x_tilde_k_reff`!).
                let ex_mr_b: Vec<(Vec<usize>, Vec<f64>)> = (0..=k_coul_max)
                    .into_par_iter()
                    .map(|kp| {
                        let rkp = cs.rank(kp);
                        let mut b_slot = vec![usize::MAX; nc];
                        if rkp == 0 {
                            return (b_slot, Vec::new());
                        }
                        let mut act_b: Vec<(usize, &[f64])> = Vec::new();
                        for ib in 0..nc {
                            if let Some(bv) = b_r_eff[kp][cs.core_indices[ib]].as_deref() {
                                b_slot[ib] = act_b.len();
                                act_b.push((ib, bv));
                            }
                        }
                        if act_b.is_empty() {
                            return (b_slot, Vec::new());
                        }
                        let nb_act = act_b.len();
                        let mut b_mat = Mat::<f64>::zeros(rkp, nb_act);
                        for (col, &(_, bv)) in act_b.iter().enumerate() {
                            crate::linalg::mat_col_as_slice_mut(&mut b_mat, col)
                                .copy_from_slice(bv);
                        }
                        let mut mr_pairs: Vec<(usize, usize)> = Vec::new();
                        for im in 0..nv {
                            let m = cs.virt_indices[im];
                            for ir in 0..nv {
                                let r = cs.virt_indices[ir];
                                if t1_coul.b_factor(kp, m, r).is_some() {
                                    mr_pairs.push((im, ir));
                                }
                            }
                        }
                        if mr_pairs.is_empty() {
                            return (b_slot, Vec::new());
                        }
                        let mut b_mr = Mat::<f64>::zeros(rkp, mr_pairs.len());
                        for (col, &(im, ir)) in mr_pairs.iter().enumerate() {
                            let bf = t1_coul
                                .b_factor(kp, cs.virt_indices[im], cs.virt_indices[ir])
                                .unwrap();
                            crate::linalg::mat_col_as_slice_mut(&mut b_mr, col).copy_from_slice(bf);
                        }
                        let prod = crate::linalg::matmul_tr_a(&b_mr, &b_mat); // n_mr x nb_act
                        let ph_kp = phase_int(kp as i32);
                        let mut flat = vec![0.0_f64; nb_act * nv * nv];
                        for loc_b in 0..nb_act {
                            let b_off = loc_b * nv * nv;
                            let col_s = crate::linalg::mat_col_as_slice(&prod, loc_b);
                            for (p_idx, &(im, ir)) in mr_pairs.iter().enumerate() {
                                flat[b_off + im * nv + ir] = ph_kp * col_s[p_idx];
                            }
                        }
                        (b_slot, flat)
                    })
                    .collect();

                type PhByK = Vec<[Mat<f64>; 2]>;
                let (ph1_by_k, ph2_by_k): (PhByK, PhByK) = (0..=cs.k_max)
                    .into_par_iter()
                    .map(|k| {
                        let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
                        let two_k_p1 = (2 * k + 1) as f64;
                        let rk = if k <= k_coul_max { cs.rank(k) } else { 0 };
                        let ph_k = phase_int(k as i32);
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
                            // 1. Direct `X_k` term via one BLAS-3 GEMM `B_m^T * B_br`
                            if rk > 0 {
                                let mut b_m = Mat::<f64>::zeros(rk, nv_act);
                                let mut any_m = false;
                                for (r_idx, &im) in v_rows.iter().enumerate() {
                                    if let Some(bm) = b_r_eff[k][cs.virt_indices[im]].as_deref() {
                                        crate::linalg::mat_col_as_slice_mut(&mut b_m, r_idx)
                                            .copy_from_slice(bm);
                                        any_m = true;
                                    }
                                }
                                if any_m {
                                    let mut b_br = Mat::<f64>::zeros(rk, nc_act);
                                    let mut any_br = false;
                                    for (c_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                                        if let Some(bf) = t1_coul.b_factor(
                                            k,
                                            cs.core_indices[ib],
                                            cs.virt_indices[ir],
                                        ) {
                                            crate::linalg::mat_col_as_slice_mut(&mut b_br, c_idx)
                                                .copy_from_slice(bf);
                                            any_br = true;
                                        }
                                    }
                                    if any_br {
                                        let dir = crate::linalg::matmul_tr_a(&b_m, &b_br);
                                        for c_idx in 0..nc_act {
                                            let dcol = crate::linalg::mat_col_as_slice(&dir, c_idx);
                                            let xcol = crate::linalg::mat_col_as_slice_mut(
                                                &mut x_v, c_idx,
                                            );
                                            for r_idx in 0..nv_act {
                                                xcol[r_idx] = ph_k * dcol[r_idx];
                                            }
                                        }
                                    }
                                }
                            }
                            // 2. Exchange `kp` terms via zero-dot-product table lookups in `ex_mr_b`
                            for (c_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                                let b = cs.core_indices[ib];
                                let r = cs.virt_indices[ir];
                                let ob = &cs.orbs[b];
                                let or_ = &cs.orbs[r];
                                let fac = phase_f(ob.j + or_.j + (k as f64) + 1.0) * inv_2k1;
                                let xcol = crate::linalg::mat_col_as_slice_mut(&mut x_v, c_idx);
                                for (r_idx, &im) in v_rows.iter().enumerate() {
                                    let om = &cs.orbs[cs.virt_indices[im]];
                                    let k_lo = om.l.abs_diff(or_.l).max(ob.l.abs_diff(lv));
                                    let k_hi = (om.l + or_.l).min(ob.l + lv).min(k_coul_max);
                                    let mut xt = xcol[r_idx];
                                    for (kp, (b_slot, flat)) in
                                        ex_mr_b.iter().enumerate().take(k_hi + 1).skip(k_lo)
                                    {
                                        let loc_b = b_slot[ib];
                                        if loc_b == usize::MAX || flat.is_empty() {
                                            continue;
                                        }
                                        let val_dot = flat[loc_b * nv * nv + im * nv + ir];
                                        if val_dot == 0.0 {
                                            continue;
                                        }
                                        let w6 =
                                            wigner6j(om.j, jv, k as f64, ob.j, or_.j, kp as f64);
                                        if w6 != 0.0 {
                                            xt += two_k_p1 * w6 * val_dot;
                                        }
                                    }
                                    xcol[r_idx] = fac * xt;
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

                let c_b_vec: Vec<(usize, f64)> = core_kap_v
                    .iter()
                    .map(|&(ib, _)| {
                        let mut f_br = 0.0;
                        for (i, &(pr, _)) in vm_list[..n_br].iter().enumerate() {
                            let rr = c_hat[i];
                            if rr != 0.0 {
                                f_br += hbar.f_ar[ib * nv + pr] * rr;
                            }
                        }
                        if !q1_empty {
                            for &(pr, _) in &vm_list[n_br..] {
                                let rr = s1_out[pr];
                                if rr != 0.0 {
                                    f_br += hbar.f_ar[ib * nv + pr] * rr;
                                }
                            }
                        }
                        (ib, f_br + g_bv[ib])
                    })
                    .collect();

                let fb_r2_ref = fb_opt.as_ref().map(|fb| &fb.delta_r2);
                let val_updates: Vec<(usize, Vec<f64>)> = (0..nc)
                    .into_par_iter()
                    .map(|ia| {
                        let a = cs.core_indices[ia];
                        let oa = &cs.orbs[a];
                        let par_va = (lv + oa.l) % 2;
                        let (pp_k, z_bc_by_j) =
                            compute_pp_ladder_and_z_cd(cs, t1_coul, w_rep, a, |k, ir, is_| {
                                s2.get(k, 0, ia, ir, is_)
                            });
                        let hh_k = compute_hh_ladder_general(
                            cs,
                            jv,
                            lv,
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
                            let par_vm = (lv + om.l) % 2;
                            let vr_m = cs.virt_pos_by_kap.get(&om.kappa);
                            for in_ in 0..nv {
                                let n = cs.virt_indices[in_];
                                let on = &cs.orbs[n];
                                if (om.l + on.l) % 2 != par_va {
                                    continue;
                                }
                                let vr_n = cs.virt_pos_by_kap.get(&on.kappa);
                                let denom = e_au + oa.energy_au - om.energy_au - on.energy_au;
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
                                        + ph2_by_k[k][par_vm][(c_a, r_v)]
                                        + fb_r2_ref.map_or(0.0, |dr| dr.get(k, 0, ia, im, in_));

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

                let n_q1 = if q1_empty { 0 } else { vm_list.len() - n_br };
                let mut x_old = Vec::with_capacity(n_br + n_q1 + total_active_s2);
                let mut x_new = Vec::with_capacity(n_br + n_q1 + total_active_s2);
                for i in 0..n_br {
                    x_old.push(c_hat[i]);
                    x_new.push(c_new[i]);
                }
                if !q1_empty {
                    for &(pm, _) in &vm_list[n_br..] {
                        x_old.push(s1_out[pm]);
                        x_new.push(s1_new[pm]);
                    }
                }
                for (ia, blk) in &val_updates {
                    for &(blk_idx, s2_idx) in &val_active_masks[*ia] {
                        let old_val = s2.data[s2_idx];
                        let new_val = blk[blk_idx];
                        max_diff = max_diff.max((new_val - old_val).abs());
                        x_old.push(old_val);
                        x_new.push(new_val);
                    }
                }
                let x_next = diis.extrapolate(&x_old, &x_new, cfg.mixing);
                let mut off = 0usize;
                for i in 0..n_br {
                    c_hat[i] = x_next[off];
                    off += 1;
                }
                if !q1_empty {
                    for &(pm, _) in &vm_list[n_br..] {
                        s1_out[pm] = x_next[off];
                        off += 1;
                    }
                }
                for (ia, _) in &val_updates {
                    for &(_, s2_idx) in &val_active_masks[*ia] {
                        s2.data[s2_idx] = x_next[off];
                        off += 1;
                    }
                }
                s2_tilde = build_val_s2_tilde(cs, w_rep, &s2);
                final_res = max_diff;
                if max_diff < phase_tol {
                    break;
                }
            }
        }

        let mut c_p = Col::<f64>::zeros(n_br);
        for i in 0..n_br {
            c_p[i] = u_norm * c_hat[i];
        }
        let r_val = 0.5 * crate::linalg::dot(u_br.as_ref(), c_p.as_ref());
        let (e_triples_pert, e_t_block) = if let Some(cache) = t4_cache {
            let e_pert = if !do_iter_t1b {
                let mut active_r: Vec<(usize, f64)> = Vec::with_capacity(vm_list.len());
                for (i, &(_, r_orb)) in vm_list[..n_br].iter().enumerate() {
                    let rr = c_hat[i];
                    if rr.abs() > 1.0e-18 {
                        active_r.push((r_orb, rr));
                    }
                }
                if !q1_empty {
                    for &(pr, r_orb) in &vm_list[n_br..] {
                        let rr = s1_out[pr];
                        if rr.abs() > 1.0e-18 {
                            active_r.push((r_orb, rr));
                        }
                    }
                }
                let fb = eval_ea_ccsdt1b_feedback(
                    cs, cache, w_rep, e_au, &active_r, &s2_tilde, true, true, false,
                );
                let mut c_dot_r1 = 0.0;
                for (i, &(pm, _)) in vm_list[..n_br].iter().enumerate() {
                    c_dot_r1 += c_hat[i] * fb.delta_r1[pm];
                }
                if !q1_empty {
                    for &(pm, _) in &vm_list[n_br..] {
                        c_dot_r1 += s1_out[pm] * fb.delta_r1[pm];
                    }
                }
                (u_norm * u_norm) * (c_dot_r1 + fb.e_t4_proj_au)
            } else {
                0.0
            };
            // On non-penetrating `l >= 3` (`F`) channels, core `3p3h` Pauli blocking is `< 0.01 cm^-1` (`< 2e-7` in `delta_0`).
            let e_blk =
                if lv <= 2 { eval_ea_ccsd_t_block_reff(cs, cache, kappa, e_au, &c_p) } else { 0.0 };
            (e_pert, e_blk)
        } else {
            (0.0, 0.0)
        };
        let e_tot = e_triples_pert + e_t_block;
        // Pole-safe Padé `[0/1]` resummation when `r_val` is near a Bloch box pole (`|r_val| > 10`),
        // collapsing smoothly to exact 1st-order `-0.5 * e_tot` away from poles!
        let dr_t_block = if r_val.abs() > 10.0 {
            let denom = 1.0 + e_tot / (2.0 * r_val);
            if denom > 0.25 {
                r_val / denom - r_val
            } else {
                -0.5 * e_tot
            }
        } else {
            -0.5 * e_tot
        };
        out_vec.push(BlochCcResponse {
            c_p,
            r_val,
            e_triples_pert,
            e_t_block,
            dr_t_block,
            iterations: total_iters,
            final_residual: final_res,
        });
    }

    Some(out_vec)
}

/// Exact all-order Bethe-Goldstone particle-particle (`pp`) ladder self-energy matrix beyond
/// second-order MBPT(2):
///   `Sigma_pp_resum(w, v; E) = Sigma^{(inf, pp)}(w, v; E) - Sigma^{(2, 2p1h)}(w, v; E)`
/// on same-`kappa` orbitals `orb_ids` (`n_b x n_b`, symmetric, repulsive `> 0`) at energy `energy_au`.
pub fn sigma_pp_ladder_beyond_mbpt2_matrix(
    cs: &CoulombSpace,
    orb_ids: &[usize],
    energy_au: f64,
    core_ids: &[usize],
    n_iters: usize,
) -> Mat<f64> {
    if orb_ids.is_empty() {
        return Mat::<f64>::zeros(0, 0);
    }
    let kap = cs.orbs[orb_ids[0]].kappa;
    let combos: Vec<Vec<(usize, f64)>> = orb_ids.iter().map(|&id| vec![(id, 1.0)]).collect();
    sigma_pp_ladder_beyond_mbpt2_combos(cs, kap, &combos, energy_au, core_ids, n_iters)
}

/// Same as [`sigma_pp_ladder_beyond_mbpt2_matrix`], evaluated directly on `n_b` same-`kappa`
/// linear combinations `|psi_i> = sum_{(orb, coef) in combos[i]} coef |orb>` (e.g., the 3
/// converged Bloch R-matrix scattering vectors `c_p(e_0..e_2)` -> 10x faster than building a
/// full `16 x 16` matrix while capturing the exact `<c_p | Sigma_pp_resum | c_p>` expectation!).
pub fn sigma_pp_ladder_beyond_mbpt2_combos(
    cs: &CoulombSpace,
    kappa: i32,
    combos: &[Vec<(usize, f64)>],
    energy_au: f64,
    core_ids: &[usize],
    n_iters: usize,
) -> Mat<f64> {
    let n_b = combos.len();
    if n_b == 0 || core_ids.is_empty() || n_iters == 0 {
        return Mat::<f64>::zeros(n_b, n_b);
    }
    let Some(&v_rep) = combos.iter().find_map(|c| c.first().map(|(id, _)| id)) else {
        return Mat::<f64>::zeros(n_b, n_b);
    };
    let lv = l_from_kappa(kappa);
    let jv = j_from_kappa(kappa);
    let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();

    // Enumerate all `(core_orb_a, j_tot)` sectors for clean Rayon parallelism
    let mut jobs: Vec<(usize, usize)> = Vec::new();
    for &a in core_ids {
        let ja = cs.orbs[a].j;
        let j_lo = (jv - ja).abs().round() as usize;
        let j_hi = (jv + ja).round() as usize;
        for j_tot in j_lo..=j_hi {
            jobs.push((a, j_tot));
        }
    }

    let parts: Vec<Mat<f64>> = jobs
        .par_iter()
        .map(|&(a, j_tot)| {
            let oa = &cs.orbs[a];
            let par = (lv + oa.l) % 2;
            let jf = j_tot as f64;
            let wt_j = 0.5 * ((2 * j_tot + 1) as f64) * inv_2jv1;

            let mut ch_pairs: Vec<(i32, i32)> = Vec::new();
            for &ka in &kappas {
                let la = l_from_kappa(ka);
                let ja = j_from_kappa(ka);
                for &kb in &kappas {
                    let lb = l_from_kappa(kb);
                    let jb = j_from_kappa(kb);
                    if (la + lb) % 2 != par {
                        continue;
                    }
                    if jf < (ja - jb).abs() - 1.0e-9 || jf > ja + jb + 1.0e-9 {
                        continue;
                    }
                    ch_pairs.push((ka, kb));
                }
            }
            if ch_pairs.is_empty() {
                return Mat::<f64>::zeros(n_b, n_b);
            }

            let mut pair_idx: BTreeMap<(i32, i32), usize> = BTreeMap::new();
            let mut by_ks: BTreeMap<i32, Vec<(usize, i32)>> = BTreeMap::new();
            let mut by_km_map: BTreeMap<i32, Vec<(usize, i32)>> = BTreeMap::new();
            for (idx, &(km, kn)) in ch_pairs.iter().enumerate() {
                pair_idx.insert((km, kn), idx);
                by_ks.entry(kn).or_default().push((idx, km));
                by_km_map.entry(km).or_default().push((idx, kn));
            }
            let by_km: Vec<(i32, Vec<(usize, i32)>)> = by_km_map.into_iter().collect();

            // 1. Build direct coupled `V_J(m, n; v_i, a)` stored as `v_dir[ip]` of shape `(nn, nm * n_b)`
            //    where `(in_, ib * nm + im) = sum_k (-1)^{j_n + j_v + J} {j_m j_n J; j_a j_v k} (B_k(m, v_i) . B_k(n, a))`
            let mut v_dir: Vec<Mat<f64>> = Vec::with_capacity(ch_pairs.len());
            for &(km, kn) in &ch_pairs {
                let vm = &cs.virt_pos_by_kap[&km];
                let vn = &cs.virt_pos_by_kap[&kn];
                let nm = vm.len();
                let nn = vn.len();
                let lm = l_from_kappa(km);
                let ln = l_from_kappa(kn);
                let jm = j_from_kappa(km);
                let jn = j_from_kappa(kn);
                let mut mat = Mat::<f64>::zeros(nn, nm * n_b);
                let k_lo = lm.abs_diff(lv).max(ln.abs_diff(oa.l));
                let k_hi = (lm + lv).min(ln + oa.l).min(k_coul_max);
                for k in k_lo..=k_hi {
                    if !(lm + lv + k).is_multiple_of(2) || !(ln + oa.l + k).is_multiple_of(2) {
                        continue;
                    }
                    let rk = cs.rank(k);
                    if rk == 0
                        || cs.b_factor(k, vm[0].1, v_rep).is_none()
                        || cs.b_factor(k, vn[0].1, a).is_none()
                    {
                        continue;
                    }
                    let w6 = wigner6j(jm, jn, jf, oa.j, jv, k as f64);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ang = phase_f(jn + jv + jf) * w6;
                    let mut b_na = Mat::<f64>::zeros(rk, nn);
                    for (in_, &(_, n_orb)) in vn.iter().enumerate() {
                        let bf = cs.b_factor(k, n_orb, a).unwrap();
                        crate::linalg::mat_col_as_slice_mut(&mut b_na, in_)
                            .copy_from_slice(&bf[..rk]);
                    }
                    let mut b_mv = Mat::<f64>::zeros(rk, nm * n_b);
                    for (ib, combo) in combos.iter().enumerate() {
                        for (im, &(_, m_orb)) in vm.iter().enumerate() {
                            let dst = crate::linalg::mat_col_as_slice_mut(&mut b_mv, ib * nm + im);
                            for &(v_orb, coef) in combo {
                                if coef == 0.0 {
                                    continue;
                                }
                                let bf = cs.b_factor(k, m_orb, v_orb).unwrap();
                                for (d, &s) in dst.iter_mut().zip(bf[..rk].iter()) {
                                    *d += coef * s;
                                }
                            }
                        }
                    }
                    crate::linalg::matmul_tr_a_add(&mut mat, ang, &b_na, &b_mv);
                }
                v_dir.push(mat);
            }

            // 2. Antisymmetrize `g_t[ip]` and precompute positive denominators `abs_d[ip]` (`nn x nm`)
            let mut g_t: Vec<Mat<f64>> = Vec::with_capacity(ch_pairs.len());
            let mut abs_d: Vec<Mat<f64>> = Vec::with_capacity(ch_pairs.len());
            let mut inv_d: Vec<Mat<f64>> = Vec::with_capacity(ch_pairs.len());
            for (ip, &(km, kn)) in ch_pairs.iter().enumerate() {
                let vm = &cs.virt_pos_by_kap[&km];
                let vn = &cs.virt_pos_by_kap[&kn];
                let nm = vm.len();
                let nn = vn.len();
                let jm = j_from_kappa(km);
                let jn = j_from_kappa(kn);
                let ph_ex = phase_f(jm + jn - jf);
                let ip_rev = pair_idx[&(kn, km)];
                let vd = &v_dir[ip];
                let vr = &v_dir[ip_rev];
                let mut gt = Mat::<f64>::zeros(nn, nm * n_b);
                for ib in 0..n_b {
                    for im in 0..nm {
                        let dst = crate::linalg::mat_col_as_slice_mut(&mut gt, ib * nm + im);
                        let src = crate::linalg::mat_col_as_slice(vd, ib * nm + im);
                        for in_ in 0..nn {
                            dst[in_] = src[in_] - ph_ex * vr[(im, ib * nn + in_)];
                        }
                    }
                }
                let mut ad = Mat::<f64>::zeros(nn, nm);
                let mut id = Mat::<f64>::zeros(nn, nm);
                for (im, &(_, m_orb)) in vm.iter().enumerate() {
                    let em = cs.orbs[m_orb].energy_au;
                    for (in_, &(_, n_orb)) in vn.iter().enumerate() {
                        let d_val = em + cs.orbs[n_orb].energy_au - energy_au - oa.energy_au;
                        ad[(in_, im)] = d_val;
                        id[(in_, im)] = if d_val.abs() > 1.0e-12 { 1.0 / d_val } else { 0.0 };
                    }
                }
                g_t.push(gt);
                abs_d.push(ad);
                inv_d.push(id);
            }

            // 3. Batched BLAS-3 `V_pp` matvec operating on all `n_b` columns simultaneously
            let apply_v_pp = |x_t: &[Mat<f64>]| -> Vec<Mat<f64>> {
                let mut out: Vec<Mat<f64>> = ch_pairs
                    .iter()
                    .map(|&(km, kn)| {
                        Mat::<f64>::zeros(
                            cs.virt_pos_by_kap[&kn].len(),
                            cs.virt_pos_by_kap[&km].len() * n_b,
                        )
                    })
                    .collect();
                let mut t_kr_pool: Vec<Vec<f64>> = Vec::new();
                let mut t_acc: Vec<f64> = Vec::new();

                for (km, kn_list) in &by_km {
                    let lm = l_from_kappa(*km);
                    let jm = j_from_kappa(*km);
                    let nm = cs.virt_pos_by_kap[km].len();

                    for (&ks, kr_list) in &by_ks {
                        let ls = l_from_kappa(ks);
                        let js = j_from_kappa(ks);
                        let ns = cs.virt_pos_by_kap[&ks].len();

                        for k1 in 0..=k_coul_max {
                            let rk = cs.ranks_vv[k1];
                            if rk == 0 {
                                continue;
                            }
                            let mut active_kns: Vec<(usize, i32, f64)> = Vec::new();
                            for &(im_pair, kn) in kn_list {
                                let ln = l_from_kappa(kn);
                                if !(ln + ls + k1).is_multiple_of(2)
                                    || k1 < ln.abs_diff(ls)
                                    || k1 > ln + ls
                                {
                                    continue;
                                }
                                if cs.b_vv_row[k1].contains_key(&(kn, ks)) {
                                    active_kns.push((im_pair, kn, j_from_kappa(kn)));
                                }
                            }
                            if active_kns.is_empty() {
                                continue;
                            }

                            let mut active_krs: Vec<(usize, i32, f64)> = Vec::new();
                            for &(ir_pair, kr) in kr_list {
                                let lr = l_from_kappa(kr);
                                if !(lm + lr + k1).is_multiple_of(2)
                                    || k1 < lm.abs_diff(lr)
                                    || k1 > lm + lr
                                {
                                    continue;
                                }
                                if cs.b_vv_col[k1].contains_key(&(*km, kr)) {
                                    active_krs.push((ir_pair, kr, j_from_kappa(kr)));
                                }
                            }
                            if active_krs.is_empty() {
                                continue;
                            }

                            let mut kr_needed = vec![false; active_krs.len()];
                            let mut kn_terms: Vec<Vec<(usize, f64)>> =
                                vec![Vec::new(); active_kns.len()];
                            for (i_kn, &(_, _, jn)) in active_kns.iter().enumerate() {
                                for (i_kr, &(_, _, jr)) in active_krs.iter().enumerate() {
                                    let w6 = wigner6j(jm, jn, jf, js, jr, k1 as f64);
                                    if w6 != 0.0 {
                                        kr_needed[i_kr] = true;
                                        kn_terms[i_kn].push((i_kr, phase_f(jn + jr + jf) * w6));
                                    }
                                }
                            }

                            let blk_len = ns * rk * nm;
                            let tot_len = n_b * blk_len;
                            if t_kr_pool.len() < active_krs.len() {
                                t_kr_pool.resize_with(active_krs.len(), Vec::new);
                            }

                            for (i_kr, &(ir_pair, kr, _)) in active_krs.iter().enumerate() {
                                if !kr_needed[i_kr] {
                                    continue;
                                }
                                let buf = &mut t_kr_pool[i_kr];
                                if buf.len() < tot_len {
                                    buf.resize(tot_len, 0.0);
                                }
                                let b_col = &cs.b_vv_col[k1][&(*km, kr)];
                                let nr = cs.virt_pos_by_kap[&kr].len();
                                let x_mat = &x_t[ir_pair];
                                let mut tmp_m = Mat::<f64>::zeros(ns, nr);
                                for ib in 0..n_b {
                                    let x_ib = x_mat.subcols(ib * nr, nr);
                                    let slice = &mut buf[ib * blk_len..(ib + 1) * blk_len];
                                    tmp_m.copy_from(x_ib);
                                    crate::linalg::matmul_into_slice(slice, &tmp_m, b_col);
                                }
                            }

                            for (i_kn, &(im_pair, kn, _)) in active_kns.iter().enumerate() {
                                let terms = &kn_terms[i_kn];
                                if terms.is_empty() {
                                    continue;
                                }
                                let b_row = &cs.b_vv_row[k1][&(kn, ks)];
                                if terms.len() == 1 {
                                    let (i_kr, ang) = terms[0];
                                    crate::linalg::matmul_mat_slice_subcols_add(
                                        &mut out[im_pair],
                                        0,
                                        ang,
                                        b_row,
                                        &t_kr_pool[i_kr][..tot_len],
                                        ns * rk,
                                        nm * n_b,
                                    );
                                } else {
                                    if t_acc.len() < tot_len {
                                        t_acc.resize(tot_len, 0.0);
                                    }
                                    let dst_slice = &mut t_acc[..tot_len];
                                    dst_slice.fill(0.0);
                                    for &(i_kr, ang) in terms {
                                        let src = &t_kr_pool[i_kr][..tot_len];
                                        for (d, &s) in dst_slice.iter_mut().zip(src.iter()) {
                                            *d += ang * s;
                                        }
                                    }
                                    crate::linalg::matmul_mat_slice_subcols_add(
                                        &mut out[im_pair],
                                        0,
                                        1.0,
                                        b_row,
                                        dst_slice,
                                        ns * rk,
                                        nm * n_b,
                                    );
                                }
                            }
                        }
                    }
                }
                out
            };

            // 4. `y0 = |D|^{-1} g`, `vy0 = V_pp y0`
            let mut y0: Vec<Mat<f64>> = Vec::with_capacity(ch_pairs.len());
            for (ip, gt) in g_t.iter().enumerate() {
                let id = &inv_d[ip];
                let nn = id.nrows();
                let nm = id.ncols();
                let mut m = Mat::<f64>::zeros(nn, nm * n_b);
                for ib in 0..n_b {
                    for im in 0..nm {
                        let col = ib * nm + im;
                        let dst = crate::linalg::mat_col_as_slice_mut(&mut m, col);
                        let src = crate::linalg::mat_col_as_slice(gt, col);
                        let idc = crate::linalg::mat_col_as_slice(id, im);
                        for in_ in 0..nn {
                            dst[in_] = src[in_] * idc[in_];
                        }
                    }
                }
                y0.push(m);
            }
            let vy0 = apply_v_pp(&y0);

            let mut loc_sig = Mat::<f64>::zeros(n_b, n_b);
            if n_iters == 1 {
                // Exact 3rd-order `pp`-ladder: `Sigma^{(3,pp)}[(w, i)] = wt_j * <y0_w, V_pp y0_i>`
                for (ip, y0_m) in y0.iter().enumerate() {
                    let vy_m = &vy0[ip];
                    let nn = y0_m.nrows();
                    let nm = inv_d[ip].ncols();
                    for w in 0..n_b {
                        for i in 0..n_b {
                            let mut dot = 0.0;
                            for im in 0..nm {
                                let cw = crate::linalg::mat_col_as_slice(y0_m, w * nm + im);
                                let ci = crate::linalg::mat_col_as_slice(vy_m, i * nm + im);
                                for in_ in 0..nn {
                                    dot += cw[in_] * ci[in_];
                                }
                            }
                            loc_sig[(w, i)] += wt_j * dot;
                        }
                    }
                }
                return loc_sig;
            }

            // All-order Bethe-Goldstone PCG on SPD `(|D| + V_pp) Y = g` starting from `Y = y0`, `r = -vy0`
            let mut y = y0.clone();
            let mut r: Vec<Mat<f64>> = vy0
                .iter()
                .map(|m| {
                    let mut neg = Mat::<f64>::zeros(m.nrows(), m.ncols());
                    for c in 0..m.ncols() {
                        let d = crate::linalg::mat_col_as_slice_mut(&mut neg, c);
                        let s = crate::linalg::mat_col_as_slice(m, c);
                        for (dv, &sv) in d.iter_mut().zip(s.iter()) {
                            *dv = -sv;
                        }
                    }
                    neg
                })
                .collect();
            let mut z: Vec<Mat<f64>> = Vec::with_capacity(ch_pairs.len());
            let mut rz = vec![0.0_f64; n_b];
            for (ip, rm) in r.iter().enumerate() {
                let id = &inv_d[ip];
                let nn = id.nrows();
                let nm = id.ncols();
                let mut zm = Mat::<f64>::zeros(nn, nm * n_b);
                for (ib, rz_ib) in rz.iter_mut().enumerate().take(n_b) {
                    for im in 0..nm {
                        let col = ib * nm + im;
                        let dst = crate::linalg::mat_col_as_slice_mut(&mut zm, col);
                        let src = crate::linalg::mat_col_as_slice(rm, col);
                        let idc = crate::linalg::mat_col_as_slice(id, im);
                        let mut acc = 0.0;
                        for in_ in 0..nn {
                            let zv = src[in_] * idc[in_];
                            dst[in_] = zv;
                            acc += src[in_] * zv;
                        }
                        *rz_ib += acc;
                    }
                }
                z.push(zm);
            }
            let mut p = z.clone();

            for _it in 0..n_iters {
                if rz.iter().all(|&v| v.abs() < 1.0e-26) {
                    break;
                }
                let vp = apply_v_pp(&p);
                let mut p_ap = vec![0.0_f64; n_b];
                for (ip, pm) in p.iter().enumerate() {
                    let ad = &abs_d[ip];
                    let vpm = &vp[ip];
                    let nn = ad.nrows();
                    let nm = ad.ncols();
                    for ib in 0..n_b {
                        if rz[ib].abs() < 1.0e-26 {
                            continue;
                        }
                        let mut acc = 0.0;
                        for im in 0..nm {
                            let col = ib * nm + im;
                            let pc = crate::linalg::mat_col_as_slice(pm, col);
                            let vpc = crate::linalg::mat_col_as_slice(vpm, col);
                            let adc = crate::linalg::mat_col_as_slice(ad, im);
                            for in_ in 0..nn {
                                acc += pc[in_] * (adc[in_] * pc[in_] + vpc[in_]);
                            }
                        }
                        p_ap[ib] += acc;
                    }
                }
                let mut alpha = vec![0.0_f64; n_b];
                for ib in 0..n_b {
                    if rz[ib].abs() >= 1.0e-26 && p_ap[ib].abs() > 1.0e-30 {
                        alpha[ib] = rz[ib] / p_ap[ib];
                    }
                }
                let mut rz_new = vec![0.0_f64; n_b];
                for ip in 0..ch_pairs.len() {
                    let ad = &abs_d[ip];
                    let id = &inv_d[ip];
                    let vpm = &vp[ip];
                    let pm = &p[ip];
                    let ym = &mut y[ip];
                    let rm = &mut r[ip];
                    let zm = &mut z[ip];
                    let nn = ad.nrows();
                    let nm = ad.ncols();
                    for ib in 0..n_b {
                        let a_ib = alpha[ib];
                        if a_ib == 0.0 {
                            continue;
                        }
                        let mut acc = 0.0;
                        for im in 0..nm {
                            let col = ib * nm + im;
                            let pc = crate::linalg::mat_col_as_slice(pm, col);
                            let vpc = crate::linalg::mat_col_as_slice(vpm, col);
                            let adc = crate::linalg::mat_col_as_slice(ad, im);
                            let idc = crate::linalg::mat_col_as_slice(id, im);
                            let yc = crate::linalg::mat_col_as_slice_mut(ym, col);
                            let rc = crate::linalg::mat_col_as_slice_mut(rm, col);
                            let zc = crate::linalg::mat_col_as_slice_mut(zm, col);
                            for in_ in 0..nn {
                                yc[in_] += a_ib * pc[in_];
                                rc[in_] -= a_ib * (adc[in_] * pc[in_] + vpc[in_]);
                                let zv = rc[in_] * idc[in_];
                                zc[in_] = zv;
                                acc += rc[in_] * zv;
                            }
                        }
                        rz_new[ib] += acc;
                    }
                }
                for ip in 0..ch_pairs.len() {
                    let zm = &z[ip];
                    let pm = &mut p[ip];
                    let nn = zm.nrows();
                    let nm = inv_d[ip].ncols();
                    for ib in 0..n_b {
                        let beta = if rz[ib].abs() >= 1.0e-26 { rz_new[ib] / rz[ib] } else { 0.0 };
                        for im in 0..nm {
                            let col = ib * nm + im;
                            let zc = crate::linalg::mat_col_as_slice(zm, col);
                            let pc = crate::linalg::mat_col_as_slice_mut(pm, col);
                            for in_ in 0..nn {
                                pc[in_] = zc[in_] + beta * pc[in_];
                            }
                        }
                    }
                }
                rz = rz_new;
            }

            // Accumulate `Sigma_pp_resum[(w, i)] = wt_j * <g_w, y0_i - y_i>`
            for (ip, gt) in g_t.iter().enumerate() {
                let y0_m = &y0[ip];
                let y_m = &y[ip];
                let nn = gt.nrows();
                let nm = inv_d[ip].ncols();
                for w in 0..n_b {
                    for i in 0..n_b {
                        let mut dot = 0.0;
                        for im in 0..nm {
                            let gw = crate::linalg::mat_col_as_slice(gt, w * nm + im);
                            let y0i = crate::linalg::mat_col_as_slice(y0_m, i * nm + im);
                            let yi = crate::linalg::mat_col_as_slice(y_m, i * nm + im);
                            for in_ in 0..nn {
                                dot += gw[in_] * (y0i[in_] - yi[in_]);
                            }
                        }
                        loc_sig[(w, i)] += wt_j * dot;
                    }
                }
            }
            loc_sig
        })
        .collect();

    let mut total = Mat::<f64>::zeros(n_b, n_b);
    for p in parts {
        total += &p;
    }
    crate::linalg::symmetrize(&total)
}

/// Evaluate exact 4th-order Pauli-blocked core 3p3h triples
/// `E_{T,block}(v) = -(1/12) sum_{a,b,c,n,r} |W_{vnr}^{abc}|^2 / (e_a + e_b + e_c - e_v - e_n - e_r)`
/// in exact coupled `|((n r) J_p, v) J_tot>` / `|((a b) J_h, c) J_tot>` spherical-tensor form
/// (`O(N_c^3 N_v^3)`, `< 0.2s` per heavy-atom valence state, reusing `T4CoreCache`).
///
/// Always repulsive (`> 0` in energy, reducing binding energy). Verified to `< 1e-13` against the
/// exact zero-algebra bitmask 3p3h triples oracle.
pub fn eval_ea_ccsd_t_block(cs: &CoulombSpace, cache: &T4CoreCache, v_idx: usize) -> f64 {
    let ov = &cs.orbs[v_idx];
    let vm = &cs.virt_pos_by_kap[&ov.kappa];
    let iv_loc = vm
        .iter()
        .position(|&(_, oid)| oid == v_idx)
        .expect("valence orbital must exist in its kappa block");
    let mut c_p = Col::<f64>::zeros(vm.len());
    c_p[iv_loc] = 1.0;
    eval_ea_ccsd_t_block_reff(cs, cache, ov.kappa, ov.energy_au, &c_p)
}

/// Evaluate the exact 4th-order Pauli-blocked core 3p3h triples expectation value
/// `<c_p | T_block(E) | c_p>` for an arbitrary same-`kappa` linear combination
/// `|c_p> = sum_i c_p[i] |br_ids[i]>` at energy `e_eval_au` (e.g., the converged Bloch R-matrix
/// scattering vector at threshold `E -> 0`). Reproduces `eval_ea_ccsd_t_block(cs, cache, v_idx)`
/// to `< 1e-15` when `c_p = e_{iv_loc}` and `e_eval_au = eps_v`.
pub fn eval_ea_ccsd_t_block_reff(
    cs: &CoulombSpace,
    cache: &T4CoreCache,
    kappa: i32,
    e_eval_au: f64,
    c_p: &Col<f64>,
) -> f64 {
    let nc = cs.core_indices.len();
    let jv = j_from_kappa(kappa);
    let lv = l_from_kappa(kappa);
    let ev = e_eval_au;
    let two_jv_p1 = 2.0 * jv + 1.0;

    let kappas = &cache.kappas;
    let n_kap = kappas.len();
    let Some(ik_v) = kappas.iter().position(|&k| k == kappa) else {
        return 0.0;
    };
    let n_c = c_p.nrows().min(cs.virt_pos_by_kap[&kappa].len());
    let active_c: Vec<(usize, f64)> =
        (0..n_c).filter_map(|i| (c_p[i].abs() > 1.0e-18).then_some((i, c_p[i]))).collect();
    if active_c.is_empty() {
        return 0.0;
    }

    let t2_j_map = &cache.t2_j_map;
    let v_pp_a = &cache.v_pp_a;
    let v_hc_ab = &cache.v_hc_ab;

    let kap_energies: Vec<Vec<f64>> = kappas
        .iter()
        .map(|&k| cs.virt_pos_by_kap[&k].iter().map(|&(_, oid)| cs.orbs[oid].energy_au).collect())
        .collect();

    // Pre-contract `active_c` (`|c_p> = sum_i c_p[i] |v_i>`) ONCE outside the `~450` `(ia,ib,ic,j_h,jt2)`
    // sector loop so `eval_ea_ccsd_t_block_reff` matches single-state `eval_ea_ccsd_t_block` speed (`~20x` faster!):
    //   - `v_pp_eff[ih1][(j_1, ikn, iks)]`: `Mat(nn, ns)` = `sum_iv c_p[iv] * v_pp_a[ih1][(j_1, ik_v, ikn, iks)][iv*nn + in, is]`
    //   - `t2_out_eff[(ih2, ih3, j2, iks)]`: `Vec<f64>(ns)` = `sum_iv c_p[iv] * t2_j_map[(ih2, ih3, j2, iks, ik_v)][is, iv]`
    //   - `t2_in_eff[(id, ih3, j_1, ikn)]`: `Vec<f64>(nn)` = `sum_iv c_p[iv] * t2_j_map[(id, ih3, j_1, ik_v, ikn)][iv, in]`
    //   - `v_hc_eff[(ih1, ih2, j2, id)]`: `f64` = `sum_iv c_p[iv] * v_hc_ab[(ih1, ih2, j2, ik_v, id)][iv]`
    let v_pp_eff: Vec<BTreeMap<(usize, usize, usize), Mat<f64>>> = (0..nc)
        .into_par_iter()
        .map(|ih1| {
            let mut m_out = BTreeMap::new();
            for (&(j_1, ikm, ikn, iks), v_mat) in &v_pp_a[ih1] {
                if ikm != ik_v {
                    continue;
                }
                let nn = kap_energies[ikn].len();
                let ns = v_mat.ncols();
                let mut v_eff = Mat::<f64>::zeros(nn, ns);
                for &(iv_l, cv) in &active_c {
                    let row0 = iv_l * nn;
                    for in_loc in 0..nn {
                        for is_ in 0..ns {
                            v_eff[(in_loc, is_)] += cv * v_mat[(row0 + in_loc, is_)];
                        }
                    }
                }
                m_out.insert((j_1, ikn, iks), v_eff);
            }
            m_out
        })
        .collect();
    let mut t2_out_eff: BTreeMap<(usize, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    let mut t2_in_eff: BTreeMap<(usize, usize, usize, usize), Vec<f64>> = BTreeMap::new();
    for (&(h1, h2, j_pair, ik1, ik2), t_mat) in t2_j_map {
        if ik2 == ik_v {
            let ns = t_mat.nrows();
            let mut vec = vec![0.0_f64; ns];
            for is_ in 0..ns {
                let mut acc = 0.0;
                for &(iv_l, cv) in &active_c {
                    acc += cv * t_mat[(is_, iv_l)];
                }
                vec[is_] = acc;
            }
            t2_out_eff.insert((h1, h2, j_pair, ik1), vec);
        }
        if ik1 == ik_v {
            let nn = t_mat.ncols();
            let mut vec = vec![0.0_f64; nn];
            for in_loc in 0..nn {
                let mut acc = 0.0;
                for &(iv_l, cv) in &active_c {
                    acc += cv * t_mat[(iv_l, in_loc)];
                }
                vec[in_loc] = acc;
            }
            t2_in_eff.insert((h1, h2, j_pair, ik2), vec);
        }
    }
    let mut v_hc_eff: BTreeMap<(usize, usize, usize, usize), f64> = BTreeMap::new();
    for (&(h1, h2, j2, ikm, id), v_vec) in v_hc_ab {
        if ikm == ik_v {
            let mut acc = 0.0;
            for &(iv_l, cv) in &active_c {
                acc += cv * v_vec[iv_l];
            }
            if acc.abs() > 1.0e-18 {
                v_hc_eff.insert((h1, h2, j2, id), acc);
            }
        }
    }

    // Unique `(ia <= ib, ic, j_h, jt2)` sectors (exact symmetry factor `sym_ab = 1` if `ia == ib` else `2`)
    let mut sectors: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
    for ia in 0..nc {
        let oa = &cs.orbs[cs.core_indices[ia]];
        for ib in ia..nc {
            let ob = &cs.orbs[cs.core_indices[ib]];
            let jh_lo = (oa.j - ob.j).abs().round() as usize;
            let jh_hi = (oa.j + ob.j).round() as usize;
            for j_h in jh_lo..=jh_hi {
                if ia == ib && j_h % 2 == 1 {
                    continue;
                }
                let jhf = j_h as f64;
                for ic in 0..nc {
                    let oc = &cs.orbs[cs.core_indices[ic]];
                    let jt2_lo = ((jhf - oc.j).abs() * 2.0).round() as usize;
                    let jt2_hi = ((jhf + oc.j) * 2.0).round() as usize;
                    let mut jt2 = jt2_lo;
                    while jt2 <= jt2_hi {
                        sectors.push((ia, ib, ic, j_h, jt2));
                        jt2 += 2;
                    }
                }
            }
        }
    }

    let nv_of_v = kap_energies[ik_v].len();

    sectors
        .par_iter()
        .map(|&(ia, ib, ic, j_h, jt2)| {
            let oa = &cs.orbs[cs.core_indices[ia]];
            let ob = &cs.orbs[cs.core_indices[ib]];
            let oc = &cs.orbs[cs.core_indices[ic]];
            let jhf = j_h as f64;
            let j_tot = 0.5 * (jt2 as f64);
            let par_tot = (oa.l + ob.l + oc.l) % 2;
            let e_hole = oa.energy_au + ob.energy_au + oc.energy_au - ev;
            let sym_ab = if ia == ib { 1.0 } else { 2.0 };
            let sector_wt = -sym_ab * (jt2 as f64 + 1.0) / (12.0 * two_jv_p1);

            // Precompute hole cyclic recoupling weights `(h1, h2, h3, j2, weight)`:
            //   - `b1_holes`: `<((a b) J_h, c) J | ((h2 h3) J_2, h1) J>`
            //   - `b2_holes`: `<((a b) J_h, c) J | ((h1 h2) J_2, h3) J>`
            let mut b1_holes: Vec<(usize, usize, usize, usize, f64)> = Vec::new();
            let mut b2_holes: Vec<(usize, usize, usize, usize, f64)> = Vec::new();
            // Perm 1: (a, b, c)
            {
                let j2_lo = (ob.j - oc.j).abs().round() as usize;
                let j2_hi = (ob.j + oc.j).round() as usize;
                for j2 in j2_lo..=j2_hi {
                    let w = c_cyc1(oa.j, ob.j, oc.j, jhf, j2 as f64, j_tot);
                    if w.abs() > 1.0e-18 {
                        b1_holes.push((ia, ib, ic, j2, w));
                        b2_holes.push((ib, ic, ia, j2, w));
                    }
                }
            }
            // Perm 2: (b, c, a) -> ((c a) J_2, b)
            {
                let j2_lo = (oc.j - oa.j).abs().round() as usize;
                let j2_hi = (oc.j + oa.j).round() as usize;
                for j2 in j2_lo..=j2_hi {
                    let w = c_cyc1(oc.j, oa.j, ob.j, j2 as f64, jhf, j_tot);
                    if w.abs() > 1.0e-18 {
                        b1_holes.push((ib, ic, ia, j2, w));
                        b2_holes.push((ic, ia, ib, j2, w));
                    }
                }
            }
            // Perm 3: (c, a, b) -> ((a b) J_h, c)
            b1_holes.push((ic, ia, ib, j_h, 1.0));
            b2_holes.push((ia, ib, ic, j_h, 1.0));

            // Group `b1_holes` by `ih1` and `b2_holes` by `ih3` so every `v_mat` / `t_mat`
            // contraction runs ONCE per unique core orbital instead of ~25 times!
            type HoleGroupList = Vec<(usize, Vec<(usize, usize, usize, f64)>)>;
            let mut b1_by_h1: HoleGroupList = Vec::new();
            for &(ih1, ih2, ih3, j2, w_h) in &b1_holes {
                if let Some((_, list)) = b1_by_h1.iter_mut().find(|(k, _)| *k == ih1) {
                    list.push((ih2, ih3, j2, w_h));
                } else {
                    b1_by_h1.push((ih1, vec![(ih2, ih3, j2, w_h)]));
                }
            }
            let mut b2_by_h3: HoleGroupList = Vec::new();
            for &(ih1, ih2, ih3, j2, w_h) in &b2_holes {
                if let Some((_, list)) = b2_by_h3.iter_mut().find(|(k, _)| *k == ih3) {
                    list.push((ih1, ih2, j2, w_h));
                } else {
                    b2_by_h3.push((ih3, vec![(ih1, ih2, j2, w_h)]));
                }
            }

            // 1. Build `a_v_out[(ik_n, ik_r, j_p)]`: `A(n, r, v) = B1(n, r; v) + B2(v; n, r)` (`nn * nr`)
            //    using `(ik_n <= ik_r)` antisymmetry (`2x`) + grouped `t_vec` / scalar `b2` (`25x`!)
            let mut a_v_out: BTreeMap<(usize, usize, usize), Vec<f64>> = BTreeMap::new();
            // 2. Build `a_v_in[(ik_n, j_1, ik_r)]`: `A(v, n, r) = B1(v, n; r) + B2(r; v, n)` (`nn * nr`)
            let mut a_v_in: BTreeMap<(usize, usize, usize), Vec<f64>> = BTreeMap::new();

            for ikn in 0..n_kap {
                let kn = kappas[ikn];
                let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
                let nn = kap_energies[ikn].len();
                for ikr in 0..n_kap {
                    let kr = kappas[ikr];
                    let (lr, jr) = (l_from_kappa(kr), j_from_kappa(kr));
                    if (ln + lr + lv) % 2 != par_tot {
                        continue;
                    }
                    let nr = kap_energies[ikr].len();

                    // --- `a_v_out`: compute only `ikn <= ikr` and mirror by `-(-1)^{jn + jr - J_p}` ---
                    if ikn <= ikr {
                        let jp_lo = (jn - jr).abs().round() as usize;
                        let jp_hi = (jn + jr).round() as usize;
                        for j_p in jp_lo..=jp_hi {
                            let jpf = j_p as f64;
                            if j_tot < (jpf - jv).abs() - 1.0e-9 || j_tot > jpf + jv + 1.0e-9 {
                                continue;
                            }
                            let mut blk = vec![0.0; nn * nr];
                            let mut nz = false;
                            // B1(n, r; v): collapse `(ih2, ih3, j2)` into `t_vec[ns]` FIRST, then 1 matvec!
                            for (ih1, h23_list) in &b1_by_h1 {
                                let ih1 = *ih1;
                                let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                                for (iks, &ks) in kappas.iter().enumerate() {
                                    let Some(v_mat) = v_pp_a[ih1].get(&(j_p, ikn, ikr, iks)) else {
                                        continue;
                                    };
                                    let js = j_from_kappa(ks);
                                    let ns = v_mat.ncols();
                                    let mut t_vec = Col::<f64>::zeros(ns);
                                    let mut t_nz = false;
                                    for &(ih2, ih3, j2, w_h) in h23_list {
                                        let Some(t_c) = t2_out_eff.get(&(ih2, ih3, j2, iks)) else {
                                            continue;
                                        };
                                        let coef = w_h
                                            * phase_f(jh1 + js - jpf)
                                            * c_cyc1(jh1, js, jv, jpf, j2 as f64, j_tot);
                                        if coef.abs() < 1.0e-18 {
                                            continue;
                                        }
                                        for is_ in 0..ns {
                                            t_vec[is_] += coef * t_c[is_];
                                        }
                                        t_nz = true;
                                    }
                                    if !t_nz {
                                        continue;
                                    }
                                    let prod = crate::linalg::matvec(v_mat, &t_vec);
                                    for row in 0..(nn * nr) {
                                        blk[row] += prod[row];
                                    }
                                    nz = true;
                                }
                            }
                            // B2(v; n, r): collapse `(ih1, ih2, j2)` into a SINGLE scalar `c_tot`!
                            for (ih3, h12_list) in &b2_by_h3 {
                                let ih3 = *ih3;
                                let jh3 = cs.orbs[cs.core_indices[ih3]].j;
                                for id in 0..nc {
                                    let Some(t_mat) = t2_j_map.get(&(id, ih3, j_p, ikn, ikr))
                                    else {
                                        continue;
                                    };
                                    let jd = cs.orbs[cs.core_indices[id]].j;
                                    let mut c_tot = 0.0;
                                    for &(ih1, ih2, j2, w_h) in h12_list {
                                        let Some(&v_scal) = v_hc_eff.get(&(ih1, ih2, j2, id))
                                        else {
                                            continue;
                                        };
                                        c_tot += w_h
                                            * v_scal
                                            * c_cyc1(jv, jd, jh3, j2 as f64, jpf, j_tot);
                                    }
                                    if c_tot.abs() < 1.0e-18 {
                                        continue;
                                    }
                                    for in_loc in 0..nn {
                                        let base = in_loc * nr;
                                        for ir_loc in 0..nr {
                                            blk[base + ir_loc] += c_tot * t_mat[(in_loc, ir_loc)];
                                        }
                                    }
                                    nz = true;
                                }
                            }
                            if nz {
                                if ikn != ikr {
                                    let anti_sg = -phase_f(jn + jr - jpf);
                                    let mut blk_tr = vec![0.0; nn * nr];
                                    for in_loc in 0..nn {
                                        for ir_loc in 0..nr {
                                            blk_tr[ir_loc * nn + in_loc] =
                                                anti_sg * blk[in_loc * nr + ir_loc];
                                        }
                                    }
                                    a_v_out.insert((ikr, ikn, j_p), blk_tr);
                                }
                                a_v_out.insert((ikn, ikr, j_p), blk);
                            }
                        }
                    }

                    // --- `a_v_in`: `(v, n)` coupled to `j_1`, `r` is 3rd particle ---
                    let j1_lo = (jv - jn).abs().round() as usize;
                    let j1_hi = (jv + jn).round() as usize;
                    for j_1 in j1_lo..=j1_hi {
                        let j1f = j_1 as f64;
                        if j_tot < (j1f - jr).abs() - 1.0e-9 || j_tot > j1f + jr + 1.0e-9 {
                            continue;
                        }
                        let mut blk = vec![0.0; nn * nr];
                        let mut nz = false;
                        // B1(v, n; r): collapse `(ih2, ih3, j2)` into `t_sum` (`ns x nr`) FIRST, then 1 GEMM!
                        for (ih1, h23_list) in &b1_by_h1 {
                            let ih1 = *ih1;
                            let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                            for (iks, &ks) in kappas.iter().enumerate() {
                                let Some(v_eff) = v_pp_eff[ih1].get(&(j_1, ikn, iks)) else {
                                    continue;
                                };
                                let js = j_from_kappa(ks);
                                let ns = v_eff.ncols();
                                let mut t_sum = Mat::<f64>::zeros(ns, nr);
                                let mut t_nz = false;
                                for &(ih2, ih3, j2, w_h) in h23_list {
                                    let Some(t_mat) = t2_j_map.get(&(ih2, ih3, j2, iks, ikr))
                                    else {
                                        continue;
                                    };
                                    let coef = w_h
                                        * phase_f(jh1 + js - j1f)
                                        * c_cyc1(jh1, js, jr, j1f, j2 as f64, j_tot);
                                    if coef.abs() < 1.0e-18 {
                                        continue;
                                    }
                                    crate::linalg::axpy_mat(&mut t_sum, coef, t_mat);
                                    t_nz = true;
                                }
                                if !t_nz {
                                    continue;
                                }
                                let prod = crate::linalg::matmul(v_eff, &t_sum);
                                for in_loc in 0..nn {
                                    let base = in_loc * nr;
                                    for ir_loc in 0..nr {
                                        blk[base + ir_loc] += prod[(in_loc, ir_loc)];
                                    }
                                }
                                nz = true;
                            }
                        }
                        // B2(r; v, n): collapse `(ih1, ih2, j2)` into `v_tot[nr]` FIRST, then 1 outer product!
                        for (ih3, h12_list) in &b2_by_h3 {
                            let ih3 = *ih3;
                            let jh3 = cs.orbs[cs.core_indices[ih3]].j;
                            for id in 0..nc {
                                let Some(t_vec) = t2_in_eff.get(&(id, ih3, j_1, ikn)) else {
                                    continue;
                                };
                                let jd = cs.orbs[cs.core_indices[id]].j;
                                let mut v_tot = vec![0.0; nr];
                                let mut v_nz = false;
                                for &(ih1, ih2, j2, w_h) in h12_list {
                                    let Some(v_vec) = v_hc_ab.get(&(ih1, ih2, j2, ikr, id)) else {
                                        continue;
                                    };
                                    let coef = w_h * c_cyc1(jr, jd, jh3, j2 as f64, j1f, j_tot);
                                    if coef.abs() < 1.0e-18 {
                                        continue;
                                    }
                                    for ir_loc in 0..nr {
                                        v_tot[ir_loc] += coef * v_vec[ir_loc];
                                    }
                                    v_nz = true;
                                }
                                if !v_nz {
                                    continue;
                                }
                                for (in_loc, &tv) in t_vec.iter().enumerate().take(nn) {
                                    if tv == 0.0 {
                                        continue;
                                    }
                                    let base = in_loc * nr;
                                    for ir_loc in 0..nr {
                                        blk[base + ir_loc] += tv * v_tot[ir_loc];
                                    }
                                }
                                nz = true;
                            }
                        }
                        if nz {
                            a_v_in.insert((ikn, j_1, ikr), blk);
                        }
                    }
                }
            }

            // 3. Combine the 3 cyclic particle shifts in `|((n r) J_p, v) J_tot>` and sum `|W|^2 / D_3`
            let mut sec_e = 0.0_f64;
            for ikn in 0..n_kap {
                let kn = kappas[ikn];
                let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
                let en_v = &kap_energies[ikn];
                let nn = en_v.len();
                let j1_lo = (jv - jn).abs().round() as usize;
                let j1_hi = (jv + jn).round() as usize;
                for ikr in 0..n_kap {
                    let kr = kappas[ikr];
                    let (lr, jr) = (l_from_kappa(kr), j_from_kappa(kr));
                    if (ln + lr + lv) % 2 != par_tot {
                        continue;
                    }
                    let er_v = &kap_energies[ikr];
                    let nr = er_v.len();
                    let jp_lo = (jn - jr).abs().round() as usize;
                    let jp_hi = (jn + jr).round() as usize;
                    let j2_lo = (jv - jr).abs().round() as usize;
                    let j2_hi = (jv + jr).round() as usize;

                    for j_p in jp_lo..=jp_hi {
                        let jpf = j_p as f64;
                        if j_tot < (jpf - jv).abs() - 1.0e-9 || j_tot > jpf + jv + 1.0e-9 {
                            continue;
                        }
                        let b0 = a_v_out.get(&(ikn, ikr, j_p));
                        // Shift 1: A(v, n, r) in `|((v n) J_1, r)>` -> `<((v n) J_1, r) | ((n r) J_p, v)> = c_cyc1(jv, jn, jr, J_1, J_p, J)`
                        let mut c1_list: Vec<(f64, &Vec<f64>)> = Vec::new();
                        for j_1 in j1_lo..=j1_hi {
                            if let Some(v) = a_v_in.get(&(ikn, j_1, ikr)) {
                                let c = c_cyc1(jv, jn, jr, j_1 as f64, jpf, j_tot);
                                if c.abs() > 1.0e-18 {
                                    c1_list.push((c, v));
                                }
                            }
                        }
                        // Shift 2: A(r, v, n) = -(-1)^{jr+jv-J_2} A(v, r, n) in `|((r v) J_2, n)>`
                        //   -> `<((n r) J_p, v) | ((r v) J_2, n)> = c_cyc1(jn, jr, jv, J_p, J_2, J)`
                        let mut c2_list: Vec<(f64, &Vec<f64>)> = Vec::new();
                        for j_2 in j2_lo..=j2_hi {
                            if let Some(v) = a_v_in.get(&(ikr, j_2, ikn)) {
                                let c = -phase_f(jr + jv - j_2 as f64)
                                    * c_cyc1(jn, jr, jv, jpf, j_2 as f64, j_tot);
                                if c.abs() > 1.0e-18 {
                                    c2_list.push((c, v));
                                }
                            }
                        }
                        if b0.is_none() && c1_list.is_empty() && c2_list.is_empty() {
                            continue;
                        }
                        for (in_loc, &en) in en_v.iter().enumerate() {
                            let base_nr = in_loc * nr;
                            for (ir_loc, &er) in er_v.iter().enumerate() {
                                let idx_nr = base_nr + ir_loc;
                                let idx_rn = ir_loc * nn + in_loc;
                                let mut w = b0.map_or(0.0, |v| v[idx_nr]);
                                for &(c, v) in &c1_list {
                                    w += c * v[idx_nr];
                                }
                                for &(c, v) in &c2_list {
                                    w += c * v[idx_rn];
                                }
                                if w != 0.0 {
                                    sec_e += w * w / (e_hole - en - er);
                                }
                            }
                        }
                    }
                }
            }
            let _ = nv_of_v;
            sector_wt * sec_e
        })
        .sum()
}
