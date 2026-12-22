//! Exact analytic spherical `J`-coupled `EA-EOM-CCSD(T)(a)*` triples relaxation for
//! one-body rank-`K` (`K = 1, 2`) even-parity expectation values (M1 hyperfine `A`, Lande `g_J`,
//! E2 hyperfine `B`).
//!
//! Computes `star`, `norm_3 = <L_3|R_3>`, the biorthogonal `SD` Lagrange gradients
//! `(rhs_r, rhs_l)`, the projected responses `(delta_r, delta_l)` solving
//! `(H_SD - E_v) delta_r = -Q_v rhs_r` and `(H_SD^T - E_v) delta_l = -Q_v^T rhs_l`,
//! and the reduced `3p2h` one-body transition densities
//! (`gamma_pp`, `gamma_hh`, `gamma_ov`, `gamma_vo`) for `K = 1, 2` in a single pass.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{ensure, Result};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::ea_spherical::{
    build_ea_intermediates, build_v_pp_linear_comb_gemm, c_cyc1, scatter_t3_all_perms, unnorm_g,
    unnorm_oovv, unpack_ea_doubles, EaCoreTriples, FlatTripleBlocks, ValHcVecMap, ValPairMap,
    VppMap,
};
use crate::angular::{hat, phase_f, wigner6j};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::ea::{EaHProduct, EaHRows, EaHamiltonian, EaRoot};
use crate::dcb::cc::sector_2p2h::Sector;
use crate::dcb::cc::solver;
use crate::dcb::cc::tensor::{lift, pair_norm, triangle};

/// Exact reduced `EA-EOM-CCSD(T)(a)*` triples relaxation bundle for one attached root.
pub(in crate::dcb::cc) struct EaTriplesRelaxation {
    pub(in crate::dcb::cc) star: f64,
    pub(in crate::dcb::cc) ground_direct: f64,
    pub(in crate::dcb::cc) ground_relax: f64,
    pub(in crate::dcb::cc) norm_3: f64,
    #[cfg(test)]
    pub(in crate::dcb::cc) rhs_r_star: Vec<f64>,
    #[cfg(test)]
    pub(in crate::dcb::cc) rhs_l_star: Vec<f64>,
    #[cfg(test)]
    pub(in crate::dcb::cc) rhs_r_direct: Vec<f64>,
    #[cfg(test)]
    pub(in crate::dcb::cc) rhs_l_direct: Vec<f64>,
    #[cfg(test)]
    pub(in crate::dcb::cc) rhs_r_relax: Vec<f64>,
    #[cfg(test)]
    pub(in crate::dcb::cc) rhs_l_relax: Vec<f64>,
    pub(in crate::dcb::cc) delta_r: Vec<f64>,
    pub(in crate::dcb::cc) delta_l: Vec<f64>,
    /// Reduced `<L_3 || [a_p^+ a_q]_K || R_3>` (`n_orbs x n_orbs`, row=p, col=q) for `K = 1, 2`.
    pub(in crate::dcb::cc) gamma_3p2h_pp: [Vec<f64>; 2],
    /// Reduced `<L_3 || [a_i^+ a_j]_K || R_3>` (`n_orbs x n_orbs`, row=i, col=j) for `K = 1, 2`.
    pub(in crate::dcb::cc) gamma_3p2h_hh: [Vec<f64>; 2],
    /// Reduced `<L_2 || [a_i^+ a_a]_K || R_3>` (`n_orbs x n_orbs`, row=i, col=a) for `K = 1, 2`.
    pub(in crate::dcb::cc) gamma_3p2h_ov: [Vec<f64>; 2],
    /// Reduced `<L_3 || [a_a^+ a_i]_K || R_2>` (`n_orbs x n_orbs`, row=a, col=i) for `K = 1, 2`.
    pub(in crate::dcb::cc) gamma_3p2h_vo: [Vec<f64>; 2],
}

impl EaTriplesRelaxation {
    /// Contract the `3p2h` reduced density matrices against bare `(pp, hh)` and `T_1`-dressed
    /// `(ov, vo)` reduced one-body operator matrices (`n_orbs x n_orbs`, row=p, col=q) for `rank` = 1 or 2.
    pub(in crate::dcb::cc) fn contract_3p2h(
        &self,
        rank: usize,
        bare: &[f64],
        dressed: &Mat<f64>,
    ) -> f64 {
        let idx = rank - 1;
        let n = dressed.nrows();
        let dot_bare = |g: &[f64]| g.iter().zip(bare).map(|(a, b)| a * b).sum::<f64>();
        let dot_dressed = |g: &[f64]| {
            let mut acc = 0.0;
            for p in 0..n {
                let row = &g[p * n..(p + 1) * n];
                for q in 0..n {
                    acc += row[q] * dressed[(p, q)];
                }
            }
            acc
        };
        dot_bare(&self.gamma_3p2h_pp[idx])
            + dot_bare(&self.gamma_3p2h_hh[idx])
            + dot_dressed(&self.gamma_3p2h_ov[idx])
            + dot_dressed(&self.gamma_3p2h_vo[idx])
    }
}

/// Convert `ValPairMap` back into packed `EA` doubles vector (exact inverse of `unpack_ea_doubles`).
fn pack_ea_doubles(
    cs: &crate::dcb::all_order::CoulombSpace,
    kappas: &[i32],
    kap_orbs: &[Vec<usize>],
    core_pos: &[usize],
    sector: &EaHamiltonian<'_>,
    map: &ValPairMap,
    out: &mut [f64],
) {
    let jv = j_from_kappa(sector.kappa);
    let hat_jv = hat(jv);
    let n1 = sector.singles.len();
    for (idx, p) in sector.pairs.iter().enumerate() {
        let ib = core_pos[p.i];
        let j_pair = p.jp;
        let ji = cs.orbs[p.i].j;
        let fac = phase_f(j_pair as f64 + ji - jv + 1.0) * hat_jv
            / (hat(j_pair as f64) * pair_norm(p.a, p.b));
        let iks = kappas.iter().position(|&k| k == cs.orbs[p.a].kappa).unwrap();
        let ikr = kappas.iter().position(|&k| k == cs.orbs[p.b].kappa).unwrap();
        let is_ = kap_orbs[iks].iter().position(|&o| o == p.a).unwrap();
        let ir = kap_orbs[ikr].iter().position(|&o| o == p.b).unwrap();
        let mut val = 0.0;
        if let Some(m) = map.get(&(ib, j_pair, iks, ikr)) {
            val += m[(is_, ir)];
        }
        if p.a != p.b {
            if let Some(m) = map.get(&(ib, j_pair, ikr, iks)) {
                let ex = -phase_f(cs.orbs[p.a].j + cs.orbs[p.b].j - j_pair as f64);
                val += ex * m[(ir, is_)];
            }
        }
        out[n1 + idx] += fac * val;
    }
}

/// Evaluate exact `rhs_r_direct = ∂ground_direct/∂L_2` and `rhs_l_direct = ∂ground_direct/∂R_1`.
fn eval_ground_direct_grads(
    core: &EaCoreTriples,
    scalar: &Sector<'_>,
    sector: &EaHamiltonian<'_>,
    r1_active: &[(usize, f64)],
    l2_j: &ValPairMap,
) -> (Vec<f64>, Vec<f64>) {
    let dim = sector.dimension();
    let mut rhs_r_direct = vec![0.0_f64; dim];
    let mut rhs_l_direct = vec![0.0_f64; dim];
    let cs = scalar.space();
    let kappas = &core.kappas;
    let Some(ik_v) = kappas.iter().position(|&k| k == sector.kappa) else {
        return (rhs_r_direct, rhs_l_direct);
    };
    let jv = j_from_kappa(sector.kappa);
    let two_jv_p1 = 2.0 * jv + 1.0;
    let nv = core.kap_orbs[ik_v].len();
    let mut r1_vec = vec![0.0_f64; nv];
    for &(r_orb, rv) in r1_active {
        if let Some(iv) = core.kap_orbs[ik_v].iter().position(|&o| o == r_orb) {
            r1_vec[iv] += rv;
        }
    }
    let mut adj_l2: ValPairMap = ValPairMap::new();
    let mut adj_r1_kv = vec![0.0_f64; nv];

    // Routing 2 (`ap = 0, ah = 0`)
    for (idx, &s) in scalar.basis.singles.iter().enumerate() {
        let y1 = core.y1_core[idx];
        if y1 == 0.0 {
            continue;
        }
        let ic = core.core_pos[s.i];
        let jc = cs.orbs[s.i].j;
        let ikm = kappas.iter().position(|&k| k == cs.orbs[s.a].kappa).unwrap();
        let im = core.kap_orbs[ikm].iter().position(|&o| o == s.a).unwrap();
        let nm = core.kap_orbs[ikm].len();
        let jp_lo = (jv - jc).abs().round() as usize;
        let jp_hi = (jv + jc).round() as usize;
        for j_p in jp_lo..=jp_hi {
            let wt = y1 * (2 * j_p + 1) as f64 * phase_f(j_p as f64 + jc - jv + 1.0)
                / (hat(jc) * two_jv_p1);
            let l_mat_opt = l2_j.get(&(ic, j_p, ikm, ik_v));
            for ir in 0..nv {
                let rv = r1_vec[ir];
                if rv != 0.0 {
                    adj_l2.entry((ic, j_p, ikm, ik_v)).or_insert_with(|| Mat::zeros(nm, nv))
                        [(im, ir)] += wt * rv;
                }
                if let Some(l_mat) = l_mat_opt {
                    let lv = l_mat[(im, ir)];
                    if lv != 0.0 {
                        adj_r1_kv[ir] += wt * lv;
                    }
                }
            }
        }
    }

    // Routing 1 (`ap = 1, ah = 0`)
    for (&(ih3, j_p, ikm, ikn, y_ikv), y_blk) in &core.y2_core {
        if y_ikv != ik_v {
            continue;
        }
        let (nm, nn) = (core.kap_orbs[ikm].len(), core.kap_orbs[ikn].len());
        let l_mat_opt = l2_j.get(&(ih3, j_p, ikm, ikn));
        for im in 0..nm {
            for in_ in 0..nn {
                let base = (im * nn + in_) * nv;
                let mut dot_r = 0.0;
                for (iv, &rv) in r1_vec.iter().enumerate() {
                    if rv != 0.0 {
                        dot_r += rv * y_blk[base + iv];
                    }
                }
                if dot_r != 0.0 {
                    adj_l2.entry((ih3, j_p, ikm, ikn)).or_insert_with(|| Mat::zeros(nm, nn))
                        [(im, in_)] += dot_r;
                }
                if let Some(l_mat) = l_mat_opt {
                    let lv = l_mat[(im, in_)];
                    if lv != 0.0 {
                        for iv in 0..nv {
                            adj_r1_kv[iv] += lv * y_blk[base + iv];
                        }
                    }
                }
            }
        }
    }

    pack_ea_doubles(cs, kappas, &core.kap_orbs, &core.core_pos, sector, &adj_l2, &mut rhs_r_direct);
    for (idx, &orb) in sector.singles.iter().enumerate() {
        if let Some(pos) = core.kap_orbs[ik_v].iter().position(|&o| o == orb) {
            rhs_l_direct[idx] += adj_r1_kv[pos];
        }
    }
    (rhs_r_direct, rhs_l_direct)
}

/// Exact adjoint of `build_ea_intermediates`, mapping `(adj_i_pp, adj_i_ph)` back into
/// `(adj_r1, adj_r2_j)`.
#[allow(clippy::too_many_arguments)]
fn adj_ea_intermediates(
    sector: &EaHamiltonian<'_>,
    core: &EaCoreTriples,
    adj_i_pp: &VppMap,
    adj_i_ph: &ValHcVecMap,
    adj_r1: &mut [f64],
    adj_r2_j: &mut ValPairMap,
) {
    let h = &sector.hbar;
    let cs = h.cs;
    let nc = cs.core_indices.len();
    let kappas = &core.kappas;
    let n_kap = kappas.len();
    let jv = j_from_kappa(sector.kappa);
    let lv = l_from_kappa(sector.kappa);
    let k_max = ((jv + kappas.iter().map(|&k| j_from_kappa(k)).fold(0.0_f64, f64::max)).round()
        as usize)
        .max(core.j_pair_max);

    let mut adj_r2_ph: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = BTreeMap::new();

    // 1. Adjoint of `I_pp`: `W_vv_vv * R1`
    if !adj_i_pp.is_empty() {
        for (idx, &r_orb) in sector.singles.iter().enumerate() {
            let vpp = build_v_pp_linear_comb_gemm(
                cs,
                Some(&h.core.hbar.t1_coul),
                kappas,
                &core.b_vv_t1,
                core.j_pair_max,
                &[(r_orb, 1.0)],
                true,
            );
            let mut acc = 0.0;
            for (key, a_mat) in adj_i_pp {
                let Some(v_mat) = vpp.get(key) else { continue };
                let (nr, nc_m) = (a_mat.nrows(), a_mat.ncols());
                for c in 0..nc_m {
                    for r in 0..nr {
                        acc += a_mat[(r, c)] * v_mat[(r, c)];
                    }
                }
            }
            adj_r1[idx] += acc;
        }
    }

    // 2. Adjoint of `I_pp`: `(G_oovv * R1) * T2`
    if !adj_i_pp.is_empty() {
        for ia in 0..nc {
            let a = cs.core_indices[ia];
            let oa = &cs.orbs[a];
            for ib in ia..nc {
                let b = cs.core_indices[ib];
                let ob = &cs.orbs[b];
                let sym = if ia == ib { 0.5 } else { 1.0 };
                let j_lo = (oa.j - ob.j).abs().round() as usize;
                let j_hi = (oa.j + ob.j).round() as usize;
                for j_p in j_lo..=j_hi {
                    if ia == ib && !j_p.is_multiple_of(2) {
                        continue;
                    }
                    let jf = j_p as f64;
                    for (iks, &ks) in kappas.iter().enumerate() {
                        let js = j_from_kappa(ks);
                        let ls = l_from_kappa(ks);
                        if (lv + ls) % 2 != (oa.l + ob.l) % 2
                            || jf < (jv - js).abs() - 1.0e-9
                            || jf > jv + js + 1.0e-9
                        {
                            continue;
                        }
                        let vs = &core.kap_orbs[iks];
                        let ns_k = vs.len();
                        let mut adj_gr1 = vec![0.0; ns_k];
                        let mut any = false;
                        for ikm in 0..n_kap {
                            let nm = core.kap_orbs[ikm].len();
                            for ikn in 0..n_kap {
                                let Some(a_mat) = adj_i_pp.get(&(j_p, ikm, ikn, iks)) else {
                                    continue;
                                };
                                let Some(t_mat) = core.t2_j.get(ia, ib, j_p, ikm, ikn) else {
                                    continue;
                                };
                                let nn = core.kap_orbs[ikn].len();
                                for im in 0..nm {
                                    for in_ in 0..nn {
                                        let tv = t_mat[(im, in_)];
                                        if tv != 0.0 {
                                            let row = im * nn + in_;
                                            for (is_, g) in adj_gr1.iter_mut().enumerate() {
                                                *g += tv * a_mat[(row, is_)];
                                            }
                                            any = true;
                                        }
                                    }
                                }
                            }
                        }
                        if !any {
                            continue;
                        }
                        for (idx, &r_orb) in sector.singles.iter().enumerate() {
                            let mut acc = 0.0;
                            for (is_, &s_id) in vs.iter().enumerate() {
                                let gv = adj_gr1[is_];
                                if gv != 0.0 {
                                    acc += gv * unnorm_oovv(h, j_p, a, b, r_orb, s_id);
                                }
                            }
                            adj_r1[idx] += sym * acc;
                        }
                    }
                }
            }
        }
    }

    // 3. Adjoint of `I_pp`: `down_pp * R2`
    if !adj_i_pp.is_empty() {
        let mut g_ph: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>> = BTreeMap::new();
        for ia_c in 0..nc {
            let ji = cs.orbs[cs.core_indices[ia_c]].j;
            let dpp = &core.down_pp_a[ia_c];
            for j2 in 0..=core.j_pair_max {
                let j2f = j2 as f64;
                for ikm in 0..n_kap {
                    let jm = j_from_kappa(kappas[ikm]);
                    let nm = core.kap_orbs[ikm].len();
                    for ika in 0..n_kap {
                        let ja = j_from_kappa(kappas[ika]);
                        let na = core.kap_orbs[ika].len();
                        let k_lo = (ji - ja).abs().round() as usize;
                        let k_hi = (ji + ja).round() as usize;
                        for iks in 0..n_kap {
                            let Some(g_mat) = dpp.get(j2, ikm, ika, iks) else { continue };
                            let js = j_from_kappa(kappas[iks]);
                            let ns = g_mat.ncols();
                            let k_lo2 = k_lo.max((jm - js).abs().round() as usize);
                            let k_hi2 = k_hi.min((jm + js).round() as usize);
                            for k in k_lo2..=k_hi2 {
                                let w6 = wigner6j(js, ji, j2f, ja, jm, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt =
                                    -phase_f(jm + ja + j2f + k as f64) * (2 * j2 + 1) as f64 * w6;
                                let dst = g_ph
                                    .entry((k, iks, ikm, ika, ia_c))
                                    .or_insert_with(|| Mat::zeros(ns * nm, na));
                                for im in 0..nm {
                                    for ia_l in 0..na {
                                        let row_g = im * na + ia_l;
                                        for is_ in 0..ns {
                                            dst[(is_ * nm + im, ia_l)] += wt * g_mat[(row_g, is_)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // Build `adj_m_k(k, iks, ikm, ikn)` from `adj_i_pp`
        for k in 0..=k_max {
            let fac_k = (2 * k + 1) as f64;
            for iks in 0..n_kap {
                let ns = core.kap_orbs[iks].len();
                let js = j_from_kappa(kappas[iks]);
                for ikm in 0..n_kap {
                    let nm = core.kap_orbs[ikm].len();
                    let jm = j_from_kappa(kappas[ikm]);
                    for ikn in 0..n_kap {
                        let nn = core.kap_orbs[ikn].len();
                        let jn = j_from_kappa(kappas[ikn]);
                        let jp_lo = (js - jn).abs().round() as usize;
                        let jp_hi = (js + jn).round() as usize;
                        let mut adj_mk = Mat::<f64>::zeros(ns * nm, nn);
                        let mut any = false;
                        for j_p in jp_lo..=jp_hi {
                            let jpf = j_p as f64;
                            if jpf < (jm - jv).abs() - 1.0e-9 || jpf > jm + jv + 1.0e-9 {
                                continue;
                            }
                            let w6 = wigner6j(js, jn, jpf, jv, jm, k as f64);
                            if w6 == 0.0 {
                                continue;
                            }
                            let wt = -phase_f(jn + jv) * w6;
                            let ex = -phase_f(js + jn - jpf);
                            if let Some(a1) = adj_i_pp.get(&(j_p, iks, ikn, ikm)) {
                                for is_ in 0..ns {
                                    for im in 0..nm {
                                        let r_sm = is_ * nm + im;
                                        for in_ in 0..nn {
                                            adj_mk[(r_sm, in_)] += wt * a1[(is_ * nn + in_, im)];
                                        }
                                    }
                                }
                                any = true;
                            }
                            if let Some(a2) = adj_i_pp.get(&(j_p, ikn, iks, ikm)) {
                                for is_ in 0..ns {
                                    for im in 0..nm {
                                        let r_sm = is_ * nm + im;
                                        for in_ in 0..nn {
                                            adj_mk[(r_sm, in_)] +=
                                                ex * wt * a2[(in_ * ns + is_, im)];
                                        }
                                    }
                                }
                                any = true;
                            }
                        }
                        if !any {
                            continue;
                        }
                        for ia_c in 0..nc {
                            for ika in 0..n_kap {
                                let Some(gm) = g_ph.get(&(k, iks, ikm, ika, ia_c)) else {
                                    continue;
                                };
                                let na = core.kap_orbs[ika].len();
                                let dst = adj_r2_ph
                                    .entry((k, ikn, ika, ia_c))
                                    .or_insert_with(|| Mat::zeros(nn, na));
                                for r in 0..ns * nm {
                                    for in_ in 0..nn {
                                        let am = fac_k * adj_mk[(r, in_)];
                                        if am != 0.0 {
                                            for ia_l in 0..na {
                                                dst[(in_, ia_l)] += am * gm[(r, ia_l)];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4a. Adjoint of `I_ph`: `W_ov_ov * R1`
    for (&(ia, j2, ikm, ic), a_vec) in adj_i_ph {
        let a = cs.core_indices[ia];
        let c = cs.core_indices[ic];
        for (im, &av) in a_vec.iter().enumerate() {
            if av == 0.0 {
                continue;
            }
            let m_id = core.kap_orbs[ikm][im];
            for (idx, &r_orb) in sector.singles.iter().enumerate() {
                adj_r1[idx] += av * unnorm_g(h, j2, m_id, c, r_orb, a);
            }
        }
    }

    // 4b. Adjoint of `I_ph`: `down_pp * R2`
    for (&(ia, j_p, ikm, ic), a_vec) in adj_i_ph {
        for ika in 0..n_kap {
            let na = core.kap_orbs[ika].len();
            for ikb in 0..n_kap {
                let Some(g_mat) = core.down_pp_a[ic].get(j_p, ika, ikb, ikm) else {
                    continue;
                };
                let nb = core.kap_orbs[ikb].len();
                let dst = adj_r2_j.entry((ia, j_p, ika, ikb)).or_insert_with(|| Mat::zeros(na, nb));
                for (im, &av) in a_vec.iter().enumerate() {
                    let wt = 0.5 * av;
                    if wt == 0.0 {
                        continue;
                    }
                    for ia_l in 0..na {
                        for ib_l in 0..nb {
                            dst[(ia_l, ib_l)] += wt * g_mat[(ia_l * nb + ib_l, im)];
                        }
                    }
                }
            }
        }
    }

    // 4c. Adjoint of `I_ph`: `down_hh * R2`
    if !adj_i_ph.is_empty() {
        let mut ghh_ph: BTreeMap<(usize, usize, usize, usize, usize), Vec<f64>> = BTreeMap::new();
        for ic in 0..nc {
            let jc = cs.orbs[cs.core_indices[ic]].j;
            for ih in 0..nc {
                let jh = cs.orbs[cs.core_indices[ih]].j;
                let j_lo = (jc - jh).abs().round() as usize;
                let j_hi = (jc + jh).round().min(core.j_pair_max as f64) as usize;
                for j_p in j_lo..=j_hi {
                    let jpf = j_p as f64;
                    for ikb in 0..n_kap {
                        let jb = j_from_kappa(kappas[ikb]);
                        let k_lo_h = (jh - jb).abs().round() as usize;
                        let k_hi_h = (jh + jb).round() as usize;
                        for ia in 0..nc {
                            let Some(vec) = core.down_hc_ab.get(ic, ih, j_p, ikb, ia) else {
                                continue;
                            };
                            let ja = cs.orbs[cs.core_indices[ia]].j;
                            let nb = vec.len();
                            let k_lo = k_lo_h.max((jc - ja).abs().round() as usize);
                            let k_hi = k_hi_h.min((jc + ja).round() as usize);
                            for k in k_lo..=k_hi {
                                let w6 = wigner6j(jc, jh, jpf, jb, ja, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = (2 * j_p + 1) as f64
                                    * phase_f(jb + ja - jpf)
                                    * phase_f(jh + ja + jpf + k as f64)
                                    * phase_f(jb - jh)
                                    * w6;
                                let dst = ghh_ph
                                    .entry((k, ic, ia, ikb, ih))
                                    .or_insert_with(|| vec![0.0; nb]);
                                for ib_l in 0..nb {
                                    dst[ib_l] += wt * vec[ib_l];
                                }
                            }
                        }
                    }
                }
            }
        }
        for (&(ia, j2, ikm, ic), a_vec) in adj_i_ph {
            let jm = j_from_kappa(kappas[ikm]);
            let jc = cs.orbs[cs.core_indices[ic]].j;
            let ja = cs.orbs[cs.core_indices[ia]].j;
            let j2f = j2 as f64;
            let nm = a_vec.len();
            let k_lo = ((jc - ja).abs().max((jv - jm).abs())).round() as usize;
            let k_hi = ((jc + ja).min(jv + jm)).round() as usize;
            for k in k_lo..=k_hi {
                let w6 = wigner6j(jc, jm, j2f, jv, ja, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let wt = (2 * k + 1) as f64 * phase_f(jm + jv) * phase_f(jm + jc - j2f) * w6;
                for ih in 0..nc {
                    for ikb in 0..n_kap {
                        let Some(gv) = ghh_ph.get(&(k, ic, ia, ikb, ih)) else { continue };
                        let nb = gv.len();
                        let dst = adj_r2_ph
                            .entry((k, ikm, ikb, ih))
                            .or_insert_with(|| Mat::zeros(nm, nb));
                        for im in 0..nm {
                            let av = wt * a_vec[im];
                            if av != 0.0 {
                                for (ib_l, &g) in gv.iter().enumerate() {
                                    dst[(im, ib_l)] += av * g;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 4d. Adjoint of `I_ph`: `(G_oovv * R1) * T2`
    if !adj_i_ph.is_empty() {
        let mut t2_ph: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>> = BTreeMap::new();
        for ia in 0..nc {
            let ja = cs.orbs[cs.core_indices[ia]].j;
            for ih in 0..nc {
                let jh = cs.orbs[cs.core_indices[ih]].j;
                let j_lo = (ja - jh).abs().round() as usize;
                let j_hi = (ja + jh).round().min(core.j_pair_max as f64) as usize;
                for j_r in j_lo..=j_hi {
                    let jrf = j_r as f64;
                    for ikm in 0..n_kap {
                        let jm = j_from_kappa(kappas[ikm]);
                        let k_lo_m = (jm - ja).abs().round() as usize;
                        let k_hi_m = (jm + ja).round() as usize;
                        for ikb in 0..n_kap {
                            let Some(t_mat) = core.t2_j.get(ia, ih, j_r, ikm, ikb) else {
                                continue;
                            };
                            let jb = j_from_kappa(kappas[ikb]);
                            let (nm, nb) = (t_mat.nrows(), t_mat.ncols());
                            let k_lo = k_lo_m.max((jh - jb).abs().round() as usize);
                            let k_hi = k_hi_m.min((jh + jb).round() as usize);
                            for k in k_lo..=k_hi {
                                let w6 = wigner6j(jm, jb, jrf, jh, ja, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt =
                                    (2 * j_r + 1) as f64 * phase_f(jb + ja + jrf + k as f64) * w6;
                                let dst = t2_ph
                                    .entry((k, ikm, ia, ikb, ih))
                                    .or_insert_with(|| Mat::zeros(nm, nb));
                                for c in 0..nb {
                                    for r in 0..nm {
                                        dst[(r, c)] += wt * t_mat[(r, c)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut adj_gr1_ph: BTreeMap<(usize, usize, usize, usize), Vec<f64>> = BTreeMap::new();
        for (&(ia, j2, ikm, ic), a_vec) in adj_i_ph {
            let jm = j_from_kappa(kappas[ikm]);
            let jc = cs.orbs[cs.core_indices[ic]].j;
            let ja = cs.orbs[cs.core_indices[ia]].j;
            let j2f = j2 as f64;
            let nm = a_vec.len();
            let k_lo = ((jc - jv).abs().max((ja - jm).abs())).round() as usize;
            let k_hi = ((jc + jv).min(ja + jm)).round() as usize;
            for k in k_lo..=k_hi {
                let w6 = wigner6j(jc, jm, j2f, ja, jv, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let wt = (2 * k + 1) as f64
                    * phase_f(jm + ja)
                    * phase_f(jm + jc - j2f)
                    * phase_f(jv + ja - j2f)
                    * w6;
                for ih in 0..nc {
                    for ikb in 0..n_kap {
                        let Some(tm) = t2_ph.get(&(k, ikm, ia, ikb, ih)) else { continue };
                        let nb = tm.ncols();
                        let dst =
                            adj_gr1_ph.entry((k, ikb, ih, ic)).or_insert_with(|| vec![0.0; nb]);
                        for im in 0..nm {
                            let av = wt * a_vec[im];
                            if av != 0.0 {
                                for ib_l in 0..nb {
                                    dst[ib_l] += av * tm[(im, ib_l)];
                                }
                            }
                        }
                    }
                }
            }
        }
        for (&(k, ikb, ih, ic), gv) in &adj_gr1_ph {
            let jc = cs.orbs[cs.core_indices[ic]].j;
            let jh = cs.orbs[cs.core_indices[ih]].j;
            let jb = j_from_kappa(kappas[ikb]);
            let j_lo = (jc - jh).abs().round() as usize;
            let j_hi = (jc + jh).round() as usize;
            for j_p in j_lo..=j_hi {
                if ic == ih && !j_p.is_multiple_of(2) {
                    continue;
                }
                let jpf = j_p as f64;
                let w6 = wigner6j(jc, jh, jpf, jb, jv, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let wt = (2 * j_p + 1) as f64
                    * phase_f(jh + jv + jpf + k as f64)
                    * phase_f(jb - jh)
                    * w6;
                for (ib_l, &b_id) in core.kap_orbs[ikb].iter().enumerate() {
                    let g = wt * gv[ib_l];
                    if g == 0.0 {
                        continue;
                    }
                    for (idx, &r_orb) in sector.singles.iter().enumerate() {
                        adj_r1[idx] += g * unnorm_oovv(
                            h,
                            j_p,
                            cs.core_indices[ic],
                            cs.core_indices[ih],
                            r_orb,
                            b_id,
                        );
                    }
                }
            }
        }
    }

    // Back-project `adj_r2_ph` -> `adj_r2_j`
    for (&(k, ikn, ika, ia_c), a_mat) in &adj_r2_ph {
        let ji = cs.orbs[cs.core_indices[ia_c]].j;
        let jn = j_from_kappa(kappas[ikn]);
        let ja = j_from_kappa(kappas[ika]);
        let (nn, na) = (a_mat.nrows(), a_mat.ncols());
        let j2_lo = (jn - ja).abs().max((ji - jv).abs()).round() as usize;
        let j2_hi = (jn + ja).min(ji + jv).round() as usize;
        for j2 in j2_lo..=j2_hi {
            let j2f = j2 as f64;
            let w6 = wigner6j(jn, ja, j2f, ji, jv, k as f64);
            if w6 == 0.0 {
                continue;
            }
            let wt = phase_f(jv + ja + j2f + k as f64) * (2 * j2 + 1) as f64 * w6;
            let dst = adj_r2_j.entry((ia_c, j2, ikn, ika)).or_insert_with(|| Mat::zeros(nn, na));
            for c in 0..na {
                for r in 0..nn {
                    dst[(r, c)] += wt * a_mat[(r, c)];
                }
            }
        }
    }
}

/// Accumulate `gamma_ov[ih1, r]` = `<L_2 || [a_ih1^+ a_r]_K || R_3>` and
/// `gamma_vo[r, ih1]` = `<L_3 || [a_r^+ a_ih1]_K || R_2>` for a single `(ia <= ib, j_h, jt2)` block.
#[allow(clippy::too_many_arguments)]
fn accum_ov_vo_block(
    core: &EaCoreTriples,
    cs: &crate::dcb::all_order::CoulombSpace,
    jv: f64,
    sym_ab: f64,
    ab_perms: &[(usize, usize, f64)],
    j_h: usize,
    j_tot: f64,
    two_jt_p1: f64,
    s2_j: &ValPairMap,
    t_full: &FlatTripleBlocks,
    is_vo: bool,
    out: &mut [Vec<f64>; 2],
) {
    let n_orbs = cs.orbs.len();
    let jhf = j_h as f64;
    for &(ih1, ih2, pab) in ab_perms {
        let h1_id = cs.core_indices[ih1];
        let o1 = &cs.orbs[h1_id];
        let j1 = o1.j;
        let j2 = cs.orbs[cs.core_indices[ih2]].j;
        for (ikm, ikn, j_p, ikr, t_blk) in t_full.iter() {
            let Some(s_mat) = s2_j.get(&(ih2, j_p, ikm, ikn)) else { continue };
            let kr = core.kappas[ikr];
            let (lr, jr) = (l_from_kappa(kr), j_from_kappa(kr));
            if !(o1.l + lr).is_multiple_of(2) {
                continue;
            }
            let jpf = j_p as f64;
            let (nm, nn, nr) =
                (core.kap_orbs[ikm].len(), core.kap_orbs[ikn].len(), core.kap_orbs[ikr].len());
            // Dot `s_mat(m, n)` with `t_blk(m, n, r)` over `(m, n)`
            let mut dot_r = vec![0.0_f64; nr];
            let mut any = false;
            for im in 0..nm {
                for in_ in 0..nn {
                    let sv = s_mat[(im, in_)];
                    if sv != 0.0 {
                        let base = (im * nn + in_) * nr;
                        for ir in 0..nr {
                            dot_r[ir] += sv * t_blk[base + ir];
                        }
                        any = true;
                    }
                }
            }
            if !any {
                continue;
            }
            // Recouple `((mn)_jp, r)_jt` with `(h1, h2)_jh` -> `((mn)_jp, h2)_jv` + `(h1, r)_K`:
            // At K=0 (L4): `-pab * phase(j2 + jv - jpf) * c_cyc1(j1, j2, jv, jhf, jpf, j_tot)`
            let c_h = c_cyc1(j1, j2, jv, jhf, jpf, j_tot);
            let _ = c_h;
            for rank in 1..=2usize {
                let kf = rank as f64;
                if !triangle(j1, jr, kf) {
                    continue;
                }
                // Check exact recoupling of `((jp, r)_jt, (h1, h2)_jh)_jv` onto `((jp, h2)_jv, (h1, r)_K)_jv`:
                // Step 1: swap `(h1, h2)_jh -> (h2, h1)_jh`: `phase(j1 + j2 - jhf)`
                // Step 2: couple `(jp, r)_jt` and `(h2, h1)_jh` to `((jp, h2)_jv, (r, h1)_K)_jv` via 9j:
                //   Wait: at `K = 0`, `r == h1`, `jt` coupled to `jh` = `jv`!
                //   `hat(jt) * hat(jh) * hat(jv) * hat(K) * wigner9j(jp, r, jt, h2, h1, jh, jv, K, jv)`
                //   With `((r, h1)_K)` swapped to `((h1, r)_K)` (`phase(jr + j1 - K)`).
                //   And note for `EaTensor` normalization: `s_mat` has `hat(jv)` baked in, while
                //   `t_blk` is normalized per `eval_hole_group`!
                //   Verify at `K = 0`:
                //     `hat(jt)*hat(jh)*hat(jv)*1 * 9j(jp, r, jt, h2, r, jh, jv, 0, jv)`
                //     `= (-1)^{...} / hat(jv) * hat(jt) * hat(jh) * 6j(jp, r, jt, jh, jv, h2)`.
                //   Multiply by `base_wt / hat(jv)` (so `K=0` matches `L4` with `f_ov(h1, r) = z/hat(j1)`!).
                // Exact recoupling matching L4 at K = 0 and spin-orbital m-sums at K = 1, 2:
                let w9 = crate::angular::wigner9j(jpf, jr, j_tot, j2, j1, jhf, jv, kf, jv);
                if w9 == 0.0 {
                    continue;
                }
                let ang_ov = -pab
                    * (sym_ab * two_jt_p1 / 4.0)
                    * phase_f(jpf + jr - jv - jhf)
                    * (hat(jpf) * hat(jhf))
                    * w9;
                let ang = if is_vo { phase_f(j1 - jr) * ang_ov } else { ang_ov };
                if ang == 0.0 {
                    continue;
                }
                let mat = &mut out[rank - 1];
                for (ir, &r_id) in core.kap_orbs[ikr].iter().enumerate() {
                    let v = ang * dot_r[ir];
                    if v != 0.0 {
                        if is_vo {
                            mat[r_id * n_orbs + h1_id] += v;
                        } else {
                            mat[h1_id * n_orbs + r_id] += v;
                        }
                    }
                }
            }
        }
    }
}

/// Exact `P`-space scalar `dT_1` commutator projections:
/// `p_dt_r = P(dT_1 |R_1>)` (in `2p1h`) and `pt_dt_l = P^T(dT_1^T |L_2>)` (in `1p`).
fn projected_scalar_dt1(
    sector: &EaHamiltonian<'_>,
    scalar: &Sector<'_>,
    dt: &[f64],
    right: &[f64],
    left: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let cs = sector.hbar.cs;
    let n = cs.orbs.len();
    let mut x = Mat::zeros(n, n);
    for (s, &v) in scalar.basis.singles.iter().zip(dt) {
        x[(s.a, s.i)] = v;
    }
    let mut r1 = vec![0.0_f64; n];
    let mut single_pos: Vec<Option<usize>> = vec![None; n];
    for (idx, &p) in sector.singles.iter().enumerate() {
        r1[p] = right[idx];
        single_pos[p] = Some(idx);
    }
    let jv = j_from_kappa(sector.kappa);
    let coupling = 1.0 / hat(jv);
    let n1 = sector.singles.len();
    let dim = sector.dimension();
    let mut create = crate::dcb::cc::ea::Creation::new(0);
    let mut p_dt_r = vec![0.0_f64; dim];
    let mut pt_dt_l = vec![0.0_f64; dim];
    for (p_idx, p) in sector.pairs.iter().enumerate() {
        let lv = left[n1 + p_idx];
        let limit = if p.a == p.b { 1 } else { 2 };
        for &v in [p.a, p.b].iter().take(limit) {
            let elem = coupling * create.element(cs, jv, p, v, |a, i| x[(a, i)]);
            if elem == 0.0 {
                continue;
            }
            if r1[v] != 0.0 {
                p_dt_r[n1 + p_idx] += r1[v] * elem;
            }
            if lv != 0.0 {
                if let Some(v_idx) = single_pos[v] {
                    pt_dt_l[v_idx] += lv * elem;
                }
            }
        }
    }
    (p_dt_r, pt_dt_l)
}

/// Evaluate the exact `EaTriplesRelaxation` bundle for `root` on `sector`.
pub(in crate::dcb::cc) fn eval_ea_triples_relax<'a>(
    sector: &EaHamiltonian<'a>,
    core: &EaCoreTriples,
    scalar: &Sector<'a>,
    ea_rows: &Arc<EaHRows>,
    root: &EaRoot,
) -> Result<EaTriplesRelaxation> {
    let h = &sector.hbar;
    let cs = h.cs;
    let nc = cs.core_indices.len();
    let n_orbs = cs.orbs.len();
    let kappas = &core.kappas;
    let n_kap = kappas.len();
    let jv = j_from_kappa(sector.kappa);
    let lv = l_from_kappa(sector.kappa);
    let two_jv_p1 = 2.0 * jv + 1.0;
    let dim = sector.dimension();
    let ik_v_opt = kappas.iter().position(|&k| k == sector.kappa);
    let nv_kv = ik_v_opt.map_or(0, |ik| core.kap_orbs[ik].len());

    // 1. Unpack singles & doubles
    let r1_active: Vec<(usize, f64)> = sector
        .singles
        .iter()
        .zip(&root.right)
        .filter_map(|(&orb, &v)| (v.abs() > 1.0e-18).then_some((orb, v)))
        .collect();
    let mut l1_kv = vec![0.0_f64; nv_kv];
    if let Some(ik_v) = ik_v_opt {
        for (&orb, &v) in sector.singles.iter().zip(&root.left) {
            if let Some(pos) = core.kap_orbs[ik_v].iter().position(|&o| o == orb) {
                l1_kv[pos] = v;
            }
        }
    }
    let r2_j = unpack_ea_doubles(cs, kappas, &core.kap_orbs, &core.core_pos, sector, &root.right);
    let l2_j = unpack_ea_doubles(cs, kappas, &core.kap_orbs, &core.core_pos, sector, &root.left);

    // 2. Build 1-destroy `R`-side intermediates
    let (i_pp, i_ph) = build_ea_intermediates(h, core, sector.kappa, &r1_active, &r2_j);

    // 3. Helper to evaluate `(u_l, u_r)` and canonical `(t_l, t_r)` for a single `(ia, ib, j_h)`.
    struct HoleGroupOut {
        star: f64,
        norm_3: f64,
        rhs_r_star: Vec<f64>,
        adj_i_pp: VppMap,
        adj_i_ph: ValHcVecMap,
        adj_r2_j: ValPairMap,
        gamma_pp: [Vec<f64>; 2],
        gamma_ov: [Vec<f64>; 2],
        gamma_vo: [Vec<f64>; 2],
    }

    let build_ul_ur = |ia: usize,
                       ib: usize,
                       j_h: usize,
                       jt2_list: &[usize],
                       jtot_list: &[f64]|
     -> (Vec<FlatTripleBlocks>, Vec<FlatTripleBlocks>) {
        let oa = &cs.orbs[cs.core_indices[ia]];
        let ob = &cs.orbs[cs.core_indices[ib]];
        let jhf = j_h as f64;
        let par_tot = (oa.l + ob.l + lv) % 2;
        let ab_perms: &[(usize, usize, f64)] = if ia == ib {
            &[(ia, ia, 2.0)]
        } else {
            &[(ia, ib, 1.0), (ib, ia, -phase_f(oa.j + ob.j - jhf))]
        };
        let n_jt = jt2_list.len();
        let mut u_r: Vec<FlatTripleBlocks> =
            (0..n_jt).map(|_| FlatTripleBlocks::new(n_kap, core.j_pair_max)).collect();
        let mut u_l: Vec<FlatTripleBlocks> =
            (0..n_jt).map(|_| FlatTripleBlocks::new(n_kap, core.j_pair_max)).collect();
        let mut active_jts = Vec::with_capacity(n_jt);
        let mut prod_buf: Vec<f64> = Vec::new();

        for ikm in 0..n_kap {
            let km = kappas[ikm];
            let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
            let nm = core.kap_energies[ikm].len();
            for ikn in ikm..n_kap {
                let kn = kappas[ikn];
                let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
                let nn = core.kap_energies[ikn].len();
                let jp_lo = (jm - jn).abs().round() as usize;
                let jp_hi = (jm + jn).round() as usize;
                let n_rows = nm * nn;
                for ikr in 0..n_kap {
                    let kr = kappas[ikr];
                    if (lm + ln + l_from_kappa(kr)) % 2 != par_tot {
                        continue;
                    }
                    let jr = j_from_kappa(kr);
                    let nr = core.kap_energies[ikr].len();
                    let blk_len = n_rows * nr;
                    for j_p in jp_lo..=jp_hi {
                        let jpf = j_p as f64;
                        active_jts.clear();
                        for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                            if j_tot >= (jpf - jr).abs() - 1.0e-9 && j_tot <= jpf + jr + 1.0e-9 {
                                active_jts.push(i_jt);
                            }
                        }
                        if active_jts.is_empty() {
                            continue;
                        }
                        // D1 / L1
                        for &(ih1, ih2, pab) in ab_perms {
                            let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                            let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                            let j2_lo = (jv - jh2).abs().round() as usize;
                            let j2_hi = (jv + jh2).round() as usize;
                            for (iks, &ks) in kappas.iter().enumerate() {
                                let js = j_from_kappa(ks);
                                for (v_opt, s_map, out_all) in [
                                    (core.up_pp_a[ih1].get(j_p, ikm, ikn, iks), &r2_j, &mut u_r),
                                    (core.down_pp_a[ih1].get(j_p, ikm, ikn, iks), &l2_j, &mut u_l),
                                ] {
                                    let Some(v_mat) = v_opt else { continue };
                                    for j2 in j2_lo..=j2_hi {
                                        let Some(s_mat) = s_map.get(&(ih2, j2, iks, ikr)) else {
                                            continue;
                                        };
                                        let j2f = j2 as f64;
                                        let mut jts = Vec::new();
                                        for &i_jt in &active_jts {
                                            let j_tot = jtot_list[i_jt];
                                            let c = pab
                                                * phase_f(jh2 + jv - j2f)
                                                * c_cyc1(jh1, jh2, jv, jhf, j2f, j_tot)
                                                * phase_f(jh1 + js - jpf)
                                                * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                                            if c.abs() > 1.0e-18 {
                                                jts.push((i_jt, c));
                                            }
                                        }
                                        if jts.is_empty() {
                                            continue;
                                        }
                                        let ns_k = v_mat.ncols();
                                        prod_buf.clear();
                                        prod_buf.resize(n_rows * nr, 0.0);
                                        for row in 0..n_rows {
                                            let p_base = row * nr;
                                            for is_ in 0..ns_k {
                                                let vv = v_mat[(row, is_)];
                                                if vv != 0.0 {
                                                    for ir in 0..nr {
                                                        prod_buf[p_base + ir] +=
                                                            vv * s_mat[(is_, ir)];
                                                    }
                                                }
                                            }
                                        }
                                        for (i_jt, c) in jts {
                                            let dst = out_all[i_jt]
                                                .entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                            for (d, &p) in dst.iter_mut().zip(&prod_buf) {
                                                *d += c * p;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // D2 / L2
                        for ic in 0..nc {
                            let jc = cs.orbs[cs.core_indices[ic]].j;
                            let ph = phase_f(jv + jc - jpf);
                            for (v_opt, s_map, out_all) in [
                                (core.up_hc_ab.get(ia, ib, j_h, ikr, ic), &r2_j, &mut u_r),
                                (core.down_hc_ab.get(ia, ib, j_h, ikr, ic), &l2_j, &mut u_l),
                            ] {
                                let Some(v_vec) = v_opt else { continue };
                                let Some(s_mat) = s_map.get(&(ic, j_p, ikm, ikn)) else {
                                    continue;
                                };
                                for &i_jt in &active_jts {
                                    let c = ph * c_cyc1(jr, jc, jv, jhf, jpf, jtot_list[i_jt]);
                                    if c.abs() < 1.0e-18 {
                                        continue;
                                    }
                                    let dst = out_all[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                    for im in 0..nm {
                                        for in_ in 0..nn {
                                            let sv = c * s_mat[(im, in_)];
                                            if sv != 0.0 {
                                                let base = (im * nn + in_) * nr;
                                                for ir in 0..nr {
                                                    dst[base + ir] += sv * v_vec[ir];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // L3
                        if j_p == j_h && ik_v_opt == Some(ikr) {
                            if let Some(v_mat) = core.oovv_j.get(ia, ib, j_h, ikm, ikn) {
                                for &i_jt in &active_jts {
                                    let dst = u_l[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                    for im in 0..nm {
                                        for in_ in 0..nn {
                                            let vv = v_mat[(im, in_)];
                                            if vv != 0.0 {
                                                let base = (im * nn + in_) * nr;
                                                for ir in 0..nr {
                                                    dst[base + ir] += vv * l1_kv[ir];
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // L4
                        for &(ih1, ih2, pab) in ab_perms {
                            let h1_id = cs.core_indices[ih1];
                            let o1 = &cs.orbs[h1_id];
                            if o1.kappa != kr {
                                continue;
                            }
                            let Some(s_mat) = l2_j.get(&(ih2, j_p, ikm, ikn)) else { continue };
                            let j1 = o1.j;
                            let j2 = cs.orbs[cs.core_indices[ih2]].j;
                            for &i_jt in &active_jts {
                                let c = -pab
                                    * phase_f(j2 + jv - jpf)
                                    * c_cyc1(j1, j2, jv, jhf, jpf, jtot_list[i_jt]);
                                if c.abs() < 1.0e-18 {
                                    continue;
                                }
                                let dst = u_l[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                for im in 0..nm {
                                    for in_ in 0..nn {
                                        let sv = c * s_mat[(im, in_)];
                                        if sv != 0.0 {
                                            let base = (im * nn + in_) * nr;
                                            for (ir, &r_id) in core.kap_orbs[ikr].iter().enumerate()
                                            {
                                                let fv = h.f(h1_id, r_id);
                                                if fv != 0.0 {
                                                    dst[base + ir] += sv * fv;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // D3
                        for (iks, &ks) in kappas.iter().enumerate() {
                            let Some(v_mat) = i_pp.get(&(j_p, ikm, ikn, iks)) else { continue };
                            let Some(t_mat) = core.t2_j.get(ia, ib, j_h, iks, ikr) else {
                                continue;
                            };
                            let js = j_from_kappa(ks);
                            let ns_k = v_mat.ncols();
                            prod_buf.clear();
                            prod_buf.resize(n_rows * nr, 0.0);
                            for row in 0..n_rows {
                                let p_base = row * nr;
                                for is_ in 0..ns_k {
                                    let vv = v_mat[(row, is_)];
                                    if vv != 0.0 {
                                        for ir in 0..nr {
                                            prod_buf[p_base + ir] += vv * t_mat[(is_, ir)];
                                        }
                                    }
                                }
                            }
                            for &i_jt in &active_jts {
                                let c = c_cyc1(jv, js, jr, jpf, jhf, jtot_list[i_jt]);
                                if c.abs() < 1.0e-18 {
                                    continue;
                                }
                                let dst = u_r[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                for (d, &p) in dst.iter_mut().zip(&prod_buf) {
                                    *d += c * p;
                                }
                            }
                        }
                        // D4
                        for &(ih1, ih2, pab) in ab_perms {
                            let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                            let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                            let j2_lo = (jv - jh1).abs().round() as usize;
                            let j2_hi = (jv + jh1).round() as usize;
                            for ic in 0..nc {
                                let Some(t_mat) = core.t2_j.get(ic, ih2, j_p, ikm, ikn) else {
                                    continue;
                                };
                                let jc = cs.orbs[cs.core_indices[ic]].j;
                                for j2 in j2_lo..=j2_hi {
                                    let Some(v_vec) = i_ph.get(&(ih1, j2, ikr, ic)) else {
                                        continue;
                                    };
                                    let j2f = j2 as f64;
                                    for &i_jt in &active_jts {
                                        let j_tot = jtot_list[i_jt];
                                        let c = -pab
                                            * c_cyc1(jv, jh1, jh2, j2f, jhf, j_tot)
                                            * c_cyc1(jr, jc, jh2, j2f, jpf, j_tot);
                                        if c.abs() < 1.0e-18 {
                                            continue;
                                        }
                                        let dst = u_r[i_jt].entry_mut(ikm, ikn, j_p, ikr, blk_len);
                                        for im in 0..nm {
                                            for in_ in 0..nn {
                                                let tv = c * t_mat[(im, in_)];
                                                if tv != 0.0 {
                                                    let base = (im * nn + in_) * nr;
                                                    for ir in 0..nr {
                                                        dst[base + ir] += tv * v_vec[ir];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        // Mirror `(ikm, ikn)` -> `(ikn, ikm)`
                        if ikm != ikn {
                            let ex = -phase_f(jm + jn - jpf);
                            for &i_jt in &active_jts {
                                for map in [&mut u_r, &mut u_l] {
                                    if let Some(src) = map[i_jt].get(ikm, ikn, j_p, ikr) {
                                        let mut dst = vec![0.0; blk_len];
                                        for im in 0..nm {
                                            for in_ in 0..nn {
                                                let s0 = (im * nn + in_) * nr;
                                                let d0 = (in_ * nm + im) * nr;
                                                for ir in 0..nr {
                                                    dst[d0 + ir] = ex * src[s0 + ir];
                                                }
                                            }
                                        }
                                        map[i_jt].insert(ikn, ikm, j_p, ikr, dst);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        (u_l, u_r)
    };

    // Build antisymmetrized `t_l_full`, `t_r_full` for a hole pair `(ia, ib, j_h)`
    let antisym_t = |ia: usize,
                     ib: usize,
                     _j_h: usize,
                     jt2_list: &[usize],
                     jtot_list: &[f64],
                     u_l: &[FlatTripleBlocks],
                     u_r: &[FlatTripleBlocks]|
     -> Result<(f64, f64, Vec<FlatTripleBlocks>, Vec<FlatTripleBlocks>)> {
        let oa = &cs.orbs[cs.core_indices[ia]];
        let ob = &cs.orbs[cs.core_indices[ib]];
        let par_tot = (oa.l + ob.l + lv) % 2;
        let e_hole = root.energy + oa.energy_au + ob.energy_au;
        let sym_ab = if ia == ib { 1.0 } else { 2.0 };
        let n_jt = jt2_list.len();
        let mut t_l_all: Vec<FlatTripleBlocks> =
            (0..n_jt).map(|_| FlatTripleBlocks::new(n_kap, core.j_pair_max)).collect();
        let mut t_r_all: Vec<FlatTripleBlocks> =
            (0..n_jt).map(|_| FlatTripleBlocks::new(n_kap, core.j_pair_max)).collect();
        let mut star = 0.0_f64;
        let mut norm_3 = 0.0_f64;

        for (i_jt, &jt2) in jt2_list.iter().enumerate() {
            let j_tot = jtot_list[i_jt];
            let sec_wt = sym_ab * (jt2 as f64 + 1.0) / (12.0 * two_jv_p1);
            let mut l_blk = Vec::new();
            let mut r_blk = Vec::new();
            for ikm in 0..n_kap {
                let km = kappas[ikm];
                let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
                let em_v = &core.kap_energies[ikm];
                let nm = em_v.len();
                for ikn in ikm..n_kap {
                    let kn = kappas[ikn];
                    let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
                    let en_v = &core.kap_energies[ikn];
                    let nn = en_v.len();
                    let jp_lo = (jm - jn).abs().round() as usize;
                    let jp_hi = (jm + jn).round() as usize;
                    for ikr in ikn..n_kap {
                        let kr = kappas[ikr];
                        if (lm + ln + l_from_kappa(kr)) % 2 != par_tot {
                            continue;
                        }
                        let perm = if ikm == ikn && ikn == ikr {
                            1.0
                        } else if ikm == ikn || ikn == ikr {
                            3.0
                        } else {
                            6.0
                        };
                        let jr = j_from_kappa(kr);
                        let er_v = &core.kap_energies[ikr];
                        let nr = er_v.len();
                        let jp1_lo = (jn - jr).abs().round() as usize;
                        let jp1_hi = (jn + jr).round() as usize;
                        let jp2_lo = (jr - jm).abs().round() as usize;
                        let jp2_hi = (jr + jm).round() as usize;
                        for j_p in jp_lo..=jp_hi {
                            let jpf = j_p as f64;
                            if j_tot < (jpf - jr).abs() - 1.0e-9 || j_tot > jpf + jr + 1.0e-9 {
                                continue;
                            }
                            let blk_len = nm * nn * nr;
                            let gather = |u: &FlatTripleBlocks, out: &mut Vec<f64>| -> bool {
                                let u0 = u.get(ikm, ikn, j_p, ikr);
                                let mut c1: Vec<(f64, &[f64])> = Vec::new();
                                for j1 in jp1_lo..=jp1_hi {
                                    if let Some(v) = u.get(ikn, ikr, j1, ikm) {
                                        let c = c_cyc1(jm, jn, jr, jpf, j1 as f64, j_tot);
                                        if c != 0.0 {
                                            c1.push((c, v));
                                        }
                                    }
                                }
                                let mut c2: Vec<(f64, &[f64])> = Vec::new();
                                for j2 in jp2_lo..=jp2_hi {
                                    if let Some(v) = u.get(ikr, ikm, j2, ikn) {
                                        let c = c_cyc1(jr, jm, jn, j2 as f64, jpf, j_tot);
                                        if c != 0.0 {
                                            c2.push((c, v));
                                        }
                                    }
                                }
                                if u0.is_none() && c1.is_empty() && c2.is_empty() {
                                    return false;
                                }
                                out.clear();
                                out.resize(blk_len, 0.0);
                                for im in 0..nm {
                                    for in_ in 0..nn {
                                        let base0 = (im * nn + in_) * nr;
                                        for ir in 0..nr {
                                            let i0 = base0 + ir;
                                            let i1 = (in_ * nr + ir) * nm + im;
                                            let i2 = (ir * nm + im) * nn + in_;
                                            let mut w = u0.map_or(0.0, |v| v[i0]);
                                            for &(c, v) in &c1 {
                                                w += c * v[i1];
                                            }
                                            for &(c, v) in &c2 {
                                                w += c * v[i2];
                                            }
                                            out[i0] = w;
                                        }
                                    }
                                }
                                true
                            };
                            let has_l = gather(&u_l[i_jt], &mut l_blk);
                            let has_r = gather(&u_r[i_jt], &mut r_blk);
                            if !has_l && !has_r {
                                continue;
                            }
                            let mut tl = vec![0.0_f64; blk_len];
                            let mut tr = vec![0.0_f64; blk_len];
                            let wt = sec_wt * perm;
                            for (im, &em) in em_v.iter().enumerate() {
                                for (in_, &en) in en_v.iter().enumerate() {
                                    let emn = e_hole - em - en;
                                    let base = (im * nn + in_) * nr;
                                    for (ir, &er) in er_v.iter().enumerate() {
                                        let i0 = base + ir;
                                        let d = emn - er;
                                        let wl = if has_l { l_blk[i0] } else { 0.0 };
                                        let wr = if has_r { r_blk[i0] } else { 0.0 };
                                        if wl != 0.0 || wr != 0.0 {
                                            ensure!(
                                                d != 0.0,
                                                "singular excited triples denominator"
                                            );
                                            let inv_d = 1.0 / d;
                                            let tlv = wl * inv_d;
                                            let trv = wr * inv_d;
                                            tl[i0] = tlv;
                                            tr[i0] = trv;
                                            star += wt * wl * trv;
                                            norm_3 += wt * tlv * trv;
                                        }
                                    }
                                }
                            }
                            if has_l {
                                scatter_t3_all_perms(
                                    kappas,
                                    &core.kap_energies,
                                    j_tot,
                                    ikm,
                                    ikn,
                                    ikr,
                                    j_p,
                                    &tl,
                                    &mut t_l_all[i_jt],
                                );
                            }
                            if has_r {
                                scatter_t3_all_perms(
                                    kappas,
                                    &core.kap_energies,
                                    j_tot,
                                    ikm,
                                    ikn,
                                    ikr,
                                    j_p,
                                    &tr,
                                    &mut t_r_all[i_jt],
                                );
                            }
                        }
                    }
                }
            }
        }
        Ok((star, norm_3, t_l_all, t_r_all))
    };

    // 4. Enumerate `ia <= ib, j_h` for `star, norm_3, rhs_r, rhs_l, gamma_pp, gamma_ov, gamma_vo`
    let mut hole_groups = Vec::new();
    for ia in 0..nc {
        let oa = &cs.orbs[cs.core_indices[ia]];
        for ib in ia..nc {
            let ob = &cs.orbs[cs.core_indices[ib]];
            let jh_lo = (oa.j - ob.j).abs().round() as usize;
            let jh_hi = (oa.j + ob.j).round() as usize;
            for j_h in jh_lo..=jh_hi {
                if ia == ib && !j_h.is_multiple_of(2) {
                    continue;
                }
                hole_groups.push((ia, ib, j_h));
            }
        }
    }

    let eval_group = |&(ia, ib, j_h): &(usize, usize, usize)| -> Result<HoleGroupOut> {
        let oa = &cs.orbs[cs.core_indices[ia]];
        let ob = &cs.orbs[cs.core_indices[ib]];
        let jhf = j_h as f64;
        let sym_ab = if ia == ib { 1.0 } else { 2.0 };
        let ab_perms: &[(usize, usize, f64)] = if ia == ib {
            &[(ia, ia, 2.0)]
        } else {
            &[(ia, ib, 1.0), (ib, ia, -phase_f(oa.j + ob.j - jhf))]
        };
        let jt2_lo = ((jhf - jv).abs() * 2.0).round() as usize;
        let jt2_hi = ((jhf + jv) * 2.0).round() as usize;
        let mut jt2_list = Vec::new();
        let mut jt2 = jt2_lo;
        while jt2 <= jt2_hi {
            jt2_list.push(jt2);
            jt2 += 2;
        }
        let jtot_list: Vec<f64> = jt2_list.iter().map(|&x| 0.5 * (x as f64)).collect();

        let (u_l, u_r) = build_ul_ur(ia, ib, j_h, &jt2_list, &jtot_list);
        let (star, norm_3, t_l_all, t_r_all) =
            antisym_t(ia, ib, j_h, &jt2_list, &jtot_list, &u_l, &u_r)?;

        let mut rhs_r_star = vec![0.0_f64; dim];
        let mut adj_l2_j: ValPairMap = ValPairMap::new();
        let mut adj_r2_j: ValPairMap = ValPairMap::new();
        let mut adj_i_pp: VppMap = VppMap::new();
        let mut adj_i_ph: ValHcVecMap = ValHcVecMap::new();
        let mut gamma_pp = [vec![0.0_f64; n_orbs * n_orbs], vec![0.0_f64; n_orbs * n_orbs]];
        let mut gamma_ov = [vec![0.0_f64; n_orbs * n_orbs], vec![0.0_f64; n_orbs * n_orbs]];
        let mut gamma_vo = [vec![0.0_f64; n_orbs * n_orbs], vec![0.0_f64; n_orbs * n_orbs]];

        // Adjoints of L1..L4 (applied to t_r_all) and D1..D4 (applied to t_l_all)
        for (i_jt, &jt2) in jt2_list.iter().enumerate() {
            let j_tot = jtot_list[i_jt];
            let two_jt_p1 = jt2 as f64 + 1.0;
            let tr_map = &t_r_all[i_jt];
            let tl_map = &t_l_all[i_jt];

            // Accumulate `gamma_ov` (`L2` vs `t_r`) and `gamma_vo` (`t_l` vs `R2`)
            accum_ov_vo_block(
                core,
                cs,
                jv,
                sym_ab,
                ab_perms,
                j_h,
                j_tot,
                two_jt_p1,
                &l2_j,
                tr_map,
                false,
                &mut gamma_ov,
            );
            accum_ov_vo_block(
                core,
                cs,
                jv,
                sym_ab,
                ab_perms,
                j_h,
                j_tot,
                two_jt_p1,
                &r2_j,
                tl_map,
                true,
                &mut gamma_vo,
            );

            for (ikm, ikn, j_p, ikr, tr_blk) in tr_map.iter() {
                if ikm > ikn {
                    continue;
                }
                let sym_mn = if ikm == ikn { 1.0 } else { 2.0 };
                let wt = sym_ab * sym_mn * two_jt_p1 / (4.0 * two_jv_p1);
                let jpf = j_p as f64;
                let jr = j_from_kappa(kappas[ikr]);
                let (nm, nn, nr) =
                    (core.kap_orbs[ikm].len(), core.kap_orbs[ikn].len(), core.kap_orbs[ikr].len());
                let n_rows = nm * nn;

                // Adjoint L1
                for &(ih1, ih2, pab) in ab_perms {
                    let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                    let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                    let j2_lo = (jv - jh2).abs().round() as usize;
                    let j2_hi = (jv + jh2).round() as usize;
                    for (iks, &ks) in kappas.iter().enumerate() {
                        let Some(v_mat) = core.down_pp_a[ih1].get(j_p, ikm, ikn, iks) else {
                            continue;
                        };
                        let js = j_from_kappa(ks);
                        let ns_k = v_mat.ncols();
                        for j2 in j2_lo..=j2_hi {
                            let j2f = j2 as f64;
                            let c = wt
                                * pab
                                * phase_f(jh2 + jv - j2f)
                                * c_cyc1(jh1, jh2, jv, jhf, j2f, j_tot)
                                * phase_f(jh1 + js - jpf)
                                * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                            if c.abs() < 1.0e-18 {
                                continue;
                            }
                            let dst = adj_l2_j
                                .entry((ih2, j2, iks, ikr))
                                .or_insert_with(|| Mat::zeros(ns_k, nr));
                            for row in 0..n_rows {
                                let p_base = row * nr;
                                for is_ in 0..ns_k {
                                    let vv = c * v_mat[(row, is_)];
                                    if vv != 0.0 {
                                        for ir in 0..nr {
                                            dst[(is_, ir)] += vv * tr_blk[p_base + ir];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Adjoint L2
                for ic in 0..nc {
                    let Some(v_vec) = core.down_hc_ab.get(ia, ib, j_h, ikr, ic) else {
                        continue;
                    };
                    let jc = cs.orbs[cs.core_indices[ic]].j;
                    let c = wt * phase_f(jv + jc - jpf) * c_cyc1(jr, jc, jv, jhf, jpf, j_tot);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    let dst =
                        adj_l2_j.entry((ic, j_p, ikm, ikn)).or_insert_with(|| Mat::zeros(nm, nn));
                    for im in 0..nm {
                        for in_ in 0..nn {
                            let base = (im * nn + in_) * nr;
                            let mut acc = 0.0;
                            for ir in 0..nr {
                                acc += tr_blk[base + ir] * v_vec[ir];
                            }
                            dst[(im, in_)] += c * acc;
                        }
                    }
                }
                // Adjoint L3
                if j_p == j_h && ik_v_opt == Some(ikr) {
                    if let Some(v_mat) = core.oovv_j.get(ia, ib, j_h, ikm, ikn) {
                        for im in 0..nm {
                            for in_ in 0..nn {
                                let vv = wt * v_mat[(im, in_)];
                                if vv != 0.0 {
                                    let base = (im * nn + in_) * nr;
                                    for (ir, &r_orb) in core.kap_orbs[ikr].iter().enumerate() {
                                        if let Some(pos) =
                                            sector.singles.iter().position(|&o| o == r_orb)
                                        {
                                            rhs_r_star[pos] += vv * tr_blk[base + ir];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Adjoint L4
                for &(ih1, ih2, pab) in ab_perms {
                    let h1_id = cs.core_indices[ih1];
                    let o1 = &cs.orbs[h1_id];
                    if o1.kappa != kappas[ikr] {
                        continue;
                    }
                    let j1 = o1.j;
                    let j2 = cs.orbs[cs.core_indices[ih2]].j;
                    let c =
                        -wt * pab * phase_f(j2 + jv - jpf) * c_cyc1(j1, j2, jv, jhf, jpf, j_tot);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    let dst =
                        adj_l2_j.entry((ih2, j_p, ikm, ikn)).or_insert_with(|| Mat::zeros(nm, nn));
                    for im in 0..nm {
                        for in_ in 0..nn {
                            let base = (im * nn + in_) * nr;
                            let mut acc = 0.0;
                            for (ir, &r_id) in core.kap_orbs[ikr].iter().enumerate() {
                                let fv = h.f(h1_id, r_id);
                                if fv != 0.0 {
                                    acc += fv * tr_blk[base + ir];
                                }
                            }
                            dst[(im, in_)] += c * acc;
                        }
                    }
                }
            }

            // Adjoints of D1..D4 applied to `tl_map`
            for (ikm, ikn, j_p, ikr, tl_blk) in tl_map.iter() {
                if ikm > ikn {
                    continue;
                }
                let sym_mn = if ikm == ikn { 1.0 } else { 2.0 };
                let wt = sym_ab * sym_mn * two_jt_p1 / (4.0 * two_jv_p1);
                let jpf = j_p as f64;
                let jr = j_from_kappa(kappas[ikr]);
                let (nm, nn, nr) =
                    (core.kap_orbs[ikm].len(), core.kap_orbs[ikn].len(), core.kap_orbs[ikr].len());
                let n_rows = nm * nn;

                // Adjoint D1
                for &(ih1, ih2, pab) in ab_perms {
                    let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                    let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                    let j2_lo = (jv - jh2).abs().round() as usize;
                    let j2_hi = (jv + jh2).round() as usize;
                    for (iks, &ks) in kappas.iter().enumerate() {
                        let Some(v_mat) = core.up_pp_a[ih1].get(j_p, ikm, ikn, iks) else {
                            continue;
                        };
                        let js = j_from_kappa(ks);
                        let ns_k = v_mat.ncols();
                        for j2 in j2_lo..=j2_hi {
                            let j2f = j2 as f64;
                            let c = wt
                                * pab
                                * phase_f(jh2 + jv - j2f)
                                * c_cyc1(jh1, jh2, jv, jhf, j2f, j_tot)
                                * phase_f(jh1 + js - jpf)
                                * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                            if c.abs() < 1.0e-18 {
                                continue;
                            }
                            let dst = adj_r2_j
                                .entry((ih2, j2, iks, ikr))
                                .or_insert_with(|| Mat::zeros(ns_k, nr));
                            for row in 0..n_rows {
                                let p_base = row * nr;
                                for is_ in 0..ns_k {
                                    let vv = c * v_mat[(row, is_)];
                                    if vv != 0.0 {
                                        for ir in 0..nr {
                                            dst[(is_, ir)] += vv * tl_blk[p_base + ir];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Adjoint D2
                for ic in 0..nc {
                    let Some(v_vec) = core.up_hc_ab.get(ia, ib, j_h, ikr, ic) else {
                        continue;
                    };
                    let jc = cs.orbs[cs.core_indices[ic]].j;
                    let c = wt * phase_f(jv + jc - jpf) * c_cyc1(jr, jc, jv, jhf, jpf, j_tot);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    let dst =
                        adj_r2_j.entry((ic, j_p, ikm, ikn)).or_insert_with(|| Mat::zeros(nm, nn));
                    for im in 0..nm {
                        for in_ in 0..nn {
                            let base = (im * nn + in_) * nr;
                            let mut acc = 0.0;
                            for ir in 0..nr {
                                acc += tl_blk[base + ir] * v_vec[ir];
                            }
                            dst[(im, in_)] += c * acc;
                        }
                    }
                }
                // Adjoint D3 -> adj_i_pp
                for (iks, &ks) in kappas.iter().enumerate() {
                    let Some(t_mat) = core.t2_j.get(ia, ib, j_h, iks, ikr) else { continue };
                    let js = j_from_kappa(ks);
                    let c = wt * c_cyc1(jv, js, jr, jpf, jhf, j_tot);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    let ns_k = core.kap_orbs[iks].len();
                    let dst = adj_i_pp
                        .entry((j_p, ikm, ikn, iks))
                        .or_insert_with(|| Mat::zeros(n_rows, ns_k));
                    for row in 0..n_rows {
                        let p_base = row * nr;
                        for is_ in 0..ns_k {
                            let mut acc = 0.0;
                            for ir in 0..nr {
                                acc += tl_blk[p_base + ir] * t_mat[(is_, ir)];
                            }
                            dst[(row, is_)] += c * acc;
                        }
                    }
                }
                // Adjoint D4 -> adj_i_ph
                for &(ih1, ih2, pab) in ab_perms {
                    let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                    let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                    let j2_lo = (jv - jh1).abs().round() as usize;
                    let j2_hi = (jv + jh1).round() as usize;
                    for ic in 0..nc {
                        let Some(t_mat) = core.t2_j.get(ic, ih2, j_p, ikm, ikn) else {
                            continue;
                        };
                        let jc = cs.orbs[cs.core_indices[ic]].j;
                        for j2 in j2_lo..=j2_hi {
                            let j2f = j2 as f64;
                            if !triangle(jr, jc, j2f) {
                                continue;
                            }
                            let c = -wt
                                * pab
                                * c_cyc1(jv, jh1, jh2, j2f, jhf, j_tot)
                                * c_cyc1(jr, jc, jh2, j2f, jpf, j_tot);
                            if c.abs() < 1.0e-18 {
                                continue;
                            }
                            let dst =
                                adj_i_ph.entry((ih1, j2, ikr, ic)).or_insert_with(|| vec![0.0; nr]);
                            for im in 0..nm {
                                for in_ in 0..nn {
                                    let tv = c * t_mat[(im, in_)];
                                    if tv != 0.0 {
                                        let base = (im * nn + in_) * nr;
                                        for ir in 0..nr {
                                            dst[ir] += tv * tl_blk[base + ir];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Accumulate `gamma_3p2h_pp` (rank K = 1, 2)
        for (i_l, &jt2_l) in jt2_list.iter().enumerate() {
            let jt_l = jtot_list[i_l];
            for (i_r, &jt2_r) in jt2_list.iter().enumerate() {
                let jt_r = jtot_list[i_r];
                let hat_lr = ((jt2_l as f64 + 1.0) * (jt2_r as f64 + 1.0)).sqrt();
                for (ikm, ikn, j_p, ikr_l, tl_blk) in t_l_all[i_l].iter() {
                    let jpf = j_p as f64;
                    let kr_l = kappas[ikr_l];
                    let (lr_l, jr_l) = (l_from_kappa(kr_l), j_from_kappa(kr_l));
                    let (nm, nn, nr_l) = (
                        core.kap_orbs[ikm].len(),
                        core.kap_orbs[ikn].len(),
                        core.kap_orbs[ikr_l].len(),
                    );
                    let n_rows = nm * nn;
                    for ikr_r in 0..n_kap {
                        let kr_r = kappas[ikr_r];
                        if l_from_kappa(kr_r) % 2 != lr_l % 2 {
                            continue;
                        }
                        let Some(tr_blk) = t_r_all[i_r].get(ikm, ikn, j_p, ikr_r) else {
                            continue;
                        };
                        let jr_r = j_from_kappa(kr_r);
                        let nr_r = core.kap_orbs[ikr_r].len();
                        let sw = phase_f(jpf + jr_l - jt_l + jpf + jr_r - jt_r);
                        for rank in 1..=2usize {
                            let kf = rank as f64;
                            if !triangle(jr_l, jr_r, kf) || !triangle(jt_l, jt_r, kf) {
                                continue;
                            }
                            let wt = (sym_ab / 4.0)
                                * (hat_lr / two_jv_p1)
                                * sw
                                * lift(jr_l, jr_r, jpf, jt_l, jt_r, kf)
                                * lift(jt_l, jt_r, jhf, jv, jv, kf);
                            if wt == 0.0 {
                                continue;
                            }
                            let mat = &mut gamma_pp[rank - 1];
                            for il in 0..nr_l {
                                let ol = core.kap_orbs[ikr_l][il];
                                for ir in 0..nr_r {
                                    let or_ = core.kap_orbs[ikr_r][ir];
                                    let mut acc = 0.0;
                                    for row in 0..n_rows {
                                        acc += tl_blk[row * nr_l + il] * tr_blk[row * nr_r + ir];
                                    }
                                    mat[ol * n_orbs + or_] += wt * acc;
                                }
                            }
                        }
                    }
                }
            }
        }

        pack_ea_doubles(
            cs,
            kappas,
            &core.kap_orbs,
            &core.core_pos,
            sector,
            &adj_l2_j,
            &mut rhs_r_star,
        );
        Ok(HoleGroupOut {
            star,
            norm_3,
            rhs_r_star,
            adj_i_pp,
            adj_i_ph,
            adj_r2_j,
            gamma_pp,
            gamma_ov,
            gamma_vo,
        })
    };

    let new_acc = || HoleGroupOut {
        star: 0.0,
        norm_3: 0.0,
        rhs_r_star: vec![0.0_f64; dim],
        adj_i_pp: VppMap::new(),
        adj_i_ph: ValHcVecMap::new(),
        adj_r2_j: ValPairMap::new(),
        gamma_pp: [vec![0.0_f64; n_orbs * n_orbs], vec![0.0_f64; n_orbs * n_orbs]],
        gamma_ov: [vec![0.0_f64; n_orbs * n_orbs], vec![0.0_f64; n_orbs * n_orbs]],
        gamma_vo: [vec![0.0_f64; n_orbs * n_orbs], vec![0.0_f64; n_orbs * n_orbs]],
    };
    let merge_acc = |mut acc: HoleGroupOut, g: HoleGroupOut| -> HoleGroupOut {
        acc.star += g.star;
        acc.norm_3 += g.norm_3;
        for (d, s) in acc.rhs_r_star.iter_mut().zip(g.rhs_r_star) {
            *d += s;
        }
        for (k, m) in g.adj_i_pp {
            let dst = acc.adj_i_pp.entry(k).or_insert_with(|| Mat::zeros(m.nrows(), m.ncols()));
            *dst += m;
        }
        for (k, v) in g.adj_i_ph {
            let dst = acc.adj_i_ph.entry(k).or_insert_with(|| vec![0.0; v.len()]);
            for (d, s) in dst.iter_mut().zip(v) {
                *d += s;
            }
        }
        for (k, m) in g.adj_r2_j {
            let dst = acc.adj_r2_j.entry(k).or_insert_with(|| Mat::zeros(m.nrows(), m.ncols()));
            *dst += m;
        }
        for rank_i in 0..2 {
            for (d, s) in acc.gamma_pp[rank_i].iter_mut().zip(g.gamma_pp[rank_i].iter()) {
                *d += *s;
            }
            for (d, s) in acc.gamma_ov[rank_i].iter_mut().zip(g.gamma_ov[rank_i].iter()) {
                *d += *s;
            }
            for (d, s) in acc.gamma_vo[rank_i].iter_mut().zip(g.gamma_vo[rank_i].iter()) {
                *d += *s;
            }
        }
        acc
    };

    #[cfg(not(target_arch = "wasm32"))]
    let HoleGroupOut {
        star,
        norm_3,
        rhs_r_star,
        adj_i_pp,
        adj_i_ph,
        mut adj_r2_j,
        gamma_pp: gamma_3p2h_pp,
        gamma_ov: gamma_3p2h_ov,
        gamma_vo: gamma_3p2h_vo,
    } = hole_groups
        .par_iter()
        .try_fold(new_acc, |acc, grp| Ok::<_, anyhow::Error>(merge_acc(acc, eval_group(grp)?)))
        .try_reduce(new_acc, |a, b| Ok(merge_acc(a, b)))?;
    #[cfg(target_arch = "wasm32")]
    let HoleGroupOut {
        star,
        norm_3,
        rhs_r_star,
        adj_i_pp,
        adj_i_ph,
        mut adj_r2_j,
        gamma_pp: gamma_3p2h_pp,
        gamma_ov: gamma_3p2h_ov,
        gamma_vo: gamma_3p2h_vo,
    } = hole_groups
        .iter()
        .try_fold(new_acc(), |acc, grp| Ok::<_, anyhow::Error>(merge_acc(acc, eval_group(grp)?)))?;

    let mut rhs_l_star = vec![0.0_f64; dim];
    adj_ea_intermediates(sector, core, &adj_i_pp, &adj_i_ph, &mut rhs_l_star, &mut adj_r2_j);
    pack_ea_doubles(cs, kappas, &core.kap_orbs, &core.core_pos, sector, &adj_r2_j, &mut rhs_l_star);

    // 5. Outer loop over spectator hole `ib` for `gamma_3p2h_hh` (compact RAM, parallel over `ib`!)
    let eval_hh_ib = |ib: usize| -> [Vec<f64>; 2] {
        let mut local_hh = [vec![0.0_f64; n_orbs * n_orbs], vec![0.0_f64; n_orbs * n_orbs]];
        let ob = &cs.orbs[cs.core_indices[ib]];
        // Store compact canonical `(tl, tr)` per `(ia, j_h, jt2)` for this fixed spectator `ib`.
        let mut by_jt: BTreeMap<usize, Vec<(usize, usize, FlatTripleBlocks, FlatTripleBlocks)>> =
            BTreeMap::new();
        for ia in 0..nc {
            let oa = &cs.orbs[cs.core_indices[ia]];
            let jh_lo = (oa.j - ob.j).abs().round() as usize;
            let jh_hi = (oa.j + ob.j).round() as usize;
            let (h0, h1) = if ia <= ib { (ia, ib) } else { (ib, ia) };
            let ex_ab = if ia <= ib { 1.0 } else { -phase_f(oa.j + ob.j - 0.0) };
            let _ = (h0, h1, ex_ab);
            for j_h in jh_lo..=jh_hi {
                if ia == ib && !j_h.is_multiple_of(2) {
                    continue;
                }
                let jhf = j_h as f64;
                let jt2_lo = ((jhf - jv).abs() * 2.0).round() as usize;
                let jt2_hi = ((jhf + jv) * 2.0).round() as usize;
                let mut jt2_list = Vec::new();
                let mut jt2 = jt2_lo;
                while jt2 <= jt2_hi {
                    jt2_list.push(jt2);
                    jt2 += 2;
                }
                let jtot_list: Vec<f64> = jt2_list.iter().map(|&x| 0.5 * (x as f64)).collect();
                let (u_l, u_r) = build_ul_ur(ia, ib, j_h, &jt2_list, &jtot_list);
                // Store only canonical `(ikm <= ikn <= ikr)` divided by `d` (6x smaller than `t_full`!)
                let par_tot = (oa.l + ob.l + lv) % 2;
                let e_hole = root.energy + oa.energy_au + ob.energy_au;
                for (i_jt, &jt2) in jt2_list.iter().enumerate() {
                    let j_tot = jtot_list[i_jt];
                    let mut tl_c = FlatTripleBlocks::new(n_kap, core.j_pair_max);
                    let mut tr_c = FlatTripleBlocks::new(n_kap, core.j_pair_max);
                    let mut any = false;
                    for ikm in 0..n_kap {
                        let (lm, jm) = (l_from_kappa(kappas[ikm]), j_from_kappa(kappas[ikm]));
                        let em_v = &core.kap_energies[ikm];
                        let nm = em_v.len();
                        for ikn in ikm..n_kap {
                            let (ln, jn) = (l_from_kappa(kappas[ikn]), j_from_kappa(kappas[ikn]));
                            let en_v = &core.kap_energies[ikn];
                            let nn = en_v.len();
                            let jp_lo = (jm - jn).abs().round() as usize;
                            let jp_hi = (jm + jn).round() as usize;
                            for ikr in ikn..n_kap {
                                if (lm + ln + l_from_kappa(kappas[ikr])) % 2 != par_tot {
                                    continue;
                                }
                                let jr = j_from_kappa(kappas[ikr]);
                                let er_v = &core.kap_energies[ikr];
                                let nr = er_v.len();
                                let jp1_lo = (jn - jr).abs().round() as usize;
                                let jp1_hi = (jn + jr).round() as usize;
                                let jp2_lo = (jr - jm).abs().round() as usize;
                                let jp2_hi = (jr + jm).round() as usize;
                                for j_p in jp_lo..=jp_hi {
                                    let jpf = j_p as f64;
                                    if j_tot < (jpf - jr).abs() - 1.0e-9
                                        || j_tot > jpf + jr + 1.0e-9
                                    {
                                        continue;
                                    }
                                    let gather_one = |u: &FlatTripleBlocks| -> Option<Vec<f64>> {
                                        let u0 = u.get(ikm, ikn, j_p, ikr);
                                        let mut c1: Vec<(f64, &[f64])> = Vec::new();
                                        for j1 in jp1_lo..=jp1_hi {
                                            if let Some(v) = u.get(ikn, ikr, j1, ikm) {
                                                let c = c_cyc1(jm, jn, jr, jpf, j1 as f64, j_tot);
                                                if c != 0.0 {
                                                    c1.push((c, v));
                                                }
                                            }
                                        }
                                        let mut c2: Vec<(f64, &[f64])> = Vec::new();
                                        for j2 in jp2_lo..=jp2_hi {
                                            if let Some(v) = u.get(ikr, ikm, j2, ikn) {
                                                let c = c_cyc1(jr, jm, jn, j2 as f64, jpf, j_tot);
                                                if c != 0.0 {
                                                    c2.push((c, v));
                                                }
                                            }
                                        }
                                        if u0.is_none() && c1.is_empty() && c2.is_empty() {
                                            return None;
                                        }
                                        let mut out = vec![0.0_f64; nm * nn * nr];
                                        for (im, &em) in em_v.iter().enumerate() {
                                            for (in_, &en) in en_v.iter().enumerate() {
                                                let emn = e_hole - em - en;
                                                let base0 = (im * nn + in_) * nr;
                                                for (ir, &er) in er_v.iter().enumerate() {
                                                    let i0 = base0 + ir;
                                                    let i1 = (in_ * nr + ir) * nm + im;
                                                    let i2 = (ir * nm + im) * nn + in_;
                                                    let mut w = u0.map_or(0.0, |v| v[i0]);
                                                    for &(c, v) in &c1 {
                                                        w += c * v[i1];
                                                    }
                                                    for &(c, v) in &c2 {
                                                        w += c * v[i2];
                                                    }
                                                    if w != 0.0 {
                                                        out[i0] = w / (emn - er);
                                                    }
                                                }
                                            }
                                        }
                                        Some(out)
                                    };
                                    if let Some(v) = gather_one(&u_l[i_jt]) {
                                        tl_c.insert(ikm, ikn, j_p, ikr, v);
                                        any = true;
                                    }
                                    if let Some(v) = gather_one(&u_r[i_jt]) {
                                        tr_c.insert(ikm, ikn, j_p, ikr, v);
                                        any = true;
                                    }
                                }
                            }
                        }
                    }
                    if any {
                        by_jt.entry(jt2).or_default().push((ia, j_h, tl_c, tr_c));
                    }
                }
            }
        }

        // Contract `(ia, j_h)` (bra) with `(ia', j_h')` (ket) at fixed `(ib, jt2)`
        for (jt2, entries) in by_jt {
            let jt = 0.5 * (jt2 as f64);
            let jt_fac = (jt2 as f64 + 1.0) / (6.0 * two_jv_p1);
            for (ia_l, jh_l, tl_c, _) in &entries {
                let id_l = cs.core_indices[*ia_l];
                let oa_l = &cs.orbs[id_l];
                let ja_l = oa_l.j;
                let jhl_f = *jh_l as f64;
                for (ia_r, jh_r, _, tr_c) in &entries {
                    let id_r = cs.core_indices[*ia_r];
                    let oa_r = &cs.orbs[id_r];
                    if oa_l.l % 2 != oa_r.l % 2 {
                        continue;
                    }
                    let ja_r = oa_r.j;
                    let jhr_f = *jh_r as f64;
                    if !triangle(ja_l, ja_r, 1.0) && !triangle(ja_l, ja_r, 2.0) {
                        continue;
                    }
                    let mut s_hh = 0.0_f64;
                    for (ikm, ikn, j_p, ikr, tl_blk) in tl_c.iter() {
                        let Some(tr_blk) = tr_c.get(ikm, ikn, j_p, ikr) else { continue };
                        let perm = if ikm == ikn && ikn == ikr {
                            1.0
                        } else if ikm == ikn || ikn == ikr {
                            3.0
                        } else {
                            6.0
                        };
                        let mut d = 0.0;
                        for (a, b) in tl_blk.iter().zip(tr_blk.iter()) {
                            d += a * b;
                        }
                        s_hh += perm * d;
                    }
                    if s_hh == 0.0 {
                        continue;
                    }
                    for rank in 1..=2usize {
                        let kf = rank as f64;
                        if !triangle(ja_l, ja_r, kf) || !triangle(jhl_f, jhr_f, kf) {
                            continue;
                        }
                        let sw = phase_f(jt + jhl_f - jv + jt + jhr_f - jv);
                        let w_hh = -jt_fac
                            * sw
                            * phase_f(ja_l - ja_r + kf)
                            * lift(ja_l, ja_r, ob.j, jhl_f, jhr_f, kf)
                            * lift(jhl_f, jhr_f, jt, jv, jv, kf);
                        local_hh[rank - 1][id_r * n_orbs + id_l] += w_hh * s_hh;
                    }
                }
            }
        }
        local_hh
    };
    let merge_hh = |mut a: [Vec<f64>; 2], b: [Vec<f64>; 2]| -> [Vec<f64>; 2] {
        for r in 0..2 {
            for (d, s) in a[r].iter_mut().zip(b[r].iter()) {
                *d += *s;
            }
        }
        a
    };
    let new_hh = || [vec![0.0_f64; n_orbs * n_orbs], vec![0.0_f64; n_orbs * n_orbs]];
    #[cfg(not(target_arch = "wasm32"))]
    let gamma_3p2h_hh = (0..nc)
        .into_par_iter()
        .fold(new_hh, |acc, ib| merge_hh(acc, eval_hh_ib(ib)))
        .reduce(new_hh, merge_hh);
    #[cfg(target_arch = "wasm32")]
    let gamma_3p2h_hh = (0..nc).fold(new_hh(), |acc, ib| merge_hh(acc, eval_hh_ib(ib)));

    // 6. Ground-direct and ground-relax SD Lagrange gradients
    let (rhs_r_direct, rhs_l_direct) = if core.has_core_triples {
        eval_ground_direct_grads(core, scalar, sector, &r1_active, &l2_j)
    } else {
        (vec![0.0; dim], vec![0.0; dim])
    };
    let (rhs_r_relax, rhs_l_relax) = if core.has_core_triples {
        let mut drive = EaHProduct::with_rows(sector, scalar, sector, &root.right, ea_rows.clone())
            .apply_drive(&core.dt);
        let mut ket = EaHProduct::with_rows(sector, scalar, sector, &[], ea_rows.clone())
            .apply_ket(&root.left, &core.dt);
        let (p_r, p_l) = projected_scalar_dt1(sector, scalar, &core.dt, &root.right, &root.left);
        let h_p_r = sector.apply(&p_r);
        let ht_p_l = sector.apply_transpose(&p_l);
        let e_v = root.energy;
        for i in 0..dim {
            drive[i] += h_p_r[i] - e_v * p_r[i];
            ket[i] += e_v * p_l[i] - ht_p_l[i];
        }
        (drive, ket)
    } else {
        (vec![0.0; dim], vec![0.0; dim])
    };

    let ground_direct = solver::dot(&root.left, &rhs_r_direct);
    let ground_relax = solver::dot(&root.left, &rhs_r_relax)
        - if core.has_core_triples { core.core_energy_relax } else { 0.0 };

    // 7. Solve projected `(H_SD - E_v) delta_r = -Q_v rhs_r` and `(H_SD^T - E_v) delta_l = -Q_v^T rhs_l`
    let rhs_r_tot: Vec<f64> = rhs_r_star
        .iter()
        .zip(&rhs_r_direct)
        .zip(&rhs_r_relax)
        .map(|((a, b), c)| a + b + c)
        .collect();
    let rhs_l_tot: Vec<f64> = rhs_l_star
        .iter()
        .zip(&rhs_l_direct)
        .zip(&rhs_l_relax)
        .map(|((a, b), c)| a + b + c)
        .collect();

    let proj_r = |x: &[f64]| -> Vec<f64> {
        let ov = solver::dot(&root.left, x);
        x.iter().zip(&root.right).map(|(&xi, &ri)| xi - ov * ri).collect()
    };
    let proj_l = |x: &[f64]| -> Vec<f64> {
        let ov = solver::dot(x, &root.right);
        x.iter().zip(&root.left).map(|(&xi, &li)| xi - ov * li).collect()
    };

    let mut q_rhs_r = proj_r(&rhs_r_tot);
    q_rhs_r.iter_mut().for_each(|v| *v = -*v);
    let mut q_rhs_l = proj_l(&rhs_l_tot);
    q_rhs_l.iter_mut().for_each(|v| *v = -*v);

    let diag: Vec<f64> = sector.diagonal.iter().map(|&d| d - root.energy).collect();
    let e_v = root.energy;
    let delta_r = if q_rhs_r.iter().all(|&x| x.abs() < 1e-18) {
        vec![0.0; dim]
    } else {
        let raw = solver::linear(&diag, &q_rhs_r, 1e-14, |x| {
            let qx = proj_r(x);
            let ov = solver::dot(&root.left, x);
            let mut y = sector.apply(&qx);
            for (yi, &qi) in y.iter_mut().zip(&qx) {
                *yi -= e_v * qi;
            }
            let mut qy = proj_r(&y);
            for (qi, &ri) in qy.iter_mut().zip(&root.right) {
                *qi += ov * ri;
            }
            qy
        })?;
        proj_r(&raw)
    };
    let delta_l = if q_rhs_l.iter().all(|&x| x.abs() < 1e-18) {
        vec![0.0; dim]
    } else {
        let raw = solver::linear(&diag, &q_rhs_l, 1e-14, |x| {
            let qx = proj_l(x);
            let ov = solver::dot(x, &root.right);
            let mut y = sector.apply_transpose(&qx);
            for (yi, &qi) in y.iter_mut().zip(&qx) {
                *yi -= e_v * qi;
            }
            let mut qy = proj_l(&y);
            for (qi, &li) in qy.iter_mut().zip(&root.left) {
                *qi += ov * li;
            }
            qy
        })?;
        proj_l(&raw)
    };

    Ok(EaTriplesRelaxation {
        star,
        ground_direct,
        ground_relax,
        norm_3,
        #[cfg(test)]
        rhs_r_star,
        #[cfg(test)]
        rhs_l_star,
        #[cfg(test)]
        rhs_r_direct,
        #[cfg(test)]
        rhs_l_direct,
        #[cfg(test)]
        rhs_r_relax,
        #[cfg(test)]
        rhs_l_relax,
        delta_r,
        delta_l,
        gamma_3p2h_pp,
        gamma_3p2h_hh,
        gamma_3p2h_ov,
        gamma_3p2h_vo,
    })
}
