//! Perturbative `EA-CCSD(T)` triples cache and iterative `EA-CCSDT-1b` feedback.

use super::*;

/// Core-only `J`-coupled 2-body amplitude and antisymmetrized Coulomb integral cache shared across
/// all valence channels for both 4th-order valence triples (`eval_ea_ccsd_t4_cached`) and
/// Pauli-blocked core 3p3h triples (`eval_ea_ccsd_t_block`).
///
/// Built once per atom using prepacked low-rank `b_factor` BLAS GEMMs.
pub struct T4CoreCache {
    pub(super) kappas: Vec<i32>,
    pub(super) j_pair_max: usize,
    /// Prepacked `(n_ik1 * n_ik2) x rk` matrices of `b_k(orb1, orb2)` keyed by `[k][ik1 * n_kap + ik2]`.
    pub(super) b_vv: Vec<Vec<Option<Mat<f64>>>>,
    pub(super) t2_j_map: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>>,
    /// Exact `J`-coupled antisymmetrized hole-hole/particle-particle Coulomb blocks
    /// `V_{J_h}(m, n; a, b) = X_tilde_J(m, n; a, b)` for `S_3 -> S_1` contraction.
    pub(super) v_hh_pp: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>>,
    pub(super) v_pp_a: Vec<VppBlockMap>,
    pub(super) v_hc_ab: BTreeMap<(usize, usize, usize, usize, usize), Vec<f64>>,
}

/// Exact cyclic recoupling `<((j1 j2) J12, j3) J | ((j2 j3) J23, j1) J>`.
#[inline]
pub(super) fn c_cyc1(j1: f64, j2: f64, j3: f64, j12: f64, j23: f64, j_tot: f64) -> f64 {
    let w6 = wigner6j(j1, j2, j12, j3, j_tot, j23);
    if w6 == 0.0 {
        return 0.0;
    }
    let pref = ((2.0 * j12 + 1.0) * (2.0 * j23 + 1.0)).sqrt();
    phase_f(2.0 * j1 + j2 + j3 + j23) * pref * w6
}

/// Prepack all virtual-virtual `b_k(orb1, orb2)` factors once per atom as `(n1 * n2) x rk` matrices.
pub(super) fn prepack_b_vv(cs: &CoulombSpace, kappas: &[i32]) -> Vec<Vec<Option<Mat<f64>>>> {
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let n_kap = kappas.len();
    (0..=k_coul_max)
        .into_par_iter()
        .map(|k| {
            let rk = cs.rank(k);
            let mut out: Vec<Option<Mat<f64>>> = vec![None; n_kap * n_kap];
            if rk == 0 {
                return out;
            }
            for ik1 in 0..n_kap {
                let k1 = kappas[ik1];
                let l1 = l_from_kappa(k1);
                let v1 = &cs.virt_pos_by_kap[&k1];
                let n1 = v1.len();
                for ik2 in 0..n_kap {
                    let k2 = kappas[ik2];
                    let l2 = l_from_kappa(k2);
                    if !(l1 + l2 + k).is_multiple_of(2) || k < l1.abs_diff(l2) || k > l1 + l2 {
                        continue;
                    }
                    let v2 = &cs.virt_pos_by_kap[&k2];
                    let n2 = v2.len();
                    let mut mat = Mat::<f64>::zeros(n1 * n2, rk);
                    let mut nz = false;
                    for (i1, &(_, o1)) in v1.iter().enumerate() {
                        for (i2, &(_, o2)) in v2.iter().enumerate() {
                            if let Some(bf) = cs.b_factor(k, o1, o2) {
                                let row = i1 * n2 + i2;
                                for alpha in 0..rk {
                                    mat[(row, alpha)] = bf[alpha];
                                }
                                nz = true;
                            }
                        }
                    }
                    if nz {
                        out[ik1 * n_kap + ik2] = Some(mat);
                    }
                }
            }
            out
        })
        .collect()
}

/// Fast low-rank `b_factor` GEMM builder for antisymmetrized `J`-coupled Coulomb blocks
/// reusing prepacked `b_vv[k][ik1 * n_kap + ik2]`!
pub(super) fn build_v_pp_fixed_orb_gemm(
    cs: &CoulombSpace,
    kappas: &[i32],
    b_vv: &[Vec<Option<Mat<f64>>>],
    j_pair_max: usize,
    orb_fix: usize,
    fixed_is_first: bool,
) -> BTreeMap<(usize, usize, usize, usize), Mat<f64>> {
    let ofix = &cs.orbs[orb_fix];
    let j_fix = ofix.j;
    let l_fix = ofix.l;
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let n_kap = kappas.len();

    // Prepack `b_fix_t[k][ik]`: `(rk x n_ik)` matrix of `b_k(orb_in_ik, orb_fix)^T`
    let b_fix_t: Vec<Vec<Option<Mat<f64>>>> = (0..=k_coul_max)
        .map(|k| {
            let rk = cs.rank(k);
            (0..n_kap)
                .map(|ik| {
                    if rk == 0 {
                        return None;
                    }
                    let km = kappas[ik];
                    let lm = l_from_kappa(km);
                    if !(lm + l_fix + k).is_multiple_of(2)
                        || k < lm.abs_diff(l_fix)
                        || k > lm + l_fix
                    {
                        return None;
                    }
                    let vm = &cs.virt_pos_by_kap[&km];
                    let mut mat = Mat::<f64>::zeros(rk, vm.len());
                    let mut nz = false;
                    for (im, &(_, oid)) in vm.iter().enumerate() {
                        if let Some(bf) = cs.b_factor(k, oid, orb_fix) {
                            for alpha in 0..rk {
                                mat[(alpha, im)] = bf[alpha];
                            }
                            nz = true;
                        }
                    }
                    nz.then_some(mat)
                })
                .collect()
        })
        .collect();

    // Precompute `raw_k[(k, ikm, ikn, iks)]` = `[b_k(m, q1) . b_k(n, q2)]` as `(nm * nn) x ns` ONCE
    // across all `j_p`!
    let raw_by_k: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = (0..=k_coul_max)
        .into_par_iter()
        .flat_map_iter(|k| {
            let mut local = Vec::new();
            if cs.rank(k) == 0 {
                return local;
            }
            for ikm in 0..n_kap {
                let nm = cs.virt_pos_by_kap[&kappas[ikm]].len();
                for ikn in 0..n_kap {
                    let nn = cs.virt_pos_by_kap[&kappas[ikn]].len();
                    for iks in 0..n_kap {
                        let ns = cs.virt_pos_by_kap[&kappas[iks]].len();
                        if fixed_is_first {
                            let Some(bm_t) = &b_fix_t[k][ikm] else { continue };
                            let Some(b_ns) = &b_vv[k][ikn * n_kap + iks] else { continue };
                            // `b_ns` [(nn * ns) x rk] * `bm_t` [rk x nm] -> `(nn * ns) x nm`
                            let prod = crate::linalg::matmul(b_ns, bm_t);
                            let mut mat = Mat::<f64>::zeros(nm * nn, ns);
                            for im in 0..nm {
                                for in_ in 0..nn {
                                    let row = im * nn + in_;
                                    let p_base = in_ * ns;
                                    for is_ in 0..ns {
                                        mat[(row, is_)] = prod[(p_base + is_, im)];
                                    }
                                }
                            }
                            local.push(((k, ikm, ikn, iks), mat));
                        } else {
                            let Some(bn_t) = &b_fix_t[k][ikn] else { continue };
                            let Some(b_ms) = &b_vv[k][ikm * n_kap + iks] else { continue };
                            // `b_ms` [(nm * ns) x rk] * `bn_t` [rk x nn] -> `(nm * ns) x nn`
                            let prod = crate::linalg::matmul(b_ms, bn_t);
                            let mut mat = Mat::<f64>::zeros(nm * nn, ns);
                            for im in 0..nm {
                                let p_base = im * ns;
                                for in_ in 0..nn {
                                    let row = im * nn + in_;
                                    for is_ in 0..ns {
                                        mat[(row, is_)] = prod[(p_base + is_, in_)];
                                    }
                                }
                            }
                            local.push(((k, ikm, ikn, iks), mat));
                        }
                    }
                }
            }
            local
        })
        .collect();

    let build_direct = |j_p: usize, ikm: usize, ikn: usize, iks: usize| -> Option<Mat<f64>> {
        let km = kappas[ikm];
        let kn = kappas[ikn];
        let ks = kappas[iks];
        let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
        let (ln, jn) = (l_from_kappa(kn), j_from_kappa(kn));
        let (ls, js) = (l_from_kappa(ks), j_from_kappa(ks));
        let jf = j_p as f64;
        if (lm + ln) % 2 != (ls + l_fix) % 2 {
            return None;
        }
        if jf < (jm - jn).abs() - 1.0e-9
            || jf > jm + jn + 1.0e-9
            || jf < (js - j_fix).abs() - 1.0e-9
            || jf > js + j_fix + 1.0e-9
        {
            return None;
        }
        let nm = cs.virt_pos_by_kap[&km].len();
        let nn = cs.virt_pos_by_kap[&kn].len();
        let ns = cs.virt_pos_by_kap[&ks].len();
        let (jq1, jq2, lq1, lq2) =
            if fixed_is_first { (j_fix, js, l_fix, ls) } else { (js, j_fix, ls, l_fix) };
        let k_lo = lm.abs_diff(lq1).max(ln.abs_diff(lq2));
        let k_hi = (lm + lq1).min(ln + lq2).min(k_coul_max);
        let ph_base = phase_f(jn + jq1 + jf);
        let mut mat = Mat::<f64>::zeros(nm * nn, ns);
        let mut nz = false;
        for k in k_lo..=k_hi {
            if !(lm + lq1 + k).is_multiple_of(2) || !(ln + lq2 + k).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(jm, jn, jf, jq2, jq1, k as f64);
            if w6 == 0.0 {
                continue;
            }
            let Some(rk_mat) = raw_by_k.get(&(k, ikm, ikn, iks)) else {
                continue;
            };
            let wt = ph_base * w6;
            crate::linalg::axpy_mat(&mut mat, wt, rk_mat);
            nz = true;
        }
        nz.then_some(mat)
    };

    // Build all `(j_p, ikm, ikn, iks)` antisymmetrized blocks in parallel over `j_p`
    (0..=j_pair_max)
        .into_par_iter()
        .flat_map_iter(|j_p| {
            let jf = j_p as f64;
            let mut local = Vec::new();
            for iks in 0..n_kap {
                let js = j_from_kappa(kappas[iks]);
                if jf < (js - j_fix).abs() - 1.0e-9 || jf > js + j_fix + 1.0e-9 {
                    continue;
                }
                let ns = cs.virt_pos_by_kap[&kappas[iks]].len();
                for ikm in 0..n_kap {
                    let jm = j_from_kappa(kappas[ikm]);
                    let nm = cs.virt_pos_by_kap[&kappas[ikm]].len();
                    for (ikn, &kn) in kappas.iter().enumerate().skip(ikm) {
                        let jn = j_from_kappa(kn);
                        let nn = cs.virt_pos_by_kap[&kn].len();
                        let d_mn = build_direct(j_p, ikm, ikn, iks);
                        let d_nm = if ikm == ikn { None } else { build_direct(j_p, ikn, ikm, iks) };
                        if d_mn.is_none() && d_nm.is_none() {
                            continue;
                        }
                        let ex_sign = -phase_f(jm + jn - jf);
                        if ikm == ikn {
                            let d = d_mn.unwrap();
                            let mut anti = Mat::<f64>::zeros(nm * nm, ns);
                            let mut any_nz = false;
                            for im in 0..nm {
                                for in_ in 0..nm {
                                    let r_mn = im * nm + in_;
                                    let r_nm = in_ * nm + im;
                                    for is_ in 0..ns {
                                        let v = d[(r_mn, is_)] + ex_sign * d[(r_nm, is_)];
                                        if v.abs() > 1.0e-18 {
                                            anti[(r_mn, is_)] = v;
                                            any_nz = true;
                                        }
                                    }
                                }
                            }
                            if any_nz {
                                local.push(((j_p, ikm, ikm, iks), anti));
                            }
                        } else {
                            let mut anti_mn = Mat::<f64>::zeros(nm * nn, ns);
                            let mut anti_nm = Mat::<f64>::zeros(nn * nm, ns);
                            let mut nz_mn = false;
                            for im in 0..nm {
                                for in_ in 0..nn {
                                    let r_mn = im * nn + in_;
                                    let r_nm = in_ * nm + im;
                                    for is_ in 0..ns {
                                        let vm = d_mn.as_ref().map_or(0.0, |m| m[(r_mn, is_)]);
                                        let vn = d_nm.as_ref().map_or(0.0, |m| m[(r_nm, is_)]);
                                        let v = vm + ex_sign * vn;
                                        if v.abs() > 1.0e-18 {
                                            anti_mn[(r_mn, is_)] = v;
                                            anti_nm[(r_nm, is_)] = ex_sign * v;
                                            nz_mn = true;
                                        }
                                    }
                                }
                            }
                            if nz_mn {
                                local.push(((j_p, ikm, ikn, iks), anti_mn));
                                local.push(((j_p, ikn, ikm, iks), anti_nm));
                            }
                        }
                    }
                }
            }
            local
        })
        .collect()
}

impl T4CoreCache {
    /// Precompute all core-only `J`-coupled triples intermediates (`b_vv`, `T2_J`, `V_pp_a`, `V_hc_ab`)
    /// once per atom for reuse across all valence channels.
    pub fn build(cs: &CoulombSpace, core: &LccsdCore) -> Self {
        let nc = cs.core_indices.len();
        let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();
        let max_j_virt = kappas.iter().map(|&k| j_from_kappa(k)).fold(0.0_f64, f64::max);
        let max_j_core = cs.core_indices.iter().map(|&id| cs.orbs[id].j).fold(0.0_f64, f64::max);
        let j_pair_max = ((max_j_virt + max_j_virt).max(max_j_virt + max_j_core)).round() as usize;

        let b_vv = prepack_b_vv(cs, &kappas);
        let core_pairs: Vec<(usize, usize)> =
            (0..nc).flat_map(|ia| (0..nc).map(move |ib| (ia, ib))).collect();

        // 1. `T2_J[(ia, ib, j_pair, ik_s, ik_r)]`: `Mat(ns, nr)` = `T2_tilde_J(s, r; a, b)`
        let t2_j_map: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>> = core_pairs
            .par_iter()
            .flat_map_iter(|&(ia, ib)| {
                let a = cs.core_indices[ia];
                let b = cs.core_indices[ib];
                let oa = &cs.orbs[a];
                let ob = &cs.orbs[b];
                let par_ab = (oa.l + ob.l) % 2;
                let j_lo = (oa.j - ob.j).abs().round() as usize;
                let j_hi = (oa.j + ob.j).round() as usize;
                let mut local = Vec::new();
                for j_pair in j_lo..=j_hi {
                    let jf = j_pair as f64;
                    for (iks, &ks) in kappas.iter().enumerate() {
                        let ls = l_from_kappa(ks);
                        let js = j_from_kappa(ks);
                        let vs = &cs.virt_pos_by_kap[&ks];
                        for (ikr, &kr) in kappas.iter().enumerate() {
                            let lr = l_from_kappa(kr);
                            let jr = j_from_kappa(kr);
                            if (ls + lr) % 2 != par_ab {
                                continue;
                            }
                            if jf < (js - jr).abs() - 1.0e-9 || jf > js + jr + 1.0e-9 {
                                continue;
                            }
                            let vr = &cs.virt_pos_by_kap[&kr];
                            let k_lo = ((js - oa.j).abs().max((jr - ob.j).abs())).round() as usize;
                            let k_hi = ((js + oa.j).min(jr + ob.j)).round() as usize;
                            let mut k_wts = Vec::new();
                            for k in k_lo..=k_hi.min(cs.k_max) {
                                let w6 = wigner6j(js, jr, jf, ob.j, oa.j, k as f64);
                                if w6 != 0.0 {
                                    k_wts.push((k, phase_f(jr + oa.j + jf + k as f64) * w6));
                                }
                            }
                            if k_wts.is_empty() {
                                continue;
                            }
                            let mut mat = Mat::<f64>::zeros(vs.len(), vr.len());
                            let mut nz = false;
                            for (is_, &(ps, _)) in vs.iter().enumerate() {
                                for (ir, &(pr, _)) in vr.iter().enumerate() {
                                    let mut acc = 0.0;
                                    for &(k, wt) in &k_wts {
                                        acc += wt * core.t2_tilde.get(k, ia, ib, ps, pr);
                                    }
                                    if acc.abs() > 1.0e-18 {
                                        mat[(is_, ir)] = acc;
                                        nz = true;
                                    }
                                }
                            }
                            if nz {
                                local.push(((ia, ib, j_pair, iks, ikr), mat));
                            }
                        }
                    }
                }
                local
            })
            .collect();

        // 2. `V_pp_a[ia][(j_p, ikm, ikn, iks)]`: fast GEMM-built `X_tilde_J(m, n; s, a)`
        let v_pp_a: Vec<VppBlockMap> = (0..nc)
            .map(|ia| {
                build_v_pp_fixed_orb_gemm(
                    cs,
                    &kappas,
                    &b_vv,
                    j_pair_max,
                    cs.core_indices[ia],
                    false,
                )
            })
            .collect();

        // 3. `V_hc_ab[(ia, ib, j_h, ikm, ic)]`: `Vec<f64>(nm)` = `X_tilde_J(m, c; a, b)`
        let v_hc_ab: BTreeMap<(usize, usize, usize, usize, usize), Vec<f64>> = core_pairs
            .par_iter()
            .flat_map_iter(|&(ia, ib)| {
                let a = cs.core_indices[ia];
                let b = cs.core_indices[ib];
                let oa = &cs.orbs[a];
                let ob = &cs.orbs[b];
                let par_ab = (oa.l + ob.l) % 2;
                let j_lo = (oa.j - ob.j).abs().round() as usize;
                let j_hi = (oa.j + ob.j).round() as usize;
                let mut local = Vec::new();
                for j_h in j_lo..=j_hi {
                    let jf = j_h as f64;
                    for ic in 0..nc {
                        let c = cs.core_indices[ic];
                        let oc = &cs.orbs[c];
                        for (ikm, &km) in kappas.iter().enumerate() {
                            let lm = l_from_kappa(km);
                            let jm = j_from_kappa(km);
                            if (lm + oc.l) % 2 != par_ab {
                                continue;
                            }
                            if jf < (jm - oc.j).abs() - 1.0e-9 || jf > jm + oc.j + 1.0e-9 {
                                continue;
                            }
                            let k_lo =
                                ((jm - oa.j).abs().max((oc.j - ob.j).abs())).round() as usize;
                            let k_hi = ((jm + oa.j).min(oc.j + ob.j)).round() as usize;
                            let mut k_wts = Vec::new();
                            for k in k_lo..=k_hi.min(cs.k_max) {
                                let w6 = wigner6j(jm, oc.j, jf, ob.j, oa.j, k as f64);
                                if w6 != 0.0 {
                                    k_wts.push((k, phase_f(oc.j + oa.j + jf + k as f64) * w6));
                                }
                            }
                            if k_wts.is_empty() {
                                continue;
                            }
                            let vm = &cs.virt_pos_by_kap[&km];
                            let mut vec = vec![0.0; vm.len()];
                            let mut nz = false;
                            for (im, &(_, om_id)) in vm.iter().enumerate() {
                                let mut acc = 0.0;
                                for &(k, wt) in &k_wts {
                                    acc += wt * cs.x_tilde_k(k, om_id, c, a, b);
                                }
                                if acc.abs() > 1.0e-18 {
                                    vec[im] = acc;
                                    nz = true;
                                }
                            }
                            if nz {
                                local.push(((ia, ib, j_h, ikm, ic), vec));
                            }
                        }
                    }
                }
                local
            })
            .collect();

        // 4. `V_hh_pp[(ia, ib, j_h, ikm, ikn)]`: `Mat(nm, nn)` = `X_tilde_J(m, n; a, b)` for `S_3 -> S_1`
        let v_hh_pp: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>> = core_pairs
            .par_iter()
            .filter(|&&(ia, ib)| ia <= ib)
            .flat_map_iter(|&(ia, ib)| {
                let a = cs.core_indices[ia];
                let b = cs.core_indices[ib];
                let oa = &cs.orbs[a];
                let ob = &cs.orbs[b];
                let par_ab = (oa.l + ob.l) % 2;
                let j_lo = (oa.j - ob.j).abs().round() as usize;
                let j_hi = (oa.j + ob.j).round() as usize;
                let mut local = Vec::new();
                for j_h in j_lo..=j_hi {
                    if ia == ib && j_h % 2 == 1 {
                        continue;
                    }
                    let jf = j_h as f64;
                    for (ikm, &km) in kappas.iter().enumerate() {
                        let lm = l_from_kappa(km);
                        let jm = j_from_kappa(km);
                        let vm = &cs.virt_pos_by_kap[&km];
                        for (ikn, &kn) in kappas.iter().enumerate().skip(ikm) {
                            let ln = l_from_kappa(kn);
                            let jn = j_from_kappa(kn);
                            if (lm + ln) % 2 != par_ab {
                                continue;
                            }
                            if jf < (jm - jn).abs() - 1.0e-9 || jf > jm + jn + 1.0e-9 {
                                continue;
                            }
                            let vn = &cs.virt_pos_by_kap[&kn];
                            let k_lo = ((jm - oa.j).abs().max((jn - ob.j).abs())).round() as usize;
                            let k_hi = ((jm + oa.j).min(jn + ob.j)).round() as usize;
                            let mut k_wts = Vec::new();
                            for k in k_lo..=k_hi.min(cs.k_max) {
                                let w6 = wigner6j(jm, jn, jf, ob.j, oa.j, k as f64);
                                if w6 != 0.0 {
                                    k_wts.push((k, phase_f(jn + oa.j + jf + k as f64) * w6));
                                }
                            }
                            if k_wts.is_empty() {
                                continue;
                            }
                            let mut mat = Mat::<f64>::zeros(vm.len(), vn.len());
                            let mut nz = false;
                            for (im, &(_, om_id)) in vm.iter().enumerate() {
                                for (in_, &(_, on_id)) in vn.iter().enumerate() {
                                    let mut acc = 0.0;
                                    for &(k, wt) in &k_wts {
                                        acc += wt * cs.x_tilde_k(k, om_id, on_id, a, b);
                                    }
                                    if acc.abs() > 1.0e-18 {
                                        mat[(im, in_)] = acc;
                                        nz = true;
                                    }
                                }
                            }
                            if nz {
                                local.push(((ia, ib, j_h, ikm, ikn), mat));
                            }
                        }
                    }
                }
                local
            })
            .collect();

        Self { kappas, j_pair_max, b_vv, t2_j_map, v_hh_pp, v_pp_a, v_hc_ab }
    }
}

/// Evaluate exact non-iterative 4th-order perturbative valence triples (`EA-CCSD(T)` / `CCSDvT`
/// `S_3 -> S_2` energy) reusing a prebuilt `T4CoreCache` across valence channels.
///
/// Returns `(e_t4_proj, e_t4_var)`:
/// - `e_t4_proj = (1/12) sum_{a,b,m,n,r} W_s2 * (W_s2 + W_t2) / D_3` (`<S_2 | W_N | S_3>`)
/// - `e_t4_var  = (1/12) sum_{a,b,m,n,r} (W_s2 + W_t2)^2 / D_3` (`<S_2 + T_2 | W_N | S_3>`)
///
/// Verified to `< 1e-13` against the zero-algebra bitmask 3p2h triples oracle.
pub fn eval_ea_ccsd_t4_cached(
    cs: &CoulombSpace,
    cache: &T4CoreCache,
    val: &LccsdValence,
) -> (f64, f64) {
    let nc = cs.core_indices.len();
    let v_idx = val.v_idx;
    let ov = &cs.orbs[v_idx];
    let jv = ov.j;
    let lv = ov.l;
    let ev = ov.energy_au;
    let two_jv_p1 = 2.0 * jv + 1.0;

    let kappas = &cache.kappas;
    let n_kap = kappas.len();
    let t2_j_map = &cache.t2_j_map;
    let v_pp_a = &cache.v_pp_a;
    let v_hc_ab = &cache.v_hc_ab;

    // Precompute valence-only `S2_J`: keyed by `(ib, j_pair, ik_s, ik_r)`
    let s2_j_map: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = (0..nc)
        .into_par_iter()
        .flat_map_iter(|ib| {
            let b = cs.core_indices[ib];
            let ob = &cs.orbs[b];
            let par_vb = (lv + ob.l) % 2;
            let j_lo = (jv - ob.j).abs().round() as usize;
            let j_hi = (jv + ob.j).round() as usize;
            let mut local = Vec::new();
            for j_pair in j_lo..=j_hi {
                let jf = j_pair as f64;
                for (iks, &ks) in kappas.iter().enumerate() {
                    let ls = l_from_kappa(ks);
                    let js = j_from_kappa(ks);
                    let vs = &cs.virt_pos_by_kap[&ks];
                    for (ikr, &kr) in kappas.iter().enumerate() {
                        let lr = l_from_kappa(kr);
                        let jr = j_from_kappa(kr);
                        if (ls + lr) % 2 != par_vb {
                            continue;
                        }
                        if jf < (js - jr).abs() - 1.0e-9 || jf > js + jr + 1.0e-9 {
                            continue;
                        }
                        let vr = &cs.virt_pos_by_kap[&kr];
                        let k_lo = ((js - jv).abs().max((jr - ob.j).abs())).round() as usize;
                        let k_hi = ((js + jv).min(jr + ob.j)).round() as usize;
                        let mut k_wts = Vec::new();
                        for k in k_lo..=k_hi.min(cs.k_max) {
                            let w6 = wigner6j(js, jr, jf, ob.j, jv, k as f64);
                            if w6 != 0.0 {
                                k_wts.push((k, phase_f(jr + jv + jf + k as f64) * w6));
                            }
                        }
                        if k_wts.is_empty() {
                            continue;
                        }
                        let mut mat = Mat::<f64>::zeros(vs.len(), vr.len());
                        let mut nz = false;
                        for (is_, &(ps, _)) in vs.iter().enumerate() {
                            for (ir, &(pr, _)) in vr.iter().enumerate() {
                                let mut acc = 0.0;
                                for &(k, wt) in &k_wts {
                                    acc += wt * val.s2_tilde.get(k, 0, ib, ps, pr);
                                }
                                if acc.abs() > 1.0e-18 {
                                    mat[(is_, ir)] = acc;
                                    nz = true;
                                }
                            }
                        }
                        if nz {
                            local.push(((ib, j_pair, iks, ikr), mat));
                        }
                    }
                }
            }
            local
        })
        .collect();

    // Fast GEMM-built `V_pp_v[(j_p, ikm, ikn, iks)]` = `X_tilde_J(m, n; v, s)`
    let v_pp_v = build_v_pp_fixed_orb_gemm(cs, kappas, &cache.b_vv, cache.j_pair_max, v_idx, true);

    // Hole-type valence integrals `V_hc_va[(ia, j2, ikm, ic)]` = `X_tilde_J(m, c; v, a)`
    let v_hc_va: BTreeMap<(usize, usize, usize, usize), Vec<f64>> = (0..nc)
        .into_par_iter()
        .flat_map_iter(|ia| {
            let a = cs.core_indices[ia];
            let oa = &cs.orbs[a];
            let par_va = (lv + oa.l) % 2;
            let j_lo = (jv - oa.j).abs().round() as usize;
            let j_hi = (jv + oa.j).round() as usize;
            let mut local = Vec::new();
            for j2 in j_lo..=j_hi {
                let jf = j2 as f64;
                for ic in 0..nc {
                    let c = cs.core_indices[ic];
                    let oc = &cs.orbs[c];
                    for (ikm, &km) in kappas.iter().enumerate() {
                        let lm = l_from_kappa(km);
                        let jm = j_from_kappa(km);
                        if (lm + oc.l) % 2 != par_va {
                            continue;
                        }
                        if jf < (jm - oc.j).abs() - 1.0e-9 || jf > jm + oc.j + 1.0e-9 {
                            continue;
                        }
                        let k_lo = ((jm - jv).abs().max((oc.j - oa.j).abs())).round() as usize;
                        let k_hi = ((jm + jv).min(oc.j + oa.j)).round() as usize;
                        let mut k_wts = Vec::new();
                        for k in k_lo..=k_hi.min(cs.k_max) {
                            let w6 = wigner6j(jm, oc.j, jf, oa.j, jv, k as f64);
                            if w6 != 0.0 {
                                k_wts.push((k, phase_f(oc.j + jv + jf + k as f64) * w6));
                            }
                        }
                        if k_wts.is_empty() {
                            continue;
                        }
                        let vm = &cs.virt_pos_by_kap[&km];
                        let mut vec = vec![0.0; vm.len()];
                        let mut nz = false;
                        for (im, &(_, om_id)) in vm.iter().enumerate() {
                            let mut acc = 0.0;
                            for &(k, wt) in &k_wts {
                                acc += wt * cs.x_tilde_k(k, om_id, c, v_idx, a);
                            }
                            if acc.abs() > 1.0e-18 {
                                vec[im] = acc;
                                nz = true;
                            }
                        }
                        if nz {
                            local.push(((ia, j2, ikm, ic), vec));
                        }
                    }
                }
            }
            local
        })
        .collect();

    // 2. Parallelize over all unique hole groups `(ia <= ib, j_h)` so expensive `(nm*nn) x ns * ns x nr`
    //    particle-particle GEMMs (`D1` and `D3`) are shared across all coupled `J_tot` values!
    let mut hole_groups: Vec<(usize, usize, usize)> = Vec::new();
    for ia in 0..nc {
        let oa = &cs.orbs[cs.core_indices[ia]];
        for ib in ia..nc {
            let ob = &cs.orbs[cs.core_indices[ib]];
            let jh_lo = (oa.j - ob.j).abs().round() as usize;
            let jh_hi = (oa.j + ob.j).round() as usize;
            for j_h in jh_lo..=jh_hi {
                // For ia == ib, odd J_h is Pauli-forbidden (`|(a a) J_h> = 0` for odd J_h!)
                if ia == ib && j_h % 2 == 1 {
                    continue;
                }
                hole_groups.push((ia, ib, j_h));
            }
        }
    }

    let kap_energies: Vec<Vec<f64>> = kappas
        .iter()
        .map(|&k| cs.virt_pos_by_kap[&k].iter().map(|&(_, oid)| cs.orbs[oid].energy_au).collect())
        .collect();

    let totals: Vec<(f64, f64)> = hole_groups
        .par_iter()
        .map(|&(ia, ib, j_h)| {
            let a = cs.core_indices[ia];
            let b = cs.core_indices[ib];
            let oa = &cs.orbs[a];
            let ob = &cs.orbs[b];
            let jhf = j_h as f64;
            let par_tot = (oa.l + ob.l + lv) % 2;
            let e_hole = ev + oa.energy_au + ob.energy_au;
            let sym_ab_fac = if ia == ib { 1.0 } else { 2.0 };

            let jt2_lo = ((jhf - jv).abs() * 2.0).round() as usize;
            let jt2_hi = ((jhf + jv) * 2.0).round() as usize;
            let mut jt2_list: Vec<usize> = Vec::new();
            let mut jt2 = jt2_lo;
            while jt2 <= jt2_hi {
                jt2_list.push(jt2);
                jt2 += 2;
            }
            let n_jt = jt2_list.len();
            let jtot_list: Vec<f64> = jt2_list.iter().map(|&x| 0.5 * (x as f64)).collect();

            // Per-`j_tot` un-antisymmetrized `U_s2[(ikm, ikn, j_p, ikr)]` and `U_t2[(ikm, ikn, j_p, ikr)]`
            type BlockMap = BTreeMap<(usize, usize, usize, usize), Vec<f64>>;
            let mut u_s2_all: Vec<BlockMap> = (0..n_jt).map(|_| BTreeMap::new()).collect();
            let mut u_t2_all: Vec<BlockMap> = (0..n_jt).map(|_| BTreeMap::new()).collect();

            fn add_block(
                map: &mut BlockMap,
                key: (usize, usize, usize, usize),
                len: usize,
            ) -> &mut Vec<f64> {
                map.entry(key).or_insert_with(|| vec![0.0; len])
            }

            // When `ia == ib`, `j_h` is even and `2 * j_a` is odd so `-phase_f(2 j_a - j_h) == +1.0`:
            // both `(a, b)` permutations are identical -> evaluate once with factor `2.0`!
            let ab_perms_diff: [(usize, usize, f64); 2] =
                [(ia, ib, 1.0), (ib, ia, -phase_f(oa.j + ob.j - jhf))];
            let ab_perms_same: [(usize, usize, f64); 1] = [(ia, ia, 2.0)];
            let ab_perms: &[(usize, usize, f64)] =
                if ia == ib { &ab_perms_same } else { &ab_perms_diff };

            let mut active_jts: Vec<usize> = Vec::with_capacity(n_jt);

            // Enumerate unique `(ikm <= ikn, ikr, j_p)` particle blocks across all `j_tot` at once!
            for ikm in 0..n_kap {
                let km = kappas[ikm];
                let lm = l_from_kappa(km);
                let jm = j_from_kappa(km);
                let nm = kap_energies[ikm].len();
                for ikn in ikm..n_kap {
                    let kn = kappas[ikn];
                    let ln = l_from_kappa(kn);
                    let jn = j_from_kappa(kn);
                    let nn = kap_energies[ikn].len();
                    let jp_lo = (jm - jn).abs().round() as usize;
                    let jp_hi = (jm + jn).round() as usize;
                    for ikr in 0..n_kap {
                        let kr = kappas[ikr];
                        let lr = l_from_kappa(kr);
                        if (lm + ln + lr) % 2 != par_tot {
                            continue;
                        }
                        let jr = j_from_kappa(kr);
                        let nr = kap_energies[ikr].len();
                        for j_p in jp_lo..=jp_hi {
                            let jpf = j_p as f64;
                            active_jts.clear();
                            for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                                if j_tot >= (jpf - jr).abs() - 1.0e-9 && j_tot <= jpf + jr + 1.0e-9
                                {
                                    active_jts.push(i_jt);
                                }
                            }
                            if active_jts.is_empty() {
                                continue;
                            }
                            let key = (ikm, ikn, j_p, ikr);
                            let blk_len = nm * nn * nr;
                            let n_rows = nm * nn;

                            // --- D1 (into U_s2): share ONE stacked BLAS GEMM across all `j_tot` / `j2` ---
                            for &(ih1, ih2, pab_sign) in ab_perms {
                                let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                                let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                                let j2_lo = (jv - jh2).abs().round() as usize;
                                let j2_hi = (jv + jh2).round() as usize;
                                for (iks, &ks) in kappas.iter().enumerate() {
                                    let Some(v_mat) = v_pp_a[ih1].get(&(j_p, ikm, ikn, iks)) else {
                                        continue;
                                    };
                                    let js = j_from_kappa(ks);
                                    let ns = v_mat.ncols();

                                    // Collect present `(j2, s_mat)` blocks for this `(ih2, iks, ikr)`
                                    let mut j2_mats: Vec<(usize, &Mat<f64>)> = Vec::new();
                                    for j2 in j2_lo..=j2_hi {
                                        if let Some(s_mat) = s2_j_map.get(&(ih2, j2, iks, ikr)) {
                                            j2_mats.push((j2, s_mat));
                                        }
                                    }
                                    if j2_mats.is_empty() {
                                        continue;
                                    }

                                    // Precompute recoupling matrix `coef[i_act][k_j2]`
                                    let n_j2 = j2_mats.len();
                                    let n_act = active_jts.len();
                                    let mut coefs = vec![0.0_f64; n_act * n_j2];
                                    let mut nz_jts: Vec<usize> = Vec::new();
                                    for (ia_loc, &i_jt) in active_jts.iter().enumerate() {
                                        let j_tot = jtot_list[i_jt];
                                        let mut row_nz = false;
                                        for (kj, &(j2, _)) in j2_mats.iter().enumerate() {
                                            let j2f = j2 as f64;
                                            let c_hole = pab_sign
                                                * phase_f(jh2 + jv - j2f)
                                                * c_cyc1(jh1, jh2, jv, jhf, j2f, j_tot);
                                            if c_hole == 0.0 {
                                                continue;
                                            }
                                            let c_part = phase_f(jh1 + js - jpf)
                                                * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                                            let coef = c_hole * c_part;
                                            if coef.abs() > 1.0e-18 {
                                                coefs[ia_loc * n_j2 + kj] = coef;
                                                row_nz = true;
                                            }
                                        }
                                        if row_nz {
                                            nz_jts.push(ia_loc);
                                        }
                                    }
                                    if nz_jts.is_empty() {
                                        continue;
                                    }

                                    if n_j2 < nz_jts.len() {
                                        // Fewer `j2` blocks than active `j_tot`s: run 1 stacked GEMM on `j2_mats`!
                                        let mut s_stack = Mat::<f64>::zeros(ns, n_j2 * nr);
                                        for (kj, &(_, s_mat)) in j2_mats.iter().enumerate() {
                                            s_stack
                                                .subcols_mut(kj * nr, nr)
                                                .copy_from(s_mat.as_ref());
                                        }
                                        let prod = crate::linalg::matmul(v_mat, &s_stack); // n_rows x (n_j2 * nr)
                                        for &ia_loc in &nz_jts {
                                            let i_jt = active_jts[ia_loc];
                                            let dst = add_block(&mut u_s2_all[i_jt], key, blk_len);
                                            for kj in 0..n_j2 {
                                                let c = coefs[ia_loc * n_j2 + kj];
                                                if c == 0.0 {
                                                    continue;
                                                }
                                                let col_off = kj * nr;
                                                for row in 0..n_rows {
                                                    let base = row * nr;
                                                    for ir_loc in 0..nr {
                                                        dst[base + ir_loc] +=
                                                            c * prod[(row, col_off + ir_loc)];
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        // Fewer active `j_tot`s than `j2` blocks: form `S_sum` per `j_tot`, 1 stacked GEMM!
                                        let n_nz = nz_jts.len();
                                        let mut s_stack = Mat::<f64>::zeros(ns, n_nz * nr);
                                        for (iz, &ia_loc) in nz_jts.iter().enumerate() {
                                            let col0 = iz * nr;
                                            for (kj, &(_, s_mat)) in j2_mats.iter().enumerate() {
                                                let c = coefs[ia_loc * n_j2 + kj];
                                                if c != 0.0 {
                                                    for jc in 0..nr {
                                                        let dst_col =
                                                            crate::linalg::mat_col_as_slice_mut(
                                                                &mut s_stack,
                                                                col0 + jc,
                                                            );
                                                        let src_col =
                                                            crate::linalg::mat_col_as_slice(
                                                                s_mat, jc,
                                                            );
                                                        for (d, &s) in
                                                            dst_col.iter_mut().zip(src_col.iter())
                                                        {
                                                            *d += c * s;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        let prod = crate::linalg::matmul(v_mat, &s_stack); // n_rows x (n_nz * nr)
                                        for (iz, &ia_loc) in nz_jts.iter().enumerate() {
                                            let i_jt = active_jts[ia_loc];
                                            let dst = add_block(&mut u_s2_all[i_jt], key, blk_len);
                                            let col_off = iz * nr;
                                            for row in 0..n_rows {
                                                let base = row * nr;
                                                for ir_loc in 0..nr {
                                                    dst[base + ir_loc] +=
                                                        prod[(row, col_off + ir_loc)];
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // --- D2 (into U_s2): +sum_c [6j] * V_{J_h}(r, c; a, b) * S_{2, J_p}(m, n; v, c) ---
                            for ic in 0..nc {
                                let Some(v_vec) = v_hc_ab.get(&(ia, ib, j_h, ikr, ic)) else {
                                    continue;
                                };
                                let Some(s_mat) = s2_j_map.get(&(ic, j_p, ikm, ikn)) else {
                                    continue;
                                };
                                let jc = cs.orbs[cs.core_indices[ic]].j;
                                let ph = phase_f(jv + jc - jpf);
                                for &i_jt in &active_jts {
                                    let j_tot = jtot_list[i_jt];
                                    let coef = ph * c_cyc1(jr, jc, jv, jhf, jpf, j_tot);
                                    if coef.abs() < 1.0e-18 {
                                        continue;
                                    }
                                    let dst = add_block(&mut u_s2_all[i_jt], key, blk_len);
                                    for im_loc in 0..nm {
                                        for in_loc in 0..nn {
                                            let sv = coef * s_mat[(im_loc, in_loc)];
                                            if sv == 0.0 {
                                                continue;
                                            }
                                            let base = (im_loc * nn + in_loc) * nr;
                                            for ir_loc in 0..nr {
                                                dst[base + ir_loc] += sv * v_vec[ir_loc];
                                            }
                                        }
                                    }
                                }
                            }

                            // --- D3 (into U_t2): `v_mat * t_mat` is INDEPENDENT of `j_tot`! Compute ONCE! ---
                            for (iks, &ks) in kappas.iter().enumerate() {
                                let Some(v_mat) = v_pp_v.get(&(j_p, ikm, ikn, iks)) else {
                                    continue;
                                };
                                let Some(t_mat) = t2_j_map.get(&(ia, ib, j_h, iks, ikr)) else {
                                    continue;
                                };
                                let js = j_from_kappa(ks);
                                let mut jt_coefs: Vec<(usize, f64)> = Vec::new();
                                for &i_jt in &active_jts {
                                    let j_tot = jtot_list[i_jt];
                                    let coef = c_cyc1(jv, js, jr, jpf, jhf, j_tot);
                                    if coef.abs() > 1.0e-18 {
                                        jt_coefs.push((i_jt, coef));
                                    }
                                }
                                if jt_coefs.is_empty() {
                                    continue;
                                }
                                let prod = crate::linalg::matmul(v_mat, t_mat);
                                for &(i_jt, coef) in &jt_coefs {
                                    let dst = add_block(&mut u_t2_all[i_jt], key, blk_len);
                                    for row in 0..n_rows {
                                        let base = row * nr;
                                        for ir_loc in 0..nr {
                                            dst[base + ir_loc] += coef * prod[(row, ir_loc)];
                                        }
                                    }
                                }
                            }

                            // --- D4 (into U_t2): hoist `j2` sum into `v_sum` (`nr`) per `j_tot` ---
                            for &(ih1, ih2, pab_sign) in ab_perms {
                                let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                                let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                                let j2_lo = (jv - jh1).abs().round() as usize;
                                let j2_hi = (jv + jh1).round() as usize;
                                for ic in 0..nc {
                                    let Some(t_mat) = t2_j_map.get(&(ic, ih2, j_p, ikm, ikn))
                                    else {
                                        continue;
                                    };
                                    let jc = cs.orbs[cs.core_indices[ic]].j;
                                    let mut j2_vecs: Vec<(usize, &Vec<f64>)> = Vec::new();
                                    for j2 in j2_lo..=j2_hi {
                                        if let Some(v_vec) = v_hc_va.get(&(ih1, j2, ikr, ic)) {
                                            j2_vecs.push((j2, v_vec));
                                        }
                                    }
                                    if j2_vecs.is_empty() {
                                        continue;
                                    }
                                    for &i_jt in &active_jts {
                                        let j_tot = jtot_list[i_jt];
                                        let mut v_sum = vec![0.0; nr];
                                        let mut v_nz = false;
                                        for &(j2, v_vec) in &j2_vecs {
                                            let j2f = j2 as f64;
                                            let c_hole =
                                                -pab_sign * c_cyc1(jv, jh1, jh2, j2f, jhf, j_tot);
                                            if c_hole == 0.0 {
                                                continue;
                                            }
                                            let c_part = c_cyc1(jr, jc, jh2, j2f, jpf, j_tot);
                                            let coef = c_hole * c_part;
                                            if coef.abs() < 1.0e-18 {
                                                continue;
                                            }
                                            for ir_loc in 0..nr {
                                                v_sum[ir_loc] += coef * v_vec[ir_loc];
                                            }
                                            v_nz = true;
                                        }
                                        if !v_nz {
                                            continue;
                                        }
                                        let dst = add_block(&mut u_t2_all[i_jt], key, blk_len);
                                        for im_loc in 0..nm {
                                            for in_loc in 0..nn {
                                                let tv = t_mat[(im_loc, in_loc)];
                                                if tv == 0.0 {
                                                    continue;
                                                }
                                                let base = (im_loc * nn + in_loc) * nr;
                                                for ir_loc in 0..nr {
                                                    dst[base + ir_loc] += tv * v_sum[ir_loc];
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Mirror `(ikm, ikn)` -> `(ikn, ikm)` by exact antisymmetry `-(-1)^{jm + jn - J_p}`
                            if ikm != ikn {
                                let anti_sg = -phase_f(jm + jn - jpf);
                                let key_tr = (ikn, ikm, j_p, ikr);
                                for &i_jt in &active_jts {
                                    if let Some(src) = u_s2_all[i_jt].get(&key).cloned() {
                                        let mut dst = vec![0.0; blk_len];
                                        for im_loc in 0..nm {
                                            for in_loc in 0..nn {
                                                let s_off = (im_loc * nn + in_loc) * nr;
                                                let d_off = (in_loc * nm + im_loc) * nr;
                                                for ir_loc in 0..nr {
                                                    dst[d_off + ir_loc] =
                                                        anti_sg * src[s_off + ir_loc];
                                                }
                                            }
                                        }
                                        u_s2_all[i_jt].insert(key_tr, dst);
                                    }
                                    if let Some(src) = u_t2_all[i_jt].get(&key).cloned() {
                                        let mut dst = vec![0.0; blk_len];
                                        for im_loc in 0..nm {
                                            for in_loc in 0..nn {
                                                let s_off = (im_loc * nn + in_loc) * nr;
                                                let d_off = (in_loc * nm + im_loc) * nr;
                                                for ir_loc in 0..nr {
                                                    dst[d_off + ir_loc] =
                                                        anti_sg * src[s_off + ir_loc];
                                                }
                                            }
                                        }
                                        u_t2_all[i_jt].insert(key_tr, dst);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Antisymmetrize and sum `(W_s2 * W_tot) / D_3` and `W_tot^2 / D_3` using exact
            // 3-particle permutation symmetry `ikm <= ikn <= ikr` (5.5x fewer triples!).
            let mut grp_proj = 0.0_f64;
            let mut grp_var = 0.0_f64;
            for (i_jt, &jt2) in jt2_list.iter().enumerate() {
                let j_tot = jtot_list[i_jt];
                let sector_wt = sym_ab_fac * (jt2 as f64 + 1.0) / (12.0 * two_jv_p1);
                let u_s2 = &u_s2_all[i_jt];
                let u_t2 = &u_t2_all[i_jt];
                let mut sec_proj = 0.0_f64;
                let mut sec_var = 0.0_f64;
                for ikm in 0..n_kap {
                    let km = kappas[ikm];
                    let lm = l_from_kappa(km);
                    let jm = j_from_kappa(km);
                    let em_v = &kap_energies[ikm];
                    let nm = em_v.len();
                    for ikn in ikm..n_kap {
                        let kn = kappas[ikn];
                        let ln = l_from_kappa(kn);
                        let jn = j_from_kappa(kn);
                        let en_v = &kap_energies[ikn];
                        let nn = en_v.len();
                        let jp_lo = (jm - jn).abs().round() as usize;
                        let jp_hi = (jm + jn).round() as usize;
                        for ikr in ikn..n_kap {
                            let kr = kappas[ikr];
                            let lr = l_from_kappa(kr);
                            if (lm + ln + lr) % 2 != par_tot {
                                continue;
                            }
                            let perm_mult = if ikm == ikn && ikn == ikr {
                                1.0
                            } else if ikm == ikn || ikn == ikr {
                                3.0
                            } else {
                                6.0
                            };
                            let jr = j_from_kappa(kr);
                            let er_v = &kap_energies[ikr];
                            let nr = er_v.len();
                            let jp1_lo = (jn - jr).abs().round() as usize;
                            let jp1_hi = (jn + jr).round() as usize;
                            let jp2_lo = (jr - jm).abs().round() as usize;
                            let jp2_hi = (jr + jm).round() as usize;

                            let mut blk_proj = 0.0_f64;
                            let mut blk_var = 0.0_f64;
                            for j_p in jp_lo..=jp_hi {
                                let jpf = j_p as f64;
                                if j_tot < (jpf - jr).abs() - 1.0e-9 || j_tot > jpf + jr + 1.0e-9 {
                                    continue;
                                }
                                let key0 = (ikm, ikn, j_p, ikr);
                                let s0 = u_s2.get(&key0);
                                let t0 = u_t2.get(&key0);

                                // Gather cyclic shift 1: `(n, r, J1; m)` -> `c_cyc1(jm, jn, jr, jpf, j1f, j_tot)`
                                let mut cyc1_s: Vec<(f64, &Vec<f64>)> = Vec::new();
                                let mut cyc1_t: Vec<(f64, &Vec<f64>)> = Vec::new();
                                for j1 in jp1_lo..=jp1_hi {
                                    let c = c_cyc1(jm, jn, jr, jpf, j1 as f64, j_tot);
                                    if c == 0.0 {
                                        continue;
                                    }
                                    let k1 = (ikn, ikr, j1, ikm);
                                    if let Some(v) = u_s2.get(&k1) {
                                        cyc1_s.push((c, v));
                                    }
                                    if let Some(v) = u_t2.get(&k1) {
                                        cyc1_t.push((c, v));
                                    }
                                }
                                // Gather cyclic shift 2: `(r, m, J2; n)` -> `c_cyc1(jr, jm, jn, j2f, jpf, j_tot)`
                                let mut cyc2_s: Vec<(f64, &Vec<f64>)> = Vec::new();
                                let mut cyc2_t: Vec<(f64, &Vec<f64>)> = Vec::new();
                                for j2 in jp2_lo..=jp2_hi {
                                    let c = c_cyc1(jr, jm, jn, j2 as f64, jpf, j_tot);
                                    if c == 0.0 {
                                        continue;
                                    }
                                    let k2 = (ikr, ikm, j2, ikn);
                                    if let Some(v) = u_s2.get(&k2) {
                                        cyc2_s.push((c, v));
                                    }
                                    if let Some(v) = u_t2.get(&k2) {
                                        cyc2_t.push((c, v));
                                    }
                                }
                                if s0.is_none()
                                    && t0.is_none()
                                    && cyc1_s.is_empty()
                                    && cyc1_t.is_empty()
                                    && cyc2_s.is_empty()
                                    && cyc2_t.is_empty()
                                {
                                    continue;
                                }
                                for (im_loc, &em) in em_v.iter().enumerate() {
                                    for (in_loc, &en) in en_v.iter().enumerate() {
                                        let emn = e_hole - em - en;
                                        let idx0_base = (im_loc * nn + in_loc) * nr;
                                        for (ir_loc, &er) in er_v.iter().enumerate() {
                                            let idx0 = idx0_base + ir_loc;
                                            let idx1 = (in_loc * nr + ir_loc) * nm + im_loc;
                                            let idx2 = (ir_loc * nm + im_loc) * nn + in_loc;
                                            let mut ws = s0.map_or(0.0, |v| v[idx0]);
                                            for &(c, v) in &cyc1_s {
                                                ws += c * v[idx1];
                                            }
                                            for &(c, v) in &cyc2_s {
                                                ws += c * v[idx2];
                                            }
                                            let mut wt = t0.map_or(0.0, |v| v[idx0]);
                                            for &(c, v) in &cyc1_t {
                                                wt += c * v[idx1];
                                            }
                                            for &(c, v) in &cyc2_t {
                                                wt += c * v[idx2];
                                            }
                                            let w_tot = ws + wt;
                                            if w_tot != 0.0 {
                                                let inv_d = 1.0 / (emn - er);
                                                blk_proj += ws * w_tot * inv_d;
                                                blk_var += w_tot * w_tot * inv_d;
                                            }
                                        }
                                    }
                                }
                            }
                            sec_proj += perm_mult * blk_proj;
                            sec_var += perm_mult * blk_var;
                        }
                    }
                }
                grp_proj += sector_wt * sec_proj;
                grp_var += sector_wt * sec_var;
            }
            (grp_proj, grp_var)
        })
        .collect();

    let mut tot_proj = 0.0;
    let mut tot_var = 0.0;
    for (p, v) in totals {
        tot_proj += p;
        tot_var += v;
    }
    (tot_proj, tot_var)
}

/// Fast low-rank `b_factor` GEMM builder for antisymmetrized `J`-coupled Coulomb blocks
/// `X_tilde_J(m, n; r_eff, s)` contracted against an arbitrary same-`kappa` linear combination
/// `r_eff = sum_{(r_orb, coef)} coef * |r_orb>` (generalizing `build_v_pp_fixed_orb_gemm`
/// for `H_{3,1} R_1` in iterative `EA-CCSDT-1b`).
pub(super) fn build_v_pp_reff_gemm(
    cs: &CoulombSpace,
    kappas: &[i32],
    b_vv: &[Vec<Option<Mat<f64>>>],
    j_pair_max: usize,
    r1_active: &[(usize, f64)],
) -> VppBlockMap {
    if r1_active.len() == 1 && (r1_active[0].1 - 1.0).abs() < 1.0e-15 {
        return build_v_pp_fixed_orb_gemm(cs, kappas, b_vv, j_pair_max, r1_active[0].0, true);
    }
    let ofix = &cs.orbs[r1_active[0].0];
    let j_fix = ofix.j;
    let l_fix = ofix.l;
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let n_kap = kappas.len();

    let b_fix_t: Vec<Vec<Option<Mat<f64>>>> = (0..=k_coul_max)
        .map(|k| {
            let rk = cs.rank(k);
            (0..n_kap)
                .map(|ik| {
                    if rk == 0 {
                        return None;
                    }
                    let km = kappas[ik];
                    let lm = l_from_kappa(km);
                    if !(lm + l_fix + k).is_multiple_of(2)
                        || k < lm.abs_diff(l_fix)
                        || k > lm + l_fix
                    {
                        return None;
                    }
                    let vm = &cs.virt_pos_by_kap[&km];
                    let mut mat = Mat::<f64>::zeros(rk, vm.len());
                    let mut nz = false;
                    for (im, &(_, oid)) in vm.iter().enumerate() {
                        for &(r_orb, coef) in r1_active {
                            if coef == 0.0 {
                                continue;
                            }
                            if let Some(bf) = cs.b_factor(k, oid, r_orb) {
                                for alpha in 0..rk {
                                    mat[(alpha, im)] += coef * bf[alpha];
                                }
                                nz = true;
                            }
                        }
                    }
                    nz.then_some(mat)
                })
                .collect()
        })
        .collect();

    let raw_by_k: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = (0..=k_coul_max)
        .into_par_iter()
        .flat_map_iter(|k| {
            let mut local = Vec::new();
            if cs.rank(k) == 0 {
                return local;
            }
            for ikm in 0..n_kap {
                let nm = cs.virt_pos_by_kap[&kappas[ikm]].len();
                for ikn in 0..n_kap {
                    let nn = cs.virt_pos_by_kap[&kappas[ikn]].len();
                    let Some(bf_m) = &b_fix_t[k][ikm] else {
                        continue;
                    };
                    for iks in 0..n_kap {
                        let Some(b_ns) = &b_vv[k][ikn * n_kap + iks] else {
                            continue;
                        };
                        let ns = cs.virt_pos_by_kap[&kappas[iks]].len();
                        let prod = crate::linalg::matmul(b_ns, bf_m); // (nn * ns) x nm
                        let mut out = Mat::<f64>::zeros(nm * nn, ns);
                        for im in 0..nm {
                            for in_ in 0..nn {
                                let row = im * nn + in_;
                                let src_row0 = in_ * ns;
                                for is_ in 0..ns {
                                    out[(row, is_)] = prod[(src_row0 + is_, im)];
                                }
                            }
                        }
                        local.push(((k, ikm, ikn, iks), out));
                    }
                }
            }
            local
        })
        .collect();

    let mut out_map: VppBlockMap = BTreeMap::new();
    for j_p in 0..=j_pair_max {
        let jpf = j_p as f64;
        for ikm in 0..n_kap {
            let km = kappas[ikm];
            let lm = l_from_kappa(km);
            let jm = j_from_kappa(km);
            let nm = cs.virt_pos_by_kap[&km].len();
            for ikn in ikm..n_kap {
                let kn = kappas[ikn];
                let ln = l_from_kappa(kn);
                let jn = j_from_kappa(kn);
                let nn = cs.virt_pos_by_kap[&kn].len();
                if jpf < (jm - jn).abs() - 1.0e-9 || jpf > jm + jn + 1.0e-9 {
                    continue;
                }
                let par_mn = (lm + ln) % 2;
                for (iks, &ks) in kappas.iter().enumerate().take(n_kap) {
                    let ls = l_from_kappa(ks);
                    let js = j_from_kappa(ks);
                    if (l_fix + ls) % 2 != par_mn {
                        continue;
                    }
                    if jpf < (j_fix - js).abs() - 1.0e-9 || jpf > j_fix + js + 1.0e-9 {
                        continue;
                    }
                    let ns = cs.virt_pos_by_kap[&ks].len();
                    let mut mat = Mat::<f64>::zeros(nm * nn, ns);
                    let mut nz = false;

                    // Direct: `X_k(m, n; r_eff, s) = (-1)^k B_k(m, r_eff) . B_k(n, s)`
                    let k_lo_d = lm.abs_diff(l_fix).max(ln.abs_diff(ls));
                    let k_hi_d = (lm + l_fix).min(ln + ls).min(k_coul_max);
                    for k in k_lo_d..=k_hi_d {
                        if !(lm + l_fix + k).is_multiple_of(2) || !(ln + ls + k).is_multiple_of(2) {
                            continue;
                        }
                        let w6 = wigner6j(jm, jn, jpf, js, j_fix, k as f64);
                        if w6 == 0.0 {
                            continue;
                        }
                        let Some(raw) = raw_by_k.get(&(k, ikm, ikn, iks)) else {
                            continue;
                        };
                        let wt = phase_f(jn + j_fix + jpf) * w6;
                        for r in 0..(nm * nn) {
                            for c in 0..ns {
                                mat[(r, c)] += wt * raw[(r, c)];
                            }
                        }
                        nz = true;
                    }

                    // Exchange: `-(-1)^{j_fix + j_s - j_p} * direct(m, n; s, r_eff)`
                    let k_lo_e = lm.abs_diff(ls).max(ln.abs_diff(l_fix));
                    let k_hi_e = (lm + ls).min(ln + l_fix).min(k_coul_max);
                    for k in k_lo_e..=k_hi_e {
                        if !(lm + ls + k).is_multiple_of(2) || !(ln + l_fix + k).is_multiple_of(2) {
                            continue;
                        }
                        let w6 = wigner6j(jm, jn, jpf, j_fix, js, k as f64);
                        if w6 == 0.0 {
                            continue;
                        }
                        let Some(raw) = raw_by_k.get(&(k, ikn, ikm, iks)) else {
                            continue;
                        };
                        let wt = -phase_f(j_fix + js - jpf) * phase_f(jn + js + jpf) * w6;
                        for im in 0..nm {
                            for in_ in 0..nn {
                                let dst_r = im * nn + in_;
                                let src_r = in_ * nm + im;
                                for c in 0..ns {
                                    mat[(dst_r, c)] += wt * raw[(src_r, c)];
                                }
                            }
                        }
                        nz = true;
                    }

                    if nz {
                        out_map.insert((j_p, ikm, ikn, iks), mat);
                    }
                }
            }
        }
    }
    out_map
}

/// Exact on-the-fly `3p2h` triples feedback (`S_3 -> S_1` and `S_3 -> S_2`) for iterative
/// `EA-CCSDT-1b` and energy-shifted `EA-CCSD(T)` reusing `T4CoreCache`.
pub struct EaCcsdt1bFeedback {
    /// `S_3 -> S_1` contribution to `rhs_s1[pm]` (length `nv`, non-zero only on `kappa == kappa_v`).
    pub delta_r1: Vec<f64>,
    /// `S_3 -> S_2` contribution to un-antisymmetrized `rhs_s2(k, 0, ia, im, in_)` (exact
    /// adjoint of `D1 + D2` satisfying `<S_2_tilde | delta_r2> == e_t4_proj_au` to `< 1e-14`).
    pub delta_r2: DoublesTensor,
    /// Exact projected triples energy `<S_2 | H_{2,3} | S_3>` evaluated at `e_val_au`.
    pub e_t4_proj_au: f64,
    /// Exact variational triples energy `<S_2 + T_2 | H_{2,3} | S_3>` evaluated at `e_val_au`.
    pub e_t4_var_au: f64,
}

/// Evaluate exact on-the-fly `3p2h` triples `S_3 = (W_{S_2} + W_{T_2}) / (E + e_a + e_b - e_m - e_n - e_r)`
/// and its exact adjoint contractions into `S_1` (`<m | V | S_3>`) and `S_2` (`<m n a^{-1} | H_{2,3} | S_3>`),
/// requiring zero persistent `3p2h` RAM storage.
///
/// Exact identities verified in unit tests:
/// 1. `sum_{ia,im,in,k} s2_tilde(k,0,ia,im,in) * delta_r2(k,0,ia,im,in) / ((2jv+1)(2k+1)) == e_t4_proj_au` (`< 1e-14`).
/// 2. Iterative `solve_ccsdt1b_valence` matches the exact bitmask `H_bar` (`1p0h + 2p1h + 3p2h`, diagonal `H_QQ`)
///    oracle to `< 1e-12` Ha.
#[allow(clippy::too_many_arguments)]
pub fn eval_ea_ccsdt1b_feedback(
    cs: &CoulombSpace,
    cache: &T4CoreCache,
    v_idx: usize,
    e_val_au: f64,
    r1_active: &[(usize, f64)],
    s2_tilde: &DoublesTensor,
    include_wt2: bool,
    compute_r1: bool,
    compute_r2: bool,
) -> EaCcsdt1bFeedback {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let ov = &cs.orbs[v_idx];
    let jv = ov.j;
    let lv = ov.l;
    let two_jv_p1 = 2.0 * jv + 1.0;

    let kappas = &cache.kappas;
    let n_kap = kappas.len();
    let ik_v_opt = kappas.iter().position(|&k| k == ov.kappa);
    let t2_j_map = &cache.t2_j_map;
    let v_hh_pp = &cache.v_hh_pp;
    let v_pp_a = &cache.v_pp_a;
    let v_hc_ab = &cache.v_hc_ab;

    // 1. Precompute `S2_J[(ib, j_pair, iks, ikr)]` from `s2_tilde`
    let s2_j_map: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = (0..nc)
        .into_par_iter()
        .flat_map_iter(|ib| {
            let b = cs.core_indices[ib];
            let ob = &cs.orbs[b];
            let par_vb = (lv + ob.l) % 2;
            let j_lo = (jv - ob.j).abs().round() as usize;
            let j_hi = (jv + ob.j).round() as usize;
            let mut local = Vec::new();
            for j_pair in j_lo..=j_hi {
                let jf = j_pair as f64;
                for (iks, &ks) in kappas.iter().enumerate() {
                    let ls = l_from_kappa(ks);
                    let js = j_from_kappa(ks);
                    let vs = &cs.virt_pos_by_kap[&ks];
                    for (ikr, &kr) in kappas.iter().enumerate() {
                        let lr = l_from_kappa(kr);
                        let jr = j_from_kappa(kr);
                        if (ls + lr) % 2 != par_vb {
                            continue;
                        }
                        if jf < (js - jr).abs() - 1.0e-9 || jf > js + jr + 1.0e-9 {
                            continue;
                        }
                        let vr = &cs.virt_pos_by_kap[&kr];
                        let k_lo = ((js - jv).abs().max((jr - ob.j).abs())).round() as usize;
                        let k_hi = ((js + jv).min(jr + ob.j)).round() as usize;
                        let mut k_wts = Vec::new();
                        for k in k_lo..=k_hi.min(cs.k_max) {
                            let w6 = wigner6j(js, jr, jf, ob.j, jv, k as f64);
                            if w6 != 0.0 {
                                k_wts.push((k, phase_f(jr + jv + jf + k as f64) * w6));
                            }
                        }
                        if k_wts.is_empty() {
                            continue;
                        }
                        let mut mat = Mat::<f64>::zeros(vs.len(), vr.len());
                        let mut nz = false;
                        for (is_, &(ps, _)) in vs.iter().enumerate() {
                            for (ir, &(pr, _)) in vr.iter().enumerate() {
                                let mut acc = 0.0;
                                for &(k, wt) in &k_wts {
                                    acc += wt * s2_tilde.get(k, 0, ib, ps, pr);
                                }
                                if acc.abs() > 1.0e-18 {
                                    mat[(is_, ir)] = acc;
                                    nz = true;
                                }
                            }
                        }
                        if nz {
                            local.push(((ib, j_pair, iks, ikr), mat));
                        }
                    }
                }
            }
            local
        })
        .collect();

    // 2. Valence `r_eff` integrals for `W_{T_2}` (`D3` and `D4`)
    let v_pp_v: VppBlockMap = if include_wt2 && !r1_active.is_empty() {
        build_v_pp_reff_gemm(cs, kappas, &cache.b_vv, cache.j_pair_max, r1_active)
    } else {
        BTreeMap::new()
    };
    let v_hc_va: BTreeMap<(usize, usize, usize, usize), Vec<f64>> = if include_wt2
        && !r1_active.is_empty()
    {
        (0..nc)
            .into_par_iter()
            .flat_map_iter(|ia| {
                let a = cs.core_indices[ia];
                let oa = &cs.orbs[a];
                let par_va = (lv + oa.l) % 2;
                let j_lo = (jv - oa.j).abs().round() as usize;
                let j_hi = (jv + oa.j).round() as usize;
                let mut local = Vec::new();
                for j2 in j_lo..=j_hi {
                    let jf = j2 as f64;
                    for ic in 0..nc {
                        let c = cs.core_indices[ic];
                        let oc = &cs.orbs[c];
                        for (ikm, &km) in kappas.iter().enumerate() {
                            let lm = l_from_kappa(km);
                            let jm = j_from_kappa(km);
                            if (lm + oc.l) % 2 != par_va {
                                continue;
                            }
                            if jf < (jm - oc.j).abs() - 1.0e-9 || jf > jm + oc.j + 1.0e-9 {
                                continue;
                            }
                            let k_lo = ((jm - jv).abs().max((oc.j - oa.j).abs())).round() as usize;
                            let k_hi = ((jm + jv).min(oc.j + oa.j)).round() as usize;
                            let mut k_wts = Vec::new();
                            for k in k_lo..=k_hi.min(cs.k_max) {
                                let w6 = wigner6j(jm, oc.j, jf, oa.j, jv, k as f64);
                                if w6 != 0.0 {
                                    k_wts.push((k, phase_f(oc.j + jv + jf + k as f64) * w6));
                                }
                            }
                            if k_wts.is_empty() {
                                continue;
                            }
                            let vm = &cs.virt_pos_by_kap[&km];
                            let mut vec = vec![0.0; vm.len()];
                            let mut nz = false;
                            for (im, &(_, om_id)) in vm.iter().enumerate() {
                                let mut acc = 0.0;
                                for &(r_orb, coef) in r1_active {
                                    if coef == 0.0 {
                                        continue;
                                    }
                                    let mut s = 0.0;
                                    for &(k, wt) in &k_wts {
                                        s += wt * cs.x_tilde_k(k, om_id, c, r_orb, a);
                                    }
                                    acc += coef * s;
                                }
                                if acc.abs() > 1.0e-18 {
                                    vec[im] = acc;
                                    nz = true;
                                }
                            }
                            if nz {
                                local.push(((ia, j2, ikm, ic), vec));
                            }
                        }
                    }
                }
                local
            })
            .collect()
    } else {
        BTreeMap::new()
    };

    let mut hole_groups: Vec<(usize, usize, usize)> = Vec::new();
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
                hole_groups.push((ia, ib, j_h));
            }
        }
    }

    let kap_energies: Vec<Vec<f64>> = kappas
        .iter()
        .map(|&k| cs.virt_pos_by_kap[&k].iter().map(|&(_, oid)| cs.orbs[oid].energy_au).collect())
        .collect();
    let nv_kv = ik_v_opt.map_or(0, |ik| kap_energies[ik].len());

    type AdjS2Map = BTreeMap<(usize, usize, usize, usize), Mat<f64>>;

    // 3. Parallel forward + exact reverse-mode adjoint per hole group `(ia <= ib, j_h)`
    let group_outs: Vec<(f64, f64, Vec<f64>, AdjS2Map)> = hole_groups
        .par_iter()
        .map(|&(ia, ib, j_h)| {
            let a = cs.core_indices[ia];
            let b = cs.core_indices[ib];
            let oa = &cs.orbs[a];
            let ob = &cs.orbs[b];
            let jhf = j_h as f64;
            let par_tot = (oa.l + ob.l + lv) % 2;
            let e_hole = e_val_au + oa.energy_au + ob.energy_au;
            let sym_ab_fac = if ia == ib { 1.0 } else { 2.0 };

            let jt2_lo = ((jhf - jv).abs() * 2.0).round() as usize;
            let jt2_hi = ((jhf + jv) * 2.0).round() as usize;
            let mut jt2_list: Vec<usize> = Vec::new();
            let mut jt2 = jt2_lo;
            while jt2 <= jt2_hi {
                jt2_list.push(jt2);
                jt2 += 2;
            }
            let n_jt = jt2_list.len();
            let jtot_list: Vec<f64> = jt2_list.iter().map(|&x| 0.5 * (x as f64)).collect();

            type BlockMap = BTreeMap<(usize, usize, usize, usize), Vec<f64>>;
            let mut u_s2_all: Vec<BlockMap> = (0..n_jt).map(|_| BTreeMap::new()).collect();
            let mut u_t2_all: Vec<BlockMap> = (0..n_jt).map(|_| BTreeMap::new()).collect();

            fn add_block(
                map: &mut BlockMap,
                key: (usize, usize, usize, usize),
                len: usize,
            ) -> &mut Vec<f64> {
                map.entry(key).or_insert_with(|| vec![0.0; len])
            }

            let ab_perms_diff: [(usize, usize, f64); 2] =
                [(ia, ib, 1.0), (ib, ia, -phase_f(oa.j + ob.j - jhf))];
            let ab_perms_same: [(usize, usize, f64); 1] = [(ia, ia, 2.0)];
            let ab_perms: &[(usize, usize, f64)] =
                if ia == ib { &ab_perms_same } else { &ab_perms_diff };

            let mut active_jts: Vec<usize> = Vec::with_capacity(n_jt);

            // --- Forward D1, D2, D3, D4 (identical to `eval_ea_ccsd_t4_cached`) ---
            for ikm in 0..n_kap {
                let km = kappas[ikm];
                let lm = l_from_kappa(km);
                let jm = j_from_kappa(km);
                let nm = kap_energies[ikm].len();
                for ikn in ikm..n_kap {
                    let kn = kappas[ikn];
                    let ln = l_from_kappa(kn);
                    let jn = j_from_kappa(kn);
                    let nn = kap_energies[ikn].len();
                    let jp_lo = (jm - jn).abs().round() as usize;
                    let jp_hi = (jm + jn).round() as usize;
                    for ikr in 0..n_kap {
                        let kr = kappas[ikr];
                        let lr = l_from_kappa(kr);
                        if (lm + ln + lr) % 2 != par_tot {
                            continue;
                        }
                        let jr = j_from_kappa(kr);
                        let nr = kap_energies[ikr].len();
                        for j_p in jp_lo..=jp_hi {
                            let jpf = j_p as f64;
                            active_jts.clear();
                            for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                                if j_tot >= (jpf - jr).abs() - 1.0e-9 && j_tot <= jpf + jr + 1.0e-9
                                {
                                    active_jts.push(i_jt);
                                }
                            }
                            if active_jts.is_empty() {
                                continue;
                            }
                            let key = (ikm, ikn, j_p, ikr);
                            let blk_len = nm * nn * nr;
                            let n_rows = nm * nn;

                            // D1
                            for &(ih1, ih2, pab_sign) in ab_perms {
                                let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                                let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                                let j2_lo = (jv - jh2).abs().round() as usize;
                                let j2_hi = (jv + jh2).round() as usize;
                                for (iks, &ks) in kappas.iter().enumerate() {
                                    let Some(v_mat) = v_pp_a[ih1].get(&(j_p, ikm, ikn, iks)) else {
                                        continue;
                                    };
                                    let js = j_from_kappa(ks);
                                    let ns = v_mat.ncols();
                                    let mut j2_mats: Vec<(usize, &Mat<f64>)> = Vec::new();
                                    for j2 in j2_lo..=j2_hi {
                                        if let Some(s_mat) = s2_j_map.get(&(ih2, j2, iks, ikr)) {
                                            j2_mats.push((j2, s_mat));
                                        }
                                    }
                                    if j2_mats.is_empty() {
                                        continue;
                                    }
                                    let n_j2 = j2_mats.len();
                                    let n_act = active_jts.len();
                                    let mut coefs = vec![0.0_f64; n_act * n_j2];
                                    let mut nz_jts: Vec<usize> = Vec::new();
                                    for (ia_loc, &i_jt) in active_jts.iter().enumerate() {
                                        let j_tot = jtot_list[i_jt];
                                        let mut row_nz = false;
                                        for (kj, &(j2, _)) in j2_mats.iter().enumerate() {
                                            let j2f = j2 as f64;
                                            let c_hole = pab_sign
                                                * phase_f(jh2 + jv - j2f)
                                                * c_cyc1(jh1, jh2, jv, jhf, j2f, j_tot);
                                            if c_hole == 0.0 {
                                                continue;
                                            }
                                            let c_part = phase_f(jh1 + js - jpf)
                                                * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                                            let coef = c_hole * c_part;
                                            if coef.abs() > 1.0e-18 {
                                                coefs[ia_loc * n_j2 + kj] = coef;
                                                row_nz = true;
                                            }
                                        }
                                        if row_nz {
                                            nz_jts.push(ia_loc);
                                        }
                                    }
                                    if nz_jts.is_empty() {
                                        continue;
                                    }
                                    if n_j2 < nz_jts.len() {
                                        let mut s_stack = Mat::<f64>::zeros(ns, n_j2 * nr);
                                        for (kj, &(_, s_mat)) in j2_mats.iter().enumerate() {
                                            s_stack
                                                .subcols_mut(kj * nr, nr)
                                                .copy_from(s_mat.as_ref());
                                        }
                                        let prod = crate::linalg::matmul(v_mat, &s_stack);
                                        for &ia_loc in &nz_jts {
                                            let i_jt = active_jts[ia_loc];
                                            let dst = add_block(&mut u_s2_all[i_jt], key, blk_len);
                                            for kj in 0..n_j2 {
                                                let c = coefs[ia_loc * n_j2 + kj];
                                                if c == 0.0 {
                                                    continue;
                                                }
                                                let col_off = kj * nr;
                                                for row in 0..n_rows {
                                                    let base = row * nr;
                                                    for ir_loc in 0..nr {
                                                        dst[base + ir_loc] +=
                                                            c * prod[(row, col_off + ir_loc)];
                                                    }
                                                }
                                            }
                                        }
                                    } else {
                                        let n_nz = nz_jts.len();
                                        let mut s_stack = Mat::<f64>::zeros(ns, n_nz * nr);
                                        for (iz, &ia_loc) in nz_jts.iter().enumerate() {
                                            let col0 = iz * nr;
                                            for (kj, &(_, s_mat)) in j2_mats.iter().enumerate() {
                                                let c = coefs[ia_loc * n_j2 + kj];
                                                if c != 0.0 {
                                                    for jc in 0..nr {
                                                        let dst_col =
                                                            crate::linalg::mat_col_as_slice_mut(
                                                                &mut s_stack,
                                                                col0 + jc,
                                                            );
                                                        let src_col =
                                                            crate::linalg::mat_col_as_slice(
                                                                s_mat, jc,
                                                            );
                                                        for (d, &s) in
                                                            dst_col.iter_mut().zip(src_col.iter())
                                                        {
                                                            *d += c * s;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        let prod = crate::linalg::matmul(v_mat, &s_stack);
                                        for (iz, &ia_loc) in nz_jts.iter().enumerate() {
                                            let i_jt = active_jts[ia_loc];
                                            let dst = add_block(&mut u_s2_all[i_jt], key, blk_len);
                                            let col_off = iz * nr;
                                            for row in 0..n_rows {
                                                let base = row * nr;
                                                for ir_loc in 0..nr {
                                                    dst[base + ir_loc] +=
                                                        prod[(row, col_off + ir_loc)];
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // D2
                            for ic in 0..nc {
                                let Some(v_vec) = v_hc_ab.get(&(ia, ib, j_h, ikr, ic)) else {
                                    continue;
                                };
                                let Some(s_mat) = s2_j_map.get(&(ic, j_p, ikm, ikn)) else {
                                    continue;
                                };
                                let jc = cs.orbs[cs.core_indices[ic]].j;
                                let ph = phase_f(jv + jc - jpf);
                                for &i_jt in &active_jts {
                                    let j_tot = jtot_list[i_jt];
                                    let coef = ph * c_cyc1(jr, jc, jv, jhf, jpf, j_tot);
                                    if coef.abs() < 1.0e-18 {
                                        continue;
                                    }
                                    let dst = add_block(&mut u_s2_all[i_jt], key, blk_len);
                                    for im_loc in 0..nm {
                                        for in_loc in 0..nn {
                                            let sv = coef * s_mat[(im_loc, in_loc)];
                                            if sv == 0.0 {
                                                continue;
                                            }
                                            let base = (im_loc * nn + in_loc) * nr;
                                            for ir_loc in 0..nr {
                                                dst[base + ir_loc] += sv * v_vec[ir_loc];
                                            }
                                        }
                                    }
                                }
                            }

                            if include_wt2 {
                                // D3
                                for (iks, &ks) in kappas.iter().enumerate() {
                                    let Some(v_mat) = v_pp_v.get(&(j_p, ikm, ikn, iks)) else {
                                        continue;
                                    };
                                    let Some(t_mat) = t2_j_map.get(&(ia, ib, j_h, iks, ikr)) else {
                                        continue;
                                    };
                                    let js = j_from_kappa(ks);
                                    let mut jt_coefs: Vec<(usize, f64)> = Vec::new();
                                    for &i_jt in &active_jts {
                                        let j_tot = jtot_list[i_jt];
                                        let coef = c_cyc1(jv, js, jr, jpf, jhf, j_tot);
                                        if coef.abs() > 1.0e-18 {
                                            jt_coefs.push((i_jt, coef));
                                        }
                                    }
                                    if jt_coefs.is_empty() {
                                        continue;
                                    }
                                    let prod = crate::linalg::matmul(v_mat, t_mat);
                                    for &(i_jt, coef) in &jt_coefs {
                                        let dst = add_block(&mut u_t2_all[i_jt], key, blk_len);
                                        for row in 0..n_rows {
                                            let base = row * nr;
                                            for ir_loc in 0..nr {
                                                dst[base + ir_loc] += coef * prod[(row, ir_loc)];
                                            }
                                        }
                                    }
                                }

                                // D4
                                for &(ih1, ih2, pab_sign) in ab_perms {
                                    let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                                    let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                                    let j2_lo = (jv - jh1).abs().round() as usize;
                                    let j2_hi = (jv + jh1).round() as usize;
                                    for ic in 0..nc {
                                        let Some(t_mat) = t2_j_map.get(&(ic, ih2, j_p, ikm, ikn))
                                        else {
                                            continue;
                                        };
                                        let jc = cs.orbs[cs.core_indices[ic]].j;
                                        let mut j2_vecs: Vec<(usize, &Vec<f64>)> = Vec::new();
                                        for j2 in j2_lo..=j2_hi {
                                            if let Some(v_vec) = v_hc_va.get(&(ih1, j2, ikr, ic)) {
                                                j2_vecs.push((j2, v_vec));
                                            }
                                        }
                                        if j2_vecs.is_empty() {
                                            continue;
                                        }
                                        for &i_jt in &active_jts {
                                            let j_tot = jtot_list[i_jt];
                                            let mut v_sum = vec![0.0; nr];
                                            let mut v_nz = false;
                                            for &(j2, v_vec) in &j2_vecs {
                                                let j2f = j2 as f64;
                                                let c_hole = -pab_sign
                                                    * c_cyc1(jv, jh1, jh2, j2f, jhf, j_tot);
                                                if c_hole == 0.0 {
                                                    continue;
                                                }
                                                let c_part = c_cyc1(jr, jc, jh2, j2f, jpf, j_tot);
                                                let coef = c_hole * c_part;
                                                if coef.abs() < 1.0e-18 {
                                                    continue;
                                                }
                                                for ir_loc in 0..nr {
                                                    v_sum[ir_loc] += coef * v_vec[ir_loc];
                                                }
                                                v_nz = true;
                                            }
                                            if !v_nz {
                                                continue;
                                            }
                                            let dst = add_block(&mut u_t2_all[i_jt], key, blk_len);
                                            for im_loc in 0..nm {
                                                for in_loc in 0..nn {
                                                    let tv = t_mat[(im_loc, in_loc)];
                                                    if tv == 0.0 {
                                                        continue;
                                                    }
                                                    let base = (im_loc * nn + in_loc) * nr;
                                                    for ir_loc in 0..nr {
                                                        dst[base + ir_loc] += tv * v_sum[ir_loc];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            // Mirror `(ikm, ikn)` -> `(ikn, ikm)`
                            if ikm != ikn {
                                let anti_sg = -phase_f(jm + jn - jpf);
                                let key_tr = (ikn, ikm, j_p, ikr);
                                for &i_jt in &active_jts {
                                    if let Some(src) = u_s2_all[i_jt].get(&key).cloned() {
                                        let mut dst = vec![0.0; blk_len];
                                        for im_loc in 0..nm {
                                            for in_loc in 0..nn {
                                                let s_off = (im_loc * nn + in_loc) * nr;
                                                let d_off = (in_loc * nm + im_loc) * nr;
                                                for ir_loc in 0..nr {
                                                    dst[d_off + ir_loc] =
                                                        anti_sg * src[s_off + ir_loc];
                                                }
                                            }
                                        }
                                        u_s2_all[i_jt].insert(key_tr, dst);
                                    }
                                    if let Some(src) = u_t2_all[i_jt].get(&key).cloned() {
                                        let mut dst = vec![0.0; blk_len];
                                        for im_loc in 0..nm {
                                            for in_loc in 0..nn {
                                                let s_off = (im_loc * nn + in_loc) * nr;
                                                let d_off = (in_loc * nm + im_loc) * nr;
                                                for ir_loc in 0..nr {
                                                    dst[d_off + ir_loc] =
                                                        anti_sg * src[s_off + ir_loc];
                                                }
                                            }
                                        }
                                        u_t2_all[i_jt].insert(key_tr, dst);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // --- Antisymmetrize `S_3 = (W_s2 + W_t2) / D_3`, accumulate energy & reverse-mode `adj_u_s2_all` ---
            let mut grp_proj = 0.0_f64;
            let mut grp_var = 0.0_f64;
            let mut loc_r1 = vec![0.0_f64; nv_kv];
            let mut adj_u_s2_all: Vec<BlockMap> =
                if compute_r2 { (0..n_jt).map(|_| BTreeMap::new()).collect() } else { Vec::new() };

            for (i_jt, &jt2) in jt2_list.iter().enumerate() {
                let j_tot = jtot_list[i_jt];
                let sector_wt = sym_ab_fac * (jt2 as f64 + 1.0) / (12.0 * two_jv_p1);
                let u_s2 = &u_s2_all[i_jt];
                let u_t2 = &u_t2_all[i_jt];
                let mut sec_proj = 0.0_f64;
                let mut sec_var = 0.0_f64;

                for ikm in 0..n_kap {
                    let km = kappas[ikm];
                    let lm = l_from_kappa(km);
                    let jm = j_from_kappa(km);
                    let em_v = &kap_energies[ikm];
                    let nm = em_v.len();
                    for ikn in ikm..n_kap {
                        let kn = kappas[ikn];
                        let ln = l_from_kappa(kn);
                        let jn = j_from_kappa(kn);
                        let en_v = &kap_energies[ikn];
                        let nn = en_v.len();
                        let jp_lo = (jm - jn).abs().round() as usize;
                        let jp_hi = (jm + jn).round() as usize;
                        for ikr in ikn..n_kap {
                            let kr = kappas[ikr];
                            let lr = l_from_kappa(kr);
                            if (lm + ln + lr) % 2 != par_tot {
                                continue;
                            }
                            let perm_mult = if ikm == ikn && ikn == ikr {
                                1.0
                            } else if ikm == ikn || ikn == ikr {
                                3.0
                            } else {
                                6.0
                            };
                            let jr = j_from_kappa(kr);
                            let er_v = &kap_energies[ikr];
                            let nr = er_v.len();
                            let jp1_lo = (jn - jr).abs().round() as usize;
                            let jp1_hi = (jn + jr).round() as usize;
                            let jp2_lo = (jr - jm).abs().round() as usize;
                            let jp2_hi = (jr + jm).round() as usize;

                            let mut blk_proj = 0.0_f64;
                            let mut blk_var = 0.0_f64;
                            for j_p in jp_lo..=jp_hi {
                                let jpf = j_p as f64;
                                if j_tot < (jpf - jr).abs() - 1.0e-9 || j_tot > jpf + jr + 1.0e-9 {
                                    continue;
                                }
                                let key0 = (ikm, ikn, j_p, ikr);
                                let s0 = u_s2.get(&key0);
                                let t0 = u_t2.get(&key0);

                                let mut cyc1_all: Vec<(f64, usize)> = Vec::new();
                                let mut cyc1_s: Vec<(f64, &Vec<f64>)> = Vec::new();
                                let mut cyc1_t: Vec<(f64, &Vec<f64>)> = Vec::new();
                                for j1 in jp1_lo..=jp1_hi {
                                    let c = c_cyc1(jm, jn, jr, jpf, j1 as f64, j_tot);
                                    if c == 0.0 {
                                        continue;
                                    }
                                    cyc1_all.push((c, j1));
                                    let k1 = (ikn, ikr, j1, ikm);
                                    if let Some(v) = u_s2.get(&k1) {
                                        cyc1_s.push((c, v));
                                    }
                                    if let Some(v) = u_t2.get(&k1) {
                                        cyc1_t.push((c, v));
                                    }
                                }
                                let mut cyc2_all: Vec<(f64, usize)> = Vec::new();
                                let mut cyc2_s: Vec<(f64, &Vec<f64>)> = Vec::new();
                                let mut cyc2_t: Vec<(f64, &Vec<f64>)> = Vec::new();
                                for j2 in jp2_lo..=jp2_hi {
                                    let c = c_cyc1(jr, jm, jn, j2 as f64, jpf, j_tot);
                                    if c == 0.0 {
                                        continue;
                                    }
                                    cyc2_all.push((c, j2));
                                    let k2 = (ikr, ikm, j2, ikn);
                                    if let Some(v) = u_s2.get(&k2) {
                                        cyc2_s.push((c, v));
                                    }
                                    if let Some(v) = u_t2.get(&k2) {
                                        cyc2_t.push((c, v));
                                    }
                                }
                                if s0.is_none()
                                    && t0.is_none()
                                    && cyc1_s.is_empty()
                                    && cyc1_t.is_empty()
                                    && cyc2_s.is_empty()
                                    && cyc2_t.is_empty()
                                {
                                    continue;
                                }

                                let blk_len = nm * nn * nr;
                                let mut s3_buf =
                                    if compute_r2 { vec![0.0_f64; blk_len] } else { Vec::new() };
                                let mut any_s3 = false;
                                let g_scale = sector_wt * perm_mult;

                                for (im_loc, &em) in em_v.iter().enumerate() {
                                    for (in_loc, &en) in en_v.iter().enumerate() {
                                        let emn = e_hole - em - en;
                                        let idx0_base = (im_loc * nn + in_loc) * nr;
                                        for (ir_loc, &er) in er_v.iter().enumerate() {
                                            let idx0 = idx0_base + ir_loc;
                                            let idx1 = (in_loc * nr + ir_loc) * nm + im_loc;
                                            let idx2 = (ir_loc * nm + im_loc) * nn + in_loc;
                                            let mut ws = s0.map_or(0.0, |v| v[idx0]);
                                            for &(c, v) in &cyc1_s {
                                                ws += c * v[idx1];
                                            }
                                            for &(c, v) in &cyc2_s {
                                                ws += c * v[idx2];
                                            }
                                            let mut wt = t0.map_or(0.0, |v| v[idx0]);
                                            for &(c, v) in &cyc1_t {
                                                wt += c * v[idx1];
                                            }
                                            for &(c, v) in &cyc2_t {
                                                wt += c * v[idx2];
                                            }
                                            let w_tot = ws + wt;
                                            if w_tot != 0.0 {
                                                let s3_val = w_tot / (emn - er);
                                                blk_proj += ws * s3_val;
                                                blk_var += w_tot * s3_val;
                                                if compute_r2 {
                                                    s3_buf[idx0] = g_scale * s3_val;
                                                    any_s3 = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                if compute_r2 && any_s3 {
                                    let adj0 = add_block(&mut adj_u_s2_all[i_jt], key0, blk_len);
                                    for idx0 in 0..blk_len {
                                        adj0[idx0] += s3_buf[idx0];
                                    }
                                    for &(c, j1) in &cyc1_all {
                                        let k1 = (ikn, ikr, j1, ikm);
                                        let adj1 = add_block(&mut adj_u_s2_all[i_jt], k1, blk_len);
                                        for im_loc in 0..nm {
                                            for in_loc in 0..nn {
                                                let base0 = (im_loc * nn + in_loc) * nr;
                                                for ir_loc in 0..nr {
                                                    let g = s3_buf[base0 + ir_loc];
                                                    if g != 0.0 {
                                                        let idx1 =
                                                            (in_loc * nr + ir_loc) * nm + im_loc;
                                                        adj1[idx1] += c * g;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    for &(c, j2) in &cyc2_all {
                                        let k2 = (ikr, ikm, j2, ikn);
                                        let adj2 = add_block(&mut adj_u_s2_all[i_jt], k2, blk_len);
                                        for im_loc in 0..nm {
                                            for in_loc in 0..nn {
                                                let base0 = (im_loc * nn + in_loc) * nr;
                                                for ir_loc in 0..nr {
                                                    let g = s3_buf[base0 + ir_loc];
                                                    if g != 0.0 {
                                                        let idx2 =
                                                            (ir_loc * nm + im_loc) * nn + in_loc;
                                                        adj2[idx2] += c * g;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            sec_proj += perm_mult * blk_proj;
                            sec_var += perm_mult * blk_var;
                        }
                    }
                }
                grp_proj += sector_wt * sec_proj;
                grp_var += sector_wt * sec_var;

                // --- Exact `S_3 -> S_1`: `Delta R_1[r] = (1/4) sum_{a,b,m,n} <a b || m n> S_3(m n r; a b)` ---
                // Only `J_p == J_h` and spectator `ikr == ik_v` contribute!
                if compute_r1 {
                    if let Some(ik_v) = ik_v_opt {
                        let er_v = &kap_energies[ik_v];
                        let nr = er_v.len();
                        let r1_sec_wt = sym_ab_fac * (jt2 as f64 + 1.0) / (4.0 * two_jv_p1);
                        for ikm in 0..n_kap {
                            let km = kappas[ikm];
                            let jm = j_from_kappa(km);
                            let em_v = &kap_energies[ikm];
                            let nm = em_v.len();
                            for ikn in ikm..n_kap {
                                let Some(v_mat) = v_hh_pp.get(&(ia, ib, j_h, ikm, ikn)) else {
                                    continue;
                                };
                                let kn = kappas[ikn];
                                let jn = j_from_kappa(kn);
                                let en_v = &kap_energies[ikn];
                                let nn = en_v.len();
                                let mn_mult = if ikm == ikn { 1.0 } else { 2.0 };
                                let wt_mn = r1_sec_wt * mn_mult;

                                let key0 = (ikm, ikn, j_h, ik_v);
                                let s0 = u_s2.get(&key0);
                                let t0 = u_t2.get(&key0);
                                let jp1_lo = (jn - jv).abs().round() as usize;
                                let jp1_hi = (jn + jv).round() as usize;
                                let jp2_lo = (jv - jm).abs().round() as usize;
                                let jp2_hi = (jv + jm).round() as usize;
                                let mut cyc1_s: Vec<(f64, &Vec<f64>)> = Vec::new();
                                let mut cyc1_t: Vec<(f64, &Vec<f64>)> = Vec::new();
                                for j1 in jp1_lo..=jp1_hi {
                                    let c = c_cyc1(jm, jn, jv, jhf, j1 as f64, j_tot);
                                    if c == 0.0 {
                                        continue;
                                    }
                                    let k1 = (ikn, ik_v, j1, ikm);
                                    if let Some(v) = u_s2.get(&k1) {
                                        cyc1_s.push((c, v));
                                    }
                                    if let Some(v) = u_t2.get(&k1) {
                                        cyc1_t.push((c, v));
                                    }
                                }
                                let mut cyc2_s: Vec<(f64, &Vec<f64>)> = Vec::new();
                                let mut cyc2_t: Vec<(f64, &Vec<f64>)> = Vec::new();
                                for j2 in jp2_lo..=jp2_hi {
                                    let c = c_cyc1(jv, jm, jn, j2 as f64, jhf, j_tot);
                                    if c == 0.0 {
                                        continue;
                                    }
                                    let k2 = (ik_v, ikm, j2, ikn);
                                    if let Some(v) = u_s2.get(&k2) {
                                        cyc2_s.push((c, v));
                                    }
                                    if let Some(v) = u_t2.get(&k2) {
                                        cyc2_t.push((c, v));
                                    }
                                }
                                if s0.is_none()
                                    && t0.is_none()
                                    && cyc1_s.is_empty()
                                    && cyc1_t.is_empty()
                                    && cyc2_s.is_empty()
                                    && cyc2_t.is_empty()
                                {
                                    continue;
                                }
                                for (im_loc, &em) in em_v.iter().enumerate() {
                                    for (in_loc, &en) in en_v.iter().enumerate() {
                                        let v_mn = v_mat[(im_loc, in_loc)];
                                        if v_mn == 0.0 {
                                            continue;
                                        }
                                        let w_v = wt_mn * v_mn;
                                        let emn = e_hole - em - en;
                                        let idx0_base = (im_loc * nn + in_loc) * nr;
                                        for (ir_loc, &er) in er_v.iter().enumerate() {
                                            let idx0 = idx0_base + ir_loc;
                                            let idx1 = (in_loc * nr + ir_loc) * nm + im_loc;
                                            let idx2 = (ir_loc * nm + im_loc) * nn + in_loc;
                                            let mut w_tot = s0.map_or(0.0, |v| v[idx0])
                                                + t0.map_or(0.0, |v| v[idx0]);
                                            for &(c, v) in &cyc1_s {
                                                w_tot += c * v[idx1];
                                            }
                                            for &(c, v) in &cyc1_t {
                                                w_tot += c * v[idx1];
                                            }
                                            for &(c, v) in &cyc2_s {
                                                w_tot += c * v[idx2];
                                            }
                                            for &(c, v) in &cyc2_t {
                                                w_tot += c * v[idx2];
                                            }
                                            if w_tot != 0.0 {
                                                loc_r1[ir_loc] += w_v * w_tot / (emn - er);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // --- Reverse-mode adjoint `adj_u_s2_all -> loc_adj_s2_j` (exact transpose of mirror + D1 + D2) ---
            let mut loc_adj_s2_j: AdjS2Map = BTreeMap::new();
            if compute_r2 {
                // Fold mirror `(ikn, ikm) -> (ikm, ikn)` for `ikm < ikn`
                for adj_map in &mut adj_u_s2_all {
                    let keys_hi: Vec<(usize, usize, usize, usize)> =
                        adj_map.keys().copied().filter(|&(ikm, ikn, _, _)| ikm > ikn).collect();
                    for key_hi in keys_hi {
                        let (ikn, ikm, j_p, ikr) = key_hi; // note ikm < ikn
                        let src = adj_map.remove(&key_hi).unwrap();
                        let jm = j_from_kappa(kappas[ikm]);
                        let jn = j_from_kappa(kappas[ikn]);
                        let nm = kap_energies[ikm].len();
                        let nn = kap_energies[ikn].len();
                        let nr = kap_energies[ikr].len();
                        let anti_sg = -phase_f(jm + jn - (j_p as f64));
                        let dst = add_block(adj_map, (ikm, ikn, j_p, ikr), nm * nn * nr);
                        for im_loc in 0..nm {
                            for in_loc in 0..nn {
                                let d_off = (im_loc * nn + in_loc) * nr;
                                let s_off = (in_loc * nm + im_loc) * nr;
                                for ir_loc in 0..nr {
                                    dst[d_off + ir_loc] += anti_sg * src[s_off + ir_loc];
                                }
                            }
                        }
                    }
                }

                // Backpropagate through D1 and D2 for every `(ikm <= ikn, ikr, j_p)`
                for ikm in 0..n_kap {
                    let km = kappas[ikm];
                    let lm = l_from_kappa(km);
                    let jm = j_from_kappa(km);
                    let nm = kap_energies[ikm].len();
                    for ikn in ikm..n_kap {
                        let kn = kappas[ikn];
                        let ln = l_from_kappa(kn);
                        let jn = j_from_kappa(kn);
                        let nn = kap_energies[ikn].len();
                        let jp_lo = (jm - jn).abs().round() as usize;
                        let jp_hi = (jm + jn).round() as usize;
                        for ikr in 0..n_kap {
                            let kr = kappas[ikr];
                            let lr = l_from_kappa(kr);
                            if (lm + ln + lr) % 2 != par_tot {
                                continue;
                            }
                            let jr = j_from_kappa(kr);
                            let nr = kap_energies[ikr].len();
                            for j_p in jp_lo..=jp_hi {
                                let jpf = j_p as f64;
                                let key = (ikm, ikn, j_p, ikr);
                                active_jts.clear();
                                for (i_jt, &j_tot) in jtot_list.iter().enumerate() {
                                    if j_tot >= (jpf - jr).abs() - 1.0e-9
                                        && j_tot <= jpf + jr + 1.0e-9
                                        && adj_u_s2_all[i_jt].contains_key(&key)
                                    {
                                        active_jts.push(i_jt);
                                    }
                                }
                                if active_jts.is_empty() {
                                    continue;
                                }
                                let n_rows = nm * nn;

                                // D1^T: accumulate `adj_j2` per `j2` then one BLAS `v_mat^T * adj_j2`!
                                for &(ih1, ih2, pab_sign) in ab_perms {
                                    let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                                    let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                                    let j2_lo = (jv - jh2).abs().round() as usize;
                                    let j2_hi = (jv + jh2).round() as usize;
                                    for (iks, &ks) in kappas.iter().enumerate() {
                                        let Some(v_mat) = v_pp_a[ih1].get(&(j_p, ikm, ikn, iks))
                                        else {
                                            continue;
                                        };
                                        let js = j_from_kappa(ks);
                                        let ns = v_mat.ncols();
                                        let mut j2_list: Vec<usize> = Vec::new();
                                        for j2 in j2_lo..=j2_hi {
                                            let j2f = j2 as f64;
                                            if j2f >= (js - jr).abs() - 1.0e-9
                                                && j2f <= js + jr + 1.0e-9
                                            {
                                                j2_list.push(j2);
                                            }
                                        }
                                        if j2_list.is_empty() {
                                            continue;
                                        }
                                        let n_j2 = j2_list.len();
                                        let mut adj_stack = Mat::<f64>::zeros(n_rows, n_j2 * nr);
                                        let mut any_j2 = vec![false; n_j2];
                                        for &i_jt in &active_jts {
                                            let j_tot = jtot_list[i_jt];
                                            let adj_u = &adj_u_s2_all[i_jt][&key];
                                            for (kj, &j2) in j2_list.iter().enumerate() {
                                                let j2f = j2 as f64;
                                                let c_hole = pab_sign
                                                    * phase_f(jh2 + jv - j2f)
                                                    * c_cyc1(jh1, jh2, jv, jhf, j2f, j_tot);
                                                if c_hole == 0.0 {
                                                    continue;
                                                }
                                                let c_part = phase_f(jh1 + js - jpf)
                                                    * c_cyc1(jh1, js, jr, jpf, j2f, j_tot);
                                                let coef = c_hole * c_part;
                                                if coef.abs() <= 1.0e-18 {
                                                    continue;
                                                }
                                                any_j2[kj] = true;
                                                let col0 = kj * nr;
                                                for row in 0..n_rows {
                                                    let base = row * nr;
                                                    for ir_loc in 0..nr {
                                                        adj_stack[(row, col0 + ir_loc)] +=
                                                            coef * adj_u[base + ir_loc];
                                                    }
                                                }
                                            }
                                        }
                                        if !any_j2.iter().any(|&b| b) {
                                            continue;
                                        }
                                        let prod = crate::linalg::matmul_tr_a(v_mat, &adj_stack); // ns x (n_j2 * nr)
                                        for (kj, &j2) in j2_list.iter().enumerate() {
                                            if !any_j2[kj] {
                                                continue;
                                            }
                                            let dst = loc_adj_s2_j
                                                .entry((ih2, j2, iks, ikr))
                                                .or_insert_with(|| Mat::<f64>::zeros(ns, nr));
                                            let col0 = kj * nr;
                                            for is_loc in 0..ns {
                                                for ir_loc in 0..nr {
                                                    dst[(is_loc, ir_loc)] +=
                                                        prod[(is_loc, col0 + ir_loc)];
                                                }
                                            }
                                        }
                                    }
                                }

                                // D2^T: `adj_s2_j[(ic, j_p, ikm, ikn)][im, in] += sum_{i_jt, ir} coef * adj_u * v_vec[ir]`
                                for ic in 0..nc {
                                    let Some(v_vec) = v_hc_ab.get(&(ia, ib, j_h, ikr, ic)) else {
                                        continue;
                                    };
                                    let jc = cs.orbs[cs.core_indices[ic]].j;
                                    let ph = phase_f(jv + jc - jpf);
                                    for &i_jt in &active_jts {
                                        let j_tot = jtot_list[i_jt];
                                        let coef = ph * c_cyc1(jr, jc, jv, jhf, jpf, j_tot);
                                        if coef.abs() < 1.0e-18 {
                                            continue;
                                        }
                                        let adj_u = &adj_u_s2_all[i_jt][&key];
                                        let dst = loc_adj_s2_j
                                            .entry((ic, j_p, ikm, ikn))
                                            .or_insert_with(|| Mat::<f64>::zeros(nm, nn));
                                        for im_loc in 0..nm {
                                            for in_loc in 0..nn {
                                                let base = (im_loc * nn + in_loc) * nr;
                                                let mut dot = 0.0;
                                                for ir_loc in 0..nr {
                                                    dot += adj_u[base + ir_loc] * v_vec[ir_loc];
                                                }
                                                dst[(im_loc, in_loc)] += coef * dot;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            (grp_proj, grp_var, loc_r1, loc_adj_s2_j)
        })
        .collect();

    // 4. Reduce scalars, `delta_r1`, and `adj_s2_j -> delta_r2`
    let mut tot_proj = 0.0;
    let mut tot_var = 0.0;
    let mut delta_r1 = vec![0.0; nv];
    let mut adj_s2_j: AdjS2Map = BTreeMap::new();
    for (p, v, loc_r1, loc_adj) in group_outs {
        tot_proj += p;
        tot_var += v;
        if compute_r1 {
            if let Some(ik_v) = ik_v_opt {
                let vv = &cs.virt_pos_by_kap[&kappas[ik_v]];
                for (ir_loc, &(pr, _)) in vv.iter().enumerate() {
                    delta_r1[pr] += loc_r1[ir_loc];
                }
            }
        }
        if compute_r2 {
            for (key, mat) in loc_adj {
                adj_s2_j
                    .entry(key)
                    .and_modify(|e| {
                        *e += &mat;
                    })
                    .or_insert(mat);
            }
        }
    }

    let mut delta_r2 = DoublesTensor::zeros(cs.k_max, 1, nc, nv);
    if compute_r2 && !adj_s2_j.is_empty() {
        // Antisymmetrize `adj_s2_j` in `(s, r)` so `tilde(delta_r2) == 2 * delta_r2` cleanly,
        // then transform back to `k`-coupled `delta_r2(k, 0, ib, ps, pr)` via exact 6j orthogonality.
        let mut adj_anti: AdjS2Map = BTreeMap::new();
        for (&(ib, j2, iks, ikr), mat) in &adj_s2_j {
            let js = j_from_kappa(kappas[iks]);
            let jr = j_from_kappa(kappas[ikr]);
            let ns = mat.nrows();
            let nr = mat.ncols();
            let anti_sg = -phase_f(js + jr - (j2 as f64));
            let dst =
                adj_anti.entry((ib, j2, iks, ikr)).or_insert_with(|| Mat::<f64>::zeros(ns, nr));
            for is_ in 0..ns {
                for ir in 0..nr {
                    dst[(is_, ir)] += 0.5 * mat[(is_, ir)];
                }
            }
            let dst_tr =
                adj_anti.entry((ib, j2, ikr, iks)).or_insert_with(|| Mat::<f64>::zeros(nr, ns));
            for is_ in 0..ns {
                for ir in 0..nr {
                    dst_tr[(ir, is_)] += 0.5 * anti_sg * mat[(is_, ir)];
                }
            }
        }

        for (&(ib, j2, iks, ikr), g_mat) in &adj_anti {
            let b = cs.core_indices[ib];
            let jb = cs.orbs[b].j;
            let ks = kappas[iks];
            let kr = kappas[ikr];
            let js = j_from_kappa(ks);
            let jr = j_from_kappa(kr);
            let vs = &cs.virt_pos_by_kap[&ks];
            let vr = &cs.virt_pos_by_kap[&kr];
            let j2f = j2 as f64;
            let k_lo = ((js - jv).abs().max((jr - jb).abs())).round() as usize;
            let k_hi = ((js + jv).min(jr + jb)).round() as usize;
            for k in k_lo..=k_hi.min(cs.k_max) {
                let w6 = wigner6j(js, jr, j2f, jb, jv, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let wt = two_jv_p1 * ((2 * k + 1) as f64) * phase_f(jr + jv + j2f + k as f64) * w6;
                for (is_, &(ps, _)) in vs.iter().enumerate() {
                    for (ir, &(pr, _)) in vr.iter().enumerate() {
                        let gv = g_mat[(is_, ir)];
                        if gv != 0.0 {
                            let cur = delta_r2.get(k, 0, ib, ps, pr);
                            delta_r2.set(k, 0, ib, ps, pr, cur + wt * gv);
                        }
                    }
                }
            }
        }
    }

    EaCcsdt1bFeedback { delta_r1, delta_r2, e_t4_proj_au: tot_proj, e_t4_var_au: tot_var }
}
