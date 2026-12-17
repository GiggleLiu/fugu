//! Nonlinear relativistic CCSD core/valence solvers and core-relaxation corrections.

#[cfg(test)]
pub(super) use super::ccsd_core::solve_ccsd_core_impl;
use super::*;

/// Simultaneous $T_1$-dressed particle-particle ladder `PP_k(m, n; h1, h2)` AND core-core
/// `J`-scheme contraction `Z_J(c, d; h1, h2) = sum_{r, s} V_J(c, d; r, s) rho_J(r, s)`
/// (used for nonlinear $T_2^2$ `W_cdab` in core CCSD and the 3-body `E2` term in valence EA-CCSD).
pub(super) fn compute_pp_ladder_and_z_cd(
    cs: &CoulombSpace,
    t1_coul: &T1CoulombFactors,
    h1_orb: usize,
    h2_orb: usize,
    rho_slice: impl Fn(usize, usize, usize) -> f64,
) -> (Vec<f64>, BTreeMap<usize, Vec<f64>>) {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let j1 = cs.orbs[h1_orb].j;
    let j2 = cs.orbs[h2_orb].j;
    let par_h = (cs.orbs[h1_orb].l + cs.orbs[h2_orb].l) % 2;

    let j_lo = (j1 - j2).abs().round() as usize;
    let j_hi = (j1 + j2).round() as usize;
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();

    let mut pp_k = vec![0.0; (cs.k_max + 1) * nv * nv];
    let mut z_cd_by_j: BTreeMap<usize, Vec<f64>> = BTreeMap::new();

    for j_tot in j_lo..=j_hi {
        let jf = j_tot as f64;
        let mut ch_pairs: Vec<(i32, i32)> = Vec::new();
        for &ka in &kappas {
            let la = l_from_kappa(ka);
            let ja = j_from_kappa(ka);
            for &kb in &kappas {
                let lb = l_from_kappa(kb);
                let jb = j_from_kappa(kb);
                if (la + lb) % 2 != par_h {
                    continue;
                }
                if jf < (ja - jb).abs() - 1.0e-9 || jf > ja + jb + 1.0e-9 {
                    continue;
                }
                ch_pairs.push((ka, kb));
            }
        }
        if ch_pairs.is_empty() {
            continue;
        }

        let mut by_km: BTreeMap<i32, Vec<(usize, i32)>> = BTreeMap::new();
        for (im_pair, &(km, kn)) in ch_pairs.iter().enumerate() {
            by_km.entry(km).or_default().push((im_pair, kn));
        }

        // Step 1: transform rho_k(r, s) -> rho_J^T(s, r)
        let mut rho_jt_blocks: Vec<Option<Mat<f64>>> = Vec::with_capacity(ch_pairs.len());
        for &(kr, ks) in &ch_pairs {
            let vr = &cs.virt_pos_by_kap[&kr];
            let vs = &cs.virt_pos_by_kap[&ks];
            let jr = j_from_kappa(kr);
            let js = j_from_kappa(ks);
            let k_lo = ((jr - j1).abs().max((js - j2).abs())).round() as usize;
            let k_hi = ((jr + j1).min(js + j2)).round() as usize;
            let mut k_weights: Vec<(usize, f64)> = Vec::new();
            for k in k_lo..=k_hi.min(cs.k_max) {
                let w6 = wigner6j(jr, js, jf, j2, j1, k as f64);
                if w6 != 0.0 {
                    k_weights.push((k, phase_f(js + j1 + jf + k as f64) * w6));
                }
            }
            let mut mat_t = Mat::<f64>::zeros(vs.len(), vr.len());
            let mut max_abs = 0.0_f64;
            for (ir, &(pr, _)) in vr.iter().enumerate() {
                for (is_, &(ps, _)) in vs.iter().enumerate() {
                    let mut acc = 0.0;
                    for &(k, wt) in &k_weights {
                        acc += wt * rho_slice(k, pr, ps);
                    }
                    mat_t[(is_, ir)] = acc;
                    max_abs = max_abs.max(acc.abs());
                }
            }
            if max_abs > 1.0e-18 {
                rho_jt_blocks.push(Some(mat_t));
            } else {
                rho_jt_blocks.push(None);
            }
        }

        // Step 2a: contract T1-dressed PP_J(m, n) = sum_{r, s} V^{T1}_J(mn; rs) rho_J(r, s)
        let mut pp_j_blocks: Vec<Mat<f64>> = ch_pairs
            .iter()
            .map(|&(km, kn)| {
                Mat::<f64>::zeros(cs.virt_pos_by_kap[&km].len(), cs.virt_pos_by_kap[&kn].len())
            })
            .collect();

        // Step 2b: simultaneously contract bare core-core Z_J(c, d) = sum_{r, s} V_J(cd; rs) rho_J(r, s)
        let mut z_cd = vec![0.0; nc * nc];
        let mut core_pairs_j: Vec<(usize, usize)> = Vec::new();
        for ic in 0..nc {
            let oc = &cs.orbs[cs.core_indices[ic]];
            for id in 0..nc {
                let od = &cs.orbs[cs.core_indices[id]];
                if (oc.l + od.l) % 2 != par_h {
                    continue;
                }
                if jf < (oc.j - od.j).abs() - 1.0e-9 || jf > oc.j + od.j + 1.0e-9 {
                    continue;
                }
                core_pairs_j.push((ic, id));
            }
        }

        for (ir_pair, &(kr, ks)) in ch_pairs.iter().enumerate() {
            let Some(rho_jt) = &rho_jt_blocks[ir_pair] else {
                continue;
            };
            let vr = &cs.virt_pos_by_kap[&kr];
            let vs = &cs.virt_pos_by_kap[&ks];
            let lr = l_from_kappa(kr);
            let ls = l_from_kappa(ks);
            let jr = j_from_kappa(kr);
            let js = j_from_kappa(ks);
            let nr = vr.len();
            let ns = vs.len();

            for (&km, kn_list) in &by_km {
                let lm = l_from_kappa(km);
                let jm = j_from_kappa(km);
                let nm = cs.virt_pos_by_kap[&km].len();
                let k1_lo = lm.abs_diff(lr);
                let k1_hi = (lm + lr).min(k_coul_max);
                for k1 in k1_lo..=k1_hi {
                    if !(lm + lr + k1).is_multiple_of(2) {
                        continue;
                    }
                    let Some(b_col) = t1_coul.b_vv_col[k1].get(&(km, kr)) else {
                        continue;
                    };
                    let mut active_kns: Vec<(usize, i32, f64)> = Vec::new();
                    for &(im_pair, kn) in kn_list {
                        let ln = l_from_kappa(kn);
                        if !(ln + ls + k1).is_multiple_of(2) || k1 < ln.abs_diff(ls) || k1 > ln + ls
                        {
                            continue;
                        }
                        if !t1_coul.b_vv_row[k1].contains_key(&(kn, ks)) {
                            continue;
                        }
                        let jn = j_from_kappa(kn);
                        let w6 = wigner6j(jm, jn, jf, js, jr, k1 as f64);
                        if w6 != 0.0 {
                            active_kns.push((im_pair, kn, phase_f(jn + jr + jf) * w6));
                        }
                    }
                    if active_kns.is_empty() {
                        continue;
                    }
                    let rk = cs.rank(k1);
                    let tmp = crate::linalg::matmul_to_flat_col_major(rho_jt, b_col);
                    for (im_pair, kn, ang_fac) in active_kns {
                        let b_row = &t1_coul.b_vv_row[k1][&(kn, ks)];
                        crate::linalg::matmul_slice_into_tr_add(
                            &mut pp_j_blocks[im_pair],
                            ang_fac,
                            b_row,
                            &tmp,
                            ns * rk,
                            nm,
                        );
                    }
                }
                // Optional signed rank-one channel (k1 = 1): -coupling * u_t1(m, r) * u_t1(n, s)
                if let Some(s1) = &t1_coul.signed_k1 {
                    if lm.abs_diff(lr) <= 1 && 1 <= lm + lr && (lm + lr + 1).is_multiple_of(2) {
                        let vm = &cs.virt_pos_by_kap[&km];
                        let mut tmp_s = Mat::<f64>::zeros(ns, nm);
                        for (im, &(_, om)) in vm.iter().enumerate() {
                            for (is_, _) in vs.iter().enumerate() {
                                let mut acc = 0.0;
                                for (ir, &(_, or_)) in vr.iter().enumerate() {
                                    acc += rho_jt[(is_, ir)] * s1.reduced_me(om, or_);
                                }
                                tmp_s[(is_, im)] = acc;
                            }
                        }
                        for &(im_pair, kn) in kn_list {
                            let ln = l_from_kappa(kn);
                            if ln.abs_diff(ls) > 1
                                || 1 > ln + ls
                                || !(ln + ls + 1).is_multiple_of(2)
                            {
                                continue;
                            }
                            let jn = j_from_kappa(kn);
                            let w6 = wigner6j(jm, jn, jf, js, jr, 1.0);
                            if w6 == 0.0 {
                                continue;
                            }
                            let scale = -s1.coupling * phase_f(jn + jr + jf) * w6;
                            let vn = &cs.virt_pos_by_kap[&kn];
                            let pp_j = &mut pp_j_blocks[im_pair];
                            for (in_, &(_, on)) in vn.iter().enumerate() {
                                for (im, _) in vm.iter().enumerate() {
                                    let mut dot = 0.0;
                                    for (is_, &(_, os)) in vs.iter().enumerate() {
                                        dot += s1.reduced_me(on, os) * tmp_s[(is_, im)];
                                    }
                                    pp_j[(im, in_)] += scale * dot;
                                }
                            }
                        }
                    }
                }
            }

            // Core-core Z_J(c, d) contraction using bare `cs.b_factor(k1, c, r)` and `cs.b_factor(k1, d, s)`
            for &(ic, id) in &core_pairs_j {
                let c = cs.core_indices[ic];
                let d = cs.core_indices[id];
                let oc = &cs.orbs[c];
                let od = &cs.orbs[d];
                let k1_lo = oc.l.abs_diff(lr).max(od.l.abs_diff(ls));
                let k1_hi = (oc.l + lr).min(od.l + ls).min(k_coul_max);
                for k1 in k1_lo..=k1_hi {
                    if !(oc.l + lr + k1).is_multiple_of(2) || !(od.l + ls + k1).is_multiple_of(2) {
                        continue;
                    }
                    let w6 = wigner6j(oc.j, od.j, jf, js, jr, k1 as f64);
                    if w6 == 0.0 {
                        continue;
                    }
                    let rk = cs.rank(k1);
                    if rk == 0
                        || cs.b_factor(k1, c, vr[0].1).is_none()
                        || cs.b_factor(k1, d, vs[0].1).is_none()
                    {
                        continue;
                    }
                    let mut b_cr = Mat::<f64>::zeros(nr, rk);
                    for (ir, &(_, r_orb)) in vr.iter().enumerate() {
                        let bf = cs.b_factor(k1, c, r_orb).unwrap();
                        for alpha in 0..rk {
                            b_cr[(ir, alpha)] = bf[alpha];
                        }
                    }
                    let tmp_c = rho_jt * b_cr; // ns x rk
                    let mut dot = 0.0;
                    for (is_, &(_, s_orb)) in vs.iter().enumerate() {
                        let bf = cs.b_factor(k1, d, s_orb).unwrap();
                        for alpha in 0..rk {
                            dot += tmp_c[(is_, alpha)] * bf[alpha];
                        }
                    }
                    z_cd[ic * nc + id] += phase_f(od.j + jr + jf) * w6 * dot;
                }
                if let Some(s1) = &cs.signed_k1 {
                    if oc.l.abs_diff(lr) <= 1
                        && 1 <= oc.l + lr
                        && od.l.abs_diff(ls) <= 1
                        && 1 <= od.l + ls
                        && (oc.l + lr + 1).is_multiple_of(2)
                        && (od.l + ls + 1).is_multiple_of(2)
                    {
                        let w6 = wigner6j(oc.j, od.j, jf, js, jr, 1.0);
                        if w6 != 0.0 {
                            let mut dot = 0.0;
                            for (is_, &(_, s_orb)) in vs.iter().enumerate() {
                                let uds = s1.reduced_me(d, s_orb);
                                if uds == 0.0 {
                                    continue;
                                }
                                let mut row_sum = 0.0;
                                for (ir, &(_, r_orb)) in vr.iter().enumerate() {
                                    row_sum += rho_jt[(is_, ir)] * s1.reduced_me(c, r_orb);
                                }
                                dot += uds * row_sum;
                            }
                            z_cd[ic * nc + id] += -s1.coupling * phase_f(od.j + jr + jf) * w6 * dot;
                        }
                    }
                }
            }
        }

        if z_cd.iter().any(|&v| v.abs() > 1.0e-18) {
            z_cd_by_j.insert(j_tot, z_cd);
        }

        // Step 3: inverse-transform PP_J(m, n) -> PP_k(m, n)
        let two_j_p1 = (2 * j_tot + 1) as f64;
        for (im_pair, &(km, kn)) in ch_pairs.iter().enumerate() {
            let pp_j = &pp_j_blocks[im_pair];
            let vm = &cs.virt_pos_by_kap[&km];
            let vn = &cs.virt_pos_by_kap[&kn];
            let jm = j_from_kappa(km);
            let jn = j_from_kappa(kn);
            let k_lo = ((jm - j1).abs().max((jn - j2).abs())).round() as usize;
            let k_hi = ((jm + j1).min(jn + j2)).round() as usize;
            for k in k_lo..=k_hi.min(cs.k_max) {
                let w6 = wigner6j(jm, jn, jf, j2, j1, k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let wt = ((2 * k + 1) as f64) * two_j_p1 * phase_f(jn + j1 + jf + k as f64) * w6;
                let k_off = k * nv;
                for (im, &(pm, _)) in vm.iter().enumerate() {
                    let row_off = (k_off + pm) * nv;
                    for (in_, &(pn, _)) in vn.iter().enumerate() {
                        pp_k[row_off + pn] += wt * pp_j[(im, in_)];
                    }
                }
            }
        }
    }

    (pp_k, z_cd_by_j)
}

/// Generalized hole-hole ladder `HH_k(m, n; h1, h2)` using an arbitrary `x_cd(k, c, d)` vertex
/// (e.g. $T_1$-dressed `X_k^{T1}(c, d; h1, h2)`) plus an optional extra `J`-scheme `z_cd_by_j`
/// contribution (for nonlinear $T_2^2$ `W_cdab` and valence 3-body `E2`).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_hh_ladder_general(
    cs: &CoulombSpace,
    j1: f64,
    l1: usize,
    j2: f64,
    l2: usize,
    core_t2: &DoublesTensor,
    x_cd: impl Fn(usize, usize, usize) -> f64,
    extra_v_j: Option<&BTreeMap<usize, Vec<f64>>>,
) -> Vec<f64> {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let par_h = (l1 + l2) % 2;
    let j_lo = (j1 - j2).abs().round() as usize;
    let j_hi = (j1 + j2).round() as usize;
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();

    let mut hh_k = vec![0.0; (cs.k_max + 1) * nv * nv];

    for j_tot in j_lo..=j_hi {
        let jf = j_tot as f64;
        let two_j_p1 = (2 * j_tot + 1) as f64;
        let z_j_opt = extra_v_j.and_then(|m| m.get(&j_tot));

        let mut v_cd_j = Vec::new();
        for ic in 0..nc {
            let c = cs.core_indices[ic];
            let jc = cs.orbs[c].j;
            let lc = cs.orbs[c].l;
            for id in 0..nc {
                let d = cs.core_indices[id];
                let jd = cs.orbs[d].j;
                let ld = cs.orbs[d].l;
                if (lc + ld) % 2 != par_h {
                    continue;
                }
                if jf < (jc - jd).abs() - 1.0e-9 || jf > jc + jd + 1.0e-9 {
                    continue;
                }
                let k_lo = lc.abs_diff(l1).max(ld.abs_diff(l2));
                let k_hi = (lc + l1).min(ld + l2).min(cs.k_max);
                let mut vj = z_j_opt.map_or(0.0, |z| z[ic * nc + id]);
                for k in k_lo..=k_hi {
                    if !(lc + l1 + k).is_multiple_of(2) || !(ld + l2 + k).is_multiple_of(2) {
                        continue;
                    }
                    let w6 = wigner6j(jc, jd, jf, j2, j1, k as f64);
                    if w6 != 0.0 {
                        vj += phase_f(jd + j1 + jf + k as f64) * w6 * x_cd(k, c, d);
                    }
                }
                if vj.abs() > 1.0e-18 {
                    v_cd_j.push((ic, id, jc, jd, vj));
                }
            }
        }
        if v_cd_j.is_empty() {
            continue;
        }

        for &km in &kappas {
            let vm = &cs.virt_pos_by_kap[&km];
            let lm = l_from_kappa(km);
            let jm = j_from_kappa(km);
            let nm = vm.len();
            for &kn in &kappas {
                let ln = l_from_kappa(kn);
                if (lm + ln) % 2 != par_h {
                    continue;
                }
                let jn = j_from_kappa(kn);
                if jf < (jm - jn).abs() - 1.0e-9 || jf > jm + jn + 1.0e-9 {
                    continue;
                }
                let vn = &cs.virt_pos_by_kap[&kn];
                let nn = vn.len();

                let k_out_lo = ((jm - j1).abs().max((jn - j2).abs())).round() as usize;
                let k_out_hi = ((jm + j1).min(jn + j2)).round() as usize;
                let mut out_weights: Vec<(usize, f64)> = Vec::new();
                for k in k_out_lo..=k_out_hi.min(cs.k_max) {
                    let w6 = wigner6j(jm, jn, jf, j2, j1, k as f64);
                    if w6 != 0.0 {
                        out_weights.push((
                            k,
                            ((2 * k + 1) as f64) * two_j_p1 * phase_f(jn + j1 + jf + k as f64) * w6,
                        ));
                    }
                }
                if out_weights.is_empty() {
                    continue;
                }

                let mut in_terms: Vec<(usize, usize, usize, f64)> = Vec::new();
                for &(ic, id, jc, jd, vj) in &v_cd_j {
                    let k_lo = ((jm - jc).abs().max((jn - jd).abs())).round() as usize;
                    let k_hi = ((jm + jc).min(jn + jd)).round() as usize;
                    for k in k_lo..=k_hi.min(cs.k_max) {
                        let w6 = wigner6j(jm, jn, jf, jd, jc, k as f64);
                        if w6 != 0.0 {
                            in_terms.push((ic, id, k, phase_f(jn + jc + jf + k as f64) * w6 * vj));
                        }
                    }
                }
                if in_terms.is_empty() {
                    continue;
                }

                let mut hh_j = vec![0.0; nm * nn];
                for &(ic, id, k, w_in) in &in_terms {
                    for (im, &(pm, _)) in vm.iter().enumerate() {
                        let row = im * nn;
                        for (in_, &(pn, _)) in vn.iter().enumerate() {
                            hh_j[row + in_] += w_in * core_t2.get(k, ic, id, pm, pn);
                        }
                    }
                }
                for &(k, w_out) in &out_weights {
                    let k_off = k * nv;
                    for (im, &(pm, _)) in vm.iter().enumerate() {
                        let row = im * nn;
                        let dst_off = (k_off + pm) * nv;
                        for (in_, &(pn, _)) in vn.iter().enumerate() {
                            hh_k[dst_off + pn] += w_out * hh_j[row + in_];
                        }
                    }
                }
            }
        }
    }

    hh_k
}

/// Evaluate exact spherical-scalar $T_1$-Fock contraction $\sum_{b, s} t_s^b \langle \tilde{p}_{\text{bra}} b || \tilde{q}_{\text{ket}} s \rangle$
/// for a pair of orbitals `(p, q)` with the same Dirac `kappa`.
pub(super) fn eval_f_t1_pair(
    cs: &CoulombSpace,
    t1_coul: &T1CoulombFactors,
    t1: &[f64],
    p: usize,
    q: usize,
) -> f64 {
    let op = &cs.orbs[p];
    let two_jp_p1 = 2.0 * op.j + 1.0;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);

    let mut acc = 0.0;
    for ib in 0..nc {
        let b = cs.core_indices[ib];
        let ob = &cs.orbs[b];
        let Some(vs_list) = cs.virt_pos_by_kap.get(&ob.kappa) else {
            continue;
        };
        let two_jb_p1 = 2.0 * ob.j + 1.0;
        let k_lo = op.l.abs_diff(ob.l);
        let k_hi = (op.l + ob.l).min(k_coul_max);
        for &(is_, s) in vs_list {
            let tsb = t1[ib * nv + is_];
            if tsb == 0.0 {
                continue;
            }
            let mut c_bs = (two_jb_p1 / two_jp_p1).sqrt() * t1_coul.x_k(0, p, b, q, s);
            for k in k_lo..=k_hi {
                if !(op.l + ob.l + k).is_multiple_of(2) {
                    continue;
                }
                let x_ex = t1_coul.x_k(k, p, b, s, q);
                if x_ex != 0.0 {
                    c_bs -= phase_f(op.j + ob.j + (k as f64) + 1.0) * x_ex / two_jp_p1;
                }
            }
            acc += c_bs * tsb;
        }
    }
    acc
}

/// Build the 1-body similarity-transformed Fock intermediates `f_ar`, `f_mr_bar`, `f_ca_bar`
/// from `(t1, t2_tilde, t1_coul)`.
pub(super) fn build_one_body_hbar(
    cs: &CoulombSpace,
    t1_coul: &T1CoulombFactors,
    t1: &[f64],
    t2_tilde: &DoublesTensor,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);

    // 1. `f_ar[ia * nv + ir]` (only kappa_a == kappa_r)
    let mut f_ar = vec![0.0; nc * nv];
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        if let Some(vr_list) = cs.virt_pos_by_kap.get(&cs.orbs[a].kappa) {
            for &(ir, r) in vr_list {
                f_ar[ia * nv + ir] = eval_f_t1_pair(cs, t1_coul, t1, a, r);
            }
        }
    }

    // 2. `f_mr_bar[im * nv + ir]` (only kappa_m == kappa_r):
    //    eval_f_t1_pair(m, r) - 1/2 sum_{a, b, s} t2_tilde_{ms}^{ab} <ab||rs>
    let mut f_mr_bar = vec![0.0; nv * nv];
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();
    let mr_blocks: Vec<Vec<(usize, usize, f64)>> = kappas
        .par_iter()
        .map(|&kap| {
            let vm_list = &cs.virt_pos_by_kap[&kap];
            let jm = j_from_kappa(kap);
            let two_jm_p1 = 2.0 * jm + 1.0;
            let n_loc = vm_list.len();
            let mut blk = vec![0.0; n_loc * n_loc];
            for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                for (loc_r, &(_, r)) in vm_list.iter().enumerate() {
                    blk[loc_m * n_loc + loc_r] = eval_f_t1_pair(cs, t1_coul, t1, m, r);
                }
            }
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let ja = cs.orbs[a].j;
                for ib in 0..nc {
                    let b = cs.core_indices[ib];
                    let jb = cs.orbs[b].j;
                    for is_ in 0..nv {
                        let s = cs.virt_indices[is_];
                        let js = cs.orbs[s].j;
                        let ph = phase_f(jm + ja + jb + js);
                        for k in 0..=k_coul_max {
                            let inv_den = ph / (two_jm_p1 * ((2 * k + 1) as f64));
                            for (loc_r, &(_, r)) in vm_list.iter().enumerate() {
                                let xk = cs.x_k(k, a, b, r, s);
                                if xk == 0.0 {
                                    continue;
                                }
                                let fac = inv_den * xk;
                                for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                                    blk[loc_m * n_loc + loc_r] -=
                                        fac * t2_tilde.get(k, ia, ib, pm, is_);
                                }
                            }
                        }
                    }
                }
            }
            let mut out = Vec::with_capacity(n_loc * n_loc);
            for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                for (loc_r, &(pr, _)) in vm_list.iter().enumerate() {
                    out.push((pm, pr, blk[loc_m * n_loc + loc_r]));
                }
            }
            out
        })
        .collect();
    for entries in mr_blocks {
        for (pm, pr, v) in entries {
            f_mr_bar[pm * nv + pr] = v;
        }
    }

    // 3. `f_ca_bar[ic * nc + ia]` (only kappa_c == kappa_a):
    //    eval_f_t1_pair(c, a) + 1/2 sum_{b, r, s} t2_tilde_{rs}^{ab} <cb||rs>
    let mut f_ca_bar = vec![0.0; nc * nc];
    for ic in 0..nc {
        let c = cs.core_indices[ic];
        let oc = &cs.orbs[c];
        let two_jc_p1 = 2.0 * oc.j + 1.0;
        for ia in 0..nc {
            let a = cs.core_indices[ia];
            if cs.orbs[a].kappa != oc.kappa {
                continue;
            }
            let mut acc = eval_f_t1_pair(cs, t1_coul, t1, c, a);
            for k in 0..=k_coul_max {
                let rk = cs.rank(k);
                if rk == 0 {
                    continue;
                }
                let inv_dk = 1.0 / (two_jc_p1 * ((2 * k + 1) as f64));
                let mut w_vec = vec![0.0; rk];
                for ib in 0..nc {
                    let b = cs.core_indices[ib];
                    let jb = cs.orbs[b].j;
                    let s_active: Vec<(usize, f64, &[f64])> = (0..nv)
                        .filter_map(|is_| {
                            let s = cs.virt_indices[is_];
                            let bs = cs.b_factor(k, b, s)?;
                            Some((is_, phase_f(cs.orbs[s].j - 0.5), bs))
                        })
                        .collect();
                    if s_active.is_empty() {
                        continue;
                    }
                    for ir in 0..nv {
                        let r = cs.virt_indices[ir];
                        let Some(bcr) = cs.b_factor(k, c, r) else {
                            continue;
                        };
                        let jr = cs.orbs[r].j;
                        w_vec.fill(0.0);
                        let mut any_nz = false;
                        for &(is_, ph_s, bs) in &s_active {
                            let tt = t2_tilde.get(k, ia, ib, ir, is_);
                            if tt != 0.0 {
                                any_nz = true;
                                let coef = ph_s * tt;
                                for alpha in 0..rk {
                                    w_vec[alpha] += coef * bs[alpha];
                                }
                            }
                        }
                        if !any_nz {
                            continue;
                        }
                        let pref = phase_f(oc.j + jb + jr + 0.5 + k as f64) * inv_dk;
                        let mut dot = 0.0;
                        for alpha in 0..rk {
                            dot += bcr[alpha] * w_vec[alpha];
                        }
                        acc += pref * dot;
                    }
                }
            }
            if let Some(s1) = &cs.signed_k1 {
                let inv_d1 = 1.0 / (two_jc_p1 * 3.0);
                for ib in 0..nc {
                    let b = cs.core_indices[ib];
                    let jb = cs.orbs[b].j;
                    for ir in 0..nv {
                        let r = cs.virt_indices[ir];
                        let ucr = s1.reduced_me(c, r);
                        if ucr == 0.0 {
                            continue;
                        }
                        let jr = cs.orbs[r].j;
                        let mut w_s = 0.0;
                        for is_ in 0..nv {
                            let s = cs.virt_indices[is_];
                            let ubs = s1.reduced_me(b, s);
                            if ubs != 0.0 {
                                let tt = t2_tilde.get(1, ia, ib, ir, is_);
                                if tt != 0.0 {
                                    w_s += phase_f(cs.orbs[s].j - 0.5) * tt * ubs;
                                }
                            }
                        }
                        if w_s != 0.0 {
                            let pref = phase_f(oc.j + jb + jr + 1.5) * inv_d1;
                            acc += pref * (-s1.coupling) * ucr * w_s;
                        }
                    }
                }
            }
            f_ca_bar[ic * nc + ia] = acc;
        }
    }

    (f_ar, f_mr_bar, f_ca_bar)
}

/// Minimum `n_core * n_virt` particle-hole dimension at which BLAS-3 GEMM batching outperforms
/// direct scalar evaluation (below this, matrix packing overhead dominates on tiny spaces).
const GEMM_BATCH_THRESHOLD: usize = 64;

/// Maximum peak memory footprint (512 MiB) allowed for the dense `O(nv^4)` particle-particle
/// GEMM caches (`vv_dots` and per-channel `v_pp_j`) in `CoreJChannels` and `PhExchangeTable`.
/// Large uncontracted virtual spaces exceed this budget and fall back to the low-rank direct path.
const MAX_GEMM_BATCH_BYTES: usize = 512 * 1024 * 1024;

/// Conservative upper bound (in bytes) on the peak working memory required by the batched GEMM
/// path (`CoreJChannels` + `PhExchangeTable`) for `cs`.
///
/// The estimate is thread-count independent (summing `v_pp_j` across all active `(J, parity)`
/// channels) so the fallback decision is deterministic across machines and bounds worst-case
/// concurrent Rayon allocations.
pub(super) fn estimated_gemm_batch_bytes(cs: &CoulombSpace) -> usize {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    if nc == 0 || nv == 0 {
        return 0;
    }
    let f64_bytes = std::mem::size_of::<f64>();
    let usize_bytes = std::mem::size_of::<usize>();
    let n_k_coul = cs.b_tensors.len();

    let mut vv_dots_bytes = 0usize;
    let mut cv_dots_bytes = 0usize;
    let mut ex_tables_bytes = 0usize;
    for k1 in 0..n_k_coul {
        let rk = cs.rank(k1);
        if rk == 0 {
            continue;
        }
        let mut n_vv_k1 = 0usize;
        for &m in &cs.virt_indices {
            for &r in &cs.virt_indices {
                if cs.b_factor(k1, m, r).is_some() {
                    n_vv_k1 += 1;
                }
            }
        }
        let mut n_cv_k1 = 0usize;
        for &c in &cs.core_indices {
            for &r in &cs.virt_indices {
                if cs.b_factor(k1, c, r).is_some() {
                    n_cv_k1 += 1;
                }
            }
        }
        let mut n_cc_k1 = 0usize;
        for &c in &cs.core_indices {
            for &a in &cs.core_indices {
                if cs.b_factor(k1, c, a).is_some() {
                    n_cc_k1 += 1;
                }
            }
        }
        if n_vv_k1 > 0 {
            let vv_mat = n_vv_k1.saturating_mul(n_vv_k1).saturating_mul(f64_bytes);
            let vv_idx = nv.saturating_mul(nv).saturating_mul(usize_bytes);
            let b_vv_tmp = n_vv_k1.saturating_mul(rk).saturating_mul(f64_bytes);
            vv_dots_bytes = vv_dots_bytes
                .saturating_add(vv_mat)
                .saturating_add(vv_idx)
                .saturating_add(b_vv_tmp);
        }
        if n_cv_k1 > 0 {
            let cv_mat = n_cv_k1.saturating_mul(n_cv_k1).saturating_mul(f64_bytes);
            let cv_idx = nc.saturating_mul(nv).saturating_mul(usize_bytes);
            let b_cv_tmp = n_cv_k1.saturating_mul(rk).saturating_mul(f64_bytes);
            cv_dots_bytes = cv_dots_bytes
                .saturating_add(cv_mat)
                .saturating_add(cv_idx)
                .saturating_add(b_cv_tmp);
        }
        if n_vv_k1 > 0 && n_cc_k1 > 0 {
            let ex_mat = n_vv_k1.saturating_mul(n_cc_k1).saturating_mul(f64_bytes);
            let ex_idx = nv
                .saturating_mul(nv)
                .saturating_add(nc.saturating_mul(nc))
                .saturating_mul(usize_bytes);
            let b_ex_tmp =
                n_vv_k1.saturating_add(n_cc_k1).saturating_mul(rk).saturating_mul(f64_bytes);
            ex_tables_bytes = ex_tables_bytes
                .saturating_add(ex_mat)
                .saturating_add(ex_idx)
                .saturating_add(b_ex_tmp);
        }
    }

    let orb_j_idx: Vec<usize> =
        cs.orbs.iter().map(|o| ((2.0 * o.j).round() as usize).saturating_sub(1) / 2).collect();
    let n_j = orb_j_idx.iter().copied().max().map(|m| m + 1).unwrap_or(0);
    let k_coul_max = n_k_coul.saturating_sub(1);
    let n_k_w6 = cs.k_max.max(k_coul_max).max(1) + 1;
    let w6_per_ch = n_j
        .saturating_mul(n_j)
        .saturating_mul(n_j)
        .saturating_mul(n_j)
        .saturating_mul(n_k_w6)
        .saturating_mul(f64_bytes);

    let max_core_j = cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max);
    let j_max_cc = (2.0 * max_core_j).round() as usize;

    let mut stored_channels_bytes = 0usize;
    let mut all_vpp_bytes = 0usize;
    for j_tot in 0..=j_max_cc {
        let jf = j_tot as f64;
        for par in 0..2 {
            let mut n_cc = 0usize;
            let mut n_ab = 0usize;
            for ic in 0..nc {
                let oc = &cs.orbs[cs.core_indices[ic]];
                for id in 0..nc {
                    let od = &cs.orbs[cs.core_indices[id]];
                    if (oc.l + od.l) % 2 != par {
                        continue;
                    }
                    if jf < (oc.j - od.j).abs() - 1.0e-9 || jf > oc.j + od.j + 1.0e-9 {
                        continue;
                    }
                    n_cc += 1;
                    if ic <= id {
                        n_ab += 1;
                    }
                }
            }
            if n_ab == 0 {
                continue;
            }
            let mut n_vv = 0usize;
            for &m in &cs.virt_indices {
                let om = &cs.orbs[m];
                for &n_orb in &cs.virt_indices {
                    let on = &cs.orbs[n_orb];
                    if (om.l + on.l) % 2 != par {
                        continue;
                    }
                    if jf < (om.j - on.j).abs() - 1.0e-9 || jf > om.j + on.j + 1.0e-9 {
                        continue;
                    }
                    n_vv += 1;
                }
            }
            if n_vv == 0 {
                continue;
            }
            let v_cc_vv = n_cc.saturating_mul(n_vv).saturating_mul(f64_bytes);
            stored_channels_bytes =
                stored_channels_bytes.saturating_add(v_cc_vv).saturating_add(w6_per_ch);
            let v_pp = n_vv.saturating_mul(n_vv).saturating_mul(f64_bytes);
            let scratch = n_vv
                .saturating_mul(n_cc.saturating_add(n_ab.saturating_mul(2)))
                .saturating_add(n_cc.saturating_mul(n_ab))
                .saturating_mul(f64_bytes);
            all_vpp_bytes = all_vpp_bytes.saturating_add(v_pp).saturating_add(scratch);
        }
    }

    // Concurrent `build_dressed_ph_blocks` per-k Wigner 6j tables and direct GEMM buffers.
    let k_lim_ph = k_coul_max.max(usize::from(cs.signed_k1.is_some()));
    let n_kp_ph = k_lim_ph + 1;
    let w6_ph_per_k = n_j
        .saturating_mul(n_j)
        .saturating_mul(n_j)
        .saturating_mul(n_j)
        .saturating_mul(n_kp_ph)
        .saturating_mul(f64_bytes);
    let mut ph_work_bytes = 0usize;
    for k in 0..=cs.k_max {
        let kf = k as f64;
        ph_work_bytes = ph_work_bytes.saturating_add(w6_ph_per_k);
        if k <= k_coul_max {
            let rk = cs.rank(k);
            if rk > 0 {
                for par in 0..2 {
                    let mut na = 0usize;
                    for &a in &cs.core_indices {
                        let oa = &cs.orbs[a];
                        for &m in &cs.virt_indices {
                            let om = &cs.orbs[m];
                            if (oa.l + om.l) % 2 != par {
                                continue;
                            }
                            if kf < (om.j - oa.j).abs() - 1.0e-9 || kf > om.j + oa.j + 1.0e-9 {
                                continue;
                            }
                            na += 1;
                        }
                    }
                    let direct_mat = na.saturating_mul(na).saturating_mul(f64_bytes);
                    let b_pair = na.saturating_mul(rk).saturating_mul(2).saturating_mul(f64_bytes);
                    ph_work_bytes = ph_work_bytes.saturating_add(direct_mat).saturating_add(b_pair);
                }
            }
        }
    }

    let build_peak = stored_channels_bytes.saturating_add(cv_dots_bytes);
    let ph_peak =
        stored_channels_bytes.saturating_add(ex_tables_bytes).saturating_add(ph_work_bytes);
    let ladder_peak =
        stored_channels_bytes.saturating_add(vv_dots_bytes).saturating_add(all_vpp_bytes);
    build_peak.max(ph_peak).max(ladder_peak)
}

/// Decide whether `solve_ccsd_core` should enable the batched GEMM path for `cs`.
pub(super) fn should_use_gemm_batching(cs: &CoulombSpace) -> bool {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    nc.saturating_mul(nv) >= GEMM_BATCH_THRESHOLD
        && estimated_gemm_batch_bytes(cs) <= MAX_GEMM_BATCH_BYTES
}

/// Precomputed multipole-`kp` exchange table `X_{kp}^{T1}(m, c; r, a)` built via a single GEMM
/// `(-1)^{kp} B_vv[kp] B_cc[kp]^T` so `build_dressed_ph_blocks` avoids scalar dot products.
struct PhExchangeTable {
    vv_row_of: Vec<usize>,
    cc_col_of: Vec<usize>,
    values: Mat<f64>,
}

/// Build the compact `PhBlock` matrix `W_ph[k][par]` = `M_PH(t1_coul) + t2_scale * (T_mat * C_PH)`.
pub(super) fn build_dressed_ph_blocks(
    cs: &CoulombSpace,
    t1_coul: &T1CoulombFactors,
    x_tilde_ph: &[[PhBlock; 2]],
    c_ph_ccvv: &[[Mat<f64>; 2]],
    t2_tilde: &DoublesTensor,
    t2_scale: f64,
    use_gemm: bool,
) -> (Vec<[PhBlock; 2]>, Vec<[Mat<f64>; 2]>) {
    if !use_gemm {
        let pairs: Vec<([PhBlock; 2], [Mat<f64>; 2])> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
                let build_par = |par: usize| -> (PhBlock, Mat<f64>) {
                    let blk_ref = &x_tilde_ph[k][par];
                    let na = blk_ref.rows.len();
                    if na == 0 {
                        return (blk_ref.clone(), Mat::<f64>::zeros(0, 0));
                    }
                    let mut m_t1 = Mat::<f64>::zeros(na, na);
                    let mut t_mat = Mat::<f64>::zeros(na, na);
                    for (r_idx, &(ia, im)) in blk_ref.rows.iter().enumerate() {
                        let a = cs.core_indices[ia];
                        let m = cs.virt_indices[im];
                        for (c_idx, &(ic, ir)) in blk_ref.rows.iter().enumerate() {
                            let c = cs.core_indices[ic];
                            let r = cs.virt_indices[ir];
                            let xt = t1_coul.x_tilde_k(cs, k, m, c, a, r);
                            if xt != 0.0 {
                                let fac = phase_f(cs.orbs[c].j + cs.orbs[r].j + (k as f64) + 1.0)
                                    * inv_2k1;
                                m_t1[(r_idx, c_idx)] = fac * xt;
                            }
                            let tv = t2_tilde.get(k, ia, ic, im, ir);
                            if tv != 0.0 {
                                t_mat[(r_idx, c_idx)] = tv;
                            }
                        }
                    }
                    if t2_scale != 0.0 {
                        crate::linalg::matmul_add(&mut m_t1, t2_scale, &t_mat, &c_ph_ccvv[k][par]);
                    }
                    let blk = PhBlock {
                        rows: blk_ref.rows.clone(),
                        row_of: blk_ref.row_of.clone(),
                        mat: m_t1,
                    };
                    (blk, t_mat)
                };
                let (b0, t0) = build_par(0);
                let (b1, t1_m) = build_par(1);
                ([b0, b1], [t0, t1_m])
            })
            .collect();
        return pairs.into_iter().unzip();
    }
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let k_coul_max = t1_coul.b_t1.len().saturating_sub(1);
    let k_lim = k_coul_max.max(usize::from(t1_coul.signed_k1.is_some()));

    let orb_j_idx: Vec<usize> =
        cs.orbs.iter().map(|o| ((2.0 * o.j).round() as usize).saturating_sub(1) / 2).collect();
    let n_j = orb_j_idx.iter().copied().max().map(|m| m + 1).unwrap_or(0);

    // Precompute `(-1)^{kp} (b_t1[kp][m, r] . b_t1[kp][c, a])` for all `kp` via BLAS-3 GEMMs.
    let ex_tables: Vec<PhExchangeTable> = (0..=k_coul_max)
        .into_par_iter()
        .map(|kp| {
            let rk = cs.rank(kp);
            if rk == 0 || nc == 0 || nv == 0 {
                return PhExchangeTable {
                    vv_row_of: Vec::new(),
                    cc_col_of: Vec::new(),
                    values: Mat::<f64>::zeros(0, 0),
                };
            }
            let mut vv_row_of = vec![usize::MAX; nv * nv];
            let mut vv_pairs: Vec<(usize, usize)> = Vec::new();
            for im in 0..nv {
                let m = cs.virt_indices[im];
                for ir in 0..nv {
                    let r = cs.virt_indices[ir];
                    if t1_coul.b_factor(kp, m, r).is_some() {
                        vv_row_of[im * nv + ir] = vv_pairs.len();
                        vv_pairs.push((m, r));
                    }
                }
            }
            let mut cc_col_of = vec![usize::MAX; nc * nc];
            let mut cc_pairs: Vec<(usize, usize)> = Vec::new();
            for ic in 0..nc {
                let c = cs.core_indices[ic];
                for ia in 0..nc {
                    let a = cs.core_indices[ia];
                    if t1_coul.b_factor(kp, c, a).is_some() {
                        cc_col_of[ic * nc + ia] = cc_pairs.len();
                        cc_pairs.push((c, a));
                    }
                }
            }
            if vv_pairs.is_empty() || cc_pairs.is_empty() {
                return PhExchangeTable {
                    vv_row_of: Vec::new(),
                    cc_col_of: Vec::new(),
                    values: Mat::<f64>::zeros(0, 0),
                };
            }
            let mut b_vv = Mat::<f64>::zeros(vv_pairs.len(), rk);
            for (row, &(m, r)) in vv_pairs.iter().enumerate() {
                let bf = t1_coul.b_factor(kp, m, r).unwrap();
                for (alpha, &v) in bf.iter().enumerate() {
                    b_vv[(row, alpha)] = v;
                }
            }
            let ph_kp = phase_int(kp as i32);
            let mut b_cc = Mat::<f64>::zeros(cc_pairs.len(), rk);
            for (col, &(c, a)) in cc_pairs.iter().enumerate() {
                let bf = t1_coul.b_factor(kp, c, a).unwrap();
                for (alpha, &v) in bf.iter().enumerate() {
                    b_cc[(col, alpha)] = ph_kp * v;
                }
            }
            let values = crate::linalg::matmul_tr_b(&b_vv, &b_cc);
            PhExchangeTable { vv_row_of, cc_col_of, values }
        })
        .collect();

    let n_kp = k_lim + 1;
    let pairs: Vec<([PhBlock; 2], [Mat<f64>; 2])> = (0..=cs.k_max)
        .into_par_iter()
        .map(|k| {
            let two_k_p1 = (2 * k + 1) as f64;
            let inv_2k1 = 1.0 / two_k_p1;
            let kf = k as f64;
            let mut w6_tbl = vec![0.0; n_j * n_j * n_j * n_j * n_kp];
            for jm_i in 0..n_j {
                let jm = (2 * jm_i + 1) as f64 * 0.5;
                for ja_i in 0..n_j {
                    let ja = (2 * ja_i + 1) as f64 * 0.5;
                    for jc_i in 0..n_j {
                        let jc = (2 * jc_i + 1) as f64 * 0.5;
                        for jr_i in 0..n_j {
                            let jr = (2 * jr_i + 1) as f64 * 0.5;
                            let base = (((jm_i * n_j + ja_i) * n_j + jc_i) * n_j + jr_i) * n_kp;
                            for kp in 0..=k_lim {
                                w6_tbl[base + kp] = wigner6j(jm, ja, kf, jc, jr, kp as f64);
                            }
                        }
                    }
                }
            }

            let build_par = |par: usize| -> (PhBlock, Mat<f64>) {
                let blk_ref = &x_tilde_ph[k][par];
                let na = blk_ref.rows.len();
                if na == 0 {
                    return (blk_ref.clone(), Mat::<f64>::zeros(0, 0));
                }

                // Direct Coulomb term `(-1)^k (b_t1[k][m, a] . b_t1[k][c, r])` via one GEMM.
                let direct = if k <= k_coul_max && cs.rank(k) > 0 {
                    let rk = cs.rank(k);
                    let ph_k = phase_int(k as i32);
                    let mut b_ma = Mat::<f64>::zeros(na, rk);
                    let mut b_cr = Mat::<f64>::zeros(na, rk);
                    for (idx, &(ia, im)) in blk_ref.rows.iter().enumerate() {
                        let a = cs.core_indices[ia];
                        let m = cs.virt_indices[im];
                        if let Some(bf) = t1_coul.b_factor(k, m, a) {
                            for (alpha, &v) in bf.iter().enumerate() {
                                b_ma[(idx, alpha)] = ph_k * v;
                            }
                        }
                        if let Some(bf) = t1_coul.b_factor(k, a, m) {
                            for (alpha, &v) in bf.iter().enumerate() {
                                b_cr[(idx, alpha)] = v;
                            }
                        }
                    }
                    Some(crate::linalg::matmul_tr_b(&b_ma, &b_cr))
                } else {
                    None
                };

                let col_fac: Vec<f64> = blk_ref
                    .rows
                    .iter()
                    .map(|&(ic, ir)| {
                        let c = cs.core_indices[ic];
                        let r = cs.virt_indices[ir];
                        phase_f(cs.orbs[c].j + cs.orbs[r].j + kf + 1.0) * inv_2k1
                    })
                    .collect();

                let mut m_t1 = Mat::<f64>::zeros(na, na);
                let mut t_mat = Mat::<f64>::zeros(na, na);
                for (r_idx, &(ia, im)) in blk_ref.rows.iter().enumerate() {
                    let a = cs.core_indices[ia];
                    let m = cs.virt_indices[im];
                    let oa = &cs.orbs[a];
                    let om = &cs.orbs[m];
                    let jm_ja_base = (orb_j_idx[m] * n_j + orb_j_idx[a]) * n_j;
                    for (c_idx, &(ic, ir)) in blk_ref.rows.iter().enumerate() {
                        let c = cs.core_indices[ic];
                        let r = cs.virt_indices[ir];
                        let oc = &cs.orbs[c];
                        let or_ = &cs.orbs[r];
                        let mut xt = direct.as_ref().map_or(0.0, |d| d[(r_idx, c_idx)]);
                        if k == 1 {
                            if let Some(s1) = &t1_coul.signed_k1 {
                                xt += s1.x_k(1, m, c, a, r);
                            }
                        }
                        let k_lo = om.l.abs_diff(or_.l).max(oc.l.abs_diff(oa.l));
                        let k_hi = (om.l + or_.l).min(oc.l + oa.l).min(k_lim);
                        if k_lo <= k_hi {
                            let w6_base = ((jm_ja_base + orb_j_idx[c]) * n_j + orb_j_idx[r]) * n_kp;
                            let mr_flat = im * nv + ir;
                            let ca_flat = ic * nc + ia;
                            for kp in k_lo..=k_hi {
                                if !(om.l + or_.l + kp).is_multiple_of(2)
                                    || !(oc.l + oa.l + kp).is_multiple_of(2)
                                {
                                    continue;
                                }
                                let w6 = w6_tbl[w6_base + kp];
                                if w6 == 0.0 {
                                    continue;
                                }
                                let mut ex_val = 0.0;
                                if kp <= k_coul_max {
                                    let tbl = &ex_tables[kp];
                                    if !tbl.vv_row_of.is_empty() {
                                        let vr = tbl.vv_row_of[mr_flat];
                                        let cc = tbl.cc_col_of[ca_flat];
                                        if vr != usize::MAX && cc != usize::MAX {
                                            ex_val += tbl.values[(vr, cc)];
                                        }
                                    }
                                }
                                if kp == 1 {
                                    if let Some(s1) = &t1_coul.signed_k1 {
                                        ex_val += s1.x_k(1, m, c, r, a);
                                    }
                                }
                                if ex_val != 0.0 {
                                    xt += two_k_p1 * w6 * ex_val;
                                }
                            }
                        }
                        if xt != 0.0 {
                            m_t1[(r_idx, c_idx)] = col_fac[c_idx] * xt;
                        }
                        let tv = t2_tilde.get(k, ia, ic, im, ir);
                        if tv != 0.0 {
                            t_mat[(r_idx, c_idx)] = tv;
                        }
                    }
                }
                if t2_scale != 0.0 {
                    crate::linalg::matmul_add(&mut m_t1, t2_scale, &t_mat, &c_ph_ccvv[k][par]);
                }
                let blk = PhBlock {
                    rows: blk_ref.rows.clone(),
                    row_of: blk_ref.row_of.clone(),
                    mat: m_t1,
                };
                (blk, t_mat)
            };
            let (b0, t0) = build_par(0);
            let (b1, t1_m) = build_par(1);
            ([b0, b1], [t0, t1_m])
        })
        .collect();
    pairs.into_iter().unzip()
}
