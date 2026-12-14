//! Nonlinear relativistic CCSD core/valence solvers and core-relaxation corrections.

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

/// Precomputed `(j_tot, parity)` channel metadata and bare `V_cc_vv_J` matrices for batched
/// BLAS-3 evaluation of `PP + Z_cd + HH` ladders across all core `(a <= b)` pairs at once.
struct CoreJChannel {
    j_tot: usize,
    vv_pairs: Vec<(usize, usize)>,
    cc_pairs: Vec<(usize, usize)>,
    /// `(cc_col_idx, unique_pair_idx, ia, ib)` for all `ia <= ib` in `cc_pairs`.
    ab_cols: Vec<(usize, usize, usize, usize)>,
    n_j: usize,
    n_k: usize,
    /// `w6_j[(j1_i, j2_i, j3_i, j4_i, k)] = wigner6j(j1, j2, J, j4, j3, k)`.
    w6_j: Vec<f64>,
    /// Bare core-core / virtual-virtual `J`-coupled Coulomb matrix `V_J(cd; rs)` (`n_cc x n_vv`).
    v_cc_vv_j: Mat<f64>,
}

impl CoreJChannel {
    #[inline]
    fn w6(&self, j1: usize, j2: usize, j3: usize, j4: usize, k: usize) -> f64 {
        let idx = ((((j1 * self.n_j + j2) * self.n_j + j3) * self.n_j + j4) * self.n_k) + k;
        self.w6_j[idx]
    }
}

struct CoreJChannels {
    orb_j_idx: Vec<usize>,
    channels: Vec<CoreJChannel>,
    /// For each `unique_pair_idx`, list of `(channel_idx, ab_col_in_channel)`.
    ab_channel_map: Vec<Vec<(usize, usize)>>,
}

impl CoreJChannels {
    fn build(cs: &CoulombSpace, unique_pairs: &[(usize, usize)]) -> Self {
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();
        let k_coul_max = cs.b_tensors.len().saturating_sub(1);
        let orb_j_idx: Vec<usize> =
            cs.orbs.iter().map(|o| ((2.0 * o.j).round() as usize).saturating_sub(1) / 2).collect();
        let n_j = orb_j_idx.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        let k_w6_max = cs.k_max.max(k_coul_max).max(1);
        let n_k = k_w6_max + 1;

        if nc == 0 || nv == 0 || unique_pairs.is_empty() {
            return Self {
                orb_j_idx,
                channels: Vec::new(),
                ab_channel_map: vec![Vec::new(); unique_pairs.len()],
            };
        }

        let mut pair_to_ab = vec![usize::MAX; nc * nc];
        for (idx, &(ia, ib)) in unique_pairs.iter().enumerate() {
            pair_to_ab[ia * nc + ib] = idx;
        }

        // Precompute bare `b_bare[k1][c, r] . b_bare[k1][d, s]` (raw dot product, no (-1)^k1).
        let bare_cv_dots: Vec<(Vec<usize>, Mat<f64>)> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k1| {
                let rk = cs.rank(k1);
                if rk == 0 {
                    return (Vec::new(), Mat::<f64>::zeros(0, 0));
                }
                let mut row_of = vec![usize::MAX; nc * nv];
                let mut pairs: Vec<(usize, usize)> = Vec::new();
                for ic in 0..nc {
                    let c = cs.core_indices[ic];
                    for ir in 0..nv {
                        let r = cs.virt_indices[ir];
                        if cs.b_factor(k1, c, r).is_some() {
                            row_of[ic * nv + ir] = pairs.len();
                            pairs.push((c, r));
                        }
                    }
                }
                if pairs.is_empty() {
                    return (Vec::new(), Mat::<f64>::zeros(0, 0));
                }
                let mut b_cv = Mat::<f64>::zeros(pairs.len(), rk);
                for (row, &(c, r)) in pairs.iter().enumerate() {
                    let bf = cs.b_factor(k1, c, r).unwrap();
                    for (alpha, &v) in bf.iter().enumerate() {
                        b_cv[(row, alpha)] = v;
                    }
                }
                let dots = crate::linalg::matmul_tr_b(&b_cv, &b_cv);
                (row_of, dots)
            })
            .collect();

        let max_core_j = cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max);
        let j_max_cc = (2.0 * max_core_j).round() as usize;
        let specs: Vec<(usize, usize)> =
            (0..=j_max_cc).flat_map(|j| (0..2).map(move |par| (j, par))).collect();

        let channels: Vec<CoreJChannel> = specs
            .into_par_iter()
            .filter_map(|(j_tot, par)| {
                let jf = j_tot as f64;
                let mut cc_pairs = Vec::new();
                let mut ab_cols = Vec::new();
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
                        let col = cc_pairs.len();
                        cc_pairs.push((ic, id));
                        if ic <= id {
                            let ab_idx = pair_to_ab[ic * nc + id];
                            if ab_idx != usize::MAX {
                                ab_cols.push((col, ab_idx, ic, id));
                            }
                        }
                    }
                }
                if ab_cols.is_empty() {
                    return None;
                }
                let mut vv_pairs = Vec::new();
                for im in 0..nv {
                    let om = &cs.orbs[cs.virt_indices[im]];
                    for in_ in 0..nv {
                        let on = &cs.orbs[cs.virt_indices[in_]];
                        if (om.l + on.l) % 2 != par {
                            continue;
                        }
                        if jf < (om.j - on.j).abs() - 1.0e-9 || jf > om.j + on.j + 1.0e-9 {
                            continue;
                        }
                        vv_pairs.push((im, in_));
                    }
                }
                if vv_pairs.is_empty() {
                    return None;
                }

                let mut w6_j = vec![0.0; n_j * n_j * n_j * n_j * n_k];
                for j1_i in 0..n_j {
                    let j1 = (2 * j1_i + 1) as f64 * 0.5;
                    for j2_i in 0..n_j {
                        let j2 = (2 * j2_i + 1) as f64 * 0.5;
                        for j3_i in 0..n_j {
                            let j3 = (2 * j3_i + 1) as f64 * 0.5;
                            for j4_i in 0..n_j {
                                let j4 = (2 * j4_i + 1) as f64 * 0.5;
                                let base = (((j1_i * n_j + j2_i) * n_j + j3_i) * n_j + j4_i) * n_k;
                                for k in 0..=k_w6_max {
                                    w6_j[base + k] = wigner6j(j1, j2, jf, j4, j3, k as f64);
                                }
                            }
                        }
                    }
                }

                let mut v_cc_vv_j = Mat::<f64>::zeros(cc_pairs.len(), vv_pairs.len());
                for (r_cd, &(ic, id)) in cc_pairs.iter().enumerate() {
                    let c = cs.core_indices[ic];
                    let d = cs.core_indices[id];
                    let oc = &cs.orbs[c];
                    let od = &cs.orbs[d];
                    let jc_i = orb_j_idx[c];
                    let jd_i = orb_j_idx[d];
                    for (c_rs, &(ir, is_)) in vv_pairs.iter().enumerate() {
                        let r = cs.virt_indices[ir];
                        let s = cs.virt_indices[is_];
                        let or_ = &cs.orbs[r];
                        let os = &cs.orbs[s];
                        let jr_i = orb_j_idx[r];
                        let js_i = orb_j_idx[s];
                        let ph = phase_f(od.j + or_.j + jf);
                        let w6_base = (((jc_i * n_j + jd_i) * n_j + jr_i) * n_j + js_i) * n_k;
                        let k1_lo = oc.l.abs_diff(or_.l).max(od.l.abs_diff(os.l));
                        let k1_hi = (oc.l + or_.l).min(od.l + os.l).min(k_coul_max);
                        let mut acc = 0.0;
                        if k1_lo <= k1_hi {
                            let cr_flat = ic * nv + ir;
                            let ds_flat = id * nv + is_;
                            for k1 in k1_lo..=k1_hi {
                                if !(oc.l + or_.l + k1).is_multiple_of(2)
                                    || !(od.l + os.l + k1).is_multiple_of(2)
                                {
                                    continue;
                                }
                                let w6 = w6_j[w6_base + k1];
                                if w6 == 0.0 {
                                    continue;
                                }
                                let (ref row_of, ref dots) = bare_cv_dots[k1];
                                if !row_of.is_empty() {
                                    let i1 = row_of[cr_flat];
                                    let i2 = row_of[ds_flat];
                                    if i1 != usize::MAX && i2 != usize::MAX {
                                        acc += w6 * dots[(i1, i2)];
                                    }
                                }
                            }
                        }
                        if let Some(s1) = &cs.signed_k1 {
                            if oc.l.abs_diff(or_.l) <= 1
                                && 1 <= oc.l + or_.l
                                && (oc.l + or_.l + 1).is_multiple_of(2)
                                && od.l.abs_diff(os.l) <= 1
                                && 1 <= od.l + os.l
                                && (od.l + os.l + 1).is_multiple_of(2)
                            {
                                let w6 = w6_j[w6_base + 1];
                                if w6 != 0.0 {
                                    acc += -s1.coupling
                                        * w6
                                        * s1.reduced_me(c, r)
                                        * s1.reduced_me(d, s);
                                }
                            }
                        }
                        if acc != 0.0 {
                            v_cc_vv_j[(r_cd, c_rs)] = ph * acc;
                        }
                    }
                }

                Some(CoreJChannel { j_tot, vv_pairs, cc_pairs, ab_cols, n_j, n_k, w6_j, v_cc_vv_j })
            })
            .collect();

        let mut ab_channel_map = vec![Vec::new(); unique_pairs.len()];
        for (ch_idx, ch) in channels.iter().enumerate() {
            for (ab_col, &(_, ab_idx, _, _)) in ch.ab_cols.iter().enumerate() {
                ab_channel_map[ab_idx].push((ch_idx, ab_col));
            }
        }

        Self { orb_j_idx, channels, ab_channel_map }
    }

    /// Compute the combined `J`-scheme ladder `L_J = PP_J + HH_J` (`n_vv x n_ab`) for every
    /// `(j_tot, parity)` channel using BLAS-3 GEMMs.
    fn compute_ladders_j(
        &self,
        cs: &CoulombSpace,
        t1_coul: &T1CoulombFactors,
        t2: &DoublesTensor,
    ) -> Vec<Mat<f64>> {
        let nv = cs.virt_indices.len();
        let k_coul_max = cs.b_tensors.len().saturating_sub(1);

        // Precompute `b_t1[k1][m, r] . b_t1[k1][n, s]` via one symmetric GEMM per `k1`.
        let vv_dots: Vec<(Vec<usize>, Mat<f64>)> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k1| {
                let rk = cs.rank(k1);
                if rk == 0 {
                    return (Vec::new(), Mat::<f64>::zeros(0, 0));
                }
                let mut row_of = vec![usize::MAX; nv * nv];
                let mut pairs: Vec<(usize, usize)> = Vec::new();
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    for ir in 0..nv {
                        let r = cs.virt_indices[ir];
                        if t1_coul.b_factor(k1, m, r).is_some() {
                            row_of[im * nv + ir] = pairs.len();
                            pairs.push((m, r));
                        }
                    }
                }
                if pairs.is_empty() {
                    return (Vec::new(), Mat::<f64>::zeros(0, 0));
                }
                let mut b_vv = Mat::<f64>::zeros(pairs.len(), rk);
                for (row, &(m, r)) in pairs.iter().enumerate() {
                    let bf = t1_coul.b_factor(k1, m, r).unwrap();
                    for (alpha, &v) in bf.iter().enumerate() {
                        b_vv[(row, alpha)] = v;
                    }
                }
                let dots = crate::linalg::matmul_tr_b(&b_vv, &b_vv);
                (row_of, dots)
            })
            .collect();

        self.channels
            .par_iter()
            .map(|ch| {
                let jf = ch.j_tot as f64;
                let n_vv = ch.vv_pairs.len();
                let n_cc = ch.cc_pairs.len();
                let n_ab = ch.ab_cols.len();

                // 1. Transform `t2_k -> t2_j` (`n_vv x n_cc`) and slice `t2_j_ab` (`n_vv x n_ab`).
                let mut t2_j = Mat::<f64>::zeros(n_vv, n_cc);
                for (col, &(ic, id)) in ch.cc_pairs.iter().enumerate() {
                    let c = cs.core_indices[ic];
                    let d = cs.core_indices[id];
                    let jc = cs.orbs[c].j;
                    let jd = cs.orbs[d].j;
                    let jc_i = self.orb_j_idx[c];
                    let jd_i = self.orb_j_idx[d];
                    for (row, &(ir, is_)) in ch.vv_pairs.iter().enumerate() {
                        let r = cs.virt_indices[ir];
                        let s = cs.virt_indices[is_];
                        let jr = cs.orbs[r].j;
                        let js = cs.orbs[s].j;
                        let k_lo = ((jr - jc).abs().max((js - jd).abs())).round() as usize;
                        let k_hi = ((jr + jc).min(js + jd)).round() as usize;
                        let k_end = k_hi.min(cs.k_max);
                        if k_lo > k_end {
                            continue;
                        }
                        let jr_i = self.orb_j_idx[r];
                        let js_i = self.orb_j_idx[s];
                        let mut acc = 0.0;
                        for k in k_lo..=k_end {
                            let w6 = ch.w6(jr_i, js_i, jc_i, jd_i, k);
                            if w6 != 0.0 {
                                acc += phase_f(js + jc + jf + k as f64)
                                    * w6
                                    * t2.get(k, ic, id, ir, is_);
                            }
                        }
                        t2_j[(row, col)] = acc;
                    }
                }
                let mut t2_j_ab = Mat::<f64>::zeros(n_vv, n_ab);
                for (col_ab, &(cc_col, _, _, _)) in ch.ab_cols.iter().enumerate() {
                    let src = crate::linalg::mat_col_as_slice(&t2_j, cc_col);
                    let dst = crate::linalg::mat_col_as_slice_mut(&mut t2_j_ab, col_ab);
                    dst.copy_from_slice(src);
                }

                // 2. Assemble T1-dressed `v_pp_j` (`n_vv x n_vv`) and evaluate `PP_J = v_pp_j * t2_j_ab`.
                let mut v_pp_j = Mat::<f64>::zeros(n_vv, n_vv);
                for (r_mn, &(im, in_)) in ch.vv_pairs.iter().enumerate() {
                    let m = cs.virt_indices[im];
                    let n = cs.virt_indices[in_];
                    let om = &cs.orbs[m];
                    let on = &cs.orbs[n];
                    let jm_i = self.orb_j_idx[m];
                    let jn_i = self.orb_j_idx[n];
                    for (c_rs, &(ir, is_)) in ch.vv_pairs.iter().enumerate() {
                        let r = cs.virt_indices[ir];
                        let s = cs.virt_indices[is_];
                        let or_ = &cs.orbs[r];
                        let os = &cs.orbs[s];
                        let jr_i = self.orb_j_idx[r];
                        let js_i = self.orb_j_idx[s];
                        let ph = phase_f(on.j + or_.j + jf);
                        let k1_lo = om.l.abs_diff(or_.l).max(on.l.abs_diff(os.l));
                        let k1_hi = (om.l + or_.l).min(on.l + os.l).min(k_coul_max);
                        let mut acc = 0.0;
                        if k1_lo <= k1_hi {
                            let mr_flat = im * nv + ir;
                            let ns_flat = in_ * nv + is_;
                            for k1 in k1_lo..=k1_hi {
                                if !(om.l + or_.l + k1).is_multiple_of(2)
                                    || !(on.l + os.l + k1).is_multiple_of(2)
                                {
                                    continue;
                                }
                                let w6 = ch.w6(jm_i, jn_i, jr_i, js_i, k1);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let (ref row_of, ref dots) = vv_dots[k1];
                                if !row_of.is_empty() {
                                    let i1 = row_of[mr_flat];
                                    let i2 = row_of[ns_flat];
                                    if i1 != usize::MAX && i2 != usize::MAX {
                                        acc += w6 * dots[(i1, i2)];
                                    }
                                }
                            }
                        }
                        if let Some(s1) = &t1_coul.signed_k1 {
                            if om.l.abs_diff(or_.l) <= 1
                                && 1 <= om.l + or_.l
                                && (om.l + or_.l + 1).is_multiple_of(2)
                                && on.l.abs_diff(os.l) <= 1
                                && 1 <= on.l + os.l
                                && (on.l + os.l + 1).is_multiple_of(2)
                            {
                                let w6 = ch.w6(jm_i, jn_i, jr_i, js_i, 1);
                                if w6 != 0.0 {
                                    acc += -s1.coupling
                                        * w6
                                        * s1.reduced_me(m, r)
                                        * s1.reduced_me(n, s);
                                }
                            }
                        }
                        if acc != 0.0 {
                            v_pp_j[(r_mn, c_rs)] = ph * acc;
                        }
                    }
                }
                let mut l_j = crate::linalg::matmul(&v_pp_j, &t2_j_ab);

                // 3. Nonlinear `Z_cd_J = V_cc_vv_J * t2_j_ab`, add `V_cc_ab_J`, then `HH_J = t2_j * W_cc_ab`.
                let mut w_cc_ab = crate::linalg::matmul(&ch.v_cc_vv_j, &t2_j_ab);
                for (r_cd, &(ic, id)) in ch.cc_pairs.iter().enumerate() {
                    let c = cs.core_indices[ic];
                    let d = cs.core_indices[id];
                    let oc = &cs.orbs[c];
                    let od = &cs.orbs[d];
                    let jc_i = self.orb_j_idx[c];
                    let jd_i = self.orb_j_idx[d];
                    for (col_ab, &(_, _, ia, ib)) in ch.ab_cols.iter().enumerate() {
                        let a = cs.core_indices[ia];
                        let b = cs.core_indices[ib];
                        let oa = &cs.orbs[a];
                        let ob = &cs.orbs[b];
                        let k_lo = oc.l.abs_diff(oa.l).max(od.l.abs_diff(ob.l));
                        let k_hi = (oc.l + oa.l).min(od.l + ob.l).min(cs.k_max);
                        if k_lo > k_hi {
                            continue;
                        }
                        let ja_i = self.orb_j_idx[a];
                        let jb_i = self.orb_j_idx[b];
                        let mut vj = 0.0;
                        for k in k_lo..=k_hi {
                            if !(oc.l + oa.l + k).is_multiple_of(2)
                                || !(od.l + ob.l + k).is_multiple_of(2)
                            {
                                continue;
                            }
                            let w6 = ch.w6(jc_i, jd_i, ja_i, jb_i, k);
                            if w6 != 0.0 {
                                vj += phase_f(od.j + oa.j + jf + k as f64)
                                    * w6
                                    * t1_coul.x_k(k, c, d, a, b);
                            }
                        }
                        if vj != 0.0 {
                            w_cc_ab[(r_cd, col_ab)] += vj;
                        }
                    }
                }
                crate::linalg::matmul_add(&mut l_j, 1.0, &t2_j, &w_cc_ab);
                l_j
            })
            .collect()
    }
}

/// Solve the full nonlinear closed-core relativistic CCSD equations
/// `<Phi | e^{-T} H_N e^T | 0> = 0` (`T = T_1 + T_2`) in spherical-tensor Pandya dual-scheme
/// using the $T_1$-transformed low-rank Coulomb representation $\tilde{H} = e^{-T_1} H_N e^{T_1}$,
/// returning both the converged amplitudes and the $\bar{H} = e^{-T} H_N e^T$ intermediates for EA-CCSD / `CCSDvT`.
pub fn solve_ccsd_core(cs: &CoulombSpace, cfg: &LccsdConfig) -> CcsdCore {
    solve_ccsd_core_with_guess(cs, cfg, None)
}

pub(in crate::dcb) fn solve_ccsd_core_with_guess(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    guess: Option<&CcsdCore>,
) -> CcsdCore {
    let use_gemm = should_use_gemm_batching(cs);
    solve_ccsd_core_impl(cs, cfg, guess, use_gemm)
}

pub(super) fn solve_ccsd_core_impl(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    guess: Option<&CcsdCore>,
    use_gemm: bool,
) -> CcsdCore {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let (mut t1, mut t2) = match guess {
        Some(g)
            if g.core.t1.len() == nc * nv
                && g.core.t2.data.len() == (cs.k_max + 1) * nc * nc * nv * nv =>
        {
            (g.core.t1.clone(), g.core.t2.clone())
        }
        _ => {
            let mut t2 = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
            // Initialize t2^{(1)} = X_k(mn; ab) / (ea + eb - em - en)
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let ea = cs.orbs[a].energy_au;
                for ib in 0..nc {
                    let b = cs.core_indices[ib];
                    let eb = cs.orbs[b].energy_au;
                    for im in 0..nv {
                        let m = cs.virt_indices[im];
                        let em = cs.orbs[m].energy_au;
                        for in_ in 0..nv {
                            let n = cs.virt_indices[in_];
                            let en = cs.orbs[n].energy_au;
                            let denom = ea + eb - em - en;
                            for k in 0..=cs.k_max {
                                let x = cs.x_k(k, m, n, a, b);
                                if x != 0.0 {
                                    t2.set(k, ia, ib, im, in_, x / denom);
                                }
                            }
                        }
                    }
                }
            }
            (vec![0.0; nc * nv], t2)
        }
    };

    // Precompute compact parity+triangle-blocked PH operators `x_tilde_ph` and `c_ph_ccvv`
    let ph_size = nc * nv;
    let (x_tilde_ph, c_ph_ccvv): (Vec<[PhBlock; 2]>, Vec<[Mat<f64>; 2]>) = (0..=cs.k_max)
        .into_par_iter()
        .map(|k| {
            let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
            let build_par = |par: usize| -> (PhBlock, Mat<f64>) {
                let mut rows = Vec::new();
                let mut row_of = vec![usize::MAX; ph_size];
                for ia in 0..nc {
                    let a = cs.core_indices[ia];
                    let ja = cs.orbs[a].j;
                    let la = cs.orbs[a].l;
                    for im in 0..nv {
                        let m = cs.virt_indices[im];
                        if (la + cs.orbs[m].l) % 2 != par {
                            continue;
                        }
                        let jm = cs.orbs[m].j;
                        if (k as f64) < (jm - ja).abs() - 1.0e-9 || (k as f64) > jm + ja + 1.0e-9 {
                            continue;
                        }
                        row_of[ia * nv + im] = rows.len();
                        rows.push((ia, im));
                    }
                }
                let na = rows.len();
                let mut mat = Mat::<f64>::zeros(na, na);
                let mut c_mat = Mat::<f64>::zeros(na, na);
                for (r_idx, &(ia, im)) in rows.iter().enumerate() {
                    let a = cs.core_indices[ia];
                    let m = cs.virt_indices[im];
                    let ph_r = phase_f(cs.orbs[a].j + cs.orbs[m].j + (k as f64) + 1.0) * inv_2k1;
                    for (c_idx, &(ic, ir)) in rows.iter().enumerate() {
                        let c = cs.core_indices[ic];
                        let r = cs.virt_indices[ir];
                        let ph_c =
                            phase_f(cs.orbs[c].j + cs.orbs[r].j + (k as f64) + 1.0) * inv_2k1;
                        let xt = cs.x_tilde_k(k, m, c, a, r);
                        if xt != 0.0 {
                            mat[(r_idx, c_idx)] = ph_c * xt;
                        }
                        // `C_PH[(d, s), (c, r)] = ph_d * ph_c * X_tilde_k(c, d; r, s)`
                        let x_ccvv = cs.x_tilde_k(k, c, a, r, m);
                        if x_ccvv != 0.0 {
                            c_mat[(r_idx, c_idx)] = ph_r * ph_c * x_ccvv;
                        }
                    }
                }
                (PhBlock { rows, row_of, mat }, c_mat)
            };
            let (b0, c0) = build_par(0);
            let (b1, c1) = build_par(1);
            ([b0, b1], [c0, c1])
        })
        .unzip();

    let mut t2_tilde = build_core_t2_tilde(cs, &t2);
    let mut final_res = 1.0_f64;
    let mut iters_done = 0usize;
    let mut diis = DiisMixer::new(6);
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let unique_pairs: Vec<(usize, usize)> =
        (0..nc).flat_map(|ia| (ia..nc).map(move |ib| (ia, ib))).collect();
    let core_j_channels = use_gemm.then(|| CoreJChannels::build(cs, &unique_pairs));

    for iter in 0..cfg.max_iters {
        iters_done = iter + 1;

        let t1_coul = T1CoulombFactors::build(cs, &t1);
        let (f_ar, f_mr_bar, f_ca_bar) = build_one_body_hbar(cs, &t1_coul, &t1, &t2_tilde);

        // 1. Update core singles `t1_new[ia, im]` using T1-transformed `S_1 + S_2 + S_3 + T2*F_ar`
        let t1_new_by_a: Vec<(usize, Vec<(usize, f64)>)> = (0..nc)
            .into_par_iter()
            .map(|ia| {
                let a = cs.core_indices[ia];
                let oa = &cs.orbs[a];
                let two_ja_p1 = 2.0 * oa.j + 1.0;
                let Some(vm_list) = cs.virt_pos_by_kap.get(&oa.kappa) else {
                    return (ia, Vec::new());
                };
                let mut rhs_m = vec![0.0; vm_list.len()];

                // 1a. All T1, T1^2, T1^3 terms collapsed into `eval_f_t1_pair(m, a)` + `sum_{c,r} t2_tilde(0; ac, mr) F_cr`
                for (loc_m, &(pm, m)) in vm_list.iter().enumerate() {
                    let mut acc = eval_f_t1_pair(cs, &t1_coul, &t1, m, a);
                    for ic in 0..nc {
                        let c = cs.core_indices[ic];
                        let oc = &cs.orbs[c];
                        let Some(vr_list) = cs.virt_pos_by_kap.get(&oc.kappa) else {
                            continue;
                        };
                        let fac = ((2.0 * oc.j + 1.0) / two_ja_p1).sqrt();
                        for &(ir, _) in vr_list {
                            let fcr = f_ar[ic * nv + ir];
                            if fcr != 0.0 {
                                acc += fac * t2_tilde.get(0, ia, ic, pm, ir) * fcr;
                            }
                        }
                    }
                    rhs_m[loc_m] += acc;
                }

                // 1b. T1-dressed S_2 (`+1/2 sum_{b, r, s} <m_tilde b || r s> t2_tilde_{rs}^{ab}`):
                //     automatically includes `-sum_c t_m^c F_{ca}^{(T_2)}`!
                for k in 0..=k_coul_max {
                    let rk = cs.rank(k);
                    if rk == 0 {
                        continue;
                    }
                    let inv_dk = 1.0 / (two_ja_p1 * ((2 * k + 1) as f64));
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
                            let jr = cs.orbs[r].j;
                            if t1_coul.b_factor(k, vm_list[0].1, r).is_none() {
                                continue;
                            }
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
                            let pref = phase_f(oa.j + jb + jr + 0.5 + k as f64) * inv_dk;
                            for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                                let bmr = t1_coul.b_factor(k, m, r).unwrap();
                                let mut dot = 0.0;
                                for alpha in 0..rk {
                                    dot += bmr[alpha] * w_vec[alpha];
                                }
                                rhs_m[loc_m] += pref * dot;
                            }
                        }
                    }
                }
                if let Some(s1) = &t1_coul.signed_k1 {
                    let inv_d1 = 1.0 / (two_ja_p1 * 3.0);
                    for ib in 0..nc {
                        let b = cs.core_indices[ib];
                        let jb = cs.orbs[b].j;
                        for ir in 0..nv {
                            let r = cs.virt_indices[ir];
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
                            if w_s == 0.0 {
                                continue;
                            }
                            let pref =
                                phase_f(oa.j + jb + jr + 1.5) * inv_d1 * (-s1.coupling) * w_s;
                            for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                                let umr = s1.reduced_me(m, r);
                                if umr != 0.0 {
                                    rhs_m[loc_m] += pref * umr;
                                }
                            }
                        }
                    }
                }

                // 1c. T1-dressed S_3 (`-1/2 sum_{b, c, r} <b c || a_tilde r> t2_tilde_{mr}^{bc}`):
                //     automatically includes `+sum_s t_s^a F_{ms}^{(T_2)}`!
                for ib in 0..nc {
                    let b = cs.core_indices[ib];
                    let jb = cs.orbs[b].j;
                    for ic in 0..nc {
                        let c = cs.core_indices[ic];
                        let jc = cs.orbs[c].j;
                        for ir in 0..nv {
                            let r = cs.virt_indices[ir];
                            let jr = cs.orbs[r].j;
                            let ph = phase_f(oa.j + jb + jc + jr);
                            for k in 0..=k_coul_max {
                                let xk = t1_coul.x_k(k, b, c, a, r);
                                if xk == 0.0 {
                                    continue;
                                }
                                let fac = ph * xk / (two_ja_p1 * ((2 * k + 1) as f64));
                                for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                                    rhs_m[loc_m] -= fac * t2_tilde.get(k, ib, ic, pm, ir);
                                }
                            }
                        }
                    }
                }

                let updates: Vec<(usize, f64)> = vm_list
                    .iter()
                    .enumerate()
                    .map(|(loc_m, &(pm, m))| {
                        (pm, rhs_m[loc_m] / (oa.energy_au - cs.orbs[m].energy_au))
                    })
                    .collect();
                (ia, updates)
            })
            .collect();
        let mut t1_new = vec![0.0; nc * nv];
        for (ia, updates) in t1_new_by_a {
            for (pm, val) in updates {
                t1_new[ia * nv + pm] = val;
            }
        }

        // 2. Nonlinear PH ring via dressed `W_ph_core = M_PH(t1) + 0.5 * T_mat * C_PH`
        let (w_ph_core, t_mats) = build_dressed_ph_blocks(
            cs,
            &t1_coul,
            &x_tilde_ph,
            &c_ph_ccvv,
            &t2_tilde,
            0.5,
            use_gemm,
        );
        let ph1_by_k: Vec<[Mat<f64>; 2]> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                [
                    crate::linalg::matmul(&w_ph_core[k][0].mat, &t_mats[k][0]),
                    crate::linalg::matmul(&w_ph_core[k][1].mat, &t_mats[k][1]),
                ]
            })
            .collect();

        // 3. Update core doubles `t2_new[k, ia, ib, im, in_]` in parallel over `ia <= ib`
        let ladders_j =
            core_j_channels.as_ref().map(|channels| channels.compute_ladders_j(cs, &t1_coul, &t2));
        let pair_updates: Vec<(usize, usize, Vec<f64>)> = unique_pairs
            .par_iter()
            .enumerate()
            .map(|(ab_idx, &(ia, ib))| {
                let a = cs.core_indices[ia];
                let b = cs.core_indices[ib];
                let oa = &cs.orbs[a];
                let ob = &cs.orbs[b];
                let par_ab = (oa.l + ob.l) % 2;

                let (pp_k, hh_k) = if let (Some(channels), Some(ladders)) =
                    (core_j_channels.as_ref(), ladders_j.as_ref())
                {
                    let ja_i = channels.orb_j_idx[a];
                    let jb_i = channels.orb_j_idx[b];
                    let mut ladder_k = vec![0.0; (cs.k_max + 1) * nv * nv];
                    for &(ch_idx, ab_col) in &channels.ab_channel_map[ab_idx] {
                        let ch = &channels.channels[ch_idx];
                        let l_j = &ladders[ch_idx];
                        let jf = ch.j_tot as f64;
                        let two_j_p1 = (2 * ch.j_tot + 1) as f64;
                        let col_slice = crate::linalg::mat_col_as_slice(l_j, ab_col);
                        for (row, &(im, in_)) in ch.vv_pairs.iter().enumerate() {
                            let val = col_slice[row];
                            if val == 0.0 {
                                continue;
                            }
                            let m = cs.virt_indices[im];
                            let n = cs.virt_indices[in_];
                            let jm = cs.orbs[m].j;
                            let jn = cs.orbs[n].j;
                            let k_lo = ((jm - oa.j).abs().max((jn - ob.j).abs())).round() as usize;
                            let k_hi = ((jm + oa.j).min(jn + ob.j)).round() as usize;
                            let k_end = k_hi.min(cs.k_max);
                            if k_lo > k_end {
                                continue;
                            }
                            let jm_i = channels.orb_j_idx[m];
                            let jn_i = channels.orb_j_idx[n];
                            for k in k_lo..=k_end {
                                let w6 = ch.w6(jm_i, jn_i, ja_i, jb_i, k);
                                if w6 != 0.0 {
                                    let wt = ((2 * k + 1) as f64)
                                        * two_j_p1
                                        * phase_f(jn + oa.j + jf + k as f64)
                                        * w6;
                                    ladder_k[(k * nv + im) * nv + in_] += wt * val;
                                }
                            }
                        }
                    }
                    (ladder_k, None)
                } else {
                    // T1-dressed PP ladder + Z_cd_J(c, d; a, b) = sum_{r,s} V_J(cd; rs) t2_J(rs; ab)
                    let (pp_k, z_cd_by_j) =
                        compute_pp_ladder_and_z_cd(cs, &t1_coul, a, b, |k, ir, is_| {
                            t2.get(k, ia, ib, ir, is_)
                        });
                    // T1-dressed HH ladder + nonlinear Z_cd_J
                    let hh_k = compute_hh_ladder_general(
                        cs,
                        oa.j,
                        oa.l,
                        ob.j,
                        ob.l,
                        &t2,
                        |k, c, d| t1_coul.x_k(k, c, d, a, b),
                        Some(&z_cd_by_j),
                    );
                    (pp_k, Some(hh_k))
                };

                let mut blk = vec![0.0; (cs.k_max + 1) * nv * nv];
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let om = &cs.orbs[m];
                    let par_am = (oa.l + om.l) % 2;
                    let vr_m = cs.virt_pos_by_kap.get(&om.kappa);
                    for in_ in 0..nv {
                        let n = cs.virt_indices[in_];
                        let on = &cs.orbs[n];
                        if (om.l + on.l) % 2 != par_ab {
                            continue;
                        }
                        let vr_n = cs.virt_pos_by_kap.get(&on.kappa);
                        let denom = oa.energy_au + ob.energy_au - om.energy_au - on.energy_au;
                        let row_am = ia * nv + im;
                        let col_bn = ib * nv + in_;
                        for k in 0..=cs.k_max {
                            let r_c = x_tilde_ph[k][par_am].row_of[row_am];
                            let c_c = x_tilde_ph[k][par_am].row_of[col_bn];
                            if r_c == usize::MAX || c_c == usize::MAX {
                                continue;
                            }
                            let idx = (k * nv + im) * nv + in_;
                            // T1-dressed driving X_k^{T1}(m, n; a, b) includes ALL T1, T1^2, T1^3, T1^4!
                            let mut rhs = t1_coul.x_k(k, m, n, a, b)
                                + pp_k[idx]
                                + hh_k.as_ref().map_or(0.0, |h| h[idx])
                                + ph1_by_k[k][par_am][(r_c, c_c)]
                                + ph1_by_k[k][par_am][(c_c, r_c)];

                            // External-leg 1-body F_bar insertions (preserve k identically!)
                            if let Some(list_m) = vr_m {
                                for &(ir, _) in list_m {
                                    let fmr = f_mr_bar[im * nv + ir];
                                    if fmr != 0.0 {
                                        rhs += fmr * t2.get(k, ia, ib, ir, in_);
                                    }
                                }
                            }
                            if let Some(list_n) = vr_n {
                                for &(ir, _) in list_n {
                                    let fnr = f_mr_bar[in_ * nv + ir];
                                    if fnr != 0.0 {
                                        rhs += fnr * t2.get(k, ia, ib, im, ir);
                                    }
                                }
                            }
                            for ic in 0..nc {
                                let fca = f_ca_bar[ic * nc + ia];
                                if fca != 0.0 {
                                    rhs -= fca * t2.get(k, ic, ib, im, in_);
                                }
                                let fcb = f_ca_bar[ic * nc + ib];
                                if fcb != 0.0 {
                                    rhs -= fcb * t2.get(k, ia, ic, im, in_);
                                }
                            }
                            blk[idx] = rhs / denom;
                        }
                    }
                }
                (ia, ib, blk)
            })
            .collect();

        let mut t2_new = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
        for (ia, ib, blk) in pair_updates {
            for k in 0..=cs.k_max {
                for im in 0..nv {
                    for in_ in 0..nv {
                        let new_val = blk[(k * nv + im) * nv + in_];
                        t2_new.set(k, ia, ib, im, in_, new_val);
                        if ia != ib {
                            t2_new.set(k, ib, ia, in_, im, new_val);
                        }
                    }
                }
            }
        }

        let mut max_diff = 0.0_f64;
        for i in 0..t1.len() {
            max_diff = nan_propagating_max(max_diff, (t1_new[i] - t1[i]).abs());
        }
        for i in 0..t2.data.len() {
            max_diff = nan_propagating_max(max_diff, (t2_new.data[i] - t2.data[i]).abs());
        }
        if !max_diff.is_finite() {
            final_res = max_diff;
            break;
        }
        let mut x_old = Vec::with_capacity(t1.len() + t2.data.len());
        x_old.extend_from_slice(&t1);
        x_old.extend_from_slice(&t2.data);
        let mut x_new = Vec::with_capacity(t1.len() + t2.data.len());
        x_new.extend_from_slice(&t1_new);
        x_new.extend_from_slice(&t2_new.data);
        let x_next = diis.extrapolate(&x_old, &x_new, cfg.mixing);
        let nt1 = t1.len();
        t1.copy_from_slice(&x_next[..nt1]);
        t2.data.copy_from_slice(&x_next[nt1..]);

        t2_tilde = build_core_t2_tilde(cs, &t2);
        final_res = max_diff;
        if residual_converged(max_diff, cfg.tol) {
            break;
        }
    }

    // Build final converged H_bar intermediates (with full `1.0 * T_2` in `w_ph_bar` for EA-CCSD!)
    let t1_coul = T1CoulombFactors::build(cs, &t1);
    let (f_ar, f_mr_bar, f_ca_bar) = build_one_body_hbar(cs, &t1_coul, &t1, &t2_tilde);
    let (w_ph_bar, _) =
        build_dressed_ph_blocks(cs, &t1_coul, &x_tilde_ph, &c_ph_ccvv, &t2_tilde, 1.0, use_gemm);

    // Exact closed-core CCSD correlation energy:
    //   E_corr = 1/2 sum_{k, a, b, m, n} X_k(m, n; a, b) t2_tilde(k, a, b, m, n) / (2k + 1)
    //          + 1/2 sum_{a, m} (2 j_a + 1) f_ar[a, m] t1[a, m]
    let mut e_corr = 0.0_f64;
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let two_ja_p1 = 2.0 * cs.orbs[a].j + 1.0;
        for im in 0..nv {
            let tma = t1[ia * nv + im];
            if tma != 0.0 {
                e_corr += 0.5 * two_ja_p1 * f_ar[ia * nv + im] * tma;
            }
        }
        for ib in 0..nc {
            let b = cs.core_indices[ib];
            for im in 0..nv {
                let m = cs.virt_indices[im];
                for in_ in 0..nv {
                    let n = cs.virt_indices[in_];
                    for k in 0..=cs.k_max {
                        let tt = t2_tilde.get(k, ia, ib, im, in_);
                        if tt != 0.0 {
                            e_corr += 0.5 * cs.x_k(k, m, n, a, b) * tt / ((2 * k + 1) as f64);
                        }
                    }
                }
            }
        }
    }

    CcsdCore {
        core: LccsdCore {
            t1,
            t2,
            t2_tilde,
            x_tilde_ph,
            iterations: iters_done,
            final_residual: final_res,
        },
        hbar: CcsdHBar {
            reference_key: cs.reference_key(),
            convergence_tolerance: cfg.tol,
            f_ar,
            f_mr_bar,
            f_ca_bar,
            w_ph_bar,
            t1_coul,
        },
        e_corr_core_au: e_corr,
    }
}

/// Solve the exact nonlinear valence $(0, 1)$ EA-CCSD / FS-CCSD equations
/// `(e^{-T} H_N e^T - E_corr) (1 + S_{1v} + S_{2v}) |v> = (eps_v + delta E_v) (1 + S_{1v} + S_{2v}) |v>`
/// for valence orbital `v_idx` given converged core CCSD `core`.
pub fn solve_ccsd_valence(
    cs: &CoulombSpace,
    core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
) -> LccsdValence {
    solve_ccsd_valence_inner(cs, core, v_idx, cfg, false, None, None)
}

pub(in crate::dcb) fn solve_ccsd_valence_with_guess(
    cs: &CoulombSpace,
    core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
    guess: Option<&LccsdValence>,
) -> LccsdValence {
    solve_ccsd_valence_inner(cs, core, v_idx, cfg, false, None, guess)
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
    solve_ccsd_valence_inner(cs, core, v_idx, cfg, true, None, None)
}

pub(super) fn solve_ccsd_valence_impl(
    cs: &CoulombSpace,
    cc_core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
    include_pt_in_s1: bool,
    frozen_triples: Option<(&LccsdValence, &[f64])>,
) -> LccsdValence {
    solve_ccsd_valence_inner(cs, cc_core, v_idx, cfg, include_pt_in_s1, frozen_triples, None)
}

fn solve_ccsd_valence_inner(
    cs: &CoulombSpace,
    cc_core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
    include_pt_in_s1: bool,
    frozen_triples: Option<(&LccsdValence, &[f64])>,
    initial_guess: Option<&LccsdValence>,
) -> LccsdValence {
    let core = &cc_core.core;
    let hbar = &cc_core.hbar;
    let t1_coul = &hbar.t1_coul;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let v_pos = cs
        .virt_indices
        .iter()
        .position(|&id| id == v_idx)
        .expect("valence orbital must belong to active virtual space");
    let ov = &cs.orbs[v_idx];
    let ev = ov.energy_au;
    let two_jv_p1 = 2.0 * ov.j + 1.0;

    let warm = frozen_triples.map(|(base, _)| base).or(initial_guess).filter(|g| {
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
    let v_rows_by_k: Vec<[(Vec<usize>, Vec<usize>); 2]> = (0..=cs.k_max)
        .map(|k| {
            let build_v = |par: usize| -> (Vec<usize>, Vec<usize>) {
                let mut rows = Vec::new();
                let mut row_of = vec![usize::MAX; nv];
                for (im, slot) in row_of.iter_mut().enumerate().take(nv) {
                    let m = cs.virt_indices[im];
                    if (ov.l + cs.orbs[m].l) % 2 != par {
                        continue;
                    }
                    let jm = cs.orbs[m].j;
                    if (k as f64) < (jm - ov.j).abs() - 1.0e-9 || (k as f64) > jm + ov.j + 1.0e-9 {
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

    // Precompute core T_2 matrices in compact `PhBlock` layout for fast `PH1` GEMM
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

    let vm_list_opt = cs.virt_pos_by_kap.get(&ov.kappa);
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
    let ph1_bare_v: Vec<[Mat<f64>; 2]> = (0..=cs.k_max)
        .into_par_iter()
        .map(|k| {
            let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
            let build_par = |par: usize| -> Mat<f64> {
                let blk = &x_tilde_ph[k][par];
                let (v_rows, _) = &v_rows_by_k[k][par];
                let nv_act = v_rows.len();
                let nc_act = blk.rows.len();
                if nv_act == 0 || nc_act == 0 {
                    return Mat::<f64>::zeros(nv_act, nc_act);
                }
                let mut x_v = Mat::<f64>::zeros(nv_act, nc_act);
                for (r_idx, &im) in v_rows.iter().enumerate() {
                    let m = cs.virt_indices[im];
                    for (c_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                        let b = cs.core_indices[ib];
                        let r = cs.virt_indices[ir];
                        let xt = cs.x_tilde_k(k, m, b, v_idx, r);
                        if xt != 0.0 {
                            let fac =
                                phase_f(cs.orbs[b].j + cs.orbs[r].j + (k as f64) + 1.0) * inv_2k1;
                            x_v[(r_idx, c_idx)] = fac * xt;
                        }
                    }
                }
                crate::linalg::matmul(&x_v, &t_ph_mats[k][par])
            };
            [build_par(0), build_par(1)]
        })
        .collect();

    let hh_all_m: Vec<Vec<Vec<f64>>> = if include_pt_in_s1 {
        if let Some(vm_list) = vm_list_opt {
            vm_list
                .iter()
                .map(|&(pm, m_orb)| {
                    if pm == v_pos {
                        hh_bare_by_a.clone()
                    } else {
                        (0..nc)
                            .into_par_iter()
                            .map(|ia| {
                                compute_hh_ladder_for_hole_pair(
                                    cs,
                                    m_orb,
                                    cs.core_indices[ia],
                                    &core.t2,
                                )
                            })
                            .collect()
                    }
                })
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    type Ph1PtEntry = Option<(Mat<f64>, Vec<Mat<f64>>)>;
    let ph1_pt_data: Vec<[Ph1PtEntry; 2]> = if include_pt_in_s1 {
        if let Some(vm_list) = vm_list_opt {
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
                                            let fac = phase_f(
                                                cs.orbs[b].j + cs.orbs[s].j + (k as f64) + 1.0,
                                            ) * inv_2k1;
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
        }
    } else {
        Vec::new()
    };

    let eval_rhs_pt_all_m = |s2t: &DoublesTensor| -> Vec<f64> {
        let Some(vm_list) = vm_list_opt else {
            return Vec::new();
        };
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
                        let dot = crate::linalg::frobenius_dot(xm, &st_mat);
                        acc[loc_m] += inv_den * dot;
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

    // Precompute exact fixed parity+triangle sparsity mask per core hole `ia` for compact valence DIIS
    let val_active_masks: Vec<Vec<(usize, usize)>> = (0..nc)
        .into_par_iter()
        .map(|ia| {
            let a = cs.core_indices[ia];
            let par_va = (ov.l + cs.orbs[a].l) % 2;
            let mut entries = Vec::new();
            for im in 0..nv {
                let lm = cs.orbs[cs.virt_indices[im]].l;
                let par_vm = (ov.l + lm) % 2;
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
                            if t1_coul.b_factor(k, vm_list[0].1, r).is_none() {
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
            if let Some(s1_t1) = &t1_coul.signed_k1 {
                let s1_bare = cs.signed_k1.as_ref().unwrap_or(s1_t1);
                let inv_d1 = 1.0 / (two_jv_p1 * 3.0);
                for ib in 0..nc {
                    let b = cs.core_indices[ib];
                    let jb = cs.orbs[b].j;
                    for ir in 0..nv {
                        let r = cs.virt_indices[ir];
                        let jr = cs.orbs[r].j;
                        let mut w_s = 0.0;
                        for is_ in 0..nv {
                            let s = cs.virt_indices[is_];
                            let ubs = s1_t1.reduced_me(b, s);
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
                        let pref = phase_f(ov.j + jb + jr + 1.5) * inv_d1 * (-s1_t1.coupling) * w_s;
                        for &(pm, m) in vm_list {
                            let umr = s1_t1.reduced_me(m, r);
                            if umr != 0.0 {
                                rhs_s1[pm] += pref * umr;
                            }
                        }
                        for &(ib_c, c_orb) in &core_kap_v {
                            let ucr = s1_bare.reduced_me(c_orb, r);
                            if ucr != 0.0 {
                                g_bv[ib_c] += pref * ucr;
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
                let rhs_pt = eval_rhs_pt_all_m(&s2_tilde);
                for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                    rhs_s1_eff[pm] += rhs_pt[loc_m];
                }
            }
        }
        if let Some((_, source)) = frozen_triples {
            for (rhs, correction) in rhs_s1_eff.iter_mut().zip(source) {
                *rhs += correction;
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
        let b_r_eff: Vec<Vec<Option<Vec<f64>>>> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = cs.rank(k);
                let mut vec_p: Vec<Option<Vec<f64>>> = vec![None; n_orb];
                if rk == 0 {
                    return vec_p;
                }
                for (p, slot) in vec_p.iter_mut().enumerate().take(n_orb) {
                    if t1_coul.b_factor(k, p, v_idx).is_none() {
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

        let u_r_eff: Option<Vec<f64>> = t1_coul.signed_k1.as_ref().map(|s1| {
            (0..n_orb)
                .map(|p| active_r.iter().map(|&(r_orb, rr)| rr * s1.reduced_me(p, r_orb)).sum())
                .collect()
        });

        // Helper closure: X_k^{T1}(p, q; r_eff, s_ket)
        let x_k_reff = |k: usize, p: usize, q: usize, s_ket: usize| -> f64 {
            let mut val = if let (Some(bpr), Some(bqs)) =
                (b_r_eff.get(k).and_then(|v| v[p].as_deref()), t1_coul.b_factor(k, q, s_ket))
            {
                let mut dot = 0.0;
                for (x, y) in bpr.iter().zip(bqs.iter()) {
                    dot += x * y;
                }
                phase_int(k as i32) * dot
            } else {
                0.0
            };
            if k == 1 {
                if let (Some(s1), Some(ur)) = (&t1_coul.signed_k1, &u_r_eff) {
                    val += s1.coupling * ur[p] * s1.reduced_me(q, s_ket);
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
            let k_lo = op.l.abs_diff(os.l).max(oq.l.abs_diff(ov.l));
            let k_hi = (op.l + os.l).min(oq.l + ov.l).min(k_lim);
            let two_k_p1 = (2 * k + 1) as f64;
            for kp in k_lo..=k_hi {
                if !(op.l + os.l + kp).is_multiple_of(2) || !(oq.l + ov.l + kp).is_multiple_of(2) {
                    continue;
                }
                let w6 = wigner6j(op.j, ov.j, k as f64, oq.j, os.j, kp as f64);
                if w6 == 0.0 {
                    continue;
                }
                // Exchange term: `X_{kp}^{T1}(p, q; s_ket, r_eff) = (-1)^{kp} b_t1(p, s_ket) . b_r_eff(q)`
                let mut x_ex = if let (Some(bps), Some(bqr)) =
                    (t1_coul.b_factor(kp, p, s_ket), b_r_eff.get(kp).and_then(|v| v[q].as_deref()))
                {
                    let mut dot = 0.0;
                    for (x, y) in bps.iter().zip(bqr.iter()) {
                        dot += x * y;
                    }
                    phase_int(kp as i32) * dot
                } else {
                    0.0
                };
                if kp == 1 {
                    if let (Some(s1), Some(ur)) = (&t1_coul.signed_k1, &u_r_eff) {
                        x_ex += s1.coupling * s1.reduced_me(p, s_ket) * ur[q];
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

    // Perturbative valence-triple (`pT`) energy shift evaluated at converged nonlinear amplitudes
    let mut delta_e_pt = 0.0_f64;
    for (ia, hh_k) in hh_bare_by_a.iter().enumerate().take(nc) {
        let a = cs.core_indices[ia];
        let la = cs.orbs[a].l;
        let par_va = (ov.l + la) % 2;
        for im in 0..nv {
            let m = cs.virt_indices[im];
            let lm = cs.orbs[m].l;
            let par_vm = (ov.l + lm) % 2;
            for in_ in 0..nv {
                let n = cs.virt_indices[in_];
                if (lm + cs.orbs[n].l) % 2 != par_va {
                    continue;
                }
                let col_an = ia * nv + in_;
                for k in 0..=cs.k_max {
                    let r_v = v_rows_by_k[k][par_vm].1[im];
                    let c_a = x_tilde_ph[k][par_vm].row_of[col_an];
                    if r_v == usize::MAX || c_a == usize::MAX {
                        continue;
                    }
                    let st = s2_tilde.get(k, 0, ia, im, in_);
                    if st == 0.0 {
                        continue;
                    }
                    let idx = (k * nv + im) * nv + in_;
                    let coup = hh_k[idx] + ph1_bare_v[k][par_vm][(r_v, c_a)];
                    delta_e_pt += st * coup / (two_jv_p1 * ((2 * k + 1) as f64));
                }
            }
        }
    }
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ea = cs.orbs[a].energy_au;
        let ja = cs.orbs[a].j;
        let fac = ((2.0 * ja + 1.0) / two_jv_p1).sqrt();
        for im in 0..nv {
            let tma = core.t1[ia * nv + im];
            if tma == 0.0 {
                continue;
            }
            let s0 = s2_tilde.get(0, 0, ia, v_pos, im);
            if s0 != 0.0 {
                let em = cs.orbs[cs.virt_indices[im]].energy_au;
                delta_e_pt += fac * (ea - em) * tma * s0;
            }
        }
    }

    // Exact linked valence normalization `N_v = <Phi_v | S^\dagger S | Phi_v>_conn - <T_v^\dagger T_v>`
    // so callers passing `solve_ccsd_valence` / `solve_ccsdpt_valence` into `lccsd_reduced_e1` get
    // the proper `1 / sqrt((1 + N_w)(1 + N_v))` normalization factor.
    let mut norm_n_v = 0.0;
    for &sv in &s1 {
        norm_n_v += sv * sv;
    }
    for ia in 0..nc {
        let tva = core.t1[ia * nv + v_pos];
        norm_n_v -= tva * tva;
        let ja = cs.orbs[cs.core_indices[ia]].j;
        let fac = 2.0 * ((2.0 * ja + 1.0) / two_jv_p1).sqrt();
        for im in 0..nv {
            let tma = core.t1[ia * nv + im];
            if tma != 0.0 {
                let s0 = s2_tilde.get(0, 0, ia, v_pos, im);
                if s0 != 0.0 {
                    norm_n_v += fac * tma * s0;
                }
            }
        }
    }
    for ia in 0..nc {
        for im in 0..nv {
            for in_ in 0..nv {
                for k in 0..=cs.k_max {
                    let r = s2.get(k, 0, ia, im, in_);
                    if r != 0.0 {
                        let rt = s2_tilde.get(k, 0, ia, im, in_);
                        norm_n_v += r * rt / (two_jv_p1 * ((2 * k + 1) as f64));
                    }
                }
            }
        }
    }
    for ia in 0..nc {
        for ib in 0..nc {
            for im in 0..nv {
                for k in 0..=cs.k_max {
                    let r = core.t2.get(k, ia, ib, v_pos, im);
                    if r != 0.0 {
                        let rt = core.t2_tilde.get(k, ia, ib, v_pos, im);
                        norm_n_v -= r * rt / (two_jv_p1 * ((2 * k + 1) as f64));
                    }
                }
            }
        }
    }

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
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);

    // Helper: <v p || v q> summed over mu_p = mu_q for kappa_p == kappa_q (normalized per mu_v)
    let v_mat_el = |p: usize, q: usize| -> f64 {
        let op = &cs.orbs[p];
        let two_jp_p1 = 2.0 * op.j + 1.0;
        let mut c = (two_jp_p1 / two_jv_p1).sqrt() * cs.x_k(0, v_idx, p, v_idx, q);
        let k_lo = ov.l.abs_diff(op.l);
        let k_hi = (ov.l + op.l).min(k_coul_max);
        for k in k_lo..=k_hi {
            if !(ov.l + op.l + k).is_multiple_of(2) {
                continue;
            }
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
