//! Precomputed `Sigma_2^(cp, ex)` and `Sigma_2^(hh)` sector tables for two-valence CI+MBPT.

use super::*;

/// Precomputed GEMM-accelerated exchange core-polarization `Sigma_2^{(cp, ex)}` (`Q_k` tables)
/// and Pauli-blocked core-core hole-hole `Sigma_2^{(hh)}` factors for two-valence CI.
pub(super) struct Sigma2ExtraTables {
    n_orb: usize,
    k_max: usize,
    include_ex: bool,
    include_hh: bool,
    /// Per `(k, parity)` map `pair_idx[a * n_orb + c] -> row/col index` in `q_ex[k][par]`.
    pub(super) pair_idx: Vec<[Vec<usize>; 2]>,
    /// Precomputed `Q_k^{(cp, ex)} = U_tot^T U_tot - U_dir^T U_dir` (`n_ac x n_ac`) for `O(1)` lookup!
    q_ex: Vec<[Mat<f64>; 2]>,
    /// Core orbital metadata & Brueckner-transformed bare `b_vc[k][v * n_core + ic]` for `Sigma_2^{(hh)}`.
    core_energies: Vec<f64>,
    core_l: Vec<usize>,
    core_j: Vec<f64>,
    b_vc_bare: Vec<Vec<Option<Vec<f64>>>>,
}

impl Sigma2ExtraTables {
    /// Build `Sigma_2^{(cp, ex)}` and `Sigma_2^{(hh)}` tables using BLAS-3 GEMM + rayon parallelism.
    ///
    /// Pass `excluded_core_shells` + `n_active_by_kap` to exclude active `open_core -> active virt`
    /// excitations from `k = 1, par = 1` (preventing double-counting with explicit open-core `3p1h`/`4p1h` CI).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        eng: &SigmaInfEngine,
        orbs: &[CiValenceOrbital],
        orbs_by_kap: &BTreeMap<i32, Vec<usize>>,
        k_coul_max: usize,
        core_min_au: f64,
        include_ex: bool,
        include_hh: bool,
        excluded_core_shells: &[(usize, usize)],
        n_active_by_kap: &BTreeMap<i32, usize>,
    ) -> Self {
        let n_orb = orbs.len();
        let core_ids: Vec<usize> = eng
            .cs
            .core_indices
            .iter()
            .copied()
            .filter(|&cid| eng.cs.orbs[cid].energy_au >= core_min_au)
            .collect();
        let n_core = core_ids.len();
        let core_energies: Vec<f64> = core_ids.iter().map(|&c| eng.cs.orbs[c].energy_au).collect();
        let core_l: Vec<usize> = core_ids.iter().map(|&c| eng.cs.orbs[c].l).collect();
        let core_j: Vec<f64> = core_ids.iter().map(|&c| eng.cs.orbs[c].j).collect();

        if n_core == 0 || (!include_ex && !include_hh) {
            return Self {
                n_orb,
                k_max: k_coul_max,
                include_ex: false,
                include_hh: false,
                pair_idx: vec![[Vec::new(), Vec::new()]; k_coul_max + 1],
                q_ex: vec![[Mat::zeros(0, 0), Mat::zeros(0, 0)]; k_coul_max + 1],
                core_energies,
                core_l,
                core_j,
                b_vc_bare: Vec::new(),
            };
        }

        // Per-kappa Brueckner transformation matrices `U_kap` (`n_k x n_k`)
        struct KapT {
            j: f64,
            cs_ids: Vec<usize>,
            ci_ids: Vec<usize>,
            u_mat: Mat<f64>,
        }
        let mut kaps = Vec::new();
        for (&kap, ci_ids) in orbs_by_kap {
            let n_k = ci_ids.len();
            let cs_ids = eng.cs.virt_by_kap[&kap][..n_k].to_vec();
            let mut u_mat = Mat::<f64>::zeros(n_k, n_k);
            for (col, &oid) in ci_ids.iter().enumerate() {
                for (row, &c) in orbs[oid].dhf_coeffs.iter().enumerate() {
                    u_mat[(row, col)] = c;
                }
            }
            kaps.push(KapT { j: j_from_kappa(kap), cs_ids, ci_ids: ci_ids.clone(), u_mat });
        }

        // Group all virtual orbitals `virt_all` by kappa for fast channel-blocked GEMM transforms
        let virt_all = &eng.cs.virt_indices;
        let n_va = virt_all.len();
        let mut va_by_kap: BTreeMap<i32, Vec<(usize, usize, usize)>> = BTreeMap::new(); // kap -> (ia, aid, ord_in_kap)
        {
            let mut ord_cnt: BTreeMap<i32, usize> = BTreeMap::new();
            for (ia, &aid) in virt_all.iter().enumerate() {
                let kap = eng.cs.orbs[aid].kappa;
                let ord = *ord_cnt.entry(kap).or_insert(0);
                *ord_cnt.get_mut(&kap).unwrap() += 1;
                va_by_kap.entry(kap).or_default().push((ia, aid, ord));
            }
        }

        // Build bare Brueckner-transformed `b_vv_bare`, `b_vc_bare`, `b_va_bare` in parallel over `k`
        type BareK = (Vec<Option<Vec<f64>>>, Vec<Option<Vec<f64>>>, Vec<Option<Vec<f64>>>);
        let bare_per_k: Vec<BareK> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = eng.cs.rank(k);
                let mut b_vv: Vec<Option<Vec<f64>>> =
                    if include_ex { vec![None; n_orb * n_orb] } else { Vec::new() };
                let mut b_vc: Vec<Option<Vec<f64>>> = vec![None; n_orb * n_core];
                let mut b_va: Vec<Option<Vec<f64>>> =
                    if include_ex { vec![None; n_orb * n_va] } else { Vec::new() };
                if rk == 0 {
                    return (b_vv, b_vc, b_va);
                }

                // 1. `b_vc[v * n_core + ic]` (`B^(k)(val_v, core_c)`) via `B_raw * U_kap`
                for (ic, &cid) in core_ids.iter().enumerate() {
                    let jc = core_j[ic];
                    for kb in &kaps {
                        if eng.cs.b_factor(k, cid, kb.cs_ids[0]).is_none() {
                            continue;
                        }
                        let nk = kb.cs_ids.len();
                        let mut raw = Mat::<f64>::zeros(rk, nk);
                        for (mu, &oid_cs) in kb.cs_ids.iter().enumerate() {
                            let bf = eng.cs.b_factor(k, cid, oid_cs).unwrap();
                            crate::linalg::mat_col_as_slice_mut(&mut raw, mu).copy_from_slice(bf);
                        }
                        let rot = crate::linalg::matmul(&raw, &kb.u_mat);
                        let ph = phase_f(jc - kb.j);
                        for (q, &gq) in kb.ci_ids.iter().enumerate() {
                            let col_s = crate::linalg::mat_col_as_slice(&rot, q);
                            let v_vc: Vec<f64> = col_s.iter().map(|&x| ph * x).collect();
                            b_vc[gq * n_core + ic] = Some(v_vc);
                        }
                    }
                }

                if !include_ex {
                    return (b_vv, b_vc, b_va);
                }

                // 2. `b_vv[a * n_orb + c]` via `U_a^T * B * U_c`
                for (i1, k1) in kaps.iter().enumerate() {
                    let n1 = k1.cs_ids.len();
                    for k2 in kaps.iter().skip(i1) {
                        let n2 = k2.cs_ids.len();
                        if eng.cs.b_factor(k, k1.cs_ids[0], k2.cs_ids[0]).is_none() {
                            continue;
                        }
                        let mut slice_buf = Mat::<f64>::zeros(n1, n2);
                        let mut mat_br = Mat::<f64>::zeros(rk, n1 * n2);
                        for alpha in 0..rk {
                            for mu in 0..n1 {
                                for nu in 0..n2 {
                                    slice_buf[(mu, nu)] =
                                        eng.cs.b_factor(k, k1.cs_ids[mu], k2.cs_ids[nu]).unwrap()
                                            [alpha];
                                }
                            }
                            let tmp = crate::linalg::matmul(
                                &crate::linalg::matmul_tr_a(&k1.u_mat, &slice_buf),
                                &k2.u_mat,
                            );
                            for p in 0..n1 {
                                for q in 0..n2 {
                                    mat_br[(alpha, p * n2 + q)] = tmp[(p, q)];
                                }
                            }
                        }
                        let ph = phase_f(k1.j - k2.j);
                        for p in 0..n1 {
                            let gp = k1.ci_ids[p];
                            for q in 0..n2 {
                                let gq = k2.ci_ids[q];
                                let col_s = crate::linalg::mat_col_as_slice(&mat_br, p * n2 + q);
                                let v = col_s.to_vec();
                                if gp != gq {
                                    let v_tr: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                                    b_vv[gq * n_orb + gp] = Some(v_tr);
                                }
                                b_vv[gp * n_orb + gq] = Some(v);
                            }
                        }
                    }
                }

                // 3. `b_va[c * n_va + ia]` (`B^(k)(val_c, virt_alpha)`) via `B_raw * U_c`
                for va_list in va_by_kap.values() {
                    let aid0 = va_list[0].1;
                    for kb in &kaps {
                        if eng.cs.b_factor(k, kb.cs_ids[0], aid0).is_none() {
                            continue;
                        }
                        let nk = kb.cs_ids.len();
                        let n_al = va_list.len();
                        // For each `alpha_r in 0..rk`, transform `nk x n_al` via `U_kb^T * raw`
                        let mut raw = Mat::<f64>::zeros(nk, n_al);
                        let mut out_buf = vec![vec![0.0_f64; rk]; nk * n_al];
                        #[allow(clippy::needless_range_loop)]
                        for r in 0..rk {
                            for mu in 0..nk {
                                let cid_cs = kb.cs_ids[mu];
                                for (j_al, &(_, aid, _)) in va_list.iter().enumerate() {
                                    raw[(mu, j_al)] = eng.cs.b_factor(k, cid_cs, aid).unwrap()[r];
                                }
                            }
                            let tr = crate::linalg::matmul_tr_a(&kb.u_mat, &raw);
                            for q in 0..nk {
                                for j_al in 0..n_al {
                                    out_buf[q * n_al + j_al][r] = tr[(q, j_al)];
                                }
                            }
                        }
                        for (q, &gq) in kb.ci_ids.iter().enumerate() {
                            for (j_al, &(ia, _, _)) in va_list.iter().enumerate() {
                                b_va[gq * n_va + ia] =
                                    Some(std::mem::take(&mut out_buf[q * n_al + j_al]));
                            }
                        }
                    }
                }

                (b_vv, b_vc, b_va)
            })
            .collect();

        let mut b_vv_bare = Vec::with_capacity(k_coul_max + 1);
        let mut b_vc_bare = Vec::with_capacity(k_coul_max + 1);
        let mut b_va_bare = Vec::with_capacity(k_coul_max + 1);
        for (vv, vc, va) in bare_per_k {
            b_vv_bare.push(vv);
            b_vc_bare.push(vc);
            b_va_bare.push(va);
        }

        if !include_ex {
            return Self {
                n_orb,
                k_max: k_coul_max,
                include_ex: false,
                include_hh,
                pair_idx: vec![[Vec::new(), Vec::new()]; k_coul_max + 1],
                q_ex: vec![[Mat::zeros(0, 0), Mat::zeros(0, 0)]; k_coul_max + 1],
                core_energies,
                core_l,
                core_j,
                b_vc_bare,
            };
        }

        // Build `(pair_idx, q_ex)` for every `(k, par)` via parallel column build + BLAS-3 GEMM!
        // For production CI (`n_orb > 30`), cap exchange core-pol at `k <= 4` (high-k >= 5 exchange
        // on `s, p, d` clock states is `< 0.2 cm^-1` while cutting build time ~4x).
        let k_ex_max = if n_orb > 30 { k_coul_max.min(4) } else { k_coul_max };
        let tasks: Vec<(usize, usize)> =
            (0..=k_ex_max).flat_map(|k| [(k, 0usize), (k, 1usize)]).collect();

        let results: Vec<(usize, usize, Vec<usize>, Mat<f64>)> = tasks
            .into_par_iter()
            .map(|(k, par)| {
                let kf = k as f64;
                let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
                let two_kp1 = (2 * k + 1) as f64;
                let ph_k = phase_f(kf);
                // All-order RPA screening factor `L_k = (I + M_k(0))^{-1/2}` applied to the direct
                // vertex `U_dir` inside the `Dir-Ex + Ex-Dir` cross-term so exchange core-polarization
                // never over-cancels RPA-screened `Sigma_2^{(dir)}` (reduces identically to bare 2nd-order
                // `U_dir` when `eng.cfg.include_screening == false`!).
                let l_scr_k: Option<Mat<f64>> = if eng.cfg.include_screening {
                    if k == 1 && !excluded_core_shells.is_empty() {
                        eng.static_bare_m0_excluding_active(
                            1,
                            excluded_core_shells,
                            n_active_by_kap,
                        )
                        .map(|m0| screened_metric_sqrt_from_m0(&m0))
                    } else {
                        eng.static_bare_m0(k).map(screened_metric_sqrt_from_m0)
                    }
                } else {
                    None
                };
                let apply_l_vec = |v: &[f64]| -> Vec<f64> {
                    if let Some(ls) = &l_scr_k {
                        let r = ls.nrows();
                        let mut out = vec![0.0; r];
                        for i in 0..r {
                            let mut s = 0.0;
                            for j in 0..r {
                                s += ls[(i, j)] * v[j];
                            }
                            out[i] = s;
                        }
                        out
                    } else {
                        v.to_vec()
                    }
                };

                // Collect `ph_pairs` grouped by `(ic, kap_al)` so Wigner-6j is hoisted out of radial loops!
                struct PhGroup {
                    ic: usize,
                    l_al: usize,
                    j_al: f64,
                    /// `(ip, ia, wt)`
                    items: Vec<(usize, usize, f64)>,
                }
                let mut ph_groups: Vec<PhGroup> = Vec::new();
                let mut ph_dir: Vec<(usize, f64, Vec<f64>)> = Vec::new(); // (ip, wt, L_k * b_an)
                let mut n_ph = 0usize;

                for (ic, &cid) in core_ids.iter().enumerate() {
                    let oc_cs = &eng.cs.orbs[cid];
                    let is_excl_shell = excluded_core_shells.contains(&(oc_cs.n, oc_cs.l));
                    let ec = core_energies[ic];
                    let ln = core_l[ic];
                    let jn = core_j[ic];
                    for (&kap_al, va_list) in &va_by_kap {
                        let l_al = l_from_kappa(kap_al);
                        let j_al = j_from_kappa(kap_al);
                        if (l_al + ln) % 2 != par {
                            continue;
                        }
                        if kf < (j_al - jn).abs() - 1.0e-9 || kf > j_al + jn + 1.0e-9 {
                            continue;
                        }
                        let n_skip = if is_excl_shell && k == 1 && par == 1 {
                            n_active_by_kap.get(&kap_al).copied().unwrap_or(0)
                        } else {
                            0
                        };
                        let mut items = Vec::new();
                        for &(ia, aid, ord_al) in va_list {
                            if ord_al < n_skip {
                                continue;
                            }
                            let de = eng.cs.orbs[aid].energy_au - ec;
                            if de <= 1.0e-10 {
                                continue;
                            }
                            let wt = (2.0 * inv_2kp1 / de).sqrt();
                            let ip = n_ph;
                            n_ph += 1;
                            if let Some(b_an) = eng.cs.b_factor(k, aid, cid) {
                                ph_dir.push((ip, wt, apply_l_vec(b_an)));
                            }
                            items.push((ip, ia, wt));
                        }
                        if !items.is_empty() {
                            ph_groups.push(PhGroup { ic, l_al, j_al, items });
                        }
                    }
                }

                let mut p_idx = vec![usize::MAX; n_orb * n_orb];
                let mut ac_pairs: Vec<(usize, usize)> = Vec::new();
                for a in 0..n_orb {
                    let oa = &orbs[a];
                    for c in 0..n_orb {
                        let oc = &orbs[c];
                        if (oa.l + oc.l) % 2 != par {
                            continue;
                        }
                        if kf < (oa.j - oc.j).abs() - 1.0e-9 || kf > oa.j + oc.j + 1.0e-9 {
                            continue;
                        }
                        p_idx[a * n_orb + c] = ac_pairs.len();
                        ac_pairs.push((a, c));
                    }
                }
                let n_ac = ac_pairs.len();
                if n_ph == 0 || n_ac == 0 {
                    // No exchange contribution in this block. A populated map
                    // would point into an empty Q matrix in s2_cp_ex_dir_j.
                    return (k, par, Vec::new(), Mat::zeros(0, 0));
                }

                let mut u_tot = Mat::<f64>::zeros(n_ph, n_ac);
                let mut u_dir = Mat::<f64>::zeros(n_ph, n_ac);
                let has_dir = !ph_dir.is_empty();

                for (col, &(a, c)) in ac_pairs.iter().enumerate() {
                    let oa = &orbs[a];
                    let oc = &orbs[c];
                    let col_t = crate::linalg::mat_col_as_slice_mut(&mut u_tot, col);
                    let col_d = crate::linalg::mat_col_as_slice_mut(&mut u_dir, col);

                    if has_dir {
                        if let Some(bac) = b_vv_bare[k][a * n_orb + c].as_ref() {
                            let bac_scr = apply_l_vec(bac);
                            for &(ip, wt, ref b_an) in &ph_dir {
                                let dot: f64 =
                                    bac_scr.iter().zip(b_an.iter()).map(|(&x, &y)| x * y).sum();
                                let val = wt * ph_k * dot;
                                col_d[ip] = val;
                                col_t[ip] = val;
                            }
                        }
                    }

                    for grp in &ph_groups {
                        let ic = grp.ic;
                        let l_n = core_l[ic];
                        let j_n = core_j[ic];
                        let kp_lo = oa.l.abs_diff(l_n).max(grp.l_al.abs_diff(oc.l));
                        let kp_hi = (oa.l + l_n).min(grp.l_al + oc.l).min(k_coul_max);
                        if kp_lo > kp_hi {
                            continue;
                        }
                        let ph_al_c = phase_f(grp.j_al - oc.j);
                        for kp in kp_lo..=kp_hi {
                            if !(oa.l + l_n + kp).is_multiple_of(2)
                                || !(grp.l_al + oc.l + kp).is_multiple_of(2)
                            {
                                continue;
                            }
                            let w6 = wigner6j(oa.j, oc.j, kf, grp.j_al, j_n, kp as f64);
                            if w6 == 0.0 {
                                continue;
                            }
                            let Some(b_an_v) = b_vc_bare[kp][a * n_core + ic].as_ref() else {
                                continue;
                            };
                            let coef = two_kp1 * w6 * ph_al_c * phase_f(kp as f64);
                            let base_va = c * n_va;
                            for &(ip, ia, wt) in &grp.items {
                                if let Some(b_ca) = b_va_bare[kp][base_va + ia].as_ref() {
                                    let dot: f64 =
                                        b_an_v.iter().zip(b_ca.iter()).map(|(&x, &y)| x * y).sum();
                                    col_t[ip] += wt * coef * dot;
                                }
                            }
                        }
                    }
                }

                // Single BLAS-3 GEMM: `Q_ex = U_tot^T U_tot - U_dir^T U_dir`
                let mut q_mat = crate::linalg::matmul_tr_a(&u_tot, &u_tot);
                if has_dir {
                    let q_d = crate::linalg::matmul_tr_a(&u_dir, &u_dir);
                    for j in 0..n_ac {
                        let dst = crate::linalg::mat_col_as_slice_mut(&mut q_mat, j);
                        let src = crate::linalg::mat_col_as_slice(&q_d, j);
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d -= s;
                        }
                    }
                }
                (k, par, p_idx, q_mat)
            })
            .collect();

        let mut pair_idx = vec![[Vec::new(), Vec::new()]; k_coul_max + 1];
        let mut q_ex = vec![[Mat::zeros(0, 0), Mat::zeros(0, 0)]; k_coul_max + 1];
        for (k, par, p_idx, q_mat) in results {
            pair_idx[k][par] = p_idx;
            q_ex[k][par] = q_mat;
        }

        Self {
            n_orb,
            k_max: k_coul_max,
            include_ex,
            include_hh,
            pair_idx,
            q_ex,
            core_energies,
            core_l,
            core_j,
            b_vc_bare,
        }
    }

    /// `O(k)` un-antisymmetrized `Sigma_2^{(cp, ex)}` lookup for `<(a b) J | Sigma_2^{(cp, ex)} | (c d) J>`.
    #[inline]
    pub(super) fn s2_cp_ex_dir_j(
        &self,
        orbs: &[CiValenceOrbital],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        j_tot: usize,
    ) -> f64 {
        if !self.include_ex {
            return 0.0;
        }
        let (oa, ob, oc, od) = (&orbs[a], &orbs[b], &orbs[c], &orbs[d]);
        let par = (oa.l + oc.l) % 2;
        if (ob.l + od.l) % 2 != par {
            return 0.0;
        }
        let k_lo = ((oa.j - oc.j).abs().max((ob.j - od.j).abs())).round() as usize;
        let k_hi = ((oa.j + oc.j).min(ob.j + od.j).round() as usize).min(self.k_max);
        if k_lo > k_hi {
            return 0.0;
        }
        let jf = j_tot as f64;
        let ph = phase_f(ob.j + oc.j + jf) * phase_f(ob.j - od.j);
        let idx_ac_off = a * self.n_orb + c;
        let idx_db_off = d * self.n_orb + b;
        let mut sum = 0.0;
        for k in k_lo..=k_hi {
            let pmap = &self.pair_idx[k][par];
            if pmap.is_empty() {
                continue;
            }
            let r = pmap[idx_ac_off];
            let col = pmap[idx_db_off];
            if r == usize::MAX || col == usize::MAX {
                continue;
            }
            let w6 = wigner6j(oa.j, ob.j, jf, od.j, oc.j, k as f64);
            if w6 == 0.0 {
                continue;
            }
            sum -= w6 * self.q_ex[k][par][(r, col)];
        }
        ph * sum
    }

    /// Exact antisymmetrized `Sigma_2^{(cp, ex)}` matrix element `<(a b) J |_A Sigma_2^{(cp, ex)} | (c d) J>_A`.
    #[inline]
    pub(super) fn s2_cp_ex_anti_j(
        &self,
        orbs: &[CiValenceOrbital],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        j_tot: usize,
    ) -> f64 {
        if !self.include_ex {
            return 0.0;
        }
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.s2_cp_ex_dir_j(orbs, a, b, c, d, j_tot);
        let ex_sign = -phase_f(orbs[c].j + orbs[d].j - (j_tot as f64));
        let v2 = self.s2_cp_ex_dir_j(orbs, a, b, d, c, j_tot);
        norm_ab * norm_cd * (v1 + ex_sign * v2)
    }

    /// `O(k)` un-antisymmetrized `Sigma_2^{(cp, ex)}` lookup using a precomputed sector Wigner-6j table.
    #[inline]
    fn s2_cp_ex_dir_j_with_w6(
        &self,
        orbs: &[CiValenceOrbital],
        w6_tbl: &Wigner6jSectorTable,
        bra: (usize, usize),
        ket: (usize, usize),
        j_tot: usize,
    ) -> f64 {
        if !self.include_ex {
            return 0.0;
        }
        let (a, b) = bra;
        let (c, d) = ket;
        let (oa, ob, oc, od) = (&orbs[a], &orbs[b], &orbs[c], &orbs[d]);
        let par = (oa.l + oc.l) % 2;
        if (ob.l + od.l) % 2 != par {
            return 0.0;
        }
        let k_lo = ((oa.j - oc.j).abs().max((ob.j - od.j).abs())).round() as usize;
        let k_hi = ((oa.j + oc.j).min(ob.j + od.j).round() as usize).min(self.k_max);
        if k_lo > k_hi {
            return 0.0;
        }
        let jf = j_tot as f64;
        let ph = phase_f(ob.j + oc.j + jf) * phase_f(ob.j - od.j);
        let idx_ac_off = a * self.n_orb + c;
        let idx_db_off = d * self.n_orb + b;
        let mut sum = 0.0;
        for k in k_lo..=k_hi {
            let w6 = w6_tbl.get(a, b, c, d, k);
            if w6 == 0.0 {
                continue;
            }
            let pmap = &self.pair_idx[k][par];
            if pmap.is_empty() {
                continue;
            }
            let r = pmap[idx_ac_off];
            let col = pmap[idx_db_off];
            if r == usize::MAX || col == usize::MAX {
                continue;
            }
            sum -= w6 * self.q_ex[k][par][(r, col)];
        }
        ph * sum
    }

    #[inline]
    pub(super) fn s2_cp_ex_anti_j_with_w6(
        &self,
        orbs: &[CiValenceOrbital],
        w6_tbl: &Wigner6jSectorTable,
        bra: (usize, usize),
        ket: (usize, usize),
        j_tot: usize,
    ) -> f64 {
        if !self.include_ex {
            return 0.0;
        }
        let (a, b) = bra;
        let (c, d) = ket;
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.s2_cp_ex_dir_j_with_w6(orbs, w6_tbl, (a, b), (c, d), j_tot);
        let ex_sign = -phase_f(orbs[c].j + orbs[d].j - (j_tot as f64));
        let v2 = self.s2_cp_ex_dir_j_with_w6(orbs, w6_tbl, (a, b), (d, c), j_tot);
        norm_ab * norm_cd * (v1 + ex_sign * v2)
    }

    /// Precompute `(a, b) -> (ic1, ic2)` hole-hole coupling amplitudes for a fixed `(j_tot, parity)`
    /// CSF sector so `Sigma_2^{(hh)}` evaluates in `O(n_core_pairs)` per matrix element instead of
    /// recomputing `v_val_cc_anti` for every `(i, j)` pair.
    pub(super) fn build_hh_sector_cache(
        &self,
        orbs: &[CiValenceOrbital],
        csfs: &[(usize, usize)],
        j_tot: usize,
        parity: usize,
    ) -> Option<Sigma2HhSectorCache> {
        if !self.include_hh || self.core_energies.is_empty() || csfs.is_empty() {
            return None;
        }
        let jf = j_tot as f64;
        let n_core = self.core_energies.len();
        let mut core_pairs = Vec::new();
        let mut core_pair_e = Vec::new();
        for ic1 in 0..n_core {
            for ic2 in ic1..n_core {
                if (self.core_l[ic1] + self.core_l[ic2]) % 2 != parity {
                    continue;
                }
                if jf < (self.core_j[ic1] - self.core_j[ic2]).abs() - 1.0e-9
                    || jf > self.core_j[ic1] + self.core_j[ic2] + 1.0e-9
                {
                    continue;
                }
                if ic1 == ic2 && j_tot % 2 == 1 {
                    continue;
                }
                core_pairs.push((ic1, ic2));
                core_pair_e.push(self.core_energies[ic1] + self.core_energies[ic2]);
            }
        }
        if core_pairs.is_empty() {
            return None;
        }
        let n_cp = core_pairs.len();
        let v_val_cc_dir = |v1: usize, v2: usize, ic1: usize, ic2: usize| -> f64 {
            let ov1 = &orbs[v1];
            let ov2 = &orbs[v2];
            let k_lo = ov1.l.abs_diff(self.core_l[ic1]).max(ov2.l.abs_diff(self.core_l[ic2]));
            let k_hi = (ov1.l + self.core_l[ic1]).min(ov2.l + self.core_l[ic2]).min(self.k_max);
            if k_lo > k_hi {
                return 0.0;
            }
            let ph = phase_f(ov2.j + self.core_j[ic1] + jf);
            let mut sum = 0.0;
            for k in k_lo..=k_hi {
                if !(ov1.l + self.core_l[ic1] + k).is_multiple_of(2)
                    || !(ov2.l + self.core_l[ic2] + k).is_multiple_of(2)
                {
                    continue;
                }
                let (Some(b1), Some(b2)) = (
                    self.b_vc_bare[k][v1 * n_core + ic1].as_ref(),
                    self.b_vc_bare[k][v2 * n_core + ic2].as_ref(),
                ) else {
                    continue;
                };
                let w6 = wigner6j(ov1.j, ov2.j, jf, self.core_j[ic2], self.core_j[ic1], k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot: f64 = b1.iter().zip(b2.iter()).map(|(&x, &y)| x * y).sum();
                sum += w6 * dot;
            }
            ph * sum
        };
        let csf_e: Vec<f64> =
            csfs.iter().map(|&(a, b)| orbs[a].energy_au + orbs[b].energy_au).collect();
        let rows: Vec<Vec<f64>> = csfs
            .par_iter()
            .map(|&(a, b)| {
                let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                let mut row = Vec::with_capacity(n_cp);
                for &(ic1, ic2) in &core_pairs {
                    let eta_c = if ic1 == ic2 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
                    let v12 = v_val_cc_dir(a, b, ic1, ic2);
                    let ex_s = -phase_f(self.core_j[ic1] + self.core_j[ic2] - jf);
                    let v21 = v_val_cc_dir(a, b, ic2, ic1);
                    row.push(eta_ab * eta_c * (v12 + ex_s * v21));
                }
                row
            })
            .collect();
        let mut v_hh = Vec::with_capacity(csfs.len() * n_cp);
        for row in rows {
            v_hh.extend_from_slice(&row);
        }
        Some(Sigma2HhSectorCache { core_pair_e, csf_e, v_hh })
    }

    /// Exact antisymmetrized Pauli-blocked core-core hole-hole box diagram `Sigma_2^{(hh)}`.
    pub(super) fn s2_hh_anti_j(
        &self,
        orbs: &[CiValenceOrbital],
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        j_tot: usize,
    ) -> f64 {
        if !self.include_hh || self.core_energies.is_empty() {
            return 0.0;
        }
        let (oa, ob, oc, od) = (&orbs[a], &orbs[b], &orbs[c], &orbs[d]);
        let parity = (oa.l + ob.l) % 2;
        if (oc.l + od.l) % 2 != parity {
            return 0.0;
        }
        let jf = j_tot as f64;
        let eta_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let eta_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let n_core = self.core_energies.len();
        let v_val_cc_dir = |v1: usize, v2: usize, ic1: usize, ic2: usize| -> f64 {
            let ov1 = &orbs[v1];
            let ov2 = &orbs[v2];
            let k_lo = ov1.l.abs_diff(self.core_l[ic1]).max(ov2.l.abs_diff(self.core_l[ic2]));
            let k_hi = (ov1.l + self.core_l[ic1]).min(ov2.l + self.core_l[ic2]).min(self.k_max);
            if k_lo > k_hi {
                return 0.0;
            }
            let ph = phase_f(ov2.j + self.core_j[ic1] + jf);
            let mut sum = 0.0;
            for k in k_lo..=k_hi {
                if !(ov1.l + self.core_l[ic1] + k).is_multiple_of(2)
                    || !(ov2.l + self.core_l[ic2] + k).is_multiple_of(2)
                {
                    continue;
                }
                let (Some(b1), Some(b2)) = (
                    self.b_vc_bare[k][v1 * n_core + ic1].as_ref(),
                    self.b_vc_bare[k][v2 * n_core + ic2].as_ref(),
                ) else {
                    continue;
                };
                let w6 = wigner6j(ov1.j, ov2.j, jf, self.core_j[ic2], self.core_j[ic1], k as f64);
                if w6 == 0.0 {
                    continue;
                }
                let dot: f64 = b1.iter().zip(b2.iter()).map(|(&x, &y)| x * y).sum();
                sum += w6 * dot;
            }
            ph * sum
        };
        let v_val_cc_anti = |v1: usize, v2: usize, ic1: usize, ic2: usize| -> f64 {
            let eta_c = if ic1 == ic2 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let v12 = v_val_cc_dir(v1, v2, ic1, ic2);
            let ex_s = -phase_f(self.core_j[ic1] + self.core_j[ic2] - jf);
            let v21 = v_val_cc_dir(v1, v2, ic2, ic1);
            eta_c * (v12 + ex_s * v21)
        };
        let e_avg = 0.5 * (oa.energy_au + ob.energy_au + oc.energy_au + od.energy_au);
        let mut sum = 0.0;
        for ic1 in 0..n_core {
            for ic2 in ic1..n_core {
                if (self.core_l[ic1] + self.core_l[ic2]) % 2 != parity {
                    continue;
                }
                if jf < (self.core_j[ic1] - self.core_j[ic2]).abs() - 1.0e-9
                    || jf > self.core_j[ic1] + self.core_j[ic2] + 1.0e-9
                {
                    continue;
                }
                if ic1 == ic2 && j_tot % 2 == 1 {
                    continue;
                }
                let de = e_avg - self.core_energies[ic1] - self.core_energies[ic2];
                if de <= 1.0e-10 {
                    continue;
                }
                let vl = v_val_cc_anti(a, b, ic1, ic2);
                let vr = v_val_cc_anti(c, d, ic1, ic2);
                sum += vl * vr / de;
            }
        }
        eta_ab * eta_cd * sum
    }
}

/// Precomputed Wigner-6j table `{j_a j_b J; j_d j_c k}` for fixed total `J`, indexed by the
/// half-integer `j` index `(2j - 1) / 2` of each orbital so sector assembly avoids redundant
/// `wigner6j` evaluations.
pub(super) struct Wigner6jSectorTable {
    orb_j_idx: Vec<usize>,
    n_j: usize,
    n_k: usize,
    table: Vec<f64>,
}

impl Wigner6jSectorTable {
    pub(super) fn build(orbs: &[CiValenceOrbital], j_tot: usize, k_max: usize) -> Self {
        let orb_j_idx: Vec<usize> =
            orbs.iter().map(|o| ((2.0 * o.j).round() as usize).saturating_sub(1) / 2).collect();
        let n_j = orb_j_idx.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        let n_k = k_max + 1;
        let jf = j_tot as f64;
        let mut table = vec![0.0; n_j * n_j * n_j * n_j * n_k];
        for ja_i in 0..n_j {
            let ja = (2 * ja_i + 1) as f64 * 0.5;
            for jb_i in 0..n_j {
                let jb = (2 * jb_i + 1) as f64 * 0.5;
                for jc_i in 0..n_j {
                    let jc = (2 * jc_i + 1) as f64 * 0.5;
                    for jd_i in 0..n_j {
                        let jd = (2 * jd_i + 1) as f64 * 0.5;
                        let base = (((ja_i * n_j + jb_i) * n_j + jc_i) * n_j + jd_i) * n_k;
                        for k in 0..n_k {
                            table[base + k] = wigner6j(ja, jb, jf, jd, jc, k as f64);
                        }
                    }
                }
            }
        }
        Self { orb_j_idx, n_j, n_k, table }
    }

    #[inline]
    pub(super) fn get(&self, a: usize, b: usize, c: usize, d: usize, k: usize) -> f64 {
        let ja_i = self.orb_j_idx[a];
        let jb_i = self.orb_j_idx[b];
        let jc_i = self.orb_j_idx[c];
        let jd_i = self.orb_j_idx[d];
        let idx = ((((ja_i * self.n_j + jb_i) * self.n_j + jc_i) * self.n_j + jd_i) * self.n_k) + k;
        self.table[idx]
    }
}

/// Precomputed sector hole-hole amplitudes `v_hh[i * n_cp + p]` for exact `O(n_cp)` evaluation of
/// `Sigma_2^{(hh)}` across all `(i, j)` CSF pairs.
pub(super) struct Sigma2HhSectorCache {
    core_pair_e: Vec<f64>,
    csf_e: Vec<f64>,
    v_hh: Vec<f64>,
}

impl Sigma2HhSectorCache {
    #[inline]
    pub(super) fn element(&self, i: usize, j: usize) -> f64 {
        let n_cp = self.core_pair_e.len();
        let e_avg = 0.5 * (self.csf_e[i] + self.csf_e[j]);
        let row_i = &self.v_hh[i * n_cp..(i + 1) * n_cp];
        let row_j = &self.v_hh[j * n_cp..(j + 1) * n_cp];
        let mut sum = 0.0;
        for p in 0..n_cp {
            let de = e_avg - self.core_pair_e[p];
            if de > 1.0e-10 {
                sum += row_i[p] * row_j[p] / de;
            }
        }
        sum
    }
}
