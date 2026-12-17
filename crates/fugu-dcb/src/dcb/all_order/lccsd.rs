//! Linearized coupled-cluster (LCCSD) core and valence amplitude solvers and ladders.

use super::*;

/// Compute antisymmetrized core doubles `t2_tilde[k, a, b, m, n]` from `t2` (channel-blocked so
/// `wigner6j` is evaluated once per `(kap_m, kap_n, k, kp)` rather than per radial pair).
pub(super) fn build_core_t2_tilde(cs: &CoulombSpace, t2: &DoublesTensor) -> DoublesTensor {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let mut out = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();

    let pairs: Vec<(usize, usize)> =
        (0..nc).flat_map(|ia| (0..nc).map(move |ib| (ia, ib))).collect();
    let blocks: Vec<(usize, usize, Vec<f64>)> = pairs
        .par_iter()
        .map(|&(ia, ib)| {
            let a = cs.core_indices[ia];
            let b = cs.core_indices[ib];
            let ja = cs.orbs[a].j;
            let jb = cs.orbs[b].j;
            let par_ab = (cs.orbs[a].l + cs.orbs[b].l) % 2;
            let mut blk = vec![0.0; (cs.k_max + 1) * nv * nv];
            for &km in &kappas {
                let vm = &cs.virt_pos_by_kap[&km];
                let jm = j_from_kappa(km);
                let lm = l_from_kappa(km);
                for &kn in &kappas {
                    if (lm + l_from_kappa(kn)) % 2 != par_ab {
                        continue;
                    }
                    let vn = &cs.virt_pos_by_kap[&kn];
                    let jn = j_from_kappa(kn);
                    let k_lo = ((jm - ja).abs().max((jn - jb).abs())).round() as usize;
                    let k_hi = ((jm + ja).min(jn + jb)).round() as usize;
                    let kp_lo = ((jm - jb).abs().max((jn - ja).abs())).round() as usize;
                    let kp_hi = ((jm + jb).min(jn + ja)).round() as usize;
                    for k in k_lo..=k_hi.min(cs.k_max) {
                        let tk1 = (2 * k + 1) as f64;
                        let mut weights: Vec<(usize, f64)> = Vec::new();
                        for kp in kp_lo..=kp_hi.min(cs.k_max) {
                            let w6 = wigner6j(jm, ja, k as f64, jn, jb, kp as f64);
                            if w6 != 0.0 {
                                weights.push((kp, tk1 * w6));
                            }
                        }
                        let k_off = k * nv;
                        for &(pm, _) in vm {
                            let row_off = (k_off + pm) * nv;
                            for &(pn, _) in vn {
                                let mut val = t2.get(k, ia, ib, pm, pn);
                                for &(kp, wt) in &weights {
                                    val += wt * t2.get(kp, ib, ia, pm, pn);
                                }
                                blk[row_off + pn] = val;
                            }
                        }
                    }
                }
            }
            (ia, ib, blk)
        })
        .collect();

    for (ia, ib, blk) in blocks {
        for k in 0..=cs.k_max {
            let src_base = k * nv * nv;
            let dst_base = (((k * nc + ia) * nc + ib) * nv) * nv;
            out.data[dst_base..dst_base + nv * nv]
                .copy_from_slice(&blk[src_base..src_base + nv * nv]);
        }
    }
    out
}

/// Compute antisymmetrized valence doubles `s2_tilde[k, 0, a, m, n]` from `s2` (channel-blocked).
pub(super) fn build_val_s2_tilde(
    cs: &CoulombSpace,
    v_idx: usize,
    s2: &DoublesTensor,
) -> DoublesTensor {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let jv = cs.orbs[v_idx].j;
    let lv = cs.orbs[v_idx].l;
    let mut out = DoublesTensor::zeros(cs.k_max, 1, nc, nv);
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();

    let blocks: Vec<(usize, Vec<f64>)> = (0..nc)
        .into_par_iter()
        .map(|ia| {
            let a = cs.core_indices[ia];
            let ja = cs.orbs[a].j;
            let par_va = (lv + cs.orbs[a].l) % 2;
            let mut blk = vec![0.0; (cs.k_max + 1) * nv * nv];
            for &km in &kappas {
                let vm = &cs.virt_pos_by_kap[&km];
                let jm = j_from_kappa(km);
                let lm = l_from_kappa(km);
                for &kn in &kappas {
                    if (lm + l_from_kappa(kn)) % 2 != par_va {
                        continue;
                    }
                    let vn = &cs.virt_pos_by_kap[&kn];
                    let jn = j_from_kappa(kn);
                    let k_lo = ((jm - jv).abs().max((jn - ja).abs())).round() as usize;
                    let k_hi = ((jm + jv).min(jn + ja)).round() as usize;
                    let kp_lo = ((jn - jv).abs().max((jm - ja).abs())).round() as usize;
                    let kp_hi = ((jn + jv).min(jm + ja)).round() as usize;
                    for k in k_lo..=k_hi.min(cs.k_max) {
                        let tk1 = (2 * k + 1) as f64;
                        let mut weights: Vec<(usize, f64)> = Vec::new();
                        for kp in kp_lo..=kp_hi.min(cs.k_max) {
                            let w6 = wigner6j(jm, jv, k as f64, jn, ja, kp as f64);
                            if w6 != 0.0 {
                                weights.push((kp, tk1 * w6));
                            }
                        }
                        let k_off = k * nv;
                        for &(pm, _) in vm {
                            let row_off = (k_off + pm) * nv;
                            for &(pn, _) in vn {
                                let mut val = s2.get(k, 0, ia, pm, pn);
                                for &(kp, wt) in &weights {
                                    // rho_k'(m, n, a, v) == rho_k'(n, m, v, a)
                                    val += wt * s2.get(kp, 0, ia, pn, pm);
                                }
                                blk[row_off + pn] = val;
                            }
                        }
                    }
                }
            }
            (ia, blk)
        })
        .collect();

    for (ia, blk) in blocks {
        for k in 0..=cs.k_max {
            let src_base = k * nv * nv;
            let dst_base = ((k * nc + ia) * nv) * nv;
            out.data[dst_base..dst_base + nv * nv]
                .copy_from_slice(&blk[src_base..src_base + nv * nv]);
        }
    }
    out
}

/// Fast batched particle-particle ladder `PP_k(m, n; h1, h2)` across an entire batch of
/// hole pairs `hole_pairs[h] = (h1_orb, h2_orb)` using exact `J`-scheme + hole-batched
/// BLAS-3 two-GEMM contraction with `kr`-channel summation before Stage 2 (`B_row * T_acc`).
///
/// Exact to machine precision (`< 1e-13`) with zero extra permanent memory:
/// - Groups all hole pairs sharing the same `(J, parity)` sector into a single batched BLAS-3
///   tensor `(ns * nh) x nr`, raising GEMM arithmetic intensity by `nh` (8x-60x).
/// - Sums the Stage-1 intermediates `T_kr` weighted by exact Wigner 6j coefficients across
///   incoming `kr` channels BEFORE multiplying by `B_row[k1](kn, ks)`, cutting Stage-2 GEMM
///   flops by ~4x-5x while keeping zero-copy column-major contiguity along `s`.
pub(super) fn compute_pp_ladder_batched(
    cs: &CoulombSpace,
    hole_pairs: &[(usize, usize)],
    rho_fn: impl Fn(usize, usize, usize, usize) -> f64 + Sync,
) -> Vec<Vec<f64>> {
    let nh_total = hole_pairs.len();
    let nv = cs.virt_indices.len();
    if nh_total == 0 {
        return Vec::new();
    }
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();

    // Group hole pairs by `(j_tot, par_h)` sector
    let mut sector_map: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (h, &(h1, h2)) in hole_pairs.iter().enumerate() {
        let j1 = cs.orbs[h1].j;
        let j2 = cs.orbs[h2].j;
        let par_h = (cs.orbs[h1].l + cs.orbs[h2].l) % 2;
        let j_lo = (j1 - j2).abs().round() as usize;
        let j_hi = (j1 + j2).round() as usize;
        for j_tot in j_lo..=j_hi {
            sector_map.entry((j_tot, par_h)).or_default().push(h);
        }
    }

    struct SectorSpec {
        j_tot: usize,
        holes: Vec<usize>,
        ch_pairs: Vec<(i32, i32)>,
        by_ks: BTreeMap<i32, Vec<(usize, i32)>>,
        by_km: Vec<(i32, Vec<(usize, i32)>)>,
        /// Per `(kr, ks)` channel pair, list of per-hole `ns x nr` matrices (`None` if zero).
        rho_jt_by_h: Vec<Option<Vec<Option<Mat<f64>>>>>,
    }

    // Step 1: For each `(j_tot, par_h)` sector, build per-hole `rho_jt[ih]` (`ns x nr`)
    let sectors: Vec<SectorSpec> = sector_map
        .into_iter()
        .collect::<Vec<_>>()
        .into_par_iter()
        .filter_map(|((j_tot, par_h), holes)| {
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
                return None;
            }
            let mut by_ks: BTreeMap<i32, Vec<(usize, i32)>> = BTreeMap::new();
            let mut by_km_map: BTreeMap<i32, Vec<(usize, i32)>> = BTreeMap::new();
            for (idx, &(ka, kb)) in ch_pairs.iter().enumerate() {
                by_ks.entry(kb).or_default().push((idx, ka));
                by_km_map.entry(ka).or_default().push((idx, kb));
            }
            let by_km: Vec<(i32, Vec<(usize, i32)>)> = by_km_map.into_iter().collect();

            let nh = holes.len();
            let mut rho_jt_by_h: Vec<Option<Vec<Option<Mat<f64>>>>> =
                Vec::with_capacity(ch_pairs.len());
            for &(kr, ks) in &ch_pairs {
                let vr = &cs.virt_pos_by_kap[&kr];
                let vs = &cs.virt_pos_by_kap[&ks];
                let nr = vr.len();
                let ns = vs.len();
                let jr = j_from_kappa(kr);
                let js = j_from_kappa(ks);
                let mut per_h: Vec<Option<Mat<f64>>> = Vec::with_capacity(nh);
                let mut any_h = false;
                for &h in &holes {
                    let (h1, h2) = hole_pairs[h];
                    let j1 = cs.orbs[h1].j;
                    let j2 = cs.orbs[h2].j;
                    let k_lo = ((jr - j1).abs().max((js - j2).abs())).round() as usize;
                    let k_hi = ((jr + j1).min(js + j2)).round() as usize;
                    let mut k_weights: Vec<(usize, f64)> = Vec::new();
                    for k in k_lo..=k_hi.min(cs.k_max) {
                        let w6 = wigner6j(jr, js, jf, j2, j1, k as f64);
                        if w6 != 0.0 {
                            k_weights.push((k, phase_f(js + j1 + jf + k as f64) * w6));
                        }
                    }
                    if k_weights.is_empty() {
                        per_h.push(None);
                        continue;
                    }
                    let mut mat_t = Mat::<f64>::zeros(ns, nr);
                    let mut max_abs = 0.0_f64;
                    for (ir, &(pr, _)) in vr.iter().enumerate() {
                        let col = crate::linalg::mat_col_as_slice_mut(&mut mat_t, ir);
                        for (is_, &(ps, _)) in vs.iter().enumerate() {
                            let mut acc = 0.0;
                            for &(k, wt) in &k_weights {
                                acc += wt * rho_fn(h, k, pr, ps);
                            }
                            col[is_] = acc;
                            max_abs = max_abs.max(acc.abs());
                        }
                    }
                    if max_abs > 1.0e-18 {
                        any_h = true;
                        per_h.push(Some(mat_t));
                    } else {
                        per_h.push(None);
                    }
                }
                if any_h {
                    rho_jt_by_h.push(Some(per_h));
                } else {
                    rho_jt_by_h.push(None);
                }
            }

            Some(SectorSpec { j_tot, holes, ch_pairs, by_ks, by_km, rho_jt_by_h })
        })
        .collect();

    // Step 2: Parallelize zero-repack, zero-allocation Stage 1 + `kr`-summed Stage 2 across `(s_idx, km_idx)`!
    let mut km_jobs: Vec<(usize, usize)> = Vec::new();
    for (s_idx, sec) in sectors.iter().enumerate() {
        for km_idx in 0..sec.by_km.len() {
            km_jobs.push((s_idx, km_idx));
        }
    }

    // Thread-local reusable scratch pool (allocated ONCE per worker thread, zero `mmap` thrashing!)
    std::thread_local! {
        static PP_SCRATCH: std::cell::RefCell<(Vec<Vec<f64>>, Vec<f64>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    // Cache-resident hole-batch chunk size: `8 * 20 * 74 * 20 * 8 ~= 1.8 MB` fits cleanly in L2 cache!
    const H_BLK: usize = 8;

    // Each job returns `(sector_idx, km_idx, Vec<Mat<f64>>)` where each matrix has shape `nn x (nm * nh)`
    let pp_j_results: Vec<(usize, usize, Vec<Mat<f64>>)> = km_jobs
        .into_par_iter()
        .map(|(s_idx, km_idx)| {
            let sec = &sectors[s_idx];
            let jf = sec.j_tot as f64;
            let nh = sec.holes.len();
            let (km, kn_list) = &sec.by_km[km_idx];
            let km = *km;
            let lm = l_from_kappa(km);
            let jm = j_from_kappa(km);
            let nm = cs.virt_pos_by_kap[&km].len();

            let mut pp_j_kn: Vec<Mat<f64>> = kn_list
                .iter()
                .map(|&(_, kn)| Mat::<f64>::zeros(cs.virt_pos_by_kap[&kn].len(), nm * nh))
                .collect();

            PP_SCRATCH.with(|cell| {
                let mut guard = cell.borrow_mut();
                let (t_kr_pool, t_acc) = &mut *guard;

                for (&ks, kr_list) in &sec.by_ks {
                    let ls = l_from_kappa(ks);
                    let js = j_from_kappa(ks);
                    let ns = cs.virt_pos_by_kap[&ks].len();

                    for k1 in 0..=k_coul_max {
                        let rk = cs.ranks_vv[k1];
                        if rk == 0 {
                            continue;
                        }
                        // Active outgoing `kn` channels for `(ks, k1)`
                        let mut active_kns: Vec<(usize, i32, f64)> = Vec::new();
                        for (loc_kn, &(_, kn)) in kn_list.iter().enumerate() {
                            let ln = l_from_kappa(kn);
                            if !(ln + ls + k1).is_multiple_of(2)
                                || k1 < ln.abs_diff(ls)
                                || k1 > ln + ls
                            {
                                continue;
                            }
                            if cs.b_vv_row[k1].contains_key(&(kn, ks)) {
                                active_kns.push((loc_kn, kn, j_from_kappa(kn)));
                            }
                        }
                        if active_kns.is_empty() {
                            continue;
                        }

                        // Active incoming `kr` channels for `(km, ks, k1)` with nonzero `rho_jt`
                        let mut active_krs: Vec<(usize, i32, f64)> = Vec::new();
                        for &(ir_pair, kr) in kr_list {
                            if sec.rho_jt_by_h[ir_pair].is_none() {
                                continue;
                            }
                            let lr = l_from_kappa(kr);
                            if !(lm + lr + k1).is_multiple_of(2)
                                || k1 < lm.abs_diff(lr)
                                || k1 > lm + lr
                            {
                                continue;
                            }
                            if cs.b_vv_col[k1].contains_key(&(km, kr)) {
                                active_krs.push((ir_pair, kr, j_from_kappa(kr)));
                            }
                        }
                        if active_krs.is_empty() {
                            continue;
                        }

                        // Pre-check per `(kn, kr)` 6j coefficients so we only compute needed `T_kr`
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
                        if t_kr_pool.len() < active_krs.len() {
                            t_kr_pool.resize_with(active_krs.len(), Vec::new);
                        }

                        // Process holes in cache-resident mini-batches of `H_BLK`
                        let mut h_start = 0usize;
                        while h_start < nh {
                            let h_end = (h_start + H_BLK).min(nh);
                            let h_cnt = h_end - h_start;
                            let tot_len = h_cnt * blk_len;
                            let col_start = h_start * nm;

                            // Stage 1: Zero-copy concatenated per-hole GEMM into thread-local buffer
                            for (i_kr, &(ir_pair, kr, _)) in active_krs.iter().enumerate() {
                                if !kr_needed[i_kr] {
                                    continue;
                                }
                                let buf = &mut t_kr_pool[i_kr];
                                if buf.len() < tot_len {
                                    buf.resize(tot_len, 0.0);
                                }
                                let per_h = sec.rho_jt_by_h[ir_pair].as_ref().unwrap();
                                let b_col = &cs.b_vv_col[k1][&(km, kr)];
                                for (loc_h, rho_opt) in per_h[h_start..h_end].iter().enumerate() {
                                    let slice = &mut buf[loc_h * blk_len..(loc_h + 1) * blk_len];
                                    if let Some(rho_jt) = rho_opt {
                                        crate::linalg::matmul_into_slice(slice, rho_jt, b_col);
                                    } else {
                                        slice.fill(0.0);
                                    }
                                }
                            }

                            // Stage 2: L2-resident linear axpy across `kr` + batched BLAS-3 GEMM
                            for (i_kn, &(loc_kn, kn, _)) in active_kns.iter().enumerate() {
                                let terms = &kn_terms[i_kn];
                                if terms.is_empty() {
                                    continue;
                                }
                                let b_row = &cs.b_vv_row[k1][&(kn, ks)]; // nn x (ns * rk)
                                if terms.len() == 1 {
                                    let (i_kr, ang) = terms[0];
                                    crate::linalg::matmul_mat_slice_subcols_add(
                                        &mut pp_j_kn[loc_kn],
                                        col_start,
                                        ang,
                                        b_row,
                                        &t_kr_pool[i_kr][..tot_len],
                                        ns * rk,
                                        nm * h_cnt,
                                    );
                                } else {
                                    if t_acc.len() < tot_len {
                                        t_acc.resize(tot_len, 0.0);
                                    }
                                    let dst_slice = &mut t_acc[..tot_len];
                                    dst_slice.fill(0.0);
                                    for &(i_kr, ang) in terms {
                                        let src_slice = &t_kr_pool[i_kr][..tot_len];
                                        for (d, &s) in dst_slice.iter_mut().zip(src_slice.iter()) {
                                            *d += ang * s;
                                        }
                                    }
                                    crate::linalg::matmul_mat_slice_subcols_add(
                                        &mut pp_j_kn[loc_kn],
                                        col_start,
                                        1.0,
                                        b_row,
                                        dst_slice,
                                        ns * rk,
                                        nm * h_cnt,
                                    );
                                }
                            }
                            h_start = h_end;
                        }
                    }
                }
            });
            (s_idx, km_idx, pp_j_kn)
        })
        .collect();

    // Organize `pp_j_by_sector[s_idx][im_pair]` -> `Mat<f64>` (`nn x (nm * nh)`)
    let mut pp_j_by_sector: Vec<Vec<Mat<f64>>> = sectors
        .iter()
        .map(|sec| (0..sec.ch_pairs.len()).map(|_| Mat::zeros(0, 0)).collect())
        .collect();
    for (s_idx, km_idx, mats) in pp_j_results {
        let kn_list = &sectors[s_idx].by_km[km_idx].1;
        for ((im_pair, _), mat) in kn_list.iter().zip(mats) {
            pp_j_by_sector[s_idx][*im_pair] = mat;
        }
    }

    // Build reverse lookup: for each hole `h`, which `(s_idx, ih)` contain it
    let mut hole_memberships: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nh_total];
    for (s_idx, sec) in sectors.iter().enumerate() {
        for (ih, &h) in sec.holes.iter().enumerate() {
            hole_memberships[h].push((s_idx, ih));
        }
    }

    // Step 3: Inverse-transform `PP_J -> PP_k` in parallel across hole pairs `h`
    (0..nh_total)
        .into_par_iter()
        .map(|h| {
            let (h1, h2) = hole_pairs[h];
            let j1 = cs.orbs[h1].j;
            let j2 = cs.orbs[h2].j;
            let mut pp_k = vec![0.0; (cs.k_max + 1) * nv * nv];
            for &(s_idx, ih) in &hole_memberships[h] {
                let sec = &sectors[s_idx];
                let jf = sec.j_tot as f64;
                let two_j_p1 = (2 * sec.j_tot + 1) as f64;
                for (im_pair, &(km, kn)) in sec.ch_pairs.iter().enumerate() {
                    let pp_j = &pp_j_by_sector[s_idx][im_pair];
                    let vm = &cs.virt_pos_by_kap[&km];
                    let vn = &cs.virt_pos_by_kap[&kn];
                    let nm = vm.len();
                    let jm = j_from_kappa(km);
                    let jn = j_from_kappa(kn);
                    let k_lo = ((jm - j1).abs().max((jn - j2).abs())).round() as usize;
                    let k_hi = ((jm + j1).min(jn + j2)).round() as usize;
                    let mut out_w: Vec<(usize, f64)> = Vec::new();
                    for k in k_lo..=k_hi.min(cs.k_max) {
                        let w6 = wigner6j(jm, jn, jf, j2, j1, k as f64);
                        if w6 != 0.0 {
                            out_w.push((
                                k,
                                ((2 * k + 1) as f64)
                                    * two_j_p1
                                    * phase_f(jn + j1 + jf + k as f64)
                                    * w6,
                            ));
                        }
                    }
                    if out_w.is_empty() {
                        continue;
                    }
                    let col_base = ih * nm;
                    for (im, &(pm, _)) in vm.iter().enumerate() {
                        let col = crate::linalg::mat_col_as_slice(pp_j, col_base + im);
                        for &(k, wt) in &out_w {
                            let row_off = (k * nv + pm) * nv;
                            for (in_, &(pn, _)) in vn.iter().enumerate() {
                                pp_k[row_off + pn] += wt * col[in_];
                            }
                        }
                    }
                }
            }
            pp_k
        })
        .collect()
}

/// Build the `rk x nv` matrix `M[alpha, im] = B_k(virt[im], orb_h)[alpha]` for a given `(k, orb_h)`.
pub(super) fn build_b_vo_mat(cs: &CoulombSpace, k: usize, orb_h: usize) -> Mat<f64> {
    let rk = cs.rank(k);
    let nv = cs.virt_indices.len();
    let mut mat = Mat::<f64>::zeros(rk, nv);
    if rk == 0 {
        return mat;
    }
    for (im, &m) in cs.virt_indices.iter().enumerate() {
        if let Some(bf) = cs.b_factor(k, m, orb_h) {
            let dst = crate::linalg::mat_col_as_slice_mut(&mut mat, im);
            dst.copy_from_slice(bf);
        }
    }
    mat
}

/// Build the `rk x nv` factorized ket-singles matrix `W_ket[alpha, im] = sum_r s_vec[ir] * B_k(virt[im], r)[alpha]`
/// for hole `h_kap` where `s_vec` is indexed by `virt_pos` (`s_vec[ir]` nonzero only for `kappa_r == h_kap`).
pub(super) fn build_singles_ket_mat(
    cs: &CoulombSpace,
    k: usize,
    h_kap: i32,
    s_vec: &[f64],
) -> Mat<f64> {
    let rk = cs.rank(k);
    let nv = cs.virt_indices.len();
    let mut mat = Mat::<f64>::zeros(rk, nv);
    if rk == 0 {
        return mat;
    }
    let Some(vr_h) = cs.virt_pos_by_kap.get(&h_kap) else {
        return mat;
    };
    let active_r: Vec<(usize, f64)> =
        vr_h.iter().filter_map(|&(ir, r)| (s_vec[ir] != 0.0).then_some((r, s_vec[ir]))).collect();
    if active_r.is_empty() {
        return mat;
    }
    for (im, &m) in cs.virt_indices.iter().enumerate() {
        if !cs.k_allowed(k, m, active_r[0].0) {
            continue;
        }
        let dst = crate::linalg::mat_col_as_slice_mut(&mut mat, im);
        for &(r, sr) in &active_r {
            let bf = cs.b_factor(k, m, r).unwrap();
            for alpha in 0..rk {
                dst[alpha] += sr * bf[alpha];
            }
        }
    }
    mat
}

/// Build the `rk x nv` factorized bra-singles matrix `W_bra[alpha, im] = sum_c t1[ic * nv + im] * B_k(c, orb_h)[alpha]`.
pub(super) fn build_singles_bra_mat(
    cs: &CoulombSpace,
    k: usize,
    orb_h: usize,
    t1: &[f64],
) -> Mat<f64> {
    let rk = cs.rank(k);
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let mut mat = Mat::<f64>::zeros(rk, nv);
    if rk == 0 {
        return mat;
    }
    for ic in 0..nc {
        let c = cs.core_indices[ic];
        let Some(bf) = cs.b_factor(k, c, orb_h) else {
            continue;
        };
        let Some(vm_list) = cs.virt_pos_by_kap.get(&cs.orbs[c].kappa) else {
            continue;
        };
        for &(im, _) in vm_list {
            let tmc = t1[ic * nv + im];
            if tmc == 0.0 {
                continue;
            }
            let dst = crate::linalg::mat_col_as_slice_mut(&mut mat, im);
            for alpha in 0..rk {
                dst[alpha] += tmc * bf[alpha];
            }
        }
    }
    mat
}

/// Fast hole-hole ladder `HH_k(m, n; h1, h2)` using exact `J`-scheme transform (channel-blocked).
pub(super) fn compute_hh_ladder_for_hole_pair(
    cs: &CoulombSpace,
    h1_orb: usize,
    h2_orb: usize,
    core_t2: &DoublesTensor,
) -> Vec<f64> {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let j1 = cs.orbs[h1_orb].j;
    let j2 = cs.orbs[h2_orb].j;
    let par_h = (cs.orbs[h1_orb].l + cs.orbs[h2_orb].l) % 2;
    let j_lo = (j1 - j2).abs().round() as usize;
    let j_hi = (j1 + j2).round() as usize;
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();

    let mut hh_k = vec![0.0; (cs.k_max + 1) * nv * nv];

    for j_tot in j_lo..=j_hi {
        let jf = j_tot as f64;
        let two_j_p1 = (2 * j_tot + 1) as f64;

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
                let k_lo = lc.abs_diff(cs.orbs[h1_orb].l).max(ld.abs_diff(cs.orbs[h2_orb].l));
                let k_hi = (lc + cs.orbs[h1_orb].l).min(ld + cs.orbs[h2_orb].l).min(cs.k_max);
                let mut vj = 0.0;
                for k in k_lo..=k_hi {
                    if !(lc + cs.orbs[h1_orb].l + k).is_multiple_of(2)
                        || !(ld + cs.orbs[h2_orb].l + k).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = wigner6j(jc, jd, jf, j2, j1, k as f64);
                    if w6 != 0.0 {
                        vj +=
                            phase_f(jd + j1 + jf + k as f64) * w6 * cs.x_k(k, c, d, h1_orb, h2_orb);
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

        // Channel-blocked accumulation: compute 6j weights once per (km, kn)!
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

                // Outgoing inverse transform weights (k, wt)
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

                // Incoming (ic, id, k, combined_weight) list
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

/// Pulay DIIS (Direct Inversion in the Iterative Subspace) accelerator for fixed-point
/// LCCSD amplitude iterations (`x_{k+1} = F(x_k)`). Falls back to linear damping when the
/// subspace is small or ill-conditioned.
pub(super) struct DiisMixer {
    pub(super) max_hist: usize,
    pub(super) xs: Vec<Vec<f64>>,
    pub(super) rs: Vec<Vec<f64>>,
}

impl DiisMixer {
    pub(super) fn new(max_hist: usize) -> Self {
        Self { max_hist: max_hist.max(2), xs: Vec::new(), rs: Vec::new() }
    }

    /// Push `(x_new, residual = x_new - x_old)` and return the extrapolated next iterate.
    pub(super) fn extrapolate(
        &mut self,
        x_old: &[f64],
        x_new: &[f64],
        fallback_mix: f64,
    ) -> Vec<f64> {
        let n = x_old.len();
        let mut r = vec![0.0; n];
        for i in 0..n {
            r[i] = x_new[i] - x_old[i];
        }
        if self.xs.len() == self.max_hist {
            self.xs.remove(0);
            self.rs.remove(0);
        }
        self.xs.push(x_new.to_vec());
        self.rs.push(r);

        let m = self.xs.len();
        if m >= 2 {
            let mut b = Mat::<f64>::zeros(m + 1, m + 1);
            let mut rhs = Col::<f64>::zeros(m + 1);
            for i in 0..m {
                for j in i..m {
                    let dot: f64 = self.rs[i].iter().zip(&self.rs[j]).map(|(&a, &b)| a * b).sum();
                    b[(i, j)] = dot;
                    b[(j, i)] = dot;
                }
                b[(i, m)] = -1.0;
                b[(m, i)] = -1.0;
            }
            rhs[m] = -1.0;
            if let Some(sol) = crate::linalg::lu_solve_vec(&b, &rhs) {
                let l1: f64 = (0..m).map(|i| sol[i].abs()).sum();
                if l1.is_finite() && l1 < 15.0 {
                    let mut out = vec![0.0; n];
                    for i in 0..m {
                        let ci = sol[i];
                        let xi = &self.xs[i];
                        for k in 0..n {
                            out[k] += ci * xi[k];
                        }
                    }
                    return out;
                }
            }
        }
        // Fallback linear mixing
        let mut out = vec![0.0; n];
        for i in 0..n {
            out[i] = (1.0 - fallback_mix) * x_old[i] + fallback_mix * x_new[i];
        }
        out
    }
}

/// Select a general, element-agnostic core energy cutoff retaining the `max_outer_shells`
/// least-bound closed core subshells (e.g. `4s, 4p, 3d` on Rb/Sr+; `5s, 5p, 4d` on Cs/Ba+;
/// `6s, 6p, 5d` on Fr/Ra+). Returns `None` when the atom has `<= max_outer_shells` core subshells.
pub fn outer_core_energy_cutoff(df: &DiracFockAtom, max_outer_shells: usize) -> Option<f64> {
    outer_core_cutoff_from_energies(df.core_orbitals.iter().map(|o| o.energy_au), max_outer_shells)
}

pub(crate) fn outer_core_cutoff_from_energies(
    energies: impl ExactSizeIterator<Item = f64>,
    max_outer_shells: usize,
) -> Option<f64> {
    if energies.len() <= max_outer_shells || max_outer_shells == 0 {
        return None;
    }
    let mut energies: Vec<f64> = energies.collect();
    // Sort descending (least bound first)
    energies.sort_by(|a, b| b.total_cmp(a));
    // Place cutoff strictly between the last retained outer shell and the first frozen deep shell,
    // keeping spin-orbit doublets together when their splitting is tiny.
    let e_keep = energies[max_outer_shells - 1];
    let e_drop = energies[max_outer_shells];
    Some(0.5 * (e_keep + e_drop))
}

/// Solve the closed-core relativistic LCCSD equations `Delta * T = [W (1 + T)]_{core, conn}`
/// in spherical-tensor Pandya dual-scheme.
pub fn solve_lccsd_core(cs: &CoulombSpace, cfg: &LccsdConfig) -> LccsdCore {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let mut t1 = vec![0.0; nc * nv];
    let mut t2 = DoublesTensor::zeros(cs.k_max, nc, nc, nv);

    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    // Precompute `b_vo_core[k][ia]` (`rk x nv`) once and use GEMMs for both `drv` and `t1 -> t2`!
    let b_vo_core: Vec<Vec<Mat<f64>>> = (0..=k_coul_max)
        .into_par_iter()
        .map(|k| (0..nc).map(|ia| build_b_vo_mat(cs, k, cs.core_indices[ia])).collect())
        .collect();
    let unique_pairs: Vec<(usize, usize)> =
        (0..nc).flat_map(|ia| (ia..nc).map(move |ib| (ia, ib))).collect();
    let core_hole_orbs: Vec<(usize, usize)> =
        unique_pairs.iter().map(|&(ia, ib)| (cs.core_indices[ia], cs.core_indices[ib])).collect();

    // Precompute driving term X_k(m, n, a, b) and initialize t2^{(1)} = X_k(mnab) / (ea + eb - em - en)
    let drv_blocks: Vec<(usize, usize, Vec<f64>, Vec<f64>)> = unique_pairs
        .par_iter()
        .map(|&(ia, ib)| {
            let a = cs.core_indices[ia];
            let b = cs.core_indices[ib];
            let ea = cs.orbs[a].energy_au;
            let eb = cs.orbs[b].energy_au;
            let mut drv_blk = vec![0.0; (cs.k_max + 1) * nv * nv];
            let mut t2_blk = vec![0.0; (cs.k_max + 1) * nv * nv];
            for (k, b_k) in b_vo_core.iter().enumerate().take(k_coul_max + 1) {
                if cs.rank(k) == 0 {
                    continue;
                }
                let ph = phase_int(k as i32);
                let xk_mat = crate::linalg::matmul_tr_a(&b_k[ia], &b_k[ib]);
                let k_off = k * nv;
                for im in 0..nv {
                    let em = cs.orbs[cs.virt_indices[im]].energy_au;
                    let row_off = (k_off + im) * nv;
                    for in_ in 0..nv {
                        let x = ph * xk_mat[(im, in_)];
                        if x != 0.0 {
                            let en = cs.orbs[cs.virt_indices[in_]].energy_au;
                            drv_blk[row_off + in_] = x;
                            t2_blk[row_off + in_] = x / (ea + eb - em - en);
                        }
                    }
                }
            }
            (ia, ib, drv_blk, t2_blk)
        })
        .collect();
    let mut drv = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
    for (ia, ib, drv_blk, t2_blk) in drv_blocks {
        for k in 0..=cs.k_max {
            let src = k * nv * nv;
            let dst = ((k * nc + ia) * nc + ib) * nv * nv;
            drv.data[dst..dst + nv * nv].copy_from_slice(&drv_blk[src..src + nv * nv]);
            t2.data[dst..dst + nv * nv].copy_from_slice(&t2_blk[src..src + nv * nv]);
            if ia != ib {
                for im in 0..nv {
                    for in_ in 0..nv {
                        let dv = drv_blk[src + im * nv + in_];
                        let tv = t2_blk[src + im * nv + in_];
                        if dv != 0.0 {
                            drv.set(k, ib, ia, in_, im, dv);
                            t2.set(k, ib, ia, in_, im, tv);
                        }
                    }
                }
            }
        }
    }

    // Precompute compact parity- and triangle-blocked PH ring operator X_tilde_k(m, c; a, r)
    let ph_size = nc * nv;
    let x_tilde_ph: Vec<[PhBlock; 2]> = (0..=cs.k_max)
        .into_par_iter()
        .map(|k| {
            let build_par = |par: usize| -> PhBlock {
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
                let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
                for (r_idx, &(ia, im)) in rows.iter().enumerate() {
                    let a = cs.core_indices[ia];
                    let m = cs.virt_indices[im];
                    for (c_idx, &(ic, ir)) in rows.iter().enumerate() {
                        let c = cs.core_indices[ic];
                        let r = cs.virt_indices[ir];
                        let xt = cs.x_tilde_k(k, m, c, a, r);
                        if xt != 0.0 {
                            let fac =
                                phase_f(cs.orbs[c].j + cs.orbs[r].j + (k as f64) + 1.0) * inv_2k1;
                            mat[(r_idx, c_idx)] = fac * xt;
                        }
                    }
                }
                PhBlock { rows, row_of, mat }
            };
            [build_par(0), build_par(1)]
        })
        .collect();

    // Precompute exact fixed parity+triangle sparsity mask per unique hole pair `(ia <= ib)` for
    // compact Pulay DIIS (~10x smaller memory and ~10x faster dot products with bit-exact norm).
    struct PairActiveMask {
        ia: usize,
        ib: usize,
        wt: f64,
        inv_wt: f64,
        /// `(blk_idx, t2_idx_ab, t2_idx_ba)`
        entries: Vec<(usize, usize, usize)>,
    }
    let pair_masks: Vec<PairActiveMask> = unique_pairs
        .par_iter()
        .map(|&(ia, ib)| {
            let a = cs.core_indices[ia];
            let b = cs.core_indices[ib];
            let la = cs.orbs[a].l;
            let par_ab = (la + cs.orbs[b].l) % 2;
            let wt = if ia == ib { 1.0 } else { std::f64::consts::SQRT_2 };
            let mut entries = Vec::new();
            for im in 0..nv {
                let lm = cs.orbs[cs.virt_indices[im]].l;
                let par_am = (la + lm) % 2;
                let row_am = ia * nv + im;
                for in_ in 0..nv {
                    if (lm + cs.orbs[cs.virt_indices[in_]].l) % 2 != par_ab {
                        continue;
                    }
                    let col_bn = ib * nv + in_;
                    for (k, x_ph) in x_tilde_ph.iter().enumerate().take(cs.k_max + 1) {
                        if x_ph[par_am].row_of[row_am] != usize::MAX
                            && x_ph[par_am].row_of[col_bn] != usize::MAX
                        {
                            let blk_idx = (k * nv + im) * nv + in_;
                            let idx_ab = ((((k * nc + ia) * nc + ib) * nv) + im) * nv + in_;
                            let idx_ba = ((((k * nc + ib) * nc + ia) * nv) + in_) * nv + im;
                            entries.push((blk_idx, idx_ab, idx_ba));
                        }
                    }
                }
            }
            PairActiveMask { ia, ib, wt, inv_wt: 1.0 / wt, entries }
        })
        .collect();
    let total_active_t2: usize = pair_masks.iter().map(|m| m.entries.len()).sum();

    let mut t2_tilde = build_core_t2_tilde(cs, &t2);
    let mut final_res = 1.0_f64;
    let mut iters_done = 0usize;
    let mut diis = DiisMixer::new(6);

    for iter in 0..cfg.max_iters {
        iters_done = iter + 1;

        // 1. Update core singles t1[ia, im] (factorized S_2 + S_3 + sparse S_1)
        let k_coul_max = cs.b_tensors.len().saturating_sub(1);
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

                // S_1: sum_{b, n: kap_n == kap_b} c_bn * t_n^b
                for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                    let mut acc = 0.0;
                    for ib in 0..nc {
                        let b = cs.core_indices[ib];
                        let ob = &cs.orbs[b];
                        let Some(vn_list) = cs.virt_pos_by_kap.get(&ob.kappa) else {
                            continue;
                        };
                        let two_jb_p1 = 2.0 * ob.j + 1.0;
                        let k_lo = oa.l.abs_diff(ob.l);
                        let k_hi = (oa.l + ob.l).min(k_coul_max);
                        for &(in_, n) in vn_list {
                            let tnb = t1[ib * nv + in_];
                            if tnb == 0.0 {
                                continue;
                            }
                            let mut c_bn = (two_jb_p1 / two_ja_p1).sqrt() * cs.x_k(0, m, b, a, n);
                            for k in k_lo..=k_hi {
                                if !(oa.l + ob.l + k).is_multiple_of(2) {
                                    continue;
                                }
                                let x_ex = cs.x_k(k, m, b, n, a);
                                if x_ex != 0.0 {
                                    c_bn -=
                                        phase_f(oa.j + ob.j + (k as f64) + 1.0) * x_ex / two_ja_p1;
                                }
                            }
                            acc += c_bn * tnb;
                        }
                    }
                    rhs_m[loc_m] += acc;
                }

                // S_2 (factorized): +(1/[ja]) sum_{k, b, r} (-1)^{ja+jb+jr+k}/[k] * B_k(m, r) . [sum_s (-1)^{js} t2_tilde(k,a,b,r,s) B_k(b,s)]
                for k in 0..=k_coul_max {
                    let rk = cs.rank(k);
                    let inv_dk = 1.0 / (two_ja_p1 * ((2 * k + 1) as f64));
                    let mut w_vec = vec![0.0; rk];
                    for ib in 0..nc {
                        let b = cs.core_indices[ib];
                        let jb = cs.orbs[b].j;
                        // Pre-collect s with nonzero B_k(b, s); shift half-integer j_s by -0.5 so phase_f takes an exact integer!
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
                            let jr = cs.orbs[r].j;
                            // Check if any m in vm_list couples to r at rank k
                            if cs.b_factor(k, vm_list[0].1, r).is_none() {
                                continue;
                            }
                            w_vec.fill(0.0);
                            let mut any_nz = false;
                            for &(is_, ph_s, bs) in &s_active {
                                let tt = t2_tilde.get(k, ia, ib, ir, is_);
                                if tt != 0.0 {
                                    any_nz = true;
                                    let c = ph_s * tt;
                                    for alpha in 0..rk {
                                        w_vec[alpha] += c * bs[alpha];
                                    }
                                }
                            }
                            if !any_nz {
                                continue;
                            }
                            let pref = phase_f(oa.j + jb + jr + 0.5 + k as f64) * inv_dk;
                            for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                                let bmr = cs.b_factor(k, m, r).unwrap();
                                let mut dot = 0.0;
                                for alpha in 0..rk {
                                    dot += bmr[alpha] * w_vec[alpha];
                                }
                                rhs_m[loc_m] += pref * dot;
                            }
                        }
                    }
                }

                // S_3: -(1/[ja]) sum_{b, c, r, k} (-1)^{ja+jb+jc+jr}/[k] * X_k(bc; ar) * t2_tilde_k(mr; bc)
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
                                let xk = cs.x_k(k, b, c, a, r);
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

        // 2. Precompute PH ring 1 via compact parity+triangle-blocked GEMMs!
        let ph1_by_k: Vec<[Mat<f64>; 2]> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let mul_par = |par: usize| -> Mat<f64> {
                    let blk = &x_tilde_ph[k][par];
                    let na = blk.rows.len();
                    if na == 0 {
                        return Mat::<f64>::zeros(0, 0);
                    }
                    let mut t_mat = Mat::<f64>::zeros(na, na);
                    for (r_idx, &(ic, ir)) in blk.rows.iter().enumerate() {
                        for (c_idx, &(ib, in_)) in blk.rows.iter().enumerate() {
                            let v = t2_tilde.get(k, ic, ib, ir, in_);
                            if v != 0.0 {
                                t_mat[(r_idx, c_idx)] = v;
                            }
                        }
                    }
                    crate::linalg::matmul(&blk.mat, &t_mat)
                };
                [mul_par(0), mul_par(1)]
            })
            .collect();

        // 3. Update core doubles t2[k, ia, ib, im, in_] via hole-batched PP ladder + factorized singles->doubles
        let pp_all = compute_pp_ladder_batched(cs, &core_hole_orbs, |h, k, ir, is_| {
            let (ia, ib) = unique_pairs[h];
            t2.get(k, ia, ib, ir, is_)
        });

        let has_t1 = t1.iter().any(|&v| v != 0.0);
        let u_vo_core: Vec<Vec<Mat<f64>>> = if has_t1 {
            (0..=k_coul_max)
                .into_par_iter()
                .map(|k| {
                    (0..nc)
                        .map(|ia| {
                            let a = cs.core_indices[ia];
                            let w_ket = build_singles_ket_mat(
                                cs,
                                k,
                                cs.orbs[a].kappa,
                                &t1[ia * nv..(ia + 1) * nv],
                            );
                            let w_bra = build_singles_bra_mat(cs, k, a, &t1);
                            &w_ket - &w_bra
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };

        let pair_updates: Vec<(usize, usize, Vec<f64>)> = unique_pairs
            .par_iter()
            .enumerate()
            .map(|(h, &(ia, ib))| {
                let a = cs.core_indices[ia];
                let b = cs.core_indices[ib];
                let ea = cs.orbs[a].energy_au;
                let eb = cs.orbs[b].energy_au;
                let la = cs.orbs[a].l;
                let lb = cs.orbs[b].l;
                let par_ab = (la + lb) % 2;

                let pp_k = &pp_all[h];
                let hh_k = compute_hh_ladder_for_hole_pair(cs, a, b, &t2);

                // Factorized singles->doubles: (-1)^k * (U(k, ia)^T * M(k, ib) + M(k, ia)^T * U(k, ib))
                let s1_to_d2: Vec<Mat<f64>> = if has_t1 {
                    (0..=k_coul_max)
                        .map(|k| {
                            let mut acc = Mat::<f64>::zeros(nv, nv);
                            if cs.rank(k) > 0 {
                                let ph = phase_int(k as i32);
                                crate::linalg::matmul_tr_a_add(
                                    &mut acc,
                                    ph,
                                    &u_vo_core[k][ia],
                                    &b_vo_core[k][ib],
                                );
                                crate::linalg::matmul_tr_a_add(
                                    &mut acc,
                                    ph,
                                    &b_vo_core[k][ia],
                                    &u_vo_core[k][ib],
                                );
                            }
                            acc
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                let mut blk = vec![0.0; (cs.k_max + 1) * nv * nv];
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let em = cs.orbs[m].energy_au;
                    let lm = cs.orbs[m].l;
                    let par_am = (la + lm) % 2;
                    for in_ in 0..nv {
                        let n = cs.virt_indices[in_];
                        if (lm + cs.orbs[n].l) % 2 != par_ab {
                            continue;
                        }
                        let en = cs.orbs[n].energy_au;
                        let denom = ea + eb - em - en;
                        let row_am = ia * nv + im;
                        let col_bn = ib * nv + in_;
                        for k in 0..=cs.k_max {
                            let r_c = x_tilde_ph[k][par_am].row_of[row_am];
                            let c_c = x_tilde_ph[k][par_am].row_of[col_bn];
                            if r_c == usize::MAX || c_c == usize::MAX {
                                continue;
                            }
                            let idx = (k * nv + im) * nv + in_;
                            let mut rhs = drv.get(k, ia, ib, im, in_)
                                + pp_k[idx]
                                + hh_k[idx]
                                + ph1_by_k[k][par_am][(r_c, c_c)]
                                + ph1_by_k[k][par_am][(c_c, r_c)];
                            if has_t1 && k <= k_coul_max {
                                rhs += s1_to_d2[k][(im, in_)];
                            }
                            blk[idx] = rhs / denom;
                        }
                    }
                }
                (ia, ib, blk)
            })
            .collect();

        // Compact symmetry- and selection-rule-compressed Pulay DIIS over unique pairs (ia <= ib):
        // ~10x smaller memory footprint and ~10x faster dot products with bit-for-bit identical
        // DIIS normal equations (weighting ia < ib entries by sqrt(2) to match full symmetric L2 norm).
        let nt1 = t1.len();
        let mut x_old = Vec::with_capacity(nt1 + total_active_t2);
        let mut x_new = Vec::with_capacity(nt1 + total_active_t2);
        let mut max_diff = 0.0_f64;
        for i in 0..nt1 {
            max_diff = max_diff.max((t1_new[i] - t1[i]).abs());
        }
        x_old.extend_from_slice(&t1);
        x_new.extend_from_slice(&t1_new);
        for (h, (_, _, blk)) in pair_updates.iter().enumerate() {
            let pm = &pair_masks[h];
            let wt = pm.wt;
            for &(blk_idx, idx_ab, _) in &pm.entries {
                let old_val = t2.data[idx_ab];
                let new_val = blk[blk_idx];
                max_diff = max_diff.max((new_val - old_val).abs());
                x_old.push(wt * old_val);
                x_new.push(wt * new_val);
            }
        }
        let x_next = diis.extrapolate(&x_old, &x_new, cfg.mixing);
        t1.copy_from_slice(&x_next[..nt1]);
        let mut off = nt1;
        for pm in &pair_masks {
            let inv_wt = pm.inv_wt;
            if pm.ia == pm.ib {
                for &(_, idx_ab, _) in &pm.entries {
                    t2.data[idx_ab] = x_next[off] * inv_wt;
                    off += 1;
                }
            } else {
                for &(_, idx_ab, idx_ba) in &pm.entries {
                    let v = x_next[off] * inv_wt;
                    t2.data[idx_ab] = v;
                    t2.data[idx_ba] = v;
                    off += 1;
                }
            }
        }

        t2_tilde = build_core_t2_tilde(cs, &t2);
        final_res = max_diff;
        if max_diff < cfg.tol {
            break;
        }
    }

    LccsdCore { t1, t2, t2_tilde, x_tilde_ph, iterations: iters_done, final_residual: final_res }
}

/// Solve the valence relativistic LCCSD equations `(Delta + delta E_v) S_v = [W (1 + T + S_v)]_{val, conn}`
/// for valence orbital `v_idx` given converged core amplitudes `core`.
pub fn solve_lccsd_valence(
    cs: &CoulombSpace,
    core: &LccsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
) -> LccsdValence {
    solve_valence_impl(cs, core, v_idx, cfg, false)
}

/// Solve the self-consistent relativistic `SDpT` valence equations (Safronova, Johnson &
/// Derevianko, PRA 60, 4476, 1999), feeding the exact all-order perturbative valence-triple
/// operator `<m | W_N | S_3(v)>` into BOTH `delta E_v` and the valence singles `S_1` (`m != v`)
/// on every iteration so strongly correlated `d` orbitals relax consistently without over-collapse.
///
/// The converged total `SDpT` correlation energy is `res.delta_e_au + res.delta_e_pt_au`.
pub fn solve_sdpt_valence(
    cs: &CoulombSpace,
    core: &LccsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
) -> LccsdValence {
    solve_valence_impl(cs, core, v_idx, cfg, true)
}

pub(super) fn solve_valence_impl(
    cs: &CoulombSpace,
    core: &LccsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
    include_pt_in_s1: bool,
) -> LccsdValence {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let v_pos = cs
        .virt_indices
        .iter()
        .position(|&id| id == v_idx)
        .expect("valence orbital must belong to active virtual space");
    let ov = &cs.orbs[v_idx];
    let ev = ov.energy_au;
    let two_jv_p1 = 2.0 * ov.j + 1.0;

    let mut s1 = vec![0.0; nv];
    let mut s2 = DoublesTensor::zeros(cs.k_max, 1, nc, nv);

    // Precompute driving term X_k(m, n, v, a) and initialize s2^{(1)}
    let mut drv = DoublesTensor::zeros(cs.k_max, 1, nc, nv);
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
                        drv.set(k, 0, ia, im, in_, x);
                        s2.set(k, 0, ia, im, in_, x / denom);
                    }
                }
            }
        }
    }

    // Precompute static valence terms that depend ONLY on frozen core T:
    // 1. Valence HH ladder HH_k(m, n; v, a)
    let hh_by_a: Vec<Vec<f64>> = (0..nc)
        .into_par_iter()
        .map(|ia| {
            let a = cs.core_indices[ia];
            compute_hh_ladder_for_hole_pair(cs, v_idx, a, &core.t2)
        })
        .collect();

    // 2. Ring 1: compact parity+triangle-blocked PH1_k(m, n; v, a)
    //    For each (k, par): v_rows_of[k][par] lists virtual im with |j_m - j_v| <= k <= j_m + j_v and (l_m + l_v) % 2 == par!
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

    let ph1_static: Vec<[Mat<f64>; 2]> = (0..=cs.k_max)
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
                let mut t_mat = Mat::<f64>::zeros(nc_act, nc_act);
                for (r_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                    for (c_idx, &(ia, in_)) in blk.rows.iter().enumerate() {
                        let val = core.t2_tilde.get(k, ib, ia, ir, in_);
                        if val != 0.0 {
                            t_mat[(r_idx, c_idx)] = val;
                        }
                    }
                }
                crate::linalg::matmul(&x_v, &t_mat)
            };
            [build_par(0), build_par(1)]
        })
        .collect();

    // 4. Static core-T contributions to valence singles/energy RHS(m) (for all m with kappa_m == kappa_v):
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let mut s1_static = vec![0.0; nv];
    if let Some(vm_list) = cs.virt_pos_by_kap.get(&ov.kappa) {
        // T_1 term
        for &(pm, m) in vm_list {
            let mut rhs = 0.0;
            for ib in 0..nc {
                let b = cs.core_indices[ib];
                let ob = &cs.orbs[b];
                let Some(vn_list) = cs.virt_pos_by_kap.get(&ob.kappa) else {
                    continue;
                };
                let two_jb_p1 = 2.0 * ob.j + 1.0;
                let k_lo = ov.l.abs_diff(ob.l);
                let k_hi = (ov.l + ob.l).min(k_coul_max);
                for &(in_, n) in vn_list {
                    let tnb = core.t1[ib * nv + in_];
                    if tnb == 0.0 {
                        continue;
                    }
                    let mut c_bn = (two_jb_p1 / two_jv_p1).sqrt() * cs.x_k(0, m, b, v_idx, n);
                    for k in k_lo..=k_hi {
                        if !(ov.l + ob.l + k).is_multiple_of(2) {
                            continue;
                        }
                        let x_ex = cs.x_k(k, m, b, n, v_idx);
                        if x_ex != 0.0 {
                            c_bn -= phase_f(ov.j + ob.j + (k as f64) + 1.0) * x_ex / two_jv_p1;
                        }
                    }
                    rhs += c_bn * tnb;
                }
            }
            s1_static[pm] = rhs;
        }
        // -T_2 (1p2h) term (compute X_k(bc; vr) once outside m loop!)
        for ib in 0..nc {
            let b = cs.core_indices[ib];
            let jb = cs.orbs[b].j;
            for ic in 0..nc {
                let c = cs.core_indices[ic];
                let jc = cs.orbs[c].j;
                for ir in 0..nv {
                    let r = cs.virt_indices[ir];
                    let jr = cs.orbs[r].j;
                    let ph = phase_f(ov.j + jb + jc + jr);
                    for k in 0..=k_coul_max {
                        let xk = cs.x_k(k, b, c, v_idx, r);
                        if xk == 0.0 {
                            continue;
                        }
                        let fac = ph * xk / (two_jv_p1 * ((2 * k + 1) as f64));
                        for &(pm, _) in vm_list {
                            s1_static[pm] -= fac * core.t2_tilde.get(k, ib, ic, pm, ir);
                        }
                    }
                }
            }
        }
    }

    // 5. Static core-T_1 contributions to valence doubles (exact factorized GEMMs):
    let b_vo_val: Vec<Mat<f64>> = (0..=k_coul_max).map(|k| build_b_vo_mat(cs, k, v_idx)).collect();
    let b_vo_core_v: Vec<Vec<Mat<f64>>> = (0..=k_coul_max)
        .into_par_iter()
        .map(|k| (0..nc).map(|ia| build_b_vo_mat(cs, k, cs.core_indices[ia])).collect())
        .collect();
    let w_bra_v: Vec<Mat<f64>> =
        (0..=k_coul_max).map(|k| build_singles_bra_mat(cs, k, v_idx, &core.t1)).collect();
    let val_hole_orbs: Vec<(usize, usize)> =
        (0..nc).map(|ia| (v_idx, cs.core_indices[ia])).collect();

    let t1_to_s2_static: Vec<Vec<f64>> = (0..nc)
        .into_par_iter()
        .map(|ia| {
            let a = cs.core_indices[ia];
            let mut blk = vec![0.0; (cs.k_max + 1) * nv * nv];
            for k in 0..=k_coul_max {
                if cs.rank(k) == 0 {
                    continue;
                }
                let ph = phase_int(k as i32);
                let w_ket_a = build_singles_ket_mat(
                    cs,
                    k,
                    cs.orbs[a].kappa,
                    &core.t1[ia * nv..(ia + 1) * nv],
                );
                let w_bra_a = build_singles_bra_mat(cs, k, a, &core.t1);
                let u_a = &w_ket_a - &w_bra_a;
                let mut mat = Mat::<f64>::zeros(nv, nv);
                crate::linalg::matmul_tr_a_add(&mut mat, ph, &b_vo_val[k], &u_a);
                crate::linalg::matmul_tr_a_add(&mut mat, -ph, &w_bra_v[k], &b_vo_core_v[k][ia]);
                let k_off = k * nv;
                for im in 0..nv {
                    let row_off = (k_off + im) * nv;
                    for in_ in 0..nv {
                        blk[row_off + in_] = mat[(im, in_)];
                    }
                }
            }
            blk
        })
        .collect();

    // Precompute `S_3 -> S_1` triple-to-singles operator blocks (only when `include_pt_in_s1` is true).
    // Note: `t_mat_ph1` is already tiny (`nc_act x nc_act`), and `x_m_ph1` packs `X_tilde_k(r, b; m, t)`
    // for every `m` in `vm_list` (`kappa_m == kappa_v`), making each iteration's `rhs_pt` evaluation
    // take `< 5 ms` via a single small GEMM per `(k, par)`.
    let vm_list_opt = cs.virt_pos_by_kap.get(&ov.kappa);
    let n_vm = vm_list_opt.map_or(0, Vec::len);
    type Ph1PtPack = (Mat<f64>, Vec<Mat<f64>>); // (t_mat^T, x_m_list[loc_m])
    let ph1_pt_data: Vec<[Option<Ph1PtPack>; 2]> = if include_pt_in_s1 && n_vm > 0 {
        let vm_list = vm_list_opt.unwrap();
        (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
                let build_par = |par: usize| -> Option<Ph1PtPack> {
                    let blk = &x_tilde_ph[k][par];
                    let (v_rows, _) = &v_rows_by_k[k][par];
                    let nv_act = v_rows.len();
                    let nc_act = blk.rows.len();
                    if nv_act == 0 || nc_act == 0 {
                        return None;
                    }
                    let mut t_mat = Mat::<f64>::zeros(nc_act, nc_act);
                    for (r_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                        for (c_idx, &(ia, in_)) in blk.rows.iter().enumerate() {
                            let val = core.t2_tilde.get(k, ib, ia, ir, in_);
                            if val != 0.0 {
                                t_mat[(r_idx, c_idx)] = val;
                            }
                        }
                    }
                    let mut x_m_list = Vec::with_capacity(n_vm);
                    for &(_, m_orb) in vm_list {
                        let mut xm = Mat::<f64>::zeros(nv_act, nc_act);
                        for (r_idx, &im_r) in v_rows.iter().enumerate() {
                            let r_orb = cs.virt_indices[im_r];
                            for (c_idx, &(ib, it)) in blk.rows.iter().enumerate() {
                                let b = cs.core_indices[ib];
                                let t_orb = cs.virt_indices[it];
                                let xt = cs.x_tilde_k(k, r_orb, b, m_orb, t_orb);
                                if xt != 0.0 {
                                    let fac =
                                        phase_f(cs.orbs[b].j + cs.orbs[t_orb].j + (k as f64) + 1.0)
                                            * inv_2k1;
                                    xm[(r_idx, c_idx)] = fac * xt;
                                }
                            }
                        }
                        x_m_list.push(xm);
                    }
                    Some((t_mat.transpose().to_owned(), x_m_list))
                };
                [build_par(0), build_par(1)]
            })
            .collect()
    } else {
        Vec::new()
    };

    // Precompute `HH` triples helper for all `m` in `vm_list`: for each `ia`, `hh_by_m_a[loc_m][ia]`
    // is `compute_hh_ladder_for_hole_pair(cs, m_orb, a, &core.t2)` (parallelized across `(loc_m, ia)`).
    let hh_all_m: Vec<Vec<Vec<f64>>> = if include_pt_in_s1 && n_vm > 0 {
        let vm_list = vm_list_opt.unwrap();
        vm_list
            .par_iter()
            .map(|&(_, m_orb)| {
                (0..nc)
                    .map(|ia| {
                        let a = cs.core_indices[ia];
                        compute_hh_ladder_for_hole_pair(cs, m_orb, a, &core.t2)
                    })
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };

    let eval_rhs_pt_all_m = |s2t: &DoublesTensor| -> Vec<f64> {
        let Some(vm_list) = vm_list_opt else {
            return Vec::new();
        };
        let mut rhs_pt = vec![0.0; vm_list.len()];
        // 1. T_1 spectator partner
        for ia in 0..nc {
            let a = cs.core_indices[ia];
            let ea = cs.orbs[a].energy_au;
            let fac = ((2.0 * cs.orbs[a].j + 1.0) / two_jv_p1).sqrt();
            for ir in 0..nv {
                let tra = core.t1[ia * nv + ir];
                if tra == 0.0 {
                    continue;
                }
                let er = cs.orbs[cs.virt_indices[ir]].energy_au;
                let w = fac * (ea - er) * tra;
                for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                    rhs_pt[loc_m] += w * s2t.get(0, 0, ia, pm, ir);
                }
            }
        }
        // 2. PH1 partner via compact GEMM `s_mat * t_mat^T`
        let ph1_add: Vec<Vec<f64>> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let mut acc = vec![0.0; vm_list.len()];
                let inv_den = 1.0 / (two_jv_p1 * ((2 * k + 1) as f64));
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
        // 3. HH partner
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
    let mut delta_e = 0.0_f64;
    let mut delta_e_sd_out = 0.0_f64;
    let mut final_res = 1.0_f64;
    let mut iters_done = 0usize;
    let mut diis = DiisMixer::new(6);

    for iter in 0..cfg.max_iters {
        iters_done = iter + 1;

        // 1. Evaluate valence energy delta_e (im == v_pos) and valence singles s1_new (im != v_pos)
        //    using factorized B_k(m, r) . [sum_s (-1)^{js} s2_tilde(k, 0, b, r, s) B_k(b, s)]!
        let mut rhs_s1 = s1_static.clone();
        if let Some(vm_list) = cs.virt_pos_by_kap.get(&ov.kappa) {
            let add_by_k: Vec<Vec<f64>> = (0..=k_coul_max)
                .into_par_iter()
                .map(|k| {
                    let rk = cs.rank(k);
                    let inv_dk = 1.0 / (two_jv_p1 * ((2 * k + 1) as f64));
                    let mut loc_rhs = vec![0.0; vm_list.len()];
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
                            if cs.b_factor(k, vm_list[0].1, r).is_none() {
                                continue;
                            }
                            let jr = cs.orbs[r].j;
                            w_vec.fill(0.0);
                            let mut any_nz = false;
                            for &(is_, ph_s, bs) in &s_active {
                                let st = s2_tilde.get(k, 0, ib, ir, is_);
                                if st != 0.0 {
                                    any_nz = true;
                                    let c = ph_s * st;
                                    for alpha in 0..rk {
                                        w_vec[alpha] += c * bs[alpha];
                                    }
                                }
                            }
                            if !any_nz {
                                continue;
                            }
                            let pref = phase_f(ov.j + jb + jr + 0.5 + k as f64) * inv_dk;
                            for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                                let bmr = cs.b_factor(k, m, r).unwrap();
                                let mut dot = 0.0;
                                for alpha in 0..rk {
                                    dot += bmr[alpha] * w_vec[alpha];
                                }
                                loc_rhs[loc_m] += pref * dot;
                            }
                        }
                    }
                    loc_rhs
                })
                .collect();
            for v_k in add_by_k {
                for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                    rhs_s1[pm] += v_k[loc_m];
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
        let delta_e_new = rhs_s1_eff[v_pos];
        // Update delta_e smoothly to keep denominators well-behaved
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

        // 2. Ring 2 (PH2) via compact parity+triangle-blocked GEMMs:
        //    PH2_{mn}^{va}(k) = sum_{b,r} X_tilde_ph[k]((a,n),(b,r)) * s2_tilde[k](m,r; v,b),
        //    where `x_tilde_ph[k]` already absorbs the angular recoupling phase and 1/[k], and the
        //    overall `+1` sign relative to `s2_tilde[k](m,r; v,b)` is verified to < 1e-11 by the
        //    literal bitmask Fock-space `<m,n;a|W_N|Psi_s>` projection oracle in tests.
        let ph2_by_k: Vec<[Mat<f64>; 2]> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let mul_par = |par: usize| -> Mat<f64> {
                    let blk = &x_tilde_ph[k][par];
                    let (v_rows, _) = &v_rows_by_k[k][par];
                    let nc_act = blk.rows.len();
                    let nv_act = v_rows.len();
                    if nc_act == 0 || nv_act == 0 {
                        return Mat::<f64>::zeros(nc_act, nv_act);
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
                    crate::linalg::matmul(&blk.mat, &s_mat)
                };
                [mul_par(0), mul_par(1)]
            })
            .collect();

        // 3. Update valence doubles s2[k, 0, ia, im, in_] via batched PP ladder + factorized S_{1v}->S_{2v}
        let pp_val_all = compute_pp_ladder_batched(cs, &val_hole_orbs, |ia, k, ir, is_| {
            s2.get(k, 0, ia, ir, is_)
        });
        let has_s1 = s1.iter().any(|&v| v != 0.0);
        let w_ket_v: Vec<Mat<f64>> = if has_s1 {
            (0..=k_coul_max)
                .into_par_iter()
                .map(|k| build_singles_ket_mat(cs, k, ov.kappa, &s1))
                .collect()
        } else {
            Vec::new()
        };

        let val_updates: Vec<(usize, Vec<f64>)> = (0..nc)
            .into_par_iter()
            .map(|ia| {
                let a = cs.core_indices[ia];
                let ea = cs.orbs[a].energy_au;
                let la = cs.orbs[a].l;
                let par_va = (ov.l + la) % 2;
                let pp_k = &pp_val_all[ia];
                let hh_k = &hh_by_a[ia];
                let t1_stat = &t1_to_s2_static[ia];

                let s1_to_s2: Vec<Mat<f64>> = if has_s1 {
                    (0..=k_coul_max)
                        .map(|k| {
                            let mut acc = Mat::<f64>::zeros(nv, nv);
                            if cs.rank(k) > 0 {
                                crate::linalg::matmul_tr_a_add(
                                    &mut acc,
                                    phase_int(k as i32),
                                    &w_ket_v[k],
                                    &b_vo_core_v[k][ia],
                                );
                            }
                            acc
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                let mut blk = vec![0.0; (cs.k_max + 1) * nv * nv];
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let em = cs.orbs[m].energy_au;
                    let lm = cs.orbs[m].l;
                    let par_vm = (ov.l + lm) % 2;
                    for in_ in 0..nv {
                        let n = cs.virt_indices[in_];
                        if (lm + cs.orbs[n].l) % 2 != par_va {
                            continue;
                        }
                        let en = cs.orbs[n].energy_au;
                        let denom = ev + ea - em - en + delta_e;
                        let col_an = ia * nv + in_;
                        for k in 0..=cs.k_max {
                            let r_v = v_rows_by_k[k][par_vm].1[im];
                            let c_a = x_tilde_ph[k][par_vm].row_of[col_an];
                            if r_v == usize::MAX || c_a == usize::MAX {
                                continue;
                            }
                            let idx = (k * nv + im) * nv + in_;
                            let mut rhs = drv.get(k, 0, ia, im, in_)
                                + pp_k[idx]
                                + hh_k[idx]
                                + ph1_static[k][par_vm][(r_v, c_a)]
                                + ph2_by_k[k][par_vm][(c_a, r_v)]
                                + t1_stat[idx];
                            if has_s1 && k <= k_coul_max {
                                rhs += s1_to_s2[k][(im, in_)];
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

    // Compute exact linked valence normalization N_v = <Phi_v|(T^dagger + S_v^dagger)(T + S_v)|Phi_v>_{val,conn}:
    // N_v = sum_{m != v} |s_m^v|^2 + (1/[jv]) sum_{m,n,a,k} (1/[k]) rho_k(mnva) * rho_tilde_k(mnva)
    //     - sum_a |t_v^a|^2        - (1/[jv]) sum_{m,a,b,k} (1/[k]) rho_k(vmab) * rho_tilde_k(vmab)
    //     + 2 sum_{a, m: kap_m == kap_a} t_m^a * sqrt([ja] / [jv]) * s2_tilde_0(v, m; v, a)
    // The final term is the exact connected <Phi_v|T_1^dagger S_{2v} + S_{2v}^dagger T_1|Phi_v>
    // overlap when one particle created by S_{2v} is the spectator valence state v.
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

    // Exact all-order perturbative valence triples (`SDpT`) energy shift:
    //   Delta E_v^(pT) = <S_{2v} | W_N | T_2> = sum_{k, a, m, n} s2_tilde(k; a, m, n) * (HH_k + PH1_k) / ([jv][k])
    // This is the exact Hermitian conjugate of the `T_2 -> S_{2v} -> v` (`HH + PH1`) path,
    // restoring the missing 3p-2h valence-triple (`S_3`) diagrams (complete 3rd-order MBPT!).
    let mut delta_e_pt = 0.0_f64;
    for (ia, hh_k) in hh_by_a.iter().enumerate().take(nc) {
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
                    let coup = hh_k[idx] + ph1_static[k][par_vm][(r_v, c_a)];
                    delta_e_pt += st * coup / (two_jv_p1 * ((2 * k + 1) as f64));
                }
            }
        }
    }

    // Add exact spectator `|v m; a> <-> T_2` (`T_1` Hermitian partner) triple contribution:
    //   sum_{a, m: kap_m == kap_a} sqrt([ja]/[jv]) * (eps_a - eps_m) * t_m^a * s2_tilde_0(v, m; v, a)
    // At 3rd order, `(eps_a - eps_m)` cancels the denominator of `s2_tilde_0`, matching `s1_static_t1[v_pos]`!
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

impl T1CoulombFactors {
    /// Packed virtual factors for the first and second GEMMs of a pair ladder.
    /// The column pack is (ket, alpha + rank * bra), and the row pack is
    /// (bra, ket + n_ket * alpha). Both use the full T1-dressed factor rank.
    pub(crate) fn b_vv_col(&self, k: usize, bra: i32, ket: i32) -> Option<&Mat<f64>> {
        self.b_vv_col.get(k)?.get(&(bra, ket))
    }

    pub(crate) fn b_vv_row(&self, k: usize, bra: i32, ket: i32) -> Option<&Mat<f64>> {
        self.b_vv_row.get(k)?.get(&(bra, ket))
    }

    /// Build $T_1$-transformed low-rank Coulomb factors $\tilde{B}^{(k)}(\tilde{p}_{\text{bra}}, \tilde{q}_{\text{ket}})$
    /// and pre-packed `b_vv_col`/`b_vv_row` blocks for $e^{-T_1} H_N e^{T_1}$.
    pub(super) fn build(cs: &CoulombSpace, t1: &[f64]) -> Self {
        let n_orb = cs.orbs.len();
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();
        let k_coul_max = cs.b_tensors.len().saturating_sub(1);

        // Precompute sparse per-virtual core list `(ic, c_orb, t_m^c)` and per-core virt list `(im, m_orb, t_m^a)`
        let mut t1_by_virt: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_orb];
        let mut t1_by_core: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_orb];
        for ia in 0..nc {
            let a = cs.core_indices[ia];
            for im in 0..nv {
                let val = t1[ia * nv + im];
                if val.abs() > 1.0e-18 {
                    let m = cs.virt_indices[im];
                    t1_by_virt[m].push((a, val));
                    t1_by_core[a].push((m, val));
                }
            }
        }

        let b_t1: Vec<Vec<Option<Vec<f64>>>> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = cs.rank(k);
                let raw = &cs.b_tensors[k];
                // Step 1: bra-virtual transform `B1(m, q) = B(m, q) - sum_c t_m^c B(c, q)`
                let mut step1 = raw.clone();
                for &m in &cs.virt_indices {
                    let pairs = &t1_by_virt[m];
                    if pairs.is_empty() {
                        continue;
                    }
                    for q in 0..n_orb {
                        let Some(dst) = step1[m * n_orb + q].as_mut() else {
                            continue;
                        };
                        for &(c, tmc) in pairs {
                            if let Some(src) = raw[c * n_orb + q].as_deref() {
                                for alpha in 0..rk {
                                    dst[alpha] -= tmc * src[alpha];
                                }
                            }
                        }
                    }
                }
                // Step 2: ket-core transform `B2(p, a) = B1(p, a) + sum_r t_r^a B1(p, r)`
                let mut step2 = step1.clone();
                for p in 0..n_orb {
                    for &a in &cs.core_indices {
                        let pairs = &t1_by_core[a];
                        if pairs.is_empty() {
                            continue;
                        }
                        let Some(dst) = step2[p * n_orb + a].as_mut() else {
                            continue;
                        };
                        for &(r, tra) in pairs {
                            if let Some(src) = step1[p * n_orb + r].as_deref() {
                                for alpha in 0..rk {
                                    dst[alpha] += tra * src[alpha];
                                }
                            }
                        }
                    }
                }
                step2
            })
            .collect();

        // Pack `b_vv_col` and `b_vv_row` from `b_t1` for zero-copy T1-dressed PP-ladder GEMMs
        type KappaBlockMap = BTreeMap<(i32, i32), Mat<f64>>;
        let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();
        let (b_vv_col, b_vv_row): (Vec<KappaBlockMap>, Vec<KappaBlockMap>) = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = cs.rank(k);
                let mut col_map = BTreeMap::new();
                let mut row_map = BTreeMap::new();
                for &km in &kappas {
                    let vm = &cs.virt_pos_by_kap[&km];
                    let nm = vm.len();
                    for &kr in &kappas {
                        if !cs.b_vv_col[k].contains_key(&(km, kr)) {
                            continue;
                        }
                        let vr = &cs.virt_pos_by_kap[&kr];
                        let nr = vr.len();
                        let mut mc = Mat::<f64>::zeros(nr, rk * nm);
                        let mut mr = Mat::<f64>::zeros(nm, nr * rk);
                        for (im, &(_, om)) in vm.iter().enumerate() {
                            for (ir, &(_, or_)) in vr.iter().enumerate() {
                                let bf = b_t1[k][om * n_orb + or_].as_ref().unwrap();
                                for (alpha, &val) in bf.iter().enumerate() {
                                    mc[(ir, im * rk + alpha)] = val;
                                    mr[(im, ir + nr * alpha)] = val;
                                }
                            }
                        }
                        col_map.insert((km, kr), mc);
                        row_map.insert((km, kr), mr);
                    }
                }
                (col_map, row_map)
            })
            .unzip();

        // Optional T1-dressed signed rank-one channel (e.g. lambda * p_i . p_j SMS)
        let signed_k1 = cs.signed_k1.as_ref().map(|src| {
            let mut u1 = vec![0.0; n_orb * n_orb];
            for p in 0..n_orb {
                for q in 0..n_orb {
                    u1[p * n_orb + q] = src.reduced_me(p, q);
                }
            }
            for &m in &cs.virt_indices {
                let pairs = &t1_by_virt[m];
                if pairs.is_empty() {
                    continue;
                }
                for q in 0..n_orb {
                    let mut val = u1[m * n_orb + q];
                    for &(c, tmc) in pairs {
                        val -= tmc * src.reduced_me(c, q);
                    }
                    u1[m * n_orb + q] = val;
                }
            }
            let mut u2 = u1.clone();
            for p in 0..n_orb {
                for &a in &cs.core_indices {
                    let pairs = &t1_by_core[a];
                    if pairs.is_empty() {
                        continue;
                    }
                    let mut val = u2[p * n_orb + a];
                    for &(r, tra) in pairs {
                        val += tra * u1[p * n_orb + r];
                    }
                    u2[p * n_orb + a] = val;
                }
            }
            crate::dcb::sms::SignedRankOneChannel::new(src.coupling, n_orb, u2)
        });

        Self { n_orb, b_t1, b_vv_col, b_vv_row, signed_k1 }
    }

    #[inline]
    pub(crate) fn b_factor(&self, k: usize, bra: usize, ket: usize) -> Option<&[f64]> {
        self.b_t1.get(k)?[bra * self.n_orb + ket].as_deref()
    }

    #[inline]
    pub(crate) fn x_k(&self, k: usize, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let mut val =
            if let (Some(bpr), Some(bqs)) = (self.b_factor(k, p, r), self.b_factor(k, q, s)) {
                let mut dot = 0.0;
                for (x, y) in bpr.iter().zip(bqs.iter()) {
                    dot += x * y;
                }
                phase_int(k as i32) * dot
            } else {
                0.0
            };
        if k == 1 {
            if let Some(term) = &self.signed_k1 {
                val += term.x_k(1, p, q, r, s);
            }
        }
        val
    }

    pub(crate) fn x_tilde_k(
        &self,
        cs: &CoulombSpace,
        k: usize,
        p: usize,
        q: usize,
        r: usize,
        s: usize,
    ) -> f64 {
        let mut val = self.x_k(k, p, q, r, s);
        let op = &cs.orbs[p];
        let oq = &cs.orbs[q];
        let or_ = &cs.orbs[r];
        let os = &cs.orbs[s];
        let k_lim = self.b_t1.len().saturating_sub(1).max(usize::from(self.signed_k1.is_some()));
        let k_lo = op.l.abs_diff(os.l).max(oq.l.abs_diff(or_.l));
        let k_hi = (op.l + os.l).min(oq.l + or_.l).min(k_lim);
        let two_k_p1 = (2 * k + 1) as f64;
        for kp in k_lo..=k_hi {
            if !(op.l + os.l + kp).is_multiple_of(2) || !(oq.l + or_.l + kp).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(op.j, or_.j, k as f64, oq.j, os.j, kp as f64);
            if w6 == 0.0 {
                continue;
            }
            val += two_k_p1 * w6 * self.x_k(kp, p, q, s, r);
        }
        val
    }
}
