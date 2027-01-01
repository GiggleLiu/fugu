//! Nonlinear closed-shell core CCSD solver (`T_1`, `T_2`, and similarity-transformed `Hbar`).

use super::*;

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
        let k_coul_max = cs.max_coulomb_multipole();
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
        let bare_cv_dots: Vec<(Vec<usize>, Mat<f64>)> = (0..cs.b_tensors.len())
            .into_par_iter()
            .map(|ch| {
                let rk = cs.rank_ch(ch);
                if rk == 0 {
                    return (Vec::new(), Mat::<f64>::zeros(0, 0));
                }
                let mut row_of = vec![usize::MAX; nc * nv];
                let mut pairs: Vec<(usize, usize)> = Vec::new();
                for ic in 0..nc {
                    let c = cs.core_indices[ic];
                    for ir in 0..nv {
                        let r = cs.virt_indices[ir];
                        if cs.b_factor_ch(ch, c, r).is_some() {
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
                    let bf = cs.b_factor_ch(ch, c, r).unwrap();
                    for (alpha, &v) in bf.iter().enumerate() {
                        b_cv[(row, alpha)] = v;
                    }
                }
                let dots = signed_matmul_tr_b(cs.rank_pos(ch), &b_cv, &b_cv);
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
                        let ranks = cs.two_leg_multipoles(c, d, r, s, k_coul_max);
                        let mut acc = 0.0;
                        if !ranks.is_empty() {
                            let cr_flat = ic * nv + ir;
                            let ds_flat = id * nv + is_;
                            for k1 in ranks {
                                let ch_idx = cs.pair_channel(k1, c, r);
                                let w6 = w6_j[w6_base + k1];
                                if w6 == 0.0 {
                                    continue;
                                }
                                let (ref row_of, ref dots) = bare_cv_dots[ch_idx];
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
                                    acc += -w6 * s1.x_k(1, c, d, r, s);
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
        let k_coul_max = cs.max_coulomb_multipole();

        // Precompute `b_t1[k1][m, r] . b_t1[k1][n, s]` via one symmetric GEMM per `k1`.
        let vv_dots: Vec<(Vec<usize>, Mat<f64>)> = (0..cs.b_tensors.len())
            .into_par_iter()
            .map(|ch| {
                let rk = cs.rank_ch(ch);
                if rk == 0 {
                    return (Vec::new(), Mat::<f64>::zeros(0, 0));
                }
                let mut row_of = vec![usize::MAX; nv * nv];
                let mut pairs: Vec<(usize, usize)> = Vec::new();
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    for ir in 0..nv {
                        let r = cs.virt_indices[ir];
                        if t1_coul.b_factor_ch(ch, m, r).is_some() {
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
                    let bf = t1_coul.b_factor_ch(ch, m, r).unwrap();
                    for (alpha, &v) in bf.iter().enumerate() {
                        b_vv[(row, alpha)] = v;
                    }
                }
                let dots = signed_matmul_tr_b(cs.rank_pos(ch), &b_vv, &b_vv);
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
                        let ranks = cs.two_leg_multipoles(m, n, r, s, k_coul_max);
                        let mut acc = 0.0;
                        if !ranks.is_empty() {
                            let mr_flat = im * nv + ir;
                            let ns_flat = in_ * nv + is_;
                            for k1 in ranks {
                                let ch_idx = cs.pair_channel(k1, m, r);
                                let w6 = ch.w6(jm_i, jn_i, jr_i, js_i, k1);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let (ref row_of, ref dots) = vv_dots[ch_idx];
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
                                    acc += -w6 * s1.x_k(1, m, n, r, s);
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
                    let od = &cs.orbs[d];
                    let jc_i = self.orb_j_idx[c];
                    let jd_i = self.orb_j_idx[d];
                    for (col_ab, &(_, _, ia, ib)) in ch.ab_cols.iter().enumerate() {
                        let a = cs.core_indices[ia];
                        let b = cs.core_indices[ib];
                        let oa = &cs.orbs[a];
                        let ja_i = self.orb_j_idx[a];
                        let jb_i = self.orb_j_idx[b];
                        let mut vj = 0.0;
                        for k in cs.two_leg_multipoles(c, d, a, b, cs.k_max) {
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

/// Reusable precomputed PH and `J`-channel ladder workspace for closed-shell CCSD/CCSDT residuals.
pub(in crate::dcb) struct CcsdCoreWorkspace {
    x_tilde_ph: Vec<[PhBlock; 2]>,
    c_ph_ccvv: Vec<[Mat<f64>; 2]>,
    unique_pairs: Vec<(usize, usize)>,
    core_j_channels: Option<CoreJChannels>,
    use_gemm: bool,
}

impl CcsdCoreWorkspace {
    pub(in crate::dcb) fn new(cs: &CoulombSpace) -> Self {
        let use_gemm = should_use_gemm_batching(cs);
        Self::with_gemm(cs, use_gemm)
    }

    fn with_gemm(cs: &CoulombSpace, use_gemm: bool) -> Self {
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();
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
                            if (k as f64) < (jm - ja).abs() - 1.0e-9
                                || (k as f64) > jm + ja + 1.0e-9
                            {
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
                        let ph_r =
                            phase_f(cs.orbs[a].j + cs.orbs[m].j + (k as f64) + 1.0) * inv_2k1;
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
        let unique_pairs: Vec<(usize, usize)> =
            (0..nc).flat_map(|ia| (ia..nc).map(move |ib| (ia, ib))).collect();
        let core_j_channels = use_gemm.then(|| CoreJChannels::build(cs, &unique_pairs));
        Self { x_tilde_ph, c_ph_ccvv, unique_pairs, core_j_channels, use_gemm }
    }

    /// Evaluate raw pre-denominator closed-shell CCSD right-hand sides `(rhs_1, rhs_2)` before
    /// adding the orbital energy diagonal `(eps_m - eps_a) t1` and `(eps_m + eps_n - eps_a - eps_b) t2`.
    fn ccsd_core_rhs(
        &self,
        cs: &CoulombSpace,
        t1: &[f64],
        t2: &DoublesTensor,
        t2_tilde: &DoublesTensor,
    ) -> (Vec<f64>, DoublesTensor) {
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();
        let k_coul_max = cs.max_coulomb_multipole();
        let t1_coul = T1CoulombFactors::build(cs, t1);
        let (f_ar, f_mr_bar, f_ca_bar) = build_one_body_hbar(cs, &t1_coul, t1, t2_tilde);

        // 1. Singles residual `R_1[ia, im]`.
        let r1_by_a: Vec<(usize, Vec<(usize, f64)>)> = (0..nc)
            .into_par_iter()
            .map(|ia| {
                let a = cs.core_indices[ia];
                let oa = &cs.orbs[a];
                let two_ja_p1 = 2.0 * oa.j + 1.0;
                let Some(vm_list) = cs.virt_pos_by_kap.get(&oa.kappa) else {
                    return (ia, Vec::new());
                };
                let mut rhs_m = vec![0.0; vm_list.len()];

                // 1a. All T1, T1^2, T1^3 terms + `sum_{c,r} t2_tilde(0; ac, mr) F_cr`
                for (loc_m, &(pm, m)) in vm_list.iter().enumerate() {
                    let mut acc = eval_f_t1_pair(cs, &t1_coul, t1, m, a);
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

                // 1b. T1-dressed S_2 (`+1/2 sum_{b, r, s} <m_tilde b || r s> t2_tilde_{rs}^{ab}`)
                for ch in cs.channels() {
                    let k = ch / 2;
                    let rk = cs.rank_ch(ch);
                    let inv_dk = 1.0 / (two_ja_p1 * ((2 * k + 1) as f64));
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
                            let jr = cs.orbs[r].j;
                            if t1_coul.b_factor_ch(ch, vm_list[0].1, r).is_none() {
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
                                let bmr = t1_coul.b_factor_ch(ch, m, r).unwrap();
                                let dot = signed_dot(cs.rank_pos(ch), bmr, &w_vec);
                                rhs_m[loc_m] += pref * dot;
                            }
                        }
                    }
                }
                if let Some(s1) = &t1_coul.signed_k1 {
                    let inv_d1 = 1.0 / (two_ja_p1 * 3.0);
                    let n_orb = cs.n_orb();
                    for (coup, u_s) in s1.terms() {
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
                                    let ubs = u_s[b * n_orb + s];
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
                                let pref = phase_f(oa.j + jb + jr + 1.5) * inv_d1 * (-coup) * w_s;
                                for (loc_m, &(_, m)) in vm_list.iter().enumerate() {
                                    let umr = u_s[m * n_orb + r];
                                    if umr != 0.0 {
                                        rhs_m[loc_m] += pref * umr;
                                    }
                                }
                            }
                        }
                    }
                }

                // 1c. T1-dressed S_3 (`-1/2 sum_{b, c, r} <b c || a_tilde r> t2_tilde_{mr}^{bc}`)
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
                    .map(|(loc_m, &(pm, _))| (pm, rhs_m[loc_m]))
                    .collect();
                (ia, updates)
            })
            .collect();
        let mut r1 = vec![0.0; nc * nv];
        for (ia, updates) in r1_by_a {
            for (pm, val) in updates {
                r1[ia * nv + pm] = val;
            }
        }

        // 2. Nonlinear PH ring via dressed `W_ph_core = M_PH(t1) + 0.5 * T_mat * C_PH`
        let (w_ph_core, t_mats) = build_dressed_ph_blocks(
            cs,
            &t1_coul,
            &self.x_tilde_ph,
            &self.c_ph_ccvv,
            t2_tilde,
            0.5,
            self.use_gemm,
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

        // 3. Doubles residual `R_2[k, ia, ib, im, in_]` in parallel over `ia <= ib`
        let ladders_j = self
            .core_j_channels
            .as_ref()
            .map(|channels| channels.compute_ladders_j(cs, &t1_coul, t2));
        let pair_updates: Vec<(usize, usize, Vec<f64>)> = self
            .unique_pairs
            .par_iter()
            .enumerate()
            .map(|(ab_idx, &(ia, ib))| {
                let a = cs.core_indices[ia];
                let b = cs.core_indices[ib];
                let oa = &cs.orbs[a];
                let ob = &cs.orbs[b];
                let par_ab = (oa.l + ob.l) % 2;

                let (pp_k, hh_k) = if let (Some(channels), Some(ladders)) =
                    (self.core_j_channels.as_ref(), ladders_j.as_ref())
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
                    let (pp_k, z_cd_by_j) =
                        compute_pp_ladder_and_z_cd(cs, &t1_coul, a, b, |k, ir, is_| {
                            t2.get(k, ia, ib, ir, is_)
                        });
                    let hh_k = compute_hh_ladder_general(
                        cs,
                        oa.j,
                        oa.l,
                        ob.j,
                        ob.l,
                        t2,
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
                        let row_am = ia * nv + im;
                        let col_bn = ib * nv + in_;
                        for k in 0..=cs.k_max {
                            let r_c = self.x_tilde_ph[k][par_am].row_of[row_am];
                            let c_c = self.x_tilde_ph[k][par_am].row_of[col_bn];
                            if r_c == usize::MAX || c_c == usize::MAX {
                                continue;
                            }
                            let idx = (k * nv + im) * nv + in_;
                            let mut rhs = t1_coul.x_k(k, m, n, a, b)
                                + pp_k[idx]
                                + hh_k.as_ref().map_or(0.0, |h| h[idx])
                                + ph1_by_k[k][par_am][(r_c, c_c)]
                                + ph1_by_k[k][par_am][(c_c, r_c)];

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
                            blk[idx] = rhs;
                        }
                    }
                }
                (ia, ib, blk)
            })
            .collect();

        let mut r2 = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
        for (ia, ib, blk) in pair_updates {
            for k in 0..=cs.k_max {
                for im in 0..nv {
                    for in_ in 0..nv {
                        let val = blk[(k * nv + im) * nv + in_];
                        r2.set(k, ia, ib, im, in_, val);
                        if ia != ib {
                            r2.set(k, ib, ia, in_, im, val);
                        }
                    }
                }
            }
        }
        (r1, r2)
    }

    /// Evaluate exact pre-denominator closed-shell CCSD residuals `(R_1, R_2)` where
    /// `R_1[ia, im] = <Phi_a^m | e^{-T} H_N e^T | 0>` and
    /// `R_2[k, ia, ib, im, in_] = <Phi_{ab}^{mn} | e^{-T} H_N e^T | 0>_k`.
    pub(in crate::dcb) fn ccsd_core_residual(
        &self,
        cs: &CoulombSpace,
        t1: &[f64],
        t2: &DoublesTensor,
        t2_tilde: &DoublesTensor,
    ) -> (Vec<f64>, DoublesTensor) {
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();
        let (mut r1, rhs2) = self.ccsd_core_rhs(cs, t1, t2, t2_tilde);
        for ia in 0..nc {
            let oa = &cs.orbs[cs.core_indices[ia]];
            for im in 0..nv {
                let om = &cs.orbs[cs.virt_indices[im]];
                if om.kappa == oa.kappa {
                    let idx = ia * nv + im;
                    r1[idx] += (om.energy_au - oa.energy_au) * t1[idx];
                }
            }
        }
        let mut r2 = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
        for ia in 0..nc {
            let ea = cs.orbs[cs.core_indices[ia]].energy_au;
            for ib in ia..nc {
                let eb = cs.orbs[cs.core_indices[ib]].energy_au;
                for im in 0..nv {
                    let em = cs.orbs[cs.virt_indices[im]].energy_au;
                    for in_ in 0..nv {
                        let en = cs.orbs[cs.virt_indices[in_]].energy_au;
                        let delta_e = em + en - ea - eb;
                        for k in 0..=cs.k_max {
                            let val =
                                rhs2.get(k, ia, ib, im, in_) + delta_e * t2.get(k, ia, ib, im, in_);
                            r2.set(k, ia, ib, im, in_, val);
                            if ia != ib {
                                r2.set(k, ib, ia, in_, im, val);
                            }
                        }
                    }
                }
            }
        }
        (r1, r2)
    }

    /// Build a complete `CcsdCore` (with all `H_bar` intermediates and `e_corr_core_au`) from
    /// arbitrary `(t1, t2)` amplitudes, reusing this workspace's `x_tilde_ph` and `c_ph_ccvv`.
    pub(in crate::dcb) fn build_ccsd_core_from_amplitudes(
        &self,
        cs: &CoulombSpace,
        t1: Vec<f64>,
        t2: DoublesTensor,
        iterations: usize,
        final_residual: f64,
        tol: f64,
    ) -> CcsdCore {
        let t2_tilde = build_core_t2_tilde(cs, &t2);
        let t1_coul = T1CoulombFactors::build(cs, &t1);
        let (f_ar, f_mr_bar, f_ca_bar) = build_one_body_hbar(cs, &t1_coul, &t1, &t2_tilde);
        let (w_ph_bar, _) = build_dressed_ph_blocks(
            cs,
            &t1_coul,
            &self.x_tilde_ph,
            &self.c_ph_ccvv,
            &t2_tilde,
            1.0,
            self.use_gemm,
        );
        let e_corr = compute_ccsd_core_energy(cs, &t1, &t2_tilde, &f_ar);
        CcsdCore {
            core: LccsdCore {
                t1,
                t2,
                t2_tilde,
                x_tilde_ph: self.x_tilde_ph.clone(),
                iterations,
                final_residual,
            },
            hbar: CcsdHBar {
                reference_key: cs.reference_key(),
                convergence_tolerance: tol,
                f_ar,
                f_mr_bar,
                f_ca_bar,
                w_ph_bar,
                t1_coul,
            },
            e_corr_core_au: e_corr,
        }
    }
}

/// Exact closed-core CCSD correlation energy from `(t1, t2_tilde, f_ar)`.
fn compute_ccsd_core_energy(
    cs: &CoulombSpace,
    t1: &[f64],
    t2_tilde: &DoublesTensor,
    f_ar: &[f64],
) -> f64 {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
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
    e_corr
}

/// Solve the full nonlinear closed-core relativistic CCSD equations
/// `<Phi | e^{-T} H_N e^T | 0> = 0` (`T = T_1 + T_2`) in spherical-tensor Pandya dual-scheme
/// using the $T_1$-transformed low-rank Coulomb representation $\tilde{H} = e^{-T_1} H_N e^{T_1}$,
/// returning both the converged amplitudes and the $\bar{H} = e^{-T} H_N e^T$ intermediates for EA-CCSD / `CCSDvT`.
pub fn solve_ccsd_core(cs: &CoulombSpace, cfg: &LccsdConfig) -> CcsdCore {
    solve_ccsd_core_with_amplitudes(cs, cfg, None)
}

#[doc(hidden)]
pub fn solve_ccsd_core_with_guess(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    guess: Option<&CcsdCore>,
) -> CcsdCore {
    let amp = guess.map(|g| (g.core.t1.as_slice(), &g.core.t2));
    solve_ccsd_core_with_amplitudes(cs, cfg, amp)
}

#[doc(hidden)]
pub fn solve_ccsd_core_with_amplitudes(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    guess: Option<(&[f64], &DoublesTensor)>,
) -> CcsdCore {
    let use_gemm = should_use_gemm_batching(cs);
    solve_ccsd_core_impl(cs, cfg, guess, use_gemm)
}

pub(super) fn solve_ccsd_core_impl(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    guess: Option<(&[f64], &DoublesTensor)>,
    use_gemm: bool,
) -> CcsdCore {
    solve_ccsd_core_impl_checked(cs, cfg, guess, use_gemm, &mut || Ok(()))
        .expect("unbounded CCSD iteration cannot be cancelled")
}

pub(in crate::dcb) fn solve_ccsd_core_checked(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    check: &mut dyn FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<CcsdCore> {
    check()?;
    solve_ccsd_core_impl_checked(cs, cfg, None, should_use_gemm_batching(cs), check)
}

fn solve_ccsd_core_impl_checked(
    cs: &CoulombSpace,
    cfg: &LccsdConfig,
    guess: Option<(&[f64], &DoublesTensor)>,
    use_gemm: bool,
    check: &mut dyn FnMut() -> anyhow::Result<()>,
) -> anyhow::Result<CcsdCore> {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let (mut t1, mut t2) = match guess {
        Some((t1_g, t2_g))
            if t1_g.len() == nc * nv
                && t2_g.k_max == cs.k_max
                && t2_g.n_h1 == nc
                && t2_g.n_h2 == nc
                && t2_g.n_v == nv
                && t2_g.data.len() == (cs.k_max + 1) * nc * nc * nv * nv =>
        {
            (t1_g.to_vec(), t2_g.clone())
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

    let ws = CcsdCoreWorkspace::with_gemm(cs, use_gemm);
    let mut t2_tilde = build_core_t2_tilde(cs, &t2);
    let mut final_res = 1.0_f64;
    let mut iters_done = 0usize;
    let mut diis = DiisMixer::new(6);

    for iter in 0..cfg.max_iters {
        check()?;
        iters_done = iter + 1;

        let (rhs1, rhs2) = ws.ccsd_core_rhs(cs, &t1, &t2, &t2_tilde);

        let mut t1_new = vec![0.0; nc * nv];
        for ia in 0..nc {
            let oa = &cs.orbs[cs.core_indices[ia]];
            let ea = oa.energy_au;
            for im in 0..nv {
                let om = &cs.orbs[cs.virt_indices[im]];
                if om.kappa == oa.kappa {
                    let idx = ia * nv + im;
                    t1_new[idx] = rhs1[idx] / (ea - om.energy_au);
                }
            }
        }
        let mut t2_new = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
        for ia in 0..nc {
            let ea = cs.orbs[cs.core_indices[ia]].energy_au;
            for ib in ia..nc {
                let eb = cs.orbs[cs.core_indices[ib]].energy_au;
                for im in 0..nv {
                    let em = cs.orbs[cs.virt_indices[im]].energy_au;
                    for in_ in 0..nv {
                        let en = cs.orbs[cs.virt_indices[in_]].energy_au;
                        let denom = ea + eb - em - en;
                        for k in 0..=cs.k_max {
                            let val = rhs2.get(k, ia, ib, im, in_) / denom;
                            if val != 0.0 {
                                t2_new.set(k, ia, ib, im, in_, val);
                                if ia != ib {
                                    t2_new.set(k, ib, ia, in_, im, val);
                                }
                            }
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

    check()?;
    Ok(ws.build_ccsd_core_from_amplitudes(cs, t1, t2, iters_done, final_res, cfg.tol))
}

impl CcsdCore {
    /// Return a copy of this converged CCSD reference with scalar `0+` ground-state triples
    /// relaxation amplitudes `dt` (`A dt = -Hbar_{SD,3} T_3^(2)`) folded into `(T_1, T_2)` and all
    /// similarity-transformed `Hbar` intermediates rebuilt consistently (`f_ar, f_mr_bar, f_ca_bar,
    /// w_ph_bar, t1_coul, e_corr_core_au`).
    pub(crate) fn with_triples_dressing(
        &self,
        cs: &CoulombSpace,
        scalar_basis: &crate::dcb::cc::basis::Basis,
        dt: &[f64],
    ) -> Self {
        if dt.is_empty() {
            return self.clone();
        }
        use crate::dcb::cc::tensor::{hat, pair_norm};
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();
        let mut t1 = self.core.t1.clone();
        let mut t2 = self.core.t2.clone();
        let mut t2_tilde = self.core.t2_tilde.clone();
        let mut pos = vec![0usize; cs.orbs.len()];
        for ids in [&cs.core_indices, &cs.virt_indices] {
            for (idx, &orb) in ids.iter().enumerate() {
                pos[orb] = idx;
            }
        }
        let ns = scalar_basis.singles.len();
        debug_assert_eq!(dt.len(), ns + scalar_basis.doubles.len());
        for (idx, s) in scalar_basis.singles.iter().enumerate() {
            let v = dt[idx];
            if v != 0.0 {
                t1[pos[s.i] * nv + pos[s.a]] += v / hat(cs.orbs[s.i].j);
            }
        }
        let racah = crate::dcb::ip_ccsd::Recoupling::new(cs);
        for (idx, d) in scalar_basis.doubles.iter().enumerate() {
            let v = dt[ns + idx];
            if v == 0.0 || d.jp != d.jh {
                continue;
            }
            let j = d.jp;
            let jf = j as f64;
            let u_j = v / (hat(jf) * pair_norm(d.a, d.b) * pair_norm(d.i, d.j));
            let p_legs: [(usize, usize, f64); 2] =
                [(d.a, d.b, 1.0), (d.b, d.a, -phase_f(cs.orbs[d.a].j + cs.orbs[d.b].j - jf))];
            let h_legs: [(usize, usize, f64); 2] =
                [(d.i, d.j, 1.0), (d.j, d.i, -phase_f(cs.orbs[d.i].j + cs.orbs[d.j].j - jf))];
            let n_p = if d.a == d.b { 1 } else { 2 };
            let n_h = if d.i == d.j { 1 } else { 2 };
            let two_j_p1 = (2 * j + 1) as f64;
            for &(p, q, sp) in &p_legs[..n_p] {
                for &(h1, h2, sh) in &h_legs[..n_h] {
                    let val_j = sp * sh * u_j;
                    let ws = racah.coefficients(cs, [p, q, h1, h2], j);
                    let (ih1, ih2, ip, iq) = (pos[h1], pos[h2], pos[p], pos[q]);
                    for (k, &w) in ws.iter().enumerate().take(cs.k_max + 1) {
                        if w != 0.0 {
                            let dtt = ((2 * k + 1) as f64) * two_j_p1 * w * val_j;
                            t2_tilde.add(k, ih1, ih2, ip, iq, dtt);
                            t2.add(k, ih1, ih2, ip, iq, 0.5 * dtt);
                        }
                    }
                }
            }
        }
        let use_gemm = should_use_gemm_batching(cs);
        let t1_coul = T1CoulombFactors::build(cs, &t1);
        let (f_ar, f_mr_bar, f_ca_bar) = build_one_body_hbar(cs, &t1_coul, &t1, &t2_tilde);
        let c_ph_ccvv: Vec<[Mat<f64>; 2]> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
                let build_par = |par: usize| -> Mat<f64> {
                    let blk = &self.core.x_tilde_ph[k][par];
                    let na = blk.rows.len();
                    let mut c_mat = Mat::<f64>::zeros(na, na);
                    for (r_idx, &(ia, im)) in blk.rows.iter().enumerate() {
                        let a = cs.core_indices[ia];
                        let m = cs.virt_indices[im];
                        let ph_r =
                            phase_f(cs.orbs[a].j + cs.orbs[m].j + (k as f64) + 1.0) * inv_2k1;
                        for (c_idx, &(ic, ir)) in blk.rows.iter().enumerate() {
                            let c = cs.core_indices[ic];
                            let r = cs.virt_indices[ir];
                            let ph_c =
                                phase_f(cs.orbs[c].j + cs.orbs[r].j + (k as f64) + 1.0) * inv_2k1;
                            let x_ccvv = cs.x_tilde_k(k, c, a, r, m);
                            if x_ccvv != 0.0 {
                                c_mat[(r_idx, c_idx)] = ph_r * ph_c * x_ccvv;
                            }
                        }
                    }
                    c_mat
                };
                [build_par(0), build_par(1)]
            })
            .collect();
        let (w_ph_bar, _) = build_dressed_ph_blocks(
            cs,
            &t1_coul,
            &self.core.x_tilde_ph,
            &c_ph_ccvv,
            &t2_tilde,
            1.0,
            use_gemm,
        );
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
        Self {
            core: LccsdCore {
                t1,
                t2,
                t2_tilde,
                x_tilde_ph: self.core.x_tilde_ph.clone(),
                iterations: self.core.iterations,
                final_residual: self.core.final_residual,
            },
            hbar: CcsdHBar {
                reference_key: self.hbar.reference_key,
                convergence_tolerance: self.hbar.convergence_tolerance,
                f_ar,
                f_mr_bar,
                f_ca_bar,
                w_ph_bar,
                t1_coul,
            },
            e_corr_core_au: e_corr,
        }
    }
}
