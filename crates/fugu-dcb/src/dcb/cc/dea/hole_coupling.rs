//! Exact spherical-tensor `H_{2p, 4p2h}` coupling (`g_{oovv}` Topologies 1 & 2) connecting
//! `DEA-EOM-CCSD` `2p` states to factorized `4p2h = T(J_p) ⊗ (2h1p)_kappa` states.
//!
//! Both topologies use the bare/T1-untouched antisymmetrized `g_{oovv}` vertex
//! (`hbar.ladders.oovv`) because `[H_N, T]` cannot lower particle+hole rank by `2p2h`.
//!
//! - **Topology 1**: a pair `(p, q)_{j_pq} ⊂ T` annihilates with `(i, j)_K` (`j_pq == K`),
//!   leaving spectator `r ∈ T` coupled with `s` from `2h1p` to match `|(a b)_J>`.
//! - **Topology 2**: spectator `r ∈ T` and `s` from `2h1p` annihilate with `(i, j)_K`
//!   (forcing `kappa_r == kappa_x` by scalar contraction), leaving `(p, q)_J == |(a b)_J>`.
//!
//! All angular phases are evaluated on exact integer sums to avoid half-integer `f64::round()`
//! sign flips across zero.

use super::super::tensor::{hat, pair_norm, phase, triangle};
#[cfg(test)]
use super::hamiltonian::DeaPair;
use super::hamiltonian::{DeaHoleContext, DeaTriple};
use crate::angular::wigner6j;
use crate::dcb::bspline::j_from_kappa;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::triples::basis::Triple;
use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
#[cfg(test)]
use crate::dcb::ip_ccsd::PairState;
use anyhow::Result;
use colmat::Mat;
use std::collections::{BTreeMap, HashMap};

/// Grouped `q_pairs` keyed by `(K = q.pair, par_ij = (l_i + l_j) % 2, s = q.p)` -> `(q_idx, q.i, q.j)`.
type QPairsByKParS = HashMap<(usize, usize, usize), Vec<(usize, usize, usize)>>;

/// Pre-packed Topology 1 slice for a single `(K, pq_par)` bucket of a `Spectral` `2h1p` channel.
pub(in crate::dcb::cc) struct T1Bucket {
    /// Deduplicated canonical core hole pairs `(i, j)` in `tbl.pairs` for `(K, pq_par)`.
    hole_pairs: Vec<(usize, usize)>,
    /// Grouped by virtual `kappa_s`: `(s_orb_id, v_s_flat)` where `v_s_flat` has length `n_ij * m`
    /// storing `V_m[q_idx, 0..m]` (or unit basis `e_{q_idx}` when `v_basis` is `None`).
    v_by_kaps: BTreeMap<i32, Vec<(usize, Vec<f64>)>>,
}

/// Pre-indexed `2h1p` channel metadata for fast `O(nnz)` folded `2p <- 4p2h <- 3p1h` contractions.
pub(in crate::dcb::cc) struct ChannelQIndex {
    by_k_par_s: QPairsByKParS,
    /// Map from virtual orbital id `r` (in `cs.virt_by_kap[&kap_x]`) to row index in `g2_proj`.
    r_row: HashMap<usize, usize>,
    /// Pre-projected Topology 2 matrix:
    /// - For `Spectral`: `nv_kap x m` (`G2 * V_m`, or `G2` when `v_basis` is `None`).
    /// - For `Direct`: `nv_kap x n2` (`G2`).
    ///
    /// Row `r` holds `phase(j_s + 0.5 - K) * hat(K) * (oovv(K, i, j, r, s) / pair_norm(r, s))`,
    /// so multiplying by `peel.weight * phase(J + J_p - 0.5) * hat(J_p) / (hat(J) * hat(j_x))`
    /// reproduces the exact integer-phase Topology 2 coupling.
    g2_proj: Mat<f64>,
    /// Row-major `n2 * m` copy of `v_basis` for sparse `u_q^T V_m` projection, or empty when
    /// `v_basis` is `None` or the channel is `Direct`.
    v_rows: Vec<f64>,
    /// Number of projected columns `m` when `v_rows` is populated, else `0`.
    v_m: usize,
    /// Spectral dimension `m` when `tbl.spectral_basis()` is `Some((m, _))`, else `0`.
    spec_m: usize,
    /// Factorized Topology 1 buckets for exact `(a, m)`-batched `Spectral` forward/transpose.
    t1_buckets: BTreeMap<(usize, usize), T1Bucket>,
}

/// Reusable sparse accumulator for `eval_bra_2p_to_q_proj_into`.
#[derive(Default)]
pub(in crate::dcb::cc) struct Bra2pQScratch {
    u_q: Vec<f64>,
    seen: Vec<bool>,
    touched: Vec<usize>,
}

impl ChannelQIndex {
    pub(in crate::dcb::cc) fn build(
        hbar: &RadialHBar<'_>,
        kap_x: i32,
        tbl: &IpHoleSelfEnergy,
    ) -> Self {
        let cs = hbar.cs;
        let mut by_k_par_s: QPairsByKParS = HashMap::new();
        for (q_idx, q) in tbl.pairs.iter().enumerate() {
            let par_ij = (cs.orbs[q.i].l + cs.orbs[q.j].l) % 2;
            by_k_par_s.entry((q.pair, par_ij, q.p)).or_default().push((q_idx, q.i, q.j));
        }

        let r_orbs = cs.virt_by_kap.get(&kap_x).map(Vec::as_slice).unwrap_or(&[]);
        let nr = r_orbs.len();
        let n2 = tbl.pairs.len();
        let mut r_row = HashMap::with_capacity(nr);
        for (row, &r) in r_orbs.iter().enumerate() {
            r_row.insert(r, row);
        }
        let mut g2_full = Mat::<f64>::zeros(nr, n2);
        for (q_idx, q) in tbl.pairs.iter().enumerate() {
            let s = q.p;
            let js = cs.orbs[s].j;
            let kf = q.pair as f64;
            // Exact integer argument: `js + 0.5 - K`.
            let ph_s = phase(js + 0.5 - kf) * hat(kf);
            for (row, &r) in r_orbs.iter().enumerate() {
                let g = hbar.ladders.oovv(q.pair, q.i, q.j, r, s);
                if g != 0.0 {
                    g2_full[(row, q_idx)] = ph_s * (g / pair_norm(r, s));
                }
            }
        }
        let spec_info = tbl.spectral_basis();
        let spec_m = spec_info.map_or(0, |(m, _)| m);
        let (g2_proj, v_rows, v_m) = match spec_info {
            Some((m, Some(v_basis))) => {
                let g2 = crate::linalg::matmul(&g2_full, v_basis);
                let mut rows = vec![0.0_f64; n2 * m];
                for r in 0..n2 {
                    let off = r * m;
                    for col in 0..m {
                        rows[off + col] = v_basis[(r, col)];
                    }
                }
                (g2, rows, m)
            }
            _ => (g2_full, Vec::new(), 0),
        };

        let mut t1_buckets: BTreeMap<(usize, usize), T1Bucket> = BTreeMap::new();
        if let Some((m, v_basis_opt)) = spec_info {
            if m > 0 {
                type RawT1Entry = (usize, usize, usize, usize);
                let mut raw: BTreeMap<(usize, usize), Vec<RawT1Entry>> = BTreeMap::new();
                for (q_idx, q) in tbl.pairs.iter().enumerate() {
                    let par_ij = (cs.orbs[q.i].l + cs.orbs[q.j].l) % 2;
                    raw.entry((q.pair, par_ij)).or_default().push((q_idx, q.i, q.j, q.p));
                }
                for (key, entries) in raw {
                    let mut hole_pairs: Vec<(usize, usize)> =
                        entries.iter().map(|&(_, i, j, _)| (i, j)).collect();
                    hole_pairs.sort_unstable();
                    hole_pairs.dedup();
                    let n_ij = hole_pairs.len();
                    let hp_idx: HashMap<(usize, usize), usize> =
                        hole_pairs.iter().enumerate().map(|(idx, &hp)| (hp, idx)).collect();
                    let mut by_s: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
                    for (q_idx, i, j, s) in entries {
                        let a = hp_idx[&(i, j)];
                        let v_s = by_s.entry(s).or_insert_with(|| vec![0.0_f64; n_ij * m]);
                        let dst = &mut v_s[a * m..(a + 1) * m];
                        if let Some(v_basis) = v_basis_opt {
                            for col in 0..m {
                                dst[col] += v_basis[(q_idx, col)];
                            }
                        } else if q_idx < m {
                            dst[q_idx] += 1.0;
                        }
                    }
                    let mut v_by_kaps: BTreeMap<i32, Vec<(usize, Vec<f64>)>> = BTreeMap::new();
                    for (s, v_s) in by_s {
                        v_by_kaps.entry(cs.orbs[s].kappa).or_default().push((s, v_s));
                    }
                    t1_buckets.insert(key, T1Bucket { hole_pairs, v_by_kaps });
                }
            }
        }

        Self { by_k_par_s, r_row, g2_proj, v_rows, v_m, spec_m, t1_buckets }
    }

    #[inline]
    pub(in crate::dcb::cc) fn spec_m(&self) -> usize {
        self.spec_m
    }

    #[inline]
    pub(in crate::dcb::cc) fn g2_proj(&self) -> &Mat<f64> {
        &self.g2_proj
    }
}

/// Exact `(a, m)`-factorized forward action `out2 += sum_{(tid, w_m)} H_{2p, Q}(tid) * V_m * w_m`
/// for a `Spectral` `2h1p` channel (`q_idx_tbl.spec_m > 0`).
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb::cc) fn apply_h2p_q_proj_forward(
    hbar: &RadialHBar<'_>,
    j_tot: usize,
    pair_lut: &[usize],
    triples_basis: &[Triple],
    kap_x: i32,
    q_idx_tbl: &ChannelQIndex,
    w_by_tid: &[(usize, &[f64])],
    out2: &mut [f64],
) {
    let m = q_idx_tbl.spec_m;
    if m == 0 || w_by_tid.is_empty() || out2.is_empty() {
        return;
    }
    let cs = hbar.cs;
    let jf = j_tot as f64;
    let jx = j_from_kappa(kap_x);
    let hat_jx = hat(jx);
    let n_orb = cs.orbs.len();
    let nv = cs.virt_indices.len();
    let mut virt_pos = vec![usize::MAX; n_orb];
    for (pos, &id) in cs.virt_indices.iter().enumerate() {
        virt_pos[id] = pos;
    }
    let mut w6_cache: HashMap<(usize, usize, i32, i32), f64> = HashMap::new();
    type T1AccEntry = (Vec<bool>, Vec<usize>, Vec<f64>);
    let mut acc_t1: HashMap<(usize, usize, i32), T1AccEntry> = HashMap::new();
    let mut acc_t2: HashMap<(usize, usize), Vec<f64>> = HashMap::new();
    let mut g_vals: Vec<f64> = Vec::new();
    let base_2_prefac = hat(jx);

    for &(tid, w_m) in w_by_tid {
        if w_m.iter().all(|&x| x == 0.0) {
            continue;
        }
        let triple = &triples_basis[tid];
        let jp = 0.5 * f64::from(triple.j2);
        let base_2_ang = phase(jf + jp - 0.5) * hat(jp) / (hat(jf) * base_2_prefac);
        for peel in &triple.peel {
            let r = peel.spectator;
            let jr = cs.orbs[r].j;
            let jr2 = (2.0 * jr).round() as usize;
            let pq_par = (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2;
            let kf = peel.j as f64;
            let r_pos = virt_pos[r];

            // Topology 1
            if r_pos != usize::MAX {
                if let Some(bucket) = q_idx_tbl.t1_buckets.get(&(peel.j, pq_par)) {
                    let n_ij = bucket.hole_pairs.len();
                    g_vals.clear();
                    g_vals.reserve(n_ij);
                    let mut any_g = false;
                    for &(qi, qj) in &bucket.hole_pairs {
                        let g = hbar.ladders.oovv(peel.j, qi, qj, peel.p, peel.q);
                        if g != 0.0 {
                            any_g = true;
                        }
                        g_vals.push(g);
                    }
                    if any_g {
                        let stride = n_ij * m;
                        for &kap_s in bucket.v_by_kaps.keys() {
                            let js = j_from_kappa(kap_s);
                            if !triangle(jr, js, jf) {
                                continue;
                            }
                            let c_ang = *w6_cache
                                .entry((jr2, peel.j, triple.j2, kap_s))
                                .or_insert_with(|| {
                                    let w6 = wigner6j(jr, kf, jp, jx, jf, js);
                                    if w6 == 0.0 {
                                        0.0
                                    } else {
                                        phase(jf + kf + js - jp) * hat(jp) * hat_jx * w6
                                    }
                                });
                            if c_ang == 0.0 {
                                continue;
                            }
                            let cw = peel.weight * c_ang;
                            let entry =
                                acc_t1.entry((peel.j, pq_par, kap_s)).or_insert_with(|| {
                                    (vec![false; nv], Vec::new(), vec![0.0_f64; nv * stride])
                                });
                            if !entry.0[r_pos] {
                                entry.0[r_pos] = true;
                                entry.1.push(r_pos);
                            }
                            let r_buf = &mut entry.2[r_pos * stride..(r_pos + 1) * stride];
                            for (a, &g) in g_vals.iter().enumerate() {
                                if g == 0.0 {
                                    continue;
                                }
                                let cg = cw * g;
                                let dst = &mut r_buf[a * m..(a + 1) * m];
                                for (d, &wv) in dst.iter_mut().zip(w_m) {
                                    *d += cg * wv;
                                }
                            }
                        }
                    }
                }
            }

            // Topology 2
            if peel.j == j_tot && cs.orbs[r].kappa == kap_x {
                let p_idx = pair_lut[peel.p * n_orb + peel.q];
                if p_idx != usize::MAX && p_idx < out2.len() {
                    if let Some(&row) = q_idx_tbl.r_row.get(&r) {
                        let cw = peel.weight * base_2_ang;
                        let dst = acc_t2.entry((p_idx, row)).or_insert_with(|| vec![0.0_f64; m]);
                        for (d, &wv) in dst.iter_mut().zip(w_m) {
                            *d += cw * wv;
                        }
                    }
                }
            }
        }
    }

    // Finalize Topology 1
    for ((k_pair, pq_par, kap_s), (_, r_touched, buf)) in acc_t1 {
        let bucket = &q_idx_tbl.t1_buckets[&(k_pair, pq_par)];
        let s_list = &bucket.v_by_kaps[&kap_s];
        let stride = bucket.hole_pairs.len() * m;
        for &r_pos in &r_touched {
            let r = cs.virt_indices[r_pos];
            let jr = cs.orbs[r].j;
            let r_buf = &buf[r_pos * stride..(r_pos + 1) * stride];
            for &(s, ref v_s) in s_list {
                let js = cs.orbs[s].j;
                let (a_orb, b_orb, pair_w) = if r == s {
                    if !j_tot.is_multiple_of(2) {
                        continue;
                    }
                    (r, r, std::f64::consts::SQRT_2)
                } else if r < s {
                    (r, s, 1.0)
                } else {
                    (s, r, -phase(jr + js - jf))
                };
                let p_idx = pair_lut[a_orb * n_orb + b_orb];
                if p_idx == usize::MAX || p_idx >= out2.len() {
                    continue;
                }
                let mut dot = 0.0_f64;
                for (&bv, &vv) in r_buf.iter().zip(v_s) {
                    dot += bv * vv;
                }
                if dot != 0.0 {
                    out2[p_idx] += pair_w * dot;
                }
            }
        }
    }

    // Finalize Topology 2
    let g2 = q_idx_tbl.g2_proj();
    for ((p_idx, row), w_sum) in acc_t2 {
        let mut dot = 0.0_f64;
        for (col, &wv) in w_sum.iter().enumerate() {
            if wv != 0.0 {
                dot += g2[(row, col)] * wv;
            }
        }
        if dot != 0.0 {
            out2[p_idx] += dot;
        }
    }
}

/// Exact Euclidean transpose of `apply_h2p_q_proj_forward` for a `Spectral` `2h1p` channel:
/// computes `u_m(tid) = (lb2^T H_{2p, Q}(tid)) V_m` for every `tid` in `tids` with nonzero output.
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb::cc) fn eval_bra_2p_to_q_proj_batch(
    hbar: &RadialHBar<'_>,
    j_tot: usize,
    pair_lut: &[usize],
    lb2: &[f64],
    triples_basis: &[Triple],
    tids: &[usize],
    kap_x: i32,
    q_idx_tbl: &ChannelQIndex,
) -> Vec<(usize, Vec<f64>)> {
    let m = q_idx_tbl.spec_m;
    if m == 0 || tids.is_empty() || lb2.iter().all(|&v| v == 0.0) {
        return Vec::new();
    }
    let cs = hbar.cs;
    let jf = j_tot as f64;
    let jx = j_from_kappa(kap_x);
    let hat_jx = hat(jx);
    let n_orb = cs.orbs.len();
    let mut virt_pos = vec![usize::MAX; n_orb];
    for (pos, &id) in cs.virt_indices.iter().enumerate() {
        virt_pos[id] = pos;
    }

    // Precompute `b_t1[(K, pq_par, kap_s, r_pos)] -> Vec<f64>(n_ij * m)` once for the whole bra vector.
    let mut b_t1: HashMap<(usize, usize, i32, usize), Vec<f64>> = HashMap::new();
    for (&(k_pair, pq_par), bucket) in &q_idx_tbl.t1_buckets {
        let stride = bucket.hole_pairs.len() * m;
        for (&kap_s, s_list) in &bucket.v_by_kaps {
            let js = j_from_kappa(kap_s);
            for (r_pos, &r) in cs.virt_indices.iter().enumerate() {
                let jr = cs.orbs[r].j;
                if !triangle(jr, js, jf) {
                    continue;
                }
                let mut acc: Option<Vec<f64>> = None;
                for &(s, ref v_s) in s_list {
                    let (a_orb, b_orb, pair_w) = if r == s {
                        if !j_tot.is_multiple_of(2) {
                            continue;
                        }
                        (r, r, std::f64::consts::SQRT_2)
                    } else if r < s {
                        (r, s, 1.0)
                    } else {
                        (s, r, -phase(jr + js - jf))
                    };
                    let p_idx = pair_lut[a_orb * n_orb + b_orb];
                    if p_idx == usize::MAX || p_idx >= lb2.len() {
                        continue;
                    }
                    let lv = lb2[p_idx];
                    if lv == 0.0 {
                        continue;
                    }
                    let c = lv * pair_w;
                    let dst = acc.get_or_insert_with(|| vec![0.0_f64; stride]);
                    for (d, &vv) in dst.iter_mut().zip(v_s) {
                        *d += c * vv;
                    }
                }
                if let Some(v) = acc {
                    b_t1.insert((k_pair, pq_par, kap_s, r_pos), v);
                }
            }
        }
    }

    // Group active `(K, pq_par, r_pos)` -> `Vec<(kap_s, c_base_w6_free)>`? Even simpler: precompute
    // active `kap_s` list per `(K, pq_par, r_pos)` so inner loop skips absent keys immediately.
    let mut active_kaps: HashMap<(usize, usize, usize), Vec<i32>> = HashMap::new();
    for &(k_pair, pq_par, kap_s, r_pos) in b_t1.keys() {
        active_kaps.entry((k_pair, pq_par, r_pos)).or_default().push(kap_s);
    }

    let g2 = q_idx_tbl.g2_proj();
    let eval_one = |w6_cache: &mut HashMap<(usize, usize, i32, i32), f64>,
                    tid: usize|
     -> Option<(usize, Vec<f64>)> {
        let triple = &triples_basis[tid];
        let jp = 0.5 * f64::from(triple.j2);
        let base_2_ang = phase(jf + jp - 0.5) * hat(jp) / (hat(jf) * hat_jx);
        let mut out = vec![0.0_f64; m];
        let mut any = false;
        for peel in &triple.peel {
            let r = peel.spectator;
            let jr = cs.orbs[r].j;
            let jr2 = (2.0 * jr).round() as usize;
            let pq_par = (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2;
            let kf = peel.j as f64;
            let r_pos = virt_pos[r];

            if r_pos != usize::MAX {
                if let Some(kaps) = active_kaps.get(&(peel.j, pq_par, r_pos)) {
                    let bucket = &q_idx_tbl.t1_buckets[&(peel.j, pq_par)];
                    for &kap_s in kaps {
                        let js = j_from_kappa(kap_s);
                        let c_ang =
                            *w6_cache.entry((jr2, peel.j, triple.j2, kap_s)).or_insert_with(|| {
                                let w6 = wigner6j(jr, kf, jp, jx, jf, js);
                                if w6 == 0.0 {
                                    0.0
                                } else {
                                    phase(jf + kf + js - jp) * hat(jp) * hat_jx * w6
                                }
                            });
                        if c_ang == 0.0 {
                            continue;
                        }
                        let cw = peel.weight * c_ang;
                        let b_vec = &b_t1[&(peel.j, pq_par, kap_s, r_pos)];
                        for (a, &(qi, qj)) in bucket.hole_pairs.iter().enumerate() {
                            let g = hbar.ladders.oovv(peel.j, qi, qj, peel.p, peel.q);
                            if g == 0.0 {
                                continue;
                            }
                            let cg = cw * g;
                            let src = &b_vec[a * m..(a + 1) * m];
                            for (d, &bv) in out.iter_mut().zip(src) {
                                *d += cg * bv;
                            }
                            any = true;
                        }
                    }
                }
            }

            if peel.j == j_tot && cs.orbs[r].kappa == kap_x {
                let p_idx = pair_lut[peel.p * n_orb + peel.q];
                if p_idx != usize::MAX && p_idx < lb2.len() {
                    let lv = lb2[p_idx];
                    if lv != 0.0 {
                        if let Some(&row) = q_idx_tbl.r_row.get(&r) {
                            let cw = lv * peel.weight * base_2_ang;
                            for (col, d) in out.iter_mut().enumerate() {
                                *d += cw * g2[(row, col)];
                            }
                            any = true;
                        }
                    }
                }
            }
        }
        (any && out.iter().any(|&x| x != 0.0)).then_some((tid, out))
    };

    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        tids.par_iter()
            .map_init(HashMap::new, |w6_cache, &tid| eval_one(w6_cache, tid))
            .flatten()
            .collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let mut w6_cache = HashMap::new();
        tids.iter().filter_map(|&tid| eval_one(&mut w6_cache, tid)).collect()
    }
}

/// `(triple_id, e_3p, holes: Vec<(t_idx, h_loc)>)`
pub(in crate::dcb::cc) type SpectralCouplingGroup = (usize, f64, Vec<(usize, usize)>);

/// Flat CSR reference for one Topology-1 peel inside `SpectralHoleCouplingChannel`.
#[derive(Clone, Copy)]
struct T1PeelRef {
    ang_key: u32,
    g_start: u32,
    g_len: u16,
}

/// Static `(K, pq_par, s)` bucket entries `(q_idx, a_idx)` for Topology-1.
type SQSlots = Vec<Vec<(u32, u16)>>;
/// Deduplicated angular entries `(p_idx, s_slot, c_ang_pw)` per `(K, pq_par, r_orb, j2)`.
type AngKeys = Vec<Vec<(u32, u32, f64)>>;

/// Static compact contraction plan for one `Spectral` `2h1p` channel of the folded
/// `2p <- 4p2h <- 3p1h` coupling, used to assemble dense `M_{2p, 3p1h}(omega)` (`np x nt`)
/// in parallel without per-matvec hashing or Wigner-6j evaluation.
pub(in crate::dcb::cc) struct SpectralHoleCouplingChannel {
    pub(in crate::dcb::cc) kap_x: i32,
    pub(in crate::dcb::cc) n1: usize,
    pub(in crate::dcb::cc) groups: Vec<SpectralCouplingGroup>,
    /// Per-group slot index into `uniq_eps` / resolvent batches for the current `omega_ref`.
    pub(in crate::dcb::cc) group_slots: Vec<usize>,
    /// Maximum `bucket.hole_pairs.len()` across all Topology-1 buckets touched by this channel.
    pub(in crate::dcb::cc) max_n_ij: usize,
    s_q_slots: SQSlots,
    ang_keys: AngKeys,
    t1_peel_offsets: Vec<u32>,
    t1_peels: Vec<T1PeelRef>,
    t1_peel_g: Vec<(u16, f64)>,
    t2_peel_offsets: Vec<u32>,
    t2_peels: Vec<(u32, u32, f64)>,
}

impl SpectralHoleCouplingChannel {
    #[allow(clippy::too_many_arguments)]
    pub(in crate::dcb::cc) fn build_static(
        hbar: &RadialHBar<'_>,
        j_tot: usize,
        n_pairs: usize,
        pair_lut: &[usize],
        triples_basis: &[Triple],
        triples: &[DeaTriple],
        triple_hole_groups: &[Vec<(usize, usize)>],
        kap_x: i32,
        q_idx_tbl: &ChannelQIndex,
        tbl: &IpHoleSelfEnergy,
    ) -> Option<Self> {
        let (m, _) = tbl.spectral_basis()?;
        let n1 = tbl.singles.len();
        if m == 0 || n1 == 0 || n_pairs == 0 {
            return None;
        }
        let cs = hbar.cs;
        let jf = j_tot as f64;
        let jx = j_from_kappa(kap_x);
        let hat_jx = hat(jx);
        let n_orb = cs.orbs.len();

        let mut groups = Vec::new();
        for group in triple_hole_groups {
            if group.is_empty() {
                continue;
            }
            let tid = triples[group[0].0].triple;
            let s = triples_basis[tid].shells;
            let e_3p = cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
            let mut holes = Vec::new();
            for &(t_idx, _) in group {
                let cid = triples[t_idx].i;
                if cs.orbs[cid].kappa != kap_x {
                    continue;
                }
                if let Some(h_loc) = tbl.singles.iter().position(|&id| id == cid) {
                    holes.push((t_idx, h_loc));
                }
            }
            if !holes.is_empty() {
                groups.push((tid, e_3p, holes));
            }
        }
        if groups.is_empty() {
            return None;
        }

        let mut hp_idx_by_bucket: HashMap<(usize, usize), HashMap<(usize, usize), u16>> =
            HashMap::new();
        for (&key, bucket) in &q_idx_tbl.t1_buckets {
            let map: HashMap<(usize, usize), u16> = bucket
                .hole_pairs
                .iter()
                .enumerate()
                .map(|(a, &hp)| (hp, u16::try_from(a).expect("n_ij fits in u16")))
                .collect();
            hp_idx_by_bucket.insert(key, map);
        }

        let mut w6_cache: HashMap<(usize, usize, i32, i32), f64> = HashMap::new();
        let mut s_slot_map: HashMap<(usize, usize, usize), u32> = HashMap::new();
        let mut s_q_slots: SQSlots = Vec::new();
        let mut ang_key_map: HashMap<(usize, usize, usize, i32), u32> = HashMap::new();
        let mut ang_keys: AngKeys = Vec::new();
        let mut max_n_ij = 0usize;

        let mut t1_peel_offsets = Vec::with_capacity(groups.len() + 1);
        t1_peel_offsets.push(0);
        let mut t1_peels: Vec<T1PeelRef> = Vec::new();
        let mut t1_peel_g: Vec<(u16, f64)> = Vec::new();

        let mut t2_peel_offsets = Vec::with_capacity(groups.len() + 1);
        t2_peel_offsets.push(0);
        let mut t2_peels: Vec<(u32, u32, f64)> = Vec::new();

        for &(tid, _, _) in &groups {
            let triple = &triples_basis[tid];
            let jp = 0.5 * f64::from(triple.j2);
            let base_2_ang = phase(jf + jp - 0.5) * hat(jp) / (hat(jf) * hat_jx);
            for peel in &triple.peel {
                let r = peel.spectator;
                let jr = cs.orbs[r].j;
                let jr2 = (2.0 * jr).round() as usize;
                let pq_par = (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2;
                let kf = peel.j as f64;

                // Topology 1
                if let Some(bucket) = q_idx_tbl.t1_buckets.get(&(peel.j, pq_par)) {
                    let ang_key =
                        *ang_key_map.entry((peel.j, pq_par, r, triple.j2)).or_insert_with(|| {
                            let hp_idx = &hp_idx_by_bucket[&(peel.j, pq_par)];
                            let mut entries: Vec<(u32, u32, f64)> = Vec::new();
                            for (&kap_s, s_list) in &bucket.v_by_kaps {
                                let js = j_from_kappa(kap_s);
                                if !triangle(jr, js, jf) {
                                    continue;
                                }
                                let c_ang = *w6_cache
                                    .entry((jr2, peel.j, triple.j2, kap_s))
                                    .or_insert_with(|| {
                                        let w6 = wigner6j(jr, kf, jp, jx, jf, js);
                                        if w6 == 0.0 {
                                            0.0
                                        } else {
                                            phase(jf + kf + js - jp) * hat(jp) * hat_jx * w6
                                        }
                                    });
                                if c_ang == 0.0 {
                                    continue;
                                }
                                for &(s, _) in s_list {
                                    let (a_orb, b_orb, pair_w) = if r == s {
                                        if !j_tot.is_multiple_of(2) {
                                            continue;
                                        }
                                        (r, r, std::f64::consts::SQRT_2)
                                    } else if r < s {
                                        (r, s, 1.0)
                                    } else {
                                        (s, r, -phase(jr + js - jf))
                                    };
                                    let p_idx = pair_lut[a_orb * n_orb + b_orb];
                                    if p_idx == usize::MAX || p_idx >= n_pairs {
                                        continue;
                                    }
                                    let c_ang_pw = pair_w * c_ang;
                                    if c_ang_pw == 0.0 {
                                        continue;
                                    }
                                    let s_slot = *s_slot_map
                                        .entry((peel.j, pq_par, s))
                                        .or_insert_with(|| {
                                            let Some(q_slice) =
                                                q_idx_tbl.by_k_par_s.get(&(peel.j, pq_par, s))
                                            else {
                                                return u32::MAX;
                                            };
                                            if q_slice.is_empty() {
                                                return u32::MAX;
                                            }
                                            let slot: Vec<(u32, u16)> = q_slice
                                                .iter()
                                                .map(|&(q_idx, qi, qj)| {
                                                    (
                                                        u32::try_from(q_idx)
                                                            .expect("q_idx fits in u32"),
                                                        hp_idx[&(qi, qj)],
                                                    )
                                                })
                                                .collect();
                                            let id = u32::try_from(s_q_slots.len())
                                                .expect("s_slot fits in u32");
                                            s_q_slots.push(slot);
                                            id
                                        });
                                    if s_slot != u32::MAX {
                                        entries.push((
                                            u32::try_from(p_idx).expect("p_idx fits in u32"),
                                            s_slot,
                                            c_ang_pw,
                                        ));
                                    }
                                }
                            }
                            if entries.is_empty() {
                                u32::MAX
                            } else {
                                max_n_ij = max_n_ij.max(bucket.hole_pairs.len());
                                let id =
                                    u32::try_from(ang_keys.len()).expect("ang_key fits in u32");
                                ang_keys.push(entries);
                                id
                            }
                        });
                    if ang_key != u32::MAX {
                        let g_start = t1_peel_g.len();
                        for (a, &(qi, qj)) in bucket.hole_pairs.iter().enumerate() {
                            let wg =
                                peel.weight * hbar.ladders.oovv(peel.j, qi, qj, peel.p, peel.q);
                            if wg != 0.0 {
                                t1_peel_g.push((u16::try_from(a).expect("a_idx fits in u16"), wg));
                            }
                        }
                        let g_len = t1_peel_g.len() - g_start;
                        if g_len > 0 {
                            t1_peels.push(T1PeelRef {
                                ang_key,
                                g_start: u32::try_from(g_start).expect("g_start fits in u32"),
                                g_len: u16::try_from(g_len).expect("g_len fits in u16"),
                            });
                        }
                    }
                }

                // Topology 2
                if peel.j == j_tot && cs.orbs[r].kappa == kap_x {
                    let p_idx = pair_lut[peel.p * n_orb + peel.q];
                    if p_idx != usize::MAX && p_idx < n_pairs {
                        if let Some(&row) = q_idx_tbl.r_row.get(&r) {
                            let c2 = peel.weight * base_2_ang;
                            if c2 != 0.0 {
                                t2_peels.push((
                                    u32::try_from(p_idx).expect("p_idx fits in u32"),
                                    u32::try_from(row).expect("row fits in u32"),
                                    c2,
                                ));
                            }
                        }
                    }
                }
            }
            t1_peel_offsets.push(u32::try_from(t1_peels.len()).expect("t1_peels fits in u32"));
            t2_peel_offsets.push(u32::try_from(t2_peels.len()).expect("t2_peels fits in u32"));
        }

        if t1_peels.is_empty() && t2_peels.is_empty() {
            return None;
        }
        let n_g = groups.len();
        Some(Self {
            kap_x,
            n1,
            groups,
            group_slots: vec![0; n_g],
            max_n_ij,
            s_q_slots,
            ang_keys,
            t1_peel_offsets,
            t1_peels,
            t1_peel_g,
            t2_peel_offsets,
            t2_peels,
        })
    }

    pub(in crate::dcb::cc) fn eval_resolvents(
        &mut self,
        tbl: &IpHoleSelfEnergy,
        q_idx_tbl: &ChannelQIndex,
        omega_ref: f64,
    ) -> (Mat<f64>, Mat<f64>) {
        let eps_max = tbl.eps_max;
        let mut keyed: Vec<(u64, usize)> = self
            .groups
            .iter()
            .enumerate()
            .map(|(gi, &(_, e_3p, _))| ((omega_ref - e_3p).min(eps_max).to_bits(), gi))
            .collect();
        keyed.sort_unstable_by_key(|&(bits, _)| bits);
        let mut uniq_eps: Vec<f64> = Vec::new();
        let mut prev_bits: Option<u64> = None;
        for (bits, gi) in keyed {
            if prev_bits != Some(bits) {
                uniq_eps.push(f64::from_bits(bits));
                prev_bits = Some(bits);
            }
            self.group_slots[gi] = uniq_eps.len() - 1;
        }
        let k_eps = uniq_eps.len();
        let Some((m, v_basis_opt)) = tbl.spectral_basis() else {
            return (Mat::zeros(0, 0), Mat::zeros(0, 0));
        };
        let n1 = tbl.singles.len();
        if m == 0 || k_eps == 0 || n1 == 0 {
            return (Mat::zeros(0, 0), Mat::zeros(0, 0));
        }
        let g2_proj = q_idx_tbl.g2_proj();
        #[cfg(not(target_arch = "wasm32"))]
        if k_eps >= 8 {
            use rayon::prelude::*;
            let nr = g2_proj.nrows();
            let n_q = v_basis_opt.map_or(m, Mat::nrows);
            let total_cols = k_eps * n1;
            let n_threads = rayon::current_num_threads().max(1);
            let chunk_eps = k_eps.div_ceil(n_threads).clamp(1, 32);
            type ResolventChunk = (usize, Mat<f64>, Mat<f64>);
            let chunks: Vec<Option<ResolventChunk>> = uniq_eps
                .chunks(chunk_eps)
                .enumerate()
                .collect::<Vec<_>>()
                .into_par_iter()
                .map_init(
                    || {
                        (
                            Mat::<colmat::c64>::zeros(0, 0),
                            Mat::<colmat::c64>::zeros(0, 0),
                            Mat::<f64>::zeros(0, 0),
                        )
                    },
                    |(rhs, prod, r_m_buf), (ci, eps_chunk)| {
                        if !tbl.eval_spectral_right_batch_m_into(eps_chunk, rhs, prod, r_m_buf) {
                            return None;
                        }
                        let t2_c = crate::linalg::matmul(g2_proj, r_m_buf);
                        let r_q_c = match v_basis_opt {
                            Some(v) => crate::linalg::matmul(v, r_m_buf),
                            None => r_m_buf.clone(),
                        };
                        Some((ci * chunk_eps * n1, r_q_c, t2_c))
                    },
                )
                .collect();
            let mut r_q = Mat::<f64>::zeros(n_q, total_cols);
            let mut t2_mat = Mat::<f64>::zeros(nr, total_cols);
            for item in chunks {
                let Some((col_off, r_q_c, t2_c)) = item else {
                    return (Mat::zeros(0, 0), Mat::zeros(0, 0));
                };
                for c in 0..r_q_c.ncols() {
                    crate::linalg::mat_col_as_slice_mut(&mut r_q, col_off + c)
                        .copy_from_slice(crate::linalg::mat_col_as_slice(&r_q_c, c));
                    crate::linalg::mat_col_as_slice_mut(&mut t2_mat, col_off + c)
                        .copy_from_slice(crate::linalg::mat_col_as_slice(&t2_c, c));
                }
            }
            return (r_q, t2_mat);
        }
        let Some(r_m) = tbl.eval_spectral_right_batch_m(&uniq_eps) else {
            return (Mat::zeros(0, 0), Mat::zeros(0, 0));
        };
        let t2_mat = crate::linalg::matmul(g2_proj, &r_m);
        let r_q = match v_basis_opt {
            Some(v) => crate::linalg::matmul(v, &r_m),
            None => r_m,
        };
        (r_q, t2_mat)
    }

    pub(in crate::dcb::cc) fn fill_column(
        &self,
        gi: usize,
        h_loc: usize,
        r_q: &Mat<f64>,
        t2_mat: &Mat<f64>,
        wg_buf: &mut [f64],
        dst_col: &mut [f64],
    ) {
        dst_col.fill(0.0);
        let r_col = self.group_slots[gi] * self.n1 + h_loc;
        let t1_lo = self.t1_peel_offsets[gi] as usize;
        let t1_hi = self.t1_peel_offsets[gi + 1] as usize;
        for peel in &self.t1_peels[t1_lo..t1_hi] {
            let g_lo = peel.g_start as usize;
            let g_slice = &self.t1_peel_g[g_lo..g_lo + peel.g_len as usize];
            for &(a_idx, wg) in g_slice {
                wg_buf[a_idx as usize] = wg;
            }
            for &(p_idx, s_slot, c_ang_pw) in &self.ang_keys[peel.ang_key as usize] {
                let mut dot = 0.0_f64;
                for &(q_idx, a_idx) in &self.s_q_slots[s_slot as usize] {
                    let wg = wg_buf[a_idx as usize];
                    if wg != 0.0 {
                        dot += wg * r_q[(q_idx as usize, r_col)];
                    }
                }
                if dot != 0.0 {
                    dst_col[p_idx as usize] += c_ang_pw * dot;
                }
            }
            for &(a_idx, _) in g_slice {
                wg_buf[a_idx as usize] = 0.0;
            }
        }
        let t2_lo = self.t2_peel_offsets[gi] as usize;
        let t2_hi = self.t2_peel_offsets[gi + 1] as usize;
        for &(p_idx, row, c2) in &self.t2_peels[t2_lo..t2_hi] {
            let v = t2_mat[(row as usize, r_col)];
            if v != 0.0 {
                dst_col[p_idx as usize] += c2 * v;
            }
        }
    }

    /// Exact forward action `out2 += sum_{(tid, w_m)} H_{2p, Q}(tid) * V_m * w_m` reusing this
    /// channel's precomputed static angular and `g_{oovv}` tables (zero `wigner6j` or `oovv`).
    pub(in crate::dcb::cc) fn apply_q_proj_forward_batch(
        &self,
        tbl: &IpHoleSelfEnergy,
        q_idx_tbl: &ChannelQIndex,
        w_by_tid: &[(usize, &[f64])],
        out2: &mut [f64],
    ) {
        if w_by_tid.is_empty() || out2.is_empty() {
            return;
        }
        let Some((m, v_basis_opt)) = tbl.spectral_basis() else {
            return;
        };
        if m == 0 {
            return;
        }
        let mut tid_to_col: HashMap<usize, usize> = HashMap::with_capacity(w_by_tid.len());
        let mut w_cols: Vec<&[f64]> = Vec::with_capacity(w_by_tid.len());
        for &(tid, w_m) in w_by_tid {
            if w_m.iter().any(|&v| v != 0.0) {
                let col = w_cols.len();
                tid_to_col.insert(tid, col);
                w_cols.push(w_m);
            }
        }
        if w_cols.is_empty() {
            return;
        }
        let k_w = w_cols.len();
        let mut active_gis: Vec<(usize, usize)> = Vec::with_capacity(k_w);
        for (gi, &(tid, _, _)) in self.groups.iter().enumerate() {
            if let Some(col) = tid_to_col.remove(&tid) {
                active_gis.push((gi, col));
            }
        }
        if active_gis.is_empty() {
            return;
        }
        let w_m_mat = Mat::from_fn(m, k_w, |r, c| w_cols[c][r]);
        let t2_w = crate::linalg::matmul(q_idx_tbl.g2_proj(), &w_m_mat);
        let w_q = match v_basis_opt {
            Some(v) => crate::linalg::matmul(v, &w_m_mat),
            None => w_m_mat,
        };
        let np = out2.len();
        let max_n_ij = self.max_n_ij;
        let accum_one = |gi: usize, col: usize, wg_buf: &mut [f64], acc: &mut [f64]| {
            let t1_lo = self.t1_peel_offsets[gi] as usize;
            let t1_hi = self.t1_peel_offsets[gi + 1] as usize;
            for peel in &self.t1_peels[t1_lo..t1_hi] {
                let g_lo = peel.g_start as usize;
                let g_slice = &self.t1_peel_g[g_lo..g_lo + peel.g_len as usize];
                for &(a_idx, wg) in g_slice {
                    wg_buf[a_idx as usize] = wg;
                }
                for &(p_idx, s_slot, c_ang_pw) in &self.ang_keys[peel.ang_key as usize] {
                    let mut dot = 0.0_f64;
                    for &(q_idx, a_idx) in &self.s_q_slots[s_slot as usize] {
                        let wg = wg_buf[a_idx as usize];
                        if wg != 0.0 {
                            dot += wg * w_q[(q_idx as usize, col)];
                        }
                    }
                    if dot != 0.0 {
                        acc[p_idx as usize] += c_ang_pw * dot;
                    }
                }
                for &(a_idx, _) in g_slice {
                    wg_buf[a_idx as usize] = 0.0;
                }
            }
            let t2_lo = self.t2_peel_offsets[gi] as usize;
            let t2_hi = self.t2_peel_offsets[gi + 1] as usize;
            for &(p_idx, row, c2) in &self.t2_peels[t2_lo..t2_hi] {
                let v = t2_w[(row as usize, col)];
                if v != 0.0 {
                    acc[p_idx as usize] += c2 * v;
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        if active_gis.len() >= 16 {
            use rayon::prelude::*;
            let sum = active_gis
                .par_iter()
                .fold(
                    || (vec![0.0_f64; max_n_ij], vec![0.0_f64; np]),
                    |(mut wg_buf, mut acc), &(gi, col)| {
                        accum_one(gi, col, &mut wg_buf, &mut acc);
                        (wg_buf, acc)
                    },
                )
                .map(|(_, acc)| acc)
                .reduce(
                    || vec![0.0_f64; np],
                    |mut a, b| {
                        for (dst, src) in a.iter_mut().zip(b) {
                            *dst += src;
                        }
                        a
                    },
                );
            for (dst, src) in out2.iter_mut().zip(sum) {
                *dst += src;
            }
            return;
        }
        let mut wg_buf = vec![0.0_f64; max_n_ij];
        for (gi, col) in active_gis {
            accum_one(gi, col, &mut wg_buf, out2);
        }
    }
}

/// Evaluate exact `H_{2p, Q}` coupling entries `(pair_idx_2p, q_idx, val)` for a single
/// `(triple, kap_x, q_pairs)` block against all `2p` pairs of sector `j_tot`.
///
/// The sign and normalization match the factorized determinant convention
/// `|T(J_p) ⊗ |q_IP(κ_x)>; J M>` verified in `oracle::dea`.
#[cfg(test)]
pub(in crate::dcb::cc) fn h2p_q_block_entries(
    hbar: &RadialHBar<'_>,
    j_tot: usize,
    pairs: &[DeaPair],
    triple: &Triple,
    kap_x: i32,
    q_pairs: &[PairState],
) -> Vec<(usize, usize, f64)> {
    let cs = hbar.cs;
    let jf = j_tot as f64;
    let jx = j_from_kappa(kap_x);
    let jp = 0.5 * f64::from(triple.j2);
    let n_orb = cs.orbs.len();
    let mut pair_lut = vec![usize::MAX; n_orb * n_orb];
    for (idx, p) in pairs.iter().enumerate() {
        pair_lut[p.a * n_orb + p.b] = idx;
    }

    let mut acc: HashMap<(usize, usize), f64> = HashMap::new();
    let hat_jp_jx = hat(jp) * hat(jx);
    // Exact integer argument: `jf + jp - 0.5`.
    let base_2_ang = phase(jf + jp - 0.5) * hat(jp) / (hat(jf) * hat(jx));
    for peel in &triple.peel {
        let r = peel.spectator;
        let jr = cs.orbs[r].j;
        let pq_par = (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2;

        // Topology 1: `(p, q)_{j_pq}` annihilates with `(i, j)_K` (`K == peel.j`); `(r, s)_J` matches `(a, b)_J`.
        for (q_idx, q) in q_pairs.iter().enumerate() {
            if q.pair != peel.j || (cs.orbs[q.i].l + cs.orbs[q.j].l) % 2 != pq_par {
                continue;
            }
            let s = q.p;
            let js = cs.orbs[s].j;
            if !triangle(jr, js, jf) {
                continue;
            }
            let (a, b, pair_w) = if r == s {
                if !j_tot.is_multiple_of(2) {
                    continue;
                }
                (r, r, std::f64::consts::SQRT_2)
            } else if r < s {
                (r, s, 1.0)
            } else {
                (s, r, -phase(jr + js - jf))
            };
            let p_idx = pair_lut[a * n_orb + b];
            if p_idx == usize::MAX {
                continue;
            }
            let g = hbar.ladders.oovv(q.pair, q.i, q.j, peel.p, peel.q);
            if g == 0.0 {
                continue;
            }
            let kf = q.pair as f64;
            let w6 = wigner6j(jr, kf, jp, jx, jf, js);
            if w6 == 0.0 {
                continue;
            }
            // Exact integer argument: `jf + kf + js - jp`.
            let val = peel.weight * pair_w * phase(jf + kf + js - jp) * hat_jp_jx * w6 * g;
            if val != 0.0 {
                *acc.entry((p_idx, q_idx)).or_insert(0.0) += val;
            }
        }

        // Topology 2: `r + s` annihilates with `(i, j)_K`, leaving `(p, q)_J == (a, b)_J`.
        // Scalar contraction forces `kappa_r == kap_x` (same `j` and parity).
        if peel.j == j_tot && cs.orbs[r].kappa == kap_x {
            let p_idx = pair_lut[peel.p * n_orb + peel.q];
            if p_idx != usize::MAX {
                let base_2 = peel.weight * base_2_ang;
                for (q_idx, q) in q_pairs.iter().enumerate() {
                    let s = q.p;
                    let js = cs.orbs[s].j;
                    let kf = q.pair as f64;
                    let g = hbar.ladders.oovv(q.pair, q.i, q.j, r, s);
                    if g == 0.0 {
                        continue;
                    }
                    // Exact integer argument: `js + 0.5 - kf`.
                    let val = base_2 * phase(js + 0.5 - kf) * hat(kf) * (g / pair_norm(r, s));
                    if val != 0.0 {
                        *acc.entry((p_idx, q_idx)).or_insert(0.0) += val;
                    }
                }
            }
        }
    }

    acc.into_iter().filter(|&(_, v)| v.abs() > 1e-16).map(|((p, q), v)| (p, q, v)).collect()
}

/// Evaluate the projected bra row `u_m = (lb2^T H_{2p, Q}(T, kap_x)) V_m` (for `Spectral`) or
/// `u_Q = lb2^T H_{2p, Q}(T, kap_x)` (for `Direct`).
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb::cc) fn eval_bra_2p_to_q_proj(
    hbar: &RadialHBar<'_>,
    j_tot: usize,
    pair_lut: &[usize],
    lb2: &[f64],
    triple: &Triple,
    kap_x: i32,
    q_idx_tbl: &ChannelQIndex,
    tbl: &IpHoleSelfEnergy,
) -> Vec<f64> {
    let mut scratch = Bra2pQScratch::default();
    eval_bra_2p_to_q_proj_into(
        hbar,
        j_tot,
        pair_lut,
        lb2,
        triple,
        kap_x,
        q_idx_tbl,
        tbl,
        &mut scratch,
    )
}

/// Evaluate `eval_bra_2p_to_q_proj` reusing a caller-provided sparse accumulator `scratch`.
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb::cc) fn eval_bra_2p_to_q_proj_into(
    hbar: &RadialHBar<'_>,
    j_tot: usize,
    pair_lut: &[usize],
    lb2: &[f64],
    triple: &Triple,
    kap_x: i32,
    q_idx_tbl: &ChannelQIndex,
    tbl: &IpHoleSelfEnergy,
    scratch: &mut Bra2pQScratch,
) -> Vec<f64> {
    let cs = hbar.cs;
    let jf = j_tot as f64;
    let jx = j_from_kappa(kap_x);
    let jp = 0.5 * f64::from(triple.j2);
    let n_orb = cs.orbs.len();
    let hat_jp_jx = hat(jp) * hat(jx);
    let base_2_ang = phase(jf + jp - 0.5) * hat(jp) / (hat(jf) * hat(jx));

    let n2 = tbl.pairs.len();
    if scratch.u_q.len() < n2 {
        scratch.u_q.resize(n2, 0.0);
        scratch.seen.resize(n2, false);
    }
    debug_assert!(scratch.touched.is_empty());
    let mut t2_weights: Vec<(usize, f64)> = Vec::new();

    for peel in &triple.peel {
        let r = peel.spectator;
        let jr = cs.orbs[r].j;
        let pq_par = (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2;
        let kf = peel.j as f64;

        // Topology 1: only virtual `s` that form a nonzero `lb2[p_idx]` pair with `r`.
        for &s in &cs.virt_indices {
            let js = cs.orbs[s].j;
            if !triangle(jr, js, jf) {
                continue;
            }
            let (a, b, pair_w) = if r == s {
                if !j_tot.is_multiple_of(2) {
                    continue;
                }
                (r, r, std::f64::consts::SQRT_2)
            } else if r < s {
                (r, s, 1.0)
            } else {
                (s, r, -phase(jr + js - jf))
            };
            let p_idx = pair_lut[a * n_orb + b];
            if p_idx == usize::MAX {
                continue;
            }
            let lv = lb2[p_idx];
            if lv == 0.0 {
                continue;
            }
            let Some(q_slice) = q_idx_tbl.by_k_par_s.get(&(peel.j, pq_par, s)) else {
                continue;
            };
            let w6 = wigner6j(jr, kf, jp, jx, jf, js);
            if w6 == 0.0 {
                continue;
            }
            let c1 = lv * peel.weight * pair_w * phase(jf + kf + js - jp) * hat_jp_jx * w6;
            if c1 == 0.0 {
                continue;
            }
            for &(q_idx, qi, qj) in q_slice {
                let g = hbar.ladders.oovv(peel.j, qi, qj, peel.p, peel.q);
                if g != 0.0 {
                    if !scratch.seen[q_idx] {
                        scratch.seen[q_idx] = true;
                        scratch.touched.push(q_idx);
                    }
                    scratch.u_q[q_idx] += c1 * g;
                }
            }
        }

        // Topology 2: accumulate scalar row weights for `g2_proj`.
        if peel.j == j_tot && cs.orbs[r].kappa == kap_x {
            let p_idx = pair_lut[peel.p * n_orb + peel.q];
            if p_idx != usize::MAX {
                let lv = lb2[p_idx];
                if lv != 0.0 {
                    if let Some(&row) = q_idx_tbl.r_row.get(&r) {
                        t2_weights.push((row, lv * peel.weight * base_2_ang));
                    }
                }
            }
        }
    }

    let mut out = if scratch.touched.is_empty() {
        let out_len = if q_idx_tbl.v_m > 0 { q_idx_tbl.v_m } else { n2 };
        vec![0.0_f64; out_len]
    } else if q_idx_tbl.v_m > 0 {
        let m = q_idx_tbl.v_m;
        let mut out = vec![0.0_f64; m];
        for &q_idx in &scratch.touched {
            let u = scratch.u_q[q_idx];
            scratch.u_q[q_idx] = 0.0;
            scratch.seen[q_idx] = false;
            if u != 0.0 {
                let row = &q_idx_tbl.v_rows[q_idx * m..(q_idx + 1) * m];
                for col in 0..m {
                    out[col] += u * row[col];
                }
            }
        }
        scratch.touched.clear();
        out
    } else {
        let mut out = vec![0.0_f64; n2];
        for &q_idx in &scratch.touched {
            out[q_idx] = scratch.u_q[q_idx];
            scratch.u_q[q_idx] = 0.0;
            scratch.seen[q_idx] = false;
        }
        scratch.touched.clear();
        out
    };
    if !t2_weights.is_empty() {
        let g2 = q_idx_tbl.g2_proj();
        let ncols = g2.ncols();
        debug_assert_eq!(out.len(), ncols);
        for (row, w) in t2_weights {
            for col in 0..ncols {
                out[col] += w * g2[(row, col)];
            }
        }
    }
    out
}

/// Exact Euclidean transpose of `eval_bra_2p_to_q_proj`: scatters `H_{2p, Q}(T, kap_x) * (V_m * w_m)`
/// (when `Spectral`) or `H_{2p, Q}(T, kap_x) * w_q` (when `Direct`) into `out2[..np]`.
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb::cc) fn scatter_q_proj_to_2p(
    hbar: &RadialHBar<'_>,
    j_tot: usize,
    pair_lut: &[usize],
    triple: &Triple,
    kap_x: i32,
    q_idx_tbl: &ChannelQIndex,
    tbl: &IpHoleSelfEnergy,
    w_proj: &[f64],
    out2: &mut [f64],
) {
    let cs = hbar.cs;
    let jf = j_tot as f64;
    let jx = j_from_kappa(kap_x);
    let jp = 0.5 * f64::from(triple.j2);
    let n_orb = cs.orbs.len();
    let hat_jp_jx = hat(jp) * hat(jx);
    let base_2_ang = phase(jf + jp - 0.5) * hat(jp) / (hat(jf) * hat(jx));

    let g2 = q_idx_tbl.g2_proj();
    debug_assert_eq!(
        w_proj.len(),
        g2.ncols(),
        "scatter_q_proj_to_2p w_proj/g2_proj width mismatch"
    );
    let w_q = tbl.lift_spectral_to_q(w_proj);

    for peel in &triple.peel {
        let r = peel.spectator;
        let jr = cs.orbs[r].j;
        let pq_par = (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2;
        let kf = peel.j as f64;

        // Topology 1
        for &s in &cs.virt_indices {
            let js = cs.orbs[s].j;
            if !triangle(jr, js, jf) {
                continue;
            }
            let (a, b, pair_w) = if r == s {
                if !j_tot.is_multiple_of(2) {
                    continue;
                }
                (r, r, std::f64::consts::SQRT_2)
            } else if r < s {
                (r, s, 1.0)
            } else {
                (s, r, -phase(jr + js - jf))
            };
            let p_idx = pair_lut[a * n_orb + b];
            if p_idx == usize::MAX {
                continue;
            }
            let Some(q_slice) = q_idx_tbl.by_k_par_s.get(&(peel.j, pq_par, s)) else {
                continue;
            };
            let w6 = wigner6j(jr, kf, jp, jx, jf, js);
            if w6 == 0.0 {
                continue;
            }
            let mut dot = 0.0_f64;
            for &(q_idx, qi, qj) in q_slice {
                let wv = w_q[q_idx];
                if wv != 0.0 {
                    let g = hbar.ladders.oovv(peel.j, qi, qj, peel.p, peel.q);
                    if g != 0.0 {
                        dot += g * wv;
                    }
                }
            }
            if dot != 0.0 {
                out2[p_idx] +=
                    peel.weight * pair_w * phase(jf + kf + js - jp) * hat_jp_jx * w6 * dot;
            }
        }

        // Topology 2
        if peel.j == j_tot && cs.orbs[r].kappa == kap_x {
            let p_idx = pair_lut[peel.p * n_orb + peel.q];
            if p_idx != usize::MAX {
                if let Some(&row) = q_idx_tbl.r_row.get(&r) {
                    let mut dot = 0.0_f64;
                    for (col, &wv) in w_proj.iter().enumerate() {
                        if wv != 0.0 {
                            dot += g2[(row, col)] * wv;
                        }
                    }
                    if dot != 0.0 {
                        out2[p_idx] += peel.weight * base_2_ang * dot;
                    }
                }
            }
        }
    }
}

/// Evaluate the folded off-diagonal coupling matrix
/// `M_{2p, 3p1h}(omega_ref) = H_{2p, Q} (eps_T - D)^{-1} H_{Q, 3p1h}` restricted strictly to
/// non-`Spectral` (`Direct`) channels, returning deduplicated `(pair_idx_2p, triple_idx_3p1h, val)`.
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb::cc) fn eval_m_2p_3p1h_direct_only(
    hbar: &RadialHBar<'_>,
    j_tot: usize,
    n_pairs: usize,
    pair_lut: &[usize],
    triples_basis: &[Triple],
    triples: &[DeaTriple],
    triple_hole_groups: &[Vec<(usize, usize)>],
    ctx: &DeaHoleContext,
    omega_ref: f64,
) -> Result<Vec<(usize, usize, f64)>> {
    let cs = hbar.cs;
    let jf = j_tot as f64;
    let n_orb = cs.orbs.len();

    // Group active `(triple_id, clamped_eps_bits)` per `kap_x` channel along with hole indices.
    type GroupEntry = (usize, u64, Vec<(usize, usize)>);
    let mut by_kap: BTreeMap<i32, Vec<GroupEntry>> = BTreeMap::new();
    for group in triple_hole_groups {
        if group.is_empty() {
            continue;
        }
        let triple_id = triples[group[0].0].triple;
        let s = triples_basis[triple_id].shells;
        let e_3p = cs.orbs[s[0]].energy_au + cs.orbs[s[1]].energy_au + cs.orbs[s[2]].energy_au;
        let eps_t = omega_ref - e_3p;
        let mut by_k_local: BTreeMap<i32, Vec<(usize, usize)>> = BTreeMap::new();
        for &(t_idx, _) in group {
            let cid = triples[t_idx].i;
            let kap = cs.orbs[cid].kappa;
            let Some(tbl) = ctx.ip_tables.get(&kap) else { continue };
            if tbl.is_zero() || tbl.spectral_basis().is_some() {
                continue;
            }
            let Some(h_loc) = tbl.singles.iter().position(|&id| id == cid) else { continue };
            by_k_local.entry(kap).or_default().push((t_idx, h_loc));
        }
        for (kap, holes) in by_k_local {
            let tbl = &ctx.ip_tables[&kap];
            let eps_c = eps_t.min(tbl.eps_max);
            by_kap.entry(kap).or_default().push((triple_id, eps_c.to_bits(), holes));
        }
    }

    let q_indices = ctx.q_indices(hbar);
    let mut acc: HashMap<(usize, usize), f64> = HashMap::new();

    for (kap_x, mut groups) in by_kap {
        let tbl = &ctx.ip_tables[&kap_x];
        let Some(q_idx_tbl) = q_indices.get(&kap_x) else { continue };
        let jx = j_from_kappa(kap_x);
        let n1 = tbl.singles.len();
        let n2 = tbl.pairs.len();
        if n2 == 0 {
            continue;
        }
        groups.sort_unstable_by_key(|&(_, bits, _)| bits);

        // Collect unique clamped `eps_c` values for this channel.
        let mut uniq_bits: Vec<u64> = Vec::new();
        for &(_, bits, _) in &groups {
            if uniq_bits.last().copied() != Some(bits) {
                uniq_bits.push(bits);
            }
        }
        let bit_slot: HashMap<u64, usize> =
            uniq_bits.iter().enumerate().map(|(i, &b)| (b, i)).collect();

        const EPS_CHUNK: usize = 64;
        let g2 = q_idx_tbl.g2_proj();
        let mut g_idx = 0usize;
        for chunk_start in (0..uniq_bits.len()).step_by(EPS_CHUNK) {
            let chunk_end = (chunk_start + EPS_CHUNK).min(uniq_bits.len());
            let chunk_eps: Vec<f64> =
                uniq_bits[chunk_start..chunk_end].iter().map(|&b| f64::from_bits(b)).collect();
            let k_eps = chunk_eps.len();

            let (r_q_chunk, t2_chunk): (Mat<f64>, Mat<f64>) =
                if let Some((_, v_basis_opt)) = tbl.spectral_basis() {
                    let r_m = tbl.eval_spectral_right_batch_m(&chunk_eps).unwrap();
                    let t2 = crate::linalg::matmul(g2, &r_m);
                    let r_q = match v_basis_opt {
                        Some(v) => crate::linalg::matmul(v, &r_m),
                        None => r_m,
                    };
                    (r_q, t2)
                } else {
                    let mut r_q = Mat::<f64>::zeros(n2, k_eps * n1);
                    for (j, &ec) in chunk_eps.iter().enumerate() {
                        let (rm, _) = tbl.eval_right_resolvent(ec).map_err(anyhow::Error::msg)?;
                        let off = j * n1;
                        for c in 0..n1 {
                            for r in 0..n2 {
                                r_q[(r, off + c)] = rm[(r, c)];
                            }
                        }
                    }
                    let t2 = crate::linalg::matmul(g2, &r_q);
                    (r_q, t2)
                };

            let mut t2_buf = vec![0.0_f64; n1];
            while g_idx < groups.len() && bit_slot[&groups[g_idx].1] < chunk_end {
                let (triple_id, bits, ref holes) = groups[g_idx];
                g_idx += 1;
                let col_off = (bit_slot[&bits] - chunk_start) * n1;
                let triple = &triples_basis[triple_id];
                let jp = 0.5 * f64::from(triple.j2);
                let hat_jp_jx = hat(jp) * hat(jx);
                let base_2_ang = phase(jf + jp - 0.5) * hat(jp) / (hat(jf) * hat(jx));

                for peel in &triple.peel {
                    let r = peel.spectator;
                    let jr = cs.orbs[r].j;
                    let pq_par = (cs.orbs[peel.p].l + cs.orbs[peel.q].l) % 2;
                    let kf = peel.j as f64;

                    // Topology 1
                    for &s in &cs.virt_indices {
                        let js = cs.orbs[s].j;
                        if !triangle(jr, js, jf) {
                            continue;
                        }
                        let (a, b, pair_w) = if r == s {
                            if !j_tot.is_multiple_of(2) {
                                continue;
                            }
                            (r, r, std::f64::consts::SQRT_2)
                        } else if r < s {
                            (r, s, 1.0)
                        } else {
                            (s, r, -phase(jr + js - jf))
                        };
                        let p_idx = pair_lut[a * n_orb + b];
                        if p_idx == usize::MAX || p_idx >= n_pairs {
                            continue;
                        }
                        let Some(q_slice) = q_idx_tbl.by_k_par_s.get(&(peel.j, pq_par, s)) else {
                            continue;
                        };
                        let w6 = wigner6j(jr, kf, jp, jx, jf, js);
                        if w6 == 0.0 {
                            continue;
                        }
                        let c1 = peel.weight * pair_w * phase(jf + kf + js - jp) * hat_jp_jx * w6;
                        if c1 == 0.0 {
                            continue;
                        }
                        t2_buf.fill(0.0);
                        let mut any = false;
                        for &(q_idx, qi, qj) in q_slice {
                            let g = hbar.ladders.oovv(peel.j, qi, qj, peel.p, peel.q);
                            if g != 0.0 {
                                let cg = c1 * g;
                                for &(_, h_loc) in holes {
                                    t2_buf[h_loc] += cg * r_q_chunk[(q_idx, col_off + h_loc)];
                                }
                                any = true;
                            }
                        }
                        if any {
                            for &(t_idx, h_loc) in holes {
                                let v = t2_buf[h_loc];
                                if v != 0.0 {
                                    *acc.entry((p_idx, t_idx)).or_insert(0.0) += v;
                                }
                            }
                        }
                    }

                    // Topology 2
                    if peel.j == j_tot && cs.orbs[r].kappa == kap_x {
                        let p_idx = pair_lut[peel.p * n_orb + peel.q];
                        if p_idx != usize::MAX && p_idx < n_pairs {
                            if let Some(&row) = q_idx_tbl.r_row.get(&r) {
                                let c2 = peel.weight * base_2_ang;
                                for &(t_idx, h_loc) in holes {
                                    let v = c2 * t2_chunk[(row, col_off + h_loc)];
                                    if v != 0.0 {
                                        *acc.entry((p_idx, t_idx)).or_insert(0.0) += v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let mut out: Vec<(usize, usize, f64)> =
        acc.into_iter().filter(|&(_, v)| v.abs() > 1e-16).map(|((p, t), v)| (p, t, v)).collect();
    out.sort_unstable_by_key(|&(p, t, _)| (p, t));
    Ok(out)
}
