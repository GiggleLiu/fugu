//! Core `CoulombSpace`, `DoublesTensor`, `CcsdCore`, and `LccsdValence` data structures.

use super::*;

#[inline]
pub(super) fn phase_int(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
pub(super) fn phase_f(x: f64) -> f64 {
    phase_int(x.round() as i32)
}

/// True iff a solver residual is finite and meets the requested convergence tolerance.
///
/// Using this check avoids both the `iterations < max_iters` off-by-one bug (converging on the
/// final permitted iteration) and IEEE-754 `f64::max` silently dropping `NaN`.
#[inline]
pub fn residual_converged(residual: f64, tol: f64) -> bool {
    residual.is_finite() && tol.is_finite() && residual <= tol
}

#[inline]
pub(super) fn nan_propagating_max(cur: f64, val: f64) -> f64 {
    if !cur.is_finite() || !val.is_finite() {
        f64::NAN
    } else if val > cur {
        val
    } else {
        cur
    }
}

/// Configuration for the relativistic LCCSD all-order solver.
#[derive(Debug, Clone)]
pub struct LccsdConfig {
    /// Maximum orbital angular momentum `l_max` included in the virtual correlation space.
    pub l_max: usize,
    /// Maximum number of positive-energy virtual orbitals retained per `kappa` channel.
    pub n_virt_per_kappa: usize,
    /// Maximum multipole rank `k` in Coulomb contractions (defaults to `2 * l_max`).
    pub k_max: usize,
    /// Relative spectral tolerance for low-rank factorization of `G_w[k]` (`1e-12`).
    pub kernel_rank_tol: f64,
    /// Maximum SCF-like iterations for core `T` and valence `S_v`.
    pub max_iters: usize,
    /// Convergence tolerance on max amplitude / energy change.
    pub tol: f64,
    /// Linear damping factor (`0.5..0.75`) for amplitude updates.
    pub mixing: f64,
    /// Optional core energy cutoff: skip deep inner core shells with `energy_au < core_min_energy_au`
    /// (`None` correlates every closed core shell).
    pub core_min_energy_au: Option<f64>,
}

impl Default for LccsdConfig {
    fn default() -> Self {
        Self {
            l_max: 5,
            n_virt_per_kappa: 28,
            k_max: 10,
            kernel_rank_tol: 1.0e-12,
            max_iters: 40,
            tol: 1.0e-7,
            mixing: 0.65,
            core_min_energy_au: None,
        }
    }
}

/// Compact orbital descriptor inside the active LCCSD space.
#[derive(Debug, Clone)]
pub struct ActiveOrb {
    pub idx: usize,
    pub n: usize,
    pub l: usize,
    pub j: f64,
    pub kappa: i32,
    pub energy_au: f64,
    pub is_core: bool,
    pub p: Vec<f64>,
    pub q: Vec<f64>,
}

/// Precomputed low-rank Coulomb factors `B^{(k)}_{p q, alpha}` so that
/// `R^k(a b; c d) = sum_alpha B^{(k)}_{a c, alpha} * B^{(k)}_{b d, alpha}` to `< 1e-12`,
/// plus exact reduced Coulomb integral `X_k` and antisymmetrized `X_tilde_k` evaluators.
pub struct CoulombSpace {
    pub orbs: Vec<ActiveOrb>,
    pub core_indices: Vec<usize>,
    pub virt_indices: Vec<usize>,
    pub k_max: usize,
    /// Map `(kappa)` -> list of virtual orbital indices in `orbs`.
    pub virt_by_kap: BTreeMap<i32, Vec<usize>>,
    /// Map `(kappa)` -> list of `(virt_pos, orb_idx)` pairs for fast channel-blocked loops.
    pub virt_pos_by_kap: BTreeMap<i32, Vec<(usize, usize)>>,
    /// Map `(kappa)` -> list of core orbital indices in `orbs`.
    pub core_by_kap: BTreeMap<i32, Vec<usize>>,
    /// Low-rank factors `l_factors[k]` of shape `(n_quad x rank_k)` where `G_w[k] ~= L L^T`.
    ranks: Vec<usize>,
    /// Exact virtual-virtual compressed ranks `ranks_vv[k]` (core-free Gram subspace for PP ladders).
    pub(super) ranks_vv: Vec<usize>,
    /// Flattened `(n_orb * n_orb)` -> `Option<Vec<f64>>` of length `rank_k` storing
    /// `ck_j(p, q, k) * sum_iq (P_p P_q + Q_p Q_q)[iq] * L_k[iq, alpha]`.
    /// Only allocated for parity/triangle-allowed `(p, q, k)` pairs!
    pub(super) b_tensors: Vec<Vec<Option<Vec<f64>>>>,
    /// Pre-packed virtual-virtual Coulomb factor matrices for zero-copy PP-ladder GEMMs:
    /// `b_vv_col[k][(km, kr)]` has shape `nr x (rk * nm)` with `(ir, im * rk + alpha) = B^(k)_{m, r, alpha}`.
    pub(super) b_vv_col: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    /// `b_vv_row[k][(kn, ks)]` has shape `nn x (ns * rk)` with `(in_, is_ + ns * alpha) = B^(k)_{n, s, alpha}`.
    pub(super) b_vv_row: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    /// Bare reduced E1 dipole matrix `z_e1[p * n_orb + q] = <p || r C^(1) || q>`.
    pub z_e1: Vec<f64>,
    /// Optional opt-in signed rank-one two-body channel (e.g. `lambda * p_i . p_j` SMS).
    pub(super) signed_k1: Option<crate::dcb::sms::SignedRankOneChannel>,
}

impl CoulombSpace {
    /// Identify the Hamiltonian and orbital ordering used to generate amplitudes.
    /// Rebuilt spaces with identical orbital and Coulomb-factor data have the same key.
    pub(crate) fn reference_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.k_max.hash(&mut h);
        self.core_indices.hash(&mut h);
        self.virt_indices.hash(&mut h);
        for o in &self.orbs {
            (o.n, o.l, o.kappa, o.j.to_bits(), o.energy_au.to_bits(), o.is_core).hash(&mut h);
            for x in o.p.iter().chain(&o.q) {
                h.write_u64(x.to_bits());
            }
        }
        for block in &self.b_tensors {
            for pair in block {
                pair.as_ref().map(Vec::len).hash(&mut h);
                if let Some(factors) = pair {
                    for x in factors {
                        h.write_u64(x.to_bits());
                    }
                }
            }
        }
        if let Some(s) = &self.signed_k1 {
            true.hash(&mut h);
            h.write_u64(s.coupling.to_bits());
            for a in 0..self.orbs.len() {
                for c in 0..self.orbs.len() {
                    h.write_u64(s.reduced_me(a, c).to_bits());
                }
            }
        } else {
            false.hash(&mut h);
        }
        h.finish()
    }

    /// Build the active orbital space and low-rank Coulomb factors from a converged `DiracFockAtom`.
    pub fn build(df: &DiracFockAtom, cfg: &LccsdConfig) -> Self {
        let mut orbs = Vec::new();
        let mut core_indices = Vec::new();
        let mut virt_indices = Vec::new();
        let mut core_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        let mut virt_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();

        // Add occupied core orbitals (optionally filtered by energy cutoff)
        for oc in &df.core_orbitals {
            if let Some(e_min) = cfg.core_min_energy_au {
                if oc.energy_au < e_min {
                    continue;
                }
            }
            let idx = orbs.len();
            core_indices.push(idx);
            core_by_kap.entry(oc.kappa).or_default().push(idx);
            orbs.push(ActiveOrb {
                idx,
                n: oc.n,
                l: oc.l,
                j: oc.j,
                kappa: oc.kappa,
                energy_au: oc.energy_au,
                is_core: true,
                p: oc.p.clone(),
                q: oc.q.clone(),
            });
        }

        // Add active positive-energy virtual orbitals for l <= cfg.l_max
        for (&kap, spec) in &df.spectrum {
            let l = l_from_kappa(kap);
            if l > cfg.l_max {
                continue;
            }
            let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
            for ov in spec.iter().skip(n_occ).take(cfg.n_virt_per_kappa) {
                let idx = orbs.len();
                virt_indices.push(idx);
                virt_by_kap.entry(kap).or_default().push(idx);
                orbs.push(ActiveOrb {
                    idx,
                    n: ov.n,
                    l: ov.l,
                    j: ov.j,
                    kappa: ov.kappa,
                    energy_au: ov.energy_au,
                    is_core: false,
                    p: ov.p.clone(),
                    q: ov.q.clone(),
                });
            }
        }

        Self::build_from_parts(
            df,
            orbs,
            core_indices,
            virt_indices,
            core_by_kap,
            virt_by_kap,
            cfg.k_max,
            cfg.kernel_rank_tol,
        )
    }

    /// Build a `CoulombSpace` from a pre-assembled set of orthonormal active spinors (canonical or
    /// semi-canonical natural orbitals).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build_from_parts(
        df: &DiracFockAtom,
        orbs: Vec<ActiveOrb>,
        core_indices: Vec<usize>,
        virt_indices: Vec<usize>,
        core_by_kap: BTreeMap<i32, Vec<usize>>,
        virt_by_kap: BTreeMap<i32, Vec<usize>>,
        k_max_cfg: usize,
        kernel_rank_tol: f64,
    ) -> Self {
        let n_orb = orbs.len();
        let nq = df.grid.n_quad();
        let max_l_present = orbs.iter().map(|o| o.l).max().unwrap_or(0);
        let max_j2_present = orbs.iter().map(|o| (2.0 * o.j).round() as usize).max().unwrap_or(1);
        // Direct Coulomb multipoles stop at 2 * l_max (parity forbids k = 2*l_max + 1),
        // whereas antisymmetrized/exchange tensors (`t2_tilde`, `s2_tilde`, `x_tilde_k`)
        // populate odd ranks up to `2 * j_max = 2 * l_max + 1`.
        let k_max_coul = k_max_cfg.min(2 * max_l_present);
        let k_max = max_j2_present.max(k_max_coul);

        // Low-rank eigendecomposition of symmetric weighted Coulomb kernels G_w[k] = L_k L_k^T
        // via colmat's divide-and-conquer EVD (filters any tiny negative quadrature modes cleanly).
        let l_factors: Vec<Mat<f64>> = (0..=k_max_coul)
            .into_par_iter()
            .map(|k| {
                let gk = if k < df.g_w.len() {
                    df.g_w[k].clone()
                } else {
                    df.grid.weighted_coulomb_kernel(k)
                };
                let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&gk);
                let lam_max = eig_vals.iter().copied().fold(0.0_f64, f64::max);
                let cut = lam_max * kernel_rank_tol;
                let mut kept: Vec<(f64, usize)> = eig_vals
                    .iter()
                    .enumerate()
                    .filter(|(_, &lam)| lam > cut)
                    .map(|(i, &lam)| (lam, i))
                    .collect();
                kept.sort_by(|a, b| b.0.total_cmp(&a.0));
                let rank = kept.len();
                let mut l_mat = Mat::<f64>::zeros(nq, rank);
                for (col, &(lam, ev_idx)) in kept.iter().enumerate() {
                    let s = lam.sqrt();
                    let src = crate::linalg::mat_col_as_slice(&eig_vecs, ev_idx);
                    let dst = crate::linalg::mat_col_as_slice_mut(&mut l_mat, col);
                    for (d, &v) in dst.iter_mut().zip(src.iter()) {
                        *d = s * v;
                    }
                }
                l_mat
            })
            .collect();

        // Group active orbitals by Dirac `kappa` and precompute per-channel density Gram matrices
        // `D_pp = P P^T`, `D_pq = P Q^T`, `D_qq = Q Q^T` ONCE across all multipoles `k`.
        // By exact Hadamard factorization:
        //   `sum_{p in c1, q in c2} rho_{pq} rho_{pq}^T = D_pp1 o D_pp2 + D_pq1 o D_pq2 + D_pq1^T o D_pq2^T + D_qq1 o D_qq2`,
        // computing the exact pair-density Gram matrix `S_R = R R^T` in O(n_kap^2 * nq^2) instead of
        // O(np * nq^2), then projecting pair blocks directly with the collapsed `nq x r_eff` factor!
        struct KapDensityGram {
            l: usize,
            j: f64,
            orb_ids: Vec<usize>,
            d_pp: Mat<f64>,
            d_pq: Mat<f64>,
            d_qp: Mat<f64>,
            d_qq: Mat<f64>,
            diag_sq: Mat<f64>,
        }
        let mut orbs_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        for (id, o) in orbs.iter().enumerate() {
            orbs_by_kap.entry(o.kappa).or_default().push(id);
        }
        let kap_grams: Vec<KapDensityGram> = orbs_by_kap
            .into_iter()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|(_, orb_ids)| {
                let l = orbs[orb_ids[0]].l;
                let j = orbs[orb_ids[0]].j;
                let nc = orb_ids.len();
                let mut p_mat = Mat::<f64>::zeros(nq, nc);
                let mut q_mat = Mat::<f64>::zeros(nq, nc);
                let mut diag_mat = Mat::<f64>::zeros(nq, nc);
                for (col, &oid) in orb_ids.iter().enumerate() {
                    let o = &orbs[oid];
                    // Downweight ultra-high-energy nuclear B-spline pseudostates (`e >> 1 Ha`)
                    // ONLY during `S_R` subspace discovery so `1/r ~ 10^4` nuclear spikes cannot
                    // drown out long-range valence/Rydberg Coulomb modes in `Q_kept`.
                    let w_sub = 1.0 / (1.0 + o.energy_au.max(0.0)).sqrt();
                    for iq in 0..nq {
                        let pv = w_sub * o.p[iq];
                        let qv = w_sub * o.q[iq];
                        p_mat[(iq, col)] = pv;
                        q_mat[(iq, col)] = qv;
                        diag_mat[(iq, col)] = pv * pv + qv * qv;
                    }
                }
                let d_pp = crate::linalg::matmul_tr_b(&p_mat, &p_mat);
                let d_pq = crate::linalg::matmul_tr_b(&p_mat, &q_mat);
                let d_qp = d_pq.transpose().to_owned();
                let d_qq = crate::linalg::matmul_tr_b(&q_mat, &q_mat);
                let diag_sq = crate::linalg::matmul_tr_b(&diag_mat, &diag_mat);
                KapDensityGram { l, j, orb_ids, d_pp, d_pq, d_qp, d_qq, diag_sq }
            })
            .collect();

        // Precompute compressed low-rank Coulomb factors `B^{(k)}_{p q, alpha}` per multipole `k`:
        // 1. Assemble exact `S_R = R R^T` (`nq x nq`) via channel-pair Hadamard products.
        // 2. Form `G_raw = L_k^T S_R L_k` (`rk_raw x rk_raw`) and extract optimal basis `Q_kept` (`r_eff`).
        // 3. Collapse projector `P_eff = L_k * Q_kept` (`nq x r_eff`) and project each allowed
        //    channel block `(c1, c2)` directly (`r_eff x n1*n2`) with zero giant `nq x np` allocation!
        type BFactorTable = Vec<Option<Vec<f64>>>;
        let (b_tensors, ranks): (Vec<BFactorTable>, Vec<usize>) = (0..=k_max_coul)
            .into_par_iter()
            .map(|k| {
                let l_mat = &l_factors[k];
                let rk_raw = l_mat.ncols();
                let mut table: Vec<Option<Vec<f64>>> = vec![None; n_orb * n_orb];
                if rk_raw == 0 {
                    return (table, 0usize);
                }

                let mut active_blocks: Vec<(usize, usize, f64)> = Vec::new();
                let mut s_r = Mat::<f64>::zeros(nq, nq);
                for (c1, kg1) in kap_grams.iter().enumerate() {
                    for (c2, kg2) in kap_grams.iter().enumerate().skip(c1) {
                        let ck = ck_j(kg1.l, kg1.j, kg2.l, kg2.j, k);
                        if ck.abs() < 1.0e-15 {
                            continue;
                        }
                        active_blocks.push((c1, c2, ck));
                        let ck2 = ck * ck;
                        let w_pair = if c1 == c2 { 0.5 * ck2 } else { ck2 };
                        for col in 0..nq {
                            let s_col = crate::linalg::mat_col_as_slice_mut(&mut s_r, col);
                            let pp1 = crate::linalg::mat_col_as_slice(&kg1.d_pp, col);
                            let pp2 = crate::linalg::mat_col_as_slice(&kg2.d_pp, col);
                            let pq1 = crate::linalg::mat_col_as_slice(&kg1.d_pq, col);
                            let pq2 = crate::linalg::mat_col_as_slice(&kg2.d_pq, col);
                            let qp1 = crate::linalg::mat_col_as_slice(&kg1.d_qp, col);
                            let qp2 = crate::linalg::mat_col_as_slice(&kg2.d_qp, col);
                            let qq1 = crate::linalg::mat_col_as_slice(&kg1.d_qq, col);
                            let qq2 = crate::linalg::mat_col_as_slice(&kg2.d_qq, col);
                            for row in 0..nq {
                                s_col[row] += w_pair
                                    * (pp1[row] * pp2[row]
                                        + pq1[row] * pq2[row]
                                        + qp1[row] * qp2[row]
                                        + qq1[row] * qq2[row]);
                            }
                            if c1 == c2 {
                                let w_diag = 0.5 * ck2;
                                let dsq = crate::linalg::mat_col_as_slice(&kg1.diag_sq, col);
                                for (dst, &src) in s_col.iter_mut().zip(dsq.iter()) {
                                    *dst += w_diag * src;
                                }
                            }
                        }
                    }
                }
                if active_blocks.is_empty() {
                    return (table, 0usize);
                }

                // Exact Gram matrix `G = L_k^T S_R L_k` -> optimal pair-density subspace `Q_kept`
                let sr_l = crate::linalg::matmul(&s_r, l_mat);
                let g_raw = crate::linalg::matmul_tr_a(l_mat, &sr_l);
                let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&g_raw);
                let lam_max = eig_vals.iter().copied().fold(0.0_f64, f64::max);
                let cut = lam_max * (kernel_rank_tol * 1.0e-2);
                let mut kept: Vec<(f64, usize)> = eig_vals
                    .iter()
                    .enumerate()
                    .filter(|(_, &lam)| lam > cut)
                    .map(|(i, &lam)| (lam, i))
                    .collect();
                kept.sort_by(|a, b| b.0.total_cmp(&a.0));
                let r_eff = kept.len();
                if r_eff == 0 {
                    return (table, 0usize);
                }
                let mut q_kept = Mat::<f64>::zeros(rk_raw, r_eff);
                for (col, &(_, ev_idx)) in kept.iter().enumerate() {
                    for row in 0..rk_raw {
                        q_kept[(row, col)] = eig_vecs[(row, ev_idx)];
                    }
                }
                let p_eff = crate::linalg::matmul(l_mat, &q_kept); // nq x r_eff

                // Project each allowed channel pair `(c1, c2)` in cache-sized blocks (`nq x nb`)
                for (c1, c2, ck) in active_blocks {
                    let ids1 = &kap_grams[c1].orb_ids;
                    let ids2 = &kap_grams[c2].orb_ids;
                    let mut pairs_blk: Vec<(usize, usize)> = Vec::new();
                    for (i1, &p) in ids1.iter().enumerate() {
                        let start2 = if c1 == c2 { i1 } else { 0 };
                        for &q in &ids2[start2..] {
                            pairs_blk.push((p, q));
                        }
                    }
                    let nb = pairs_blk.len();
                    if nb == 0 {
                        continue;
                    }
                    let mut r_blk = Mat::<f64>::zeros(nq, nb);
                    for (col, &(p, q)) in pairs_blk.iter().enumerate() {
                        let op = &orbs[p];
                        let oq = &orbs[q];
                        for iq in 0..nq {
                            r_blk[(iq, col)] = ck * (op.p[iq] * oq.p[iq] + op.q[iq] * oq.q[iq]);
                        }
                    }
                    let v_comp = crate::linalg::matmul_tr_a(&p_eff, &r_blk); // r_eff x nb
                    for (col, &(p, q)) in pairs_blk.iter().enumerate() {
                        let mut v = Vec::with_capacity(r_eff);
                        for a in 0..r_eff {
                            v.push(v_comp[(a, col)]);
                        }
                        if p != q {
                            let ph = phase_f(orbs[p].j - orbs[q].j);
                            let v_qp: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                            table[q * n_orb + p] = Some(v_qp);
                        }
                        table[p * n_orb + q] = Some(v);
                    }
                }
                (table, r_eff)
            })
            .unzip();

        // Precompute bare reduced E1 matrix elements z_e1[p * n_orb + q] = <p || r C^(1) || q>
        let mut z_e1 = vec![0.0; n_orb * n_orb];
        for p in 0..n_orb {
            let op = &orbs[p];
            for q in p..n_orb {
                let oq = &orbs[q];
                let c1 = ck_j(op.l, op.j, oq.l, oq.j, 1);
                if c1.abs() < 1.0e-15 {
                    continue;
                }
                let mut rad = 0.0;
                for iq in 0..nq {
                    rad +=
                        df.grid.w[iq] * df.grid.r[iq] * (op.p[iq] * oq.p[iq] + op.q[iq] * oq.q[iq]);
                }
                let val = c1 * rad;
                z_e1[p * n_orb + q] = val;
                z_e1[q * n_orb + p] = phase_f(op.j - oq.j) * val;
            }
        }

        let mut virt_pos_by_kap: BTreeMap<i32, Vec<(usize, usize)>> = BTreeMap::new();
        for (pos, &oid) in virt_indices.iter().enumerate() {
            virt_pos_by_kap.entry(orbs[oid].kappa).or_default().push((pos, oid));
        }

        // Pre-pack virtual-virtual B matrices compressed onto the exact virtual-virtual Gram
        // subspace (`G_vv[k] = sum_{m,r in virt} B_k(m,r) B_k(m,r)^T`, eliminating core-only short-range
        // modes from PP-ladder GEMMs with zero accuracy loss at `cfg.kernel_rank_tol`).
        type KappaBlockMap = BTreeMap<(i32, i32), Mat<f64>>;
        let kappas: Vec<i32> = virt_pos_by_kap.keys().copied().collect();
        let vv_packed: Vec<(usize, KappaBlockMap, KappaBlockMap)> = (0..=k_max_coul)
            .into_par_iter()
            .map(|k| {
                let rk = ranks[k];
                let mut col_map = BTreeMap::new();
                let mut row_map = BTreeMap::new();
                if rk == 0 {
                    return (0usize, col_map, row_map);
                }

                // Collect all allowed virtual-virtual pair vectors into `b_vv_all` (`rk x n_pairs`)
                let mut pair_blocks: Vec<(i32, i32)> = Vec::new();
                let mut n_vv_pairs = 0usize;
                for &km in &kappas {
                    let lm = l_from_kappa(km);
                    let jm = j_from_kappa(km);
                    let nm = virt_pos_by_kap[&km].len();
                    for &kr in &kappas {
                        let lr = l_from_kappa(kr);
                        let jr = j_from_kappa(kr);
                        if ck_j(lm, jm, lr, jr, k).abs() < 1.0e-15 {
                            continue;
                        }
                        pair_blocks.push((km, kr));
                        n_vv_pairs += nm * virt_pos_by_kap[&kr].len();
                    }
                }
                if n_vv_pairs == 0 {
                    return (0usize, col_map, row_map);
                }

                let mut b_vv_all = Mat::<f64>::zeros(rk, n_vv_pairs);
                let mut col_idx = 0usize;
                for &(km, kr) in &pair_blocks {
                    let vm = &virt_pos_by_kap[&km];
                    let vr = &virt_pos_by_kap[&kr];
                    for &(_, om) in vm {
                        for &(_, or_) in vr {
                            let bf = b_tensors[k][om * n_orb + or_].as_ref().unwrap();
                            crate::linalg::mat_col_as_slice_mut(&mut b_vv_all, col_idx)
                                .copy_from_slice(bf);
                            col_idx += 1;
                        }
                    }
                }

                // Exact virtual-virtual Gram compression with per-column unit normalization during
                // subspace discovery so high-energy nuclear B-splines (`||B|| ~ 10^4`) never
                // truncate long-range valence-virtual modes (`||B|| ~ 10^{-2}`)!
                let mut b_vv_norm = Mat::<f64>::zeros(rk, n_vv_pairs);
                for c in 0..n_vv_pairs {
                    let src = crate::linalg::mat_col_as_slice(&b_vv_all, c);
                    let n2: f64 = src.iter().map(|&x| x * x).sum();
                    if n2 > 1.0e-30 {
                        let inv_n = 1.0 / n2.sqrt();
                        let dst = crate::linalg::mat_col_as_slice_mut(&mut b_vv_norm, c);
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = s * inv_n;
                        }
                    }
                }
                let g_vv = crate::linalg::matmul_tr_b(&b_vv_norm, &b_vv_norm);
                let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&g_vv);
                let lam_max = eig_vals.iter().copied().fold(0.0_f64, f64::max);
                let cut = lam_max * (kernel_rank_tol * 1.0e-2);
                let mut kept: Vec<(f64, usize)> = eig_vals
                    .iter()
                    .enumerate()
                    .filter(|(_, &lam)| lam > cut)
                    .map(|(i, &lam)| (lam, i))
                    .collect();
                kept.sort_by(|a, b| b.0.total_cmp(&a.0));
                let r_vv = kept.len();
                if r_vv == 0 {
                    return (0usize, col_map, row_map);
                }
                let mut q_vv = Mat::<f64>::zeros(rk, r_vv);
                for (c, &(_, ev_idx)) in kept.iter().enumerate() {
                    let src = crate::linalg::mat_col_as_slice(&eig_vecs, ev_idx);
                    crate::linalg::mat_col_as_slice_mut(&mut q_vv, c).copy_from_slice(src);
                }
                let b_proj = crate::linalg::matmul_tr_a(&q_vv, &b_vv_all); // r_vv x n_vv_pairs

                let mut p_off = 0usize;
                for &(km, kr) in &pair_blocks {
                    let vm = &virt_pos_by_kap[&km];
                    let vr = &virt_pos_by_kap[&kr];
                    let nm = vm.len();
                    let nr = vr.len();
                    let mut mc = Mat::<f64>::zeros(nr, r_vv * nm);
                    let mut mr = Mat::<f64>::zeros(nm, nr * r_vv);
                    for im in 0..nm {
                        for ir in 0..nr {
                            let bf = crate::linalg::mat_col_as_slice(&b_proj, p_off);
                            p_off += 1;
                            for (alpha, &val) in bf.iter().enumerate() {
                                mc[(ir, im * r_vv + alpha)] = val;
                                mr[(im, ir + nr * alpha)] = val;
                            }
                        }
                    }
                    col_map.insert((km, kr), mc);
                    row_map.insert((km, kr), mr);
                }
                (r_vv, col_map, row_map)
            })
            .collect();
        let mut ranks_vv = Vec::with_capacity(vv_packed.len());
        let mut b_vv_col = Vec::with_capacity(vv_packed.len());
        let mut b_vv_row = Vec::with_capacity(vv_packed.len());
        for (rv, cm, rm) in vv_packed {
            ranks_vv.push(rv);
            b_vv_col.push(cm);
            b_vv_row.push(rm);
        }

        Self {
            orbs,
            core_indices,
            virt_indices,
            k_max,
            virt_by_kap,
            virt_pos_by_kap,
            core_by_kap,
            ranks,
            ranks_vv,
            b_tensors,
            b_vv_col,
            b_vv_row,
            z_e1,
            signed_k1: None,
        }
    }

    #[inline]
    pub fn n_orb(&self) -> usize {
        self.orbs.len()
    }

    /// Look up the lowest virtual orbital index in channel `kappa`.
    pub fn lowest_valence_idx(&self, kappa: i32) -> Option<usize> {
        self.virt_by_kap.get(&kappa)?.first().copied()
    }

    /// Bare reduced E1 dipole `<p || r C^(1) || q>`.
    #[inline]
    pub fn z_e1(&self, p: usize, q: usize) -> f64 {
        self.z_e1[p * self.orbs.len() + q]
    }

    /// Attach or clear an opt-in signed rank-one two-body channel (e.g. `lambda * p_i . p_j`).
    /// A zero-coupling channel is cleared so unperturbed (`lambda == 0`) solves execute unchanged.
    pub fn with_signed_k1(
        &mut self,
        signed: Option<crate::dcb::sms::SignedRankOneChannel>,
    ) -> anyhow::Result<()> {
        if let Some(term) = signed {
            anyhow::ensure!(term.coupling.is_finite(), "nonfinite signed rank-one coupling");
            anyhow::ensure!(
                term.n_orb == self.orbs.len(),
                "SignedRankOneChannel orbital count {} != CoulombSpace orbital count {}",
                term.n_orb,
                self.orbs.len()
            );
            self.signed_k1 = (!term.is_zero()).then_some(term);
        } else {
            self.signed_k1 = None;
        }
        Ok(())
    }

    /// Return this canonical `CoulombSpace` augmented with `lambda * sum_{i < j} p_i . p_j`.
    /// When `lambda == 0.0`, the space is returned unchanged with no signed channel attached.
    pub fn with_sms(mut self, df: &DiracFockAtom, lambda: f64) -> anyhow::Result<Self> {
        anyhow::ensure!(lambda.is_finite(), "nonfinite SMS coupling");
        if lambda == 0.0 {
            self.signed_k1 = None;
            return Ok(self);
        }
        let op = crate::dcb::sms::NonrelSmsOperator::from_coulomb_space(df, &self, lambda)
            .ok_or_else(|| {
                anyhow::anyhow!("SMS requires canonical orbitals matching DiracFockAtom")
            })?;
        self.with_signed_k1(Some(op.channel().clone()))?;
        Ok(self)
    }

    /// Borrow the active signed rank-one channel, if any.
    #[inline]
    pub fn signed_k1(&self) -> Option<&crate::dcb::sms::SignedRankOneChannel> {
        self.signed_k1.as_ref()
    }

    /// Exact reduced multipole Coulomb integral `X_k(a b; c d) = (-1)^k <a||C^k||c><b||C^k||d> R^k(ab;cd)`
    /// plus any attached signed rank-one channel at `k == 1`.
    #[inline]
    pub fn x_k(&self, k: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let mut val = if k < self.b_tensors.len() {
            let n_orb = self.orbs.len();
            if let (Some(bac), Some(bbd)) =
                (&self.b_tensors[k][a * n_orb + c], &self.b_tensors[k][b * n_orb + d])
            {
                let mut dot = 0.0;
                for (x, y) in bac.iter().zip(bbd.iter()) {
                    dot += x * y;
                }
                phase_int(k as i32) * dot
            } else {
                0.0
            }
        } else {
            0.0
        };
        if k == 1 {
            if let Some(term) = &self.signed_k1 {
                val += term.x_k(1, a, b, c, d);
            }
        }
        val
    }

    /// Exact antisymmetrized reduced multipole Coulomb integral:
    /// `X_tilde_k(a b; c d) = X_k(a b; c d) + (2k + 1) sum_{k'} {j_a j_c k; j_b j_d k'} X_{k'}(a b; d c)`.
    pub fn x_tilde_k(&self, k: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let mut val = self.x_k(k, a, b, c, d);
        let oa = &self.orbs[a];
        let ob = &self.orbs[b];
        let oc = &self.orbs[c];
        let od = &self.orbs[d];
        let k_lim =
            self.b_tensors.len().saturating_sub(1).max(usize::from(self.signed_k1.is_some()));
        let k_lo = oa.l.abs_diff(od.l).max(ob.l.abs_diff(oc.l));
        let k_hi = (oa.l + od.l).min(ob.l + oc.l).min(k_lim);
        let two_k_p1 = (2 * k + 1) as f64;
        for kp in k_lo..=k_hi {
            if !(oa.l + od.l + kp).is_multiple_of(2) || !(ob.l + oc.l + kp).is_multiple_of(2) {
                continue;
            }
            let w6 = wigner6j(oa.j, oc.j, k as f64, ob.j, od.j, kp as f64);
            if w6 == 0.0 {
                continue;
            }
            val += two_k_p1 * w6 * self.x_k(kp, a, b, d, c);
        }
        val
    }

    /// Reduced multipole integral `X_k(a b; c d)` augmented with an opt-in signed rank-one
    /// channel kept strictly separate from positive-definite `b_tensors`.
    ///
    /// When `signed` is `None` or has `coupling == 0.0`, returns [`Self::x_k`] unchanged.
    #[inline]
    pub fn x_k_with_signed(
        &self,
        signed: Option<&crate::dcb::sms::SignedRankOneChannel>,
        k: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> f64 {
        let base = self.x_k(k, a, b, c, d);
        let Some(term) = signed else {
            return base;
        };
        assert_eq!(
            term.n_orb,
            self.orbs.len(),
            "SignedRankOneChannel orbital count {} != CoulombSpace orbital count {}",
            term.n_orb,
            self.orbs.len()
        );
        if k != 1 || term.is_zero() {
            return base;
        }
        base + term.x_k(1, a, b, c, d)
    }

    /// Antisymmetrized reduced multipole integral `X_tilde_k(a b; c d)` augmented with an opt-in
    /// signed rank-one channel.
    ///
    /// When `signed` is `None` or has `coupling == 0.0`, returns [`Self::x_tilde_k`] unchanged.
    pub fn x_tilde_k_with_signed(
        &self,
        signed: Option<&crate::dcb::sms::SignedRankOneChannel>,
        k: usize,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
    ) -> f64 {
        let base = self.x_tilde_k(k, a, b, c, d);
        let Some(term) = signed else {
            return base;
        };
        assert_eq!(
            term.n_orb,
            self.orbs.len(),
            "SignedRankOneChannel orbital count {} != CoulombSpace orbital count {}",
            term.n_orb,
            self.orbs.len()
        );
        if term.is_zero() {
            return base;
        }
        let mut val = base + term.x_k(k, a, b, c, d);
        let x1_ex = term.x_k(1, a, b, d, c);
        if x1_ex != 0.0 {
            let oa = &self.orbs[a];
            let ob = &self.orbs[b];
            let oc = &self.orbs[c];
            let od = &self.orbs[d];
            let w6 = wigner6j(oa.j, oc.j, k as f64, ob.j, od.j, 1.0);
            if w6 != 0.0 {
                val += ((2 * k + 1) as f64) * w6 * x1_ex;
            }
        }
        val
    }

    /// Allowed `k` range for `(p, q)` pairing (`|j_p - j_q| <= k <= j_p + j_q`, `l_p + l_q + k` even).
    #[inline]
    pub fn k_allowed(&self, k: usize, p: usize, q: usize) -> bool {
        if k >= self.b_tensors.len() {
            return false;
        }
        let n_orb = self.orbs.len();
        self.b_tensors[k][p * n_orb + q].is_some()
    }

    /// Access low-rank factor `B^{(k)}_{p q}` directly (`None` if angular-forbidden).
    #[inline]
    pub fn b_factor(&self, k: usize, p: usize, q: usize) -> Option<&[f64]> {
        if k >= self.b_tensors.len() {
            return None;
        }
        self.b_tensors[k][p * self.orbs.len() + q].as_deref()
    }

    #[inline]
    pub fn rank(&self, k: usize) -> usize {
        self.ranks.get(k).copied().unwrap_or(0)
    }

    /// Highest bare Coulomb multipole in this space. Exchange recoupling can
    /// produce amplitudes up to the separate, larger `k_max`.
    pub(crate) fn max_coulomb_multipole(&self) -> usize {
        self.b_tensors.len().saturating_sub(1)
    }
}

/// Dense storage for reduced doubles `rho_k(m, n, h1, h2)` indexed by `(k, h1_pos, h2_pos, m_pos, n_pos)`.
///
/// For core doubles `T_2`: `h1, h2 in core_indices` (`n_h1 = n_h2 = n_core`).
/// For valence doubles `S_{2v}`: `h1 = v` (`n_h1 = 1`), `h2 in core_indices` (`n_h2 = n_core`).
#[derive(Debug, Clone)]
pub struct DoublesTensor {
    pub k_max: usize,
    pub n_h1: usize,
    pub n_h2: usize,
    pub n_v: usize,
    /// Flat array `data[((((k * n_h1 + i1) * n_h2 + i2) * n_v + im) * n_v + in_)]`.
    pub data: Vec<f64>,
}

impl DoublesTensor {
    pub fn zeros(k_max: usize, n_h1: usize, n_h2: usize, n_v: usize) -> Self {
        Self { k_max, n_h1, n_h2, n_v, data: vec![0.0; (k_max + 1) * n_h1 * n_h2 * n_v * n_v] }
    }

    #[inline]
    pub(super) fn idx(&self, k: usize, i1: usize, i2: usize, im: usize, in_: usize) -> usize {
        ((((k * self.n_h1 + i1) * self.n_h2 + i2) * self.n_v + im) * self.n_v) + in_
    }

    #[inline]
    pub fn get(&self, k: usize, i1: usize, i2: usize, im: usize, in_: usize) -> f64 {
        self.data[self.idx(k, i1, i2, im, in_)]
    }

    #[inline]
    pub fn set(&mut self, k: usize, i1: usize, i2: usize, im: usize, in_: usize, val: f64) {
        let idx = self.idx(k, i1, i2, im, in_);
        self.data[idx] = val;
    }

    #[inline]
    pub fn add(&mut self, k: usize, i1: usize, i2: usize, im: usize, in_: usize, val: f64) {
        let idx = self.idx(k, i1, i2, im, in_);
        self.data[idx] += val;
    }
}

/// Compact parity- and triangle-blocked particle-hole interaction operator for rank `k` and parity `0/1`.
#[derive(Debug, Clone)]
pub(crate) struct PhBlock {
    /// Active `(i_core, i_virt)` pairs matching `|j_v - j_c| <= k <= j_v + j_c` and `(l_v + l_c) % 2 == parity`.
    pub(super) rows: Vec<(usize, usize)>,
    /// Lookup `row_of[i_core * nv + i_virt] -> compact index` (`usize::MAX` if inactive).
    pub(in crate::dcb) row_of: Vec<usize>,
    /// Compact `n_act x n_act` PH matrix `(-1)^{j_c+j_r+k+1}/(2k+1) * X_tilde_k(m, c; a, r)`.
    pub(in crate::dcb) mat: Mat<f64>,
}

impl PhBlock {
    /// Active (core radial position, virtual radial position) labels in matrix order.
    pub(crate) fn rows(&self) -> &[(usize, usize)] {
        &self.rows
    }

    /// Index by core position times the number of virtuals plus virtual position.
    pub(crate) fn row_of(&self) -> &[usize] {
        &self.row_of
    }

    pub(crate) fn mat(&self) -> &Mat<f64> {
        &self.mat
    }
}

/// Converged core LCCSD amplitudes `T = T_1 + T_2`.
#[derive(Debug, Clone)]
pub struct LccsdCore {
    /// Core singles `rho_ma` stored as `[i_a * n_v + i_m]` (nonzero only when `kappa_m == kappa_a`).
    pub t1: Vec<f64>,
    /// Core doubles `rho_k(m, n, a, b)`.
    pub t2: DoublesTensor,
    /// Antisymmetrized core doubles `rho_tilde_k(m, n, a, b)`.
    pub t2_tilde: DoublesTensor,
    /// Cached parity+triangle-blocked PH ring operator `x_tilde_ph[k][parity]` reused by valence solves.
    pub(crate) x_tilde_ph: Vec<[PhBlock; 2]>,
    pub iterations: usize,
    pub final_residual: f64,
}

/// $T_1$-transformed low-rank Coulomb factors $\tilde{B}^{(k)}(\tilde{p}_{\text{bra}}, \tilde{q}_{\text{ket}})$
/// implementing the similarity-transformed two-electron operator $\tilde{H} = e^{-T_1} H_N e^{T_1}$:
/// bra virtuals are dressed as $\tilde{m} = m - \sum_c t_m^c c$ and ket core holes as
/// $\tilde{a} = a + \sum_r t_r^a r$ (preserving Dirac $\kappa$ exactly).
#[derive(Debug, Clone)]
pub(crate) struct T1CoulombFactors {
    pub(super) n_orb: usize,
    pub(super) b_t1: Vec<Vec<Option<Vec<f64>>>>,
    pub(super) b_vv_col: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    pub(super) b_vv_row: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    pub(super) signed_k1: Option<crate::dcb::sms::SignedRankOneChannel>,
}

/// Converged core similarity-transformed Hamiltonian $\bar{H} = e^{-T} H_N e^T$ intermediates
/// shared across all valence EA-CCSD / `CCSDvT` channels.
#[derive(Debug, Clone)]
pub struct CcsdHBar {
    pub(crate) reference_key: u64,
    pub(crate) convergence_tolerance: f64,
    /// Core-virt 1-body intermediate $\bar{F}_{ar}$ (`nc * nv`, nonzero only for $\kappa_a = \kappa_r$).
    pub f_ar: Vec<f64>,
    /// Virt-virt 1-body correlation intermediate $\bar{F}_{mr}$ (`nv * nv`, excluding $\varepsilon_m \delta_{mr}$).
    pub f_mr_bar: Vec<f64>,
    /// Core-core 1-body correlation intermediate $\bar{F}_{ca}$ (`nc * nc`, excluding $\varepsilon_a \delta_{ca}$).
    pub f_ca_bar: Vec<f64>,
    /// Full dressed PH vertex $\bar{W}_{mcar}$ in compact `PhBlock` representation (`1 * T_2` coefficient).
    pub(crate) w_ph_bar: Vec<[PhBlock; 2]>,
    /// Converged $T_1$-transformed low-rank Coulomb factors for valence EA-CCSD.
    pub(crate) t1_coul: T1CoulombFactors,
}

/// Converged nonlinear closed-core relativistic CCSD solution (`T = T_1 + T_2`) plus $\bar{H}$ intermediates.
#[derive(Debug, Clone)]
pub struct CcsdCore {
    pub core: LccsdCore,
    pub hbar: CcsdHBar,
    /// Exact closed-core CCSD correlation energy `E_corr = <0 | H_N e^T | 0>` (Ha).
    pub e_corr_core_au: f64,
}

impl CcsdCore {
    /// Whether the nonlinear amplitude residual met the tolerance used by the solver.
    pub fn is_converged(&self) -> bool {
        self.core.iterations > 0
            && residual_converged(self.core.final_residual, self.hbar.convergence_tolerance)
    }
}

/// Converged valence LCCSD amplitudes `S_v = S_{1v} + S_{2v}` and correlation energy `delta_e_v`.
#[derive(Debug, Clone)]
pub struct LccsdValence {
    /// Active orbital index of valence state `v` inside `CoulombSpace::orbs`.
    pub v_idx: usize,
    /// Position of `v` inside `CoulombSpace::virt_indices`.
    pub v_pos: usize,
    /// Converged valence correlation energy `delta E_v` in Hartrees (`E_tot = eps_v + delta E_v`).
    pub delta_e_au: f64,
    /// All-order perturbative valence triple (`SDpT`) correction `Delta E_v^{(S_3)}` (Ha):
    /// exact Hermitian partner `<S_{2v} | W_N | T_2>` of the `T_2 -> S_{2v}` coupling (`HH + PH1`),
    /// restoring complete 3rd-order MBPT (`E^{(3)}`) on top of linearized `SD`.
    pub delta_e_pt_au: f64,
    /// Valence singles `rho_{m v}` indexed by `i_m in 0..n_v` (`s1[v_pos] == 0.0`).
    pub s1: Vec<f64>,
    /// Valence doubles `rho_k(m, n, v, a)` (`n_h1 = 1, n_h2 = n_core`).
    pub s2: DoublesTensor,
    /// Antisymmetrized valence doubles `rho_tilde_k(m, n, v, a)`.
    pub s2_tilde: DoublesTensor,
    /// Linked valence normalization `N_v = <Phi_v | A_v^dagger A_v | Phi_v>_{val, conn}`.
    pub norm_n_v: f64,
    pub iterations: usize,
    pub final_residual: f64,
}
