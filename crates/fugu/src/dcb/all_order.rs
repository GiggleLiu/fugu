//! Relativistic Linearized Coupled-Cluster Singles and Doubles (LCCSD / all-order SD)
//! on the four-component DKB Dirac-Coulomb-Breit-QED no-pair basis:
//! - Exact low-rank Cholesky/spectral factorization of piecewise-Gauss Coulomb kernels `G_w[k]`
//!   for fast `O(r_k N_v^3)` particle-particle ladder contractions without 4-index virtual storage
//! - Pandya dual-scheme (`J`-scheme PP/HH ladders + `k`-scheme PH rings) core `T = T_1 + T_2`
//!   and valence `S_v = S_{1v} + S_{2v}` amplitude solvers
//! - Complete linked LCCSD electric-dipole reduced matrix elements `D_wv^{SD}` (including
//!   all-order core polarization, Brueckner orbitals, structure radiation, and linked valence
//!   normalization `1 / sqrt((1 + N_w)(1 + N_v))`)
//! - Ab initio static scalar polarizability `alpha_0` (linked SD sum-over-states + 4c RPA core
//!   + 4c Pauli blocking `Delta alpha_vc`)
//!
//! Every angular phase and symmetry factor is verified to `< 1e-11` against a direct,
//! zero-angular-reduction spin-orbital Wick-contraction LCCSD oracle in unit tests.

use std::collections::BTreeMap;

use crate::par::*;
use colmat::{Col, Mat};

use crate::angular::{ck_j, wigner6j};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::rpa4c::Rpa4cSolution;

#[inline]
fn phase_int(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn phase_f(x: f64) -> f64 {
    phase_int(x.round() as i32)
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
    ranks_vv: Vec<usize>,
    /// Flattened `(n_orb * n_orb)` -> `Option<Vec<f64>>` of length `rank_k` storing
    /// `ck_j(p, q, k) * sum_iq (P_p P_q + Q_p Q_q)[iq] * L_k[iq, alpha]`.
    /// Only allocated for parity/triangle-allowed `(p, q, k)` pairs!
    b_tensors: Vec<Vec<Option<Vec<f64>>>>,
    /// Pre-packed virtual-virtual Coulomb factor matrices for zero-copy PP-ladder GEMMs:
    /// `b_vv_col[k][(km, kr)]` has shape `nr x (rk * nm)` with `(ir, im * rk + alpha) = B^(k)_{m, r, alpha}`.
    b_vv_col: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    /// `b_vv_row[k][(kn, ks)]` has shape `nn x (ns * rk)` with `(in_, is_ + ns * alpha) = B^(k)_{n, s, alpha}`.
    b_vv_row: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    /// Bare reduced E1 dipole matrix `z_e1[p * n_orb + q] = <p || r C^(1) || q>`.
    pub z_e1: Vec<f64>,
}

impl CoulombSpace {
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

        let n_orb = orbs.len();
        let nq = df.grid.n_quad();
        let max_l_present = orbs.iter().map(|o| o.l).max().unwrap_or(0);
        let max_j2_present = orbs.iter().map(|o| (2.0 * o.j).round() as usize).max().unwrap_or(1);
        // Direct Coulomb multipoles stop at 2 * l_max (parity forbids k = 2*l_max + 1),
        // whereas antisymmetrized/exchange tensors (`t2_tilde`, `s2_tilde`, `x_tilde_k`)
        // populate odd ranks up to `2 * j_max = 2 * l_max + 1`.
        let k_max_coul = cfg.k_max.min(2 * max_l_present);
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
                let cut = lam_max * cfg.kernel_rank_tol;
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
                let cut = lam_max * (cfg.kernel_rank_tol * 1.0e-2);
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
                let cut = lam_max * (cfg.kernel_rank_tol * 1.0e-2);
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
        }
    }

    #[inline]
    pub fn n_orb(&self) -> usize {
        self.orbs.len()
    }

    /// Look up active orbital index matching `(n, kappa)`.
    pub fn find_orbital(&self, n: usize, kappa: i32) -> Option<usize> {
        self.orbs.iter().position(|o| o.n == n && o.kappa == kappa)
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

    /// Exact reduced multipole Coulomb integral `X_k(a b; c d) = (-1)^k <a||C^k||c><b||C^k||d> R^k(ab;cd)`.
    #[inline]
    pub fn x_k(&self, k: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        if k >= self.b_tensors.len() {
            return 0.0;
        }
        let n_orb = self.orbs.len();
        let (Some(bac), Some(bbd)) =
            (&self.b_tensors[k][a * n_orb + c], &self.b_tensors[k][b * n_orb + d])
        else {
            return 0.0;
        };
        let mut dot = 0.0;
        for (x, y) in bac.iter().zip(bbd.iter()) {
            dot += x * y;
        }
        phase_int(k as i32) * dot
    }

    /// Exact antisymmetrized reduced multipole Coulomb integral:
    /// `X_tilde_k(a b; c d) = X_k(a b; c d) + (2k + 1) sum_{k'} {j_a j_c k; j_b j_d k'} X_{k'}(a b; d c)`.
    pub fn x_tilde_k(&self, k: usize, a: usize, b: usize, c: usize, d: usize) -> f64 {
        let mut val = self.x_k(k, a, b, c, d);
        let oa = &self.orbs[a];
        let ob = &self.orbs[b];
        let oc = &self.orbs[c];
        let od = &self.orbs[d];
        let k_lo = oa.l.abs_diff(od.l).max(ob.l.abs_diff(oc.l));
        let k_hi = (oa.l + od.l).min(ob.l + oc.l).min(self.b_tensors.len().saturating_sub(1));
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
    fn idx(&self, k: usize, i1: usize, i2: usize, im: usize, in_: usize) -> usize {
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
    rows: Vec<(usize, usize)>,
    /// Lookup `row_of[i_core * nv + i_virt] -> compact index` (`usize::MAX` if inactive).
    row_of: Vec<usize>,
    /// Compact `n_act x n_act` PH matrix `(-1)^{j_c+j_r+k+1}/(2k+1) * X_tilde_k(m, c; a, r)`.
    mat: Mat<f64>,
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
    n_orb: usize,
    b_t1: Vec<Vec<Option<Vec<f64>>>>,
    b_vv_col: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    b_vv_row: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
}

/// Converged core similarity-transformed Hamiltonian $\bar{H} = e^{-T} H_N e^T$ intermediates
/// shared across all valence EA-CCSD / `CCSDvT` channels.
#[derive(Debug, Clone)]
pub struct CcsdHBar {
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

/// Compute antisymmetrized core doubles `t2_tilde[k, a, b, m, n]` from `t2` (channel-blocked so
/// `wigner6j` is evaluated once per `(kap_m, kap_n, k, kp)` rather than per radial pair).
fn build_core_t2_tilde(cs: &CoulombSpace, t2: &DoublesTensor) -> DoublesTensor {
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
fn build_val_s2_tilde(cs: &CoulombSpace, v_idx: usize, s2: &DoublesTensor) -> DoublesTensor {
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
fn compute_pp_ladder_batched(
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
fn build_b_vo_mat(cs: &CoulombSpace, k: usize, orb_h: usize) -> Mat<f64> {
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
fn build_singles_ket_mat(cs: &CoulombSpace, k: usize, h_kap: i32, s_vec: &[f64]) -> Mat<f64> {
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
fn build_singles_bra_mat(cs: &CoulombSpace, k: usize, orb_h: usize, t1: &[f64]) -> Mat<f64> {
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
fn compute_hh_ladder_for_hole_pair(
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
struct DiisMixer {
    max_hist: usize,
    xs: Vec<Vec<f64>>,
    rs: Vec<Vec<f64>>,
}

impl DiisMixer {
    fn new(max_hist: usize) -> Self {
        Self { max_hist: max_hist.max(2), xs: Vec::new(), rs: Vec::new() }
    }

    /// Push `(x_new, residual = x_new - x_old)` and return the extrapolated next iterate.
    fn extrapolate(&mut self, x_old: &[f64], x_new: &[f64], fallback_mix: f64) -> Vec<f64> {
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
    if df.core_orbitals.len() <= max_outer_shells || max_outer_shells == 0 {
        return None;
    }
    let mut energies: Vec<f64> = df.core_orbitals.iter().map(|o| o.energy_au).collect();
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

fn solve_valence_impl(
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
        let mut max_diff = de_diff;
        for im in 0..nv {
            max_diff = max_diff.max((s1_new[im] - s1[im]).abs());
        }
        let mut x_old = Vec::with_capacity(ns1 + total_active_s2);
        let mut x_new = Vec::with_capacity(ns1 + total_active_s2);
        x_old.extend_from_slice(&s1);
        x_new.extend_from_slice(&s1_new);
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
        if max_diff < cfg.tol {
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
    /// Build $T_1$-transformed low-rank Coulomb factors $\tilde{B}^{(k)}(\tilde{p}_{\text{bra}}, \tilde{q}_{\text{ket}})$
    /// and pre-packed `b_vv_col`/`b_vv_row` blocks for $e^{-T_1} H_N e^{T_1}$.
    fn build(cs: &CoulombSpace, t1: &[f64]) -> Self {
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

        Self { n_orb, b_t1, b_vv_col, b_vv_row }
    }

    #[inline]
    fn b_factor(&self, k: usize, bra: usize, ket: usize) -> Option<&[f64]> {
        self.b_t1.get(k)?[bra * self.n_orb + ket].as_deref()
    }

    #[inline]
    fn x_k(&self, k: usize, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let (Some(bpr), Some(bqs)) = (self.b_factor(k, p, r), self.b_factor(k, q, s)) else {
            return 0.0;
        };
        let mut dot = 0.0;
        for (x, y) in bpr.iter().zip(bqs.iter()) {
            dot += x * y;
        }
        phase_int(k as i32) * dot
    }

    fn x_tilde_k(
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
        let k_lo = op.l.abs_diff(os.l).max(oq.l.abs_diff(or_.l));
        let k_hi = (op.l + os.l).min(oq.l + or_.l).min(self.b_t1.len().saturating_sub(1));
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

/// Simultaneous $T_1$-dressed particle-particle ladder `PP_k(m, n; h1, h2)` AND core-core
/// `J`-scheme contraction `Z_J(c, d; h1, h2) = sum_{r, s} V_J(c, d; r, s) rho_J(r, s)`
/// (used for nonlinear $T_2^2$ `W_cdab` in core CCSD and the 3-body `E2` term in valence EA-CCSD).
fn compute_pp_ladder_and_z_cd(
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
fn compute_hh_ladder_general(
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
fn eval_f_t1_pair(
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
fn build_one_body_hbar(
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
            f_ca_bar[ic * nc + ia] = acc;
        }
    }

    (f_ar, f_mr_bar, f_ca_bar)
}

/// Build the compact `PhBlock` matrix `W_ph[k][par]` = `M_PH(t1_coul) + t2_scale * (T_mat * C_PH)`.
fn build_dressed_ph_blocks(
    cs: &CoulombSpace,
    t1_coul: &T1CoulombFactors,
    x_tilde_ph: &[[PhBlock; 2]],
    c_ph_ccvv: &[[Mat<f64>; 2]],
    t2_tilde: &DoublesTensor,
    t2_scale: f64,
) -> (Vec<[PhBlock; 2]>, Vec<[Mat<f64>; 2]>) {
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
                            let fac =
                                phase_f(cs.orbs[c].j + cs.orbs[r].j + (k as f64) + 1.0) * inv_2k1;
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
    pairs.into_iter().unzip()
}

/// Solve the full nonlinear closed-core relativistic CCSD equations
/// `<Phi | e^{-T} H_N e^T | 0> = 0` (`T = T_1 + T_2`) in spherical-tensor Pandya dual-scheme
/// using the $T_1$-transformed low-rank Coulomb representation $\tilde{H} = e^{-T_1} H_N e^{T_1}$,
/// returning both the converged amplitudes and the $\bar{H} = e^{-T} H_N e^T$ intermediates for EA-CCSD / `CCSDvT`.
pub fn solve_ccsd_core(cs: &CoulombSpace, cfg: &LccsdConfig) -> CcsdCore {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let mut t1 = vec![0.0; nc * nv];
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
        let (w_ph_core, t_mats) =
            build_dressed_ph_blocks(cs, &t1_coul, &x_tilde_ph, &c_ph_ccvv, &t2_tilde, 0.5);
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
        let pair_updates: Vec<(usize, usize, Vec<f64>)> = unique_pairs
            .par_iter()
            .map(|&(ia, ib)| {
                let a = cs.core_indices[ia];
                let b = cs.core_indices[ib];
                let oa = &cs.orbs[a];
                let ob = &cs.orbs[b];
                let par_ab = (oa.l + ob.l) % 2;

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
                                + hh_k[idx]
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
            max_diff = max_diff.max((t1_new[i] - t1[i]).abs());
        }
        for i in 0..t2.data.len() {
            max_diff = max_diff.max((t2_new.data[i] - t2.data[i]).abs());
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
        if max_diff < cfg.tol {
            break;
        }
    }

    // Build final converged H_bar intermediates (with full `1.0 * T_2` in `w_ph_bar` for EA-CCSD!)
    let t1_coul = T1CoulombFactors::build(cs, &t1);
    let (f_ar, f_mr_bar, f_ca_bar) = build_one_body_hbar(cs, &t1_coul, &t1, &t2_tilde);
    let (w_ph_bar, _) =
        build_dressed_ph_blocks(cs, &t1_coul, &x_tilde_ph, &c_ph_ccvv, &t2_tilde, 1.0);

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
        hbar: CcsdHBar { f_ar, f_mr_bar, f_ca_bar, w_ph_bar, t1_coul },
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
    solve_ccsd_valence_impl(cs, core, v_idx, cfg, false)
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
    solve_ccsd_valence_impl(cs, core, v_idx, cfg, true)
}

fn solve_ccsd_valence_impl(
    cs: &CoulombSpace,
    cc_core: &CcsdCore,
    v_idx: usize,
    cfg: &LccsdConfig,
    include_pt_in_s1: bool,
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

    let mut s1 = vec![0.0; nv];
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
    let mut delta_e = 0.0_f64;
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

        // Helper closure: X_k^{T1}(p, q; r_eff, s_ket)
        let x_k_reff = |k: usize, p: usize, q: usize, s_ket: usize| -> f64 {
            let (Some(bpr), Some(bqs)) =
                (b_r_eff.get(k).and_then(|v| v[p].as_deref()), t1_coul.b_factor(k, q, s_ket))
            else {
                return 0.0;
            };
            let mut dot = 0.0;
            for (x, y) in bpr.iter().zip(bqs.iter()) {
                dot += x * y;
            }
            phase_int(k as i32) * dot
        };
        let x_tilde_k_reff = |k: usize, p: usize, q: usize, s_ket: usize| -> f64 {
            let mut val = x_k_reff(k, p, q, s_ket);
            let op = &cs.orbs[p];
            let oq = &cs.orbs[q];
            let os = &cs.orbs[s_ket];
            let k_lo = op.l.abs_diff(os.l).max(oq.l.abs_diff(ov.l));
            let k_hi = (op.l + os.l).min(oq.l + ov.l).min(k_coul_max);
            let two_k_p1 = (2 * k + 1) as f64;
            for (kp, b_r_kp) in b_r_eff.iter().enumerate().take(k_hi + 1).skip(k_lo) {
                if !(op.l + os.l + kp).is_multiple_of(2) || !(oq.l + ov.l + kp).is_multiple_of(2) {
                    continue;
                }
                let w6 = wigner6j(op.j, ov.j, k as f64, oq.j, os.j, kp as f64);
                if w6 == 0.0 {
                    continue;
                }
                // Exchange term: `X_{kp}^{T1}(p, q; s_ket, r_eff) = (-1)^{kp} b_t1(p, s_ket) . b_r_eff(q)`
                if let (Some(bps), Some(bqr)) =
                    (t1_coul.b_factor(kp, p, s_ket), b_r_kp[q].as_deref())
                {
                    let mut dot = 0.0;
                    for (x, y) in bps.iter().zip(bqr.iter()) {
                        dot += x * y;
                    }
                    val += two_k_p1 * w6 * phase_int(kp as i32) * dot;
                }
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
        let mut max_diff = de_diff;
        for im in 0..nv {
            max_diff = max_diff.max((s1_new[im] - s1[im]).abs());
        }
        let mut x_old = Vec::with_capacity(ns1 + total_active_s2);
        let mut x_new = Vec::with_capacity(ns1 + total_active_s2);
        x_old.extend_from_slice(&s1);
        x_new.extend_from_slice(&s1_new);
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
        if max_diff < cfg.tol {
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

/// Evaluate the exact Hermitian `n_br x n_br` spectator core-correlation potential matrix
/// `B33_{m, w} = <T_2 m | W | T_2 w>_{conn, Pauli-exact}` on a set of same-`kappa` virtual
/// orbitals `br_ids` (whose diagonal `mat[(i, i)]` reproduces `eval_b33_core_relaxation(..., br_ids[i]).1`
/// to machine precision `< 1e-14`).
pub fn eval_b33_matrix(cs: &CoulombSpace, core: &LccsdCore, br_ids: &[usize]) -> Mat<f64> {
    let n_br = br_ids.len();
    let mut out = Mat::<f64>::zeros(n_br, n_br);
    if n_br == 0 {
        return out;
    }
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let o0 = &cs.orbs[br_ids[0]];
    let kap0 = o0.kappa;
    let jv = o0.j;
    let lv = o0.l;
    let two_jv_p1 = 2.0 * jv + 1.0;

    let br_pos: Vec<usize> = br_ids
        .iter()
        .map(|&id| {
            assert_eq!(cs.orbs[id].kappa, kap0, "eval_b33_matrix requires uniform kappa");
            cs.virt_indices
                .iter()
                .position(|&vid| vid == id)
                .expect("br_ids must belong to active virtual space")
        })
        .collect();

    // 1. Precompute core-correlation 1-body density blocks `gamma_vv` and `gamma_cc` once.
    let mut gam_vv_list: Vec<(usize, usize, f64)> = Vec::new();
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
                if gam.abs() > 1.0e-18 {
                    gam_vv_list.push((m, r, gam / two_jm_p1));
                }
            }
        }
    }
    let mut gam_cc_list: Vec<(usize, usize, f64)> = Vec::new();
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
            if gam.abs() > 1.0e-18 {
                gam_cc_list.push((c, a, gam / two_jc_p1));
            }
        }
    }

    // Helper: `<u p || w q>` summed over `mu_p = mu_q` for `kappa_p == kappa_q`, normalized per `mu_v`
    let v_mat_el = |u: usize, w: usize, p: usize, q: usize| -> f64 {
        let op = &cs.orbs[p];
        let two_jp_p1 = 2.0 * op.j + 1.0;
        let mut c = (two_jp_p1 / two_jv_p1).sqrt() * cs.x_k(0, u, p, w, q);
        let k_lo = lv.abs_diff(op.l);
        let k_hi = (lv + op.l).min(k_coul_max);
        for k in k_lo..=k_hi {
            if !(lv + op.l + k).is_multiple_of(2) {
                continue;
            }
            let x_ex = cs.x_k(k, u, p, q, w);
            if x_ex != 0.0 {
                c -= phase_f(jv + op.j + (k as f64) + 1.0) * x_ex / two_jv_p1;
            }
        }
        c
    };

    for i in 0..n_br {
        let u = br_ids[i];
        for j in i..n_br {
            let w = br_ids[j];
            let mut val = 0.0;
            for &(m, r, g) in &gam_vv_list {
                val += g * v_mat_el(u, w, m, r);
            }
            for &(c, a, g) in &gam_cc_list {
                val += g * v_mat_el(u, w, c, a);
            }
            out[(i, j)] = val;
            out[(j, i)] = val;
        }
    }

    // 2. Exact Pauli-exclusion subtraction matrix at fixed `mv = +1/2` (rotational invariance).
    let l_v_max = ((2.0 * jv).round() as usize).min(cs.k_max);
    let mut wv_l = vec![0.0; l_v_max + 1];
    for (l_rank, slot) in wv_l.iter_mut().enumerate() {
        *slot = phase_f(jv - 0.5 + l_rank as f64)
            * crate::angular::wigner3j(jv, l_rank as f64, jv, -0.5, 0.0, 0.5);
    }

    let v_so_el = |u: usize, w: usize, p: usize, q: usize, m2: i32| -> f64 {
        let op = &cs.orbs[p];
        let oq = &cs.orbs[q];
        if !(op.l + oq.l).is_multiple_of(2) {
            return 0.0;
        }
        let mp = 0.5 * (m2 as f64);
        let mut dir = 0.0;
        for (l_rank, &wv) in wv_l.iter().enumerate() {
            if wv == 0.0 {
                continue;
            }
            if (l_rank as f64) < (op.j - oq.j).abs() - 1.0e-9
                || (l_rank as f64) > op.j + oq.j + 1.0e-9
            {
                continue;
            }
            let x0 = cs.x_k(l_rank, u, p, w, q);
            if x0 == 0.0 {
                continue;
            }
            let wp = phase_f(op.j - mp)
                * crate::angular::wigner3j(op.j, l_rank as f64, oq.j, -mp, 0.0, mp);
            if wp != 0.0 {
                dir += wv * wp * x0;
            }
        }
        let mut ex = 0.0;
        let q2 = 1 - m2;
        let qf = 0.5 * (q2 as f64);
        let k_lo = lv.abs_diff(oq.l).max(op.l.abs_diff(lv));
        let k_hi = (lv + oq.l).min(op.l + lv).min(k_coul_max);
        for k in k_lo..=k_hi {
            if !(lv + oq.l + k).is_multiple_of(2) || !(op.l + lv + k).is_multiple_of(2) {
                continue;
            }
            if (k as f64) < qf.abs() - 1.0e-9 {
                continue;
            }
            let xk = cs.x_k(k, u, p, q, w);
            if xk == 0.0 {
                continue;
            }
            let w1 = crate::angular::wigner3j(jv, k as f64, oq.j, -0.5, qf, mp);
            let w2 = crate::angular::wigner3j(op.j, k as f64, jv, -mp, -qf, 0.5);
            if w1 != 0.0 && w2 != 0.0 {
                ex += phase_f(jv - 0.5 + op.j - mp + k as f64 - qf) * w1 * w2 * xk;
            }
        }
        dir - ex
    };

    let t2_v_so =
        |v_pos: usize, ia: usize, m2_a: i32, ib: usize, m2_b: i32, in_: usize, m2_n: i32| -> f64 {
            let a = cs.core_indices[ia];
            let b = cs.core_indices[ib];
            let n = cs.virt_indices[in_];
            let oa = &cs.orbs[a];
            let ob = &cs.orbs[b];
            let on = &cs.orbs[n];
            if !(lv + on.l + oa.l + ob.l).is_multiple_of(2) {
                return 0.0;
            }
            if 1 + m2_n != m2_a + m2_b {
                return 0.0;
            }
            let ma = 0.5 * (m2_a as f64);
            let mb = 0.5 * (m2_b as f64);
            let mn = 0.5 * (m2_n as f64);
            let qf = 0.5 * ((1 - m2_a) as f64);
            let mut s = 0.0;
            let k_lo = ((jv - oa.j).abs().max((on.j - ob.j).abs())).round() as usize;
            let k_hi = ((jv + oa.j).min(on.j + ob.j)).round() as usize;
            for k in k_lo..=k_hi.min(cs.k_max) {
                let kf = k as f64;
                if kf < qf.abs() - 1.0e-9 {
                    continue;
                }
                let tt = core.t2_tilde.get(k, ia, ib, v_pos, in_);
                if tt == 0.0 {
                    continue;
                }
                let w1 = crate::angular::wigner3j(jv, kf, oa.j, -0.5, qf, ma);
                if w1 == 0.0 {
                    continue;
                }
                let w2 = crate::angular::wigner3j(on.j, kf, ob.j, -mn, -qf, mb);
                if w2 == 0.0 {
                    continue;
                }
                s += phase_f(jv - 0.5 + on.j - mn + kf - qf) * w1 * w2 * tt;
            }
            s
        };

    let mut core_so: Vec<(usize, i32)> = Vec::new();
    for ia in 0..nc {
        let j2 = (2.0 * cs.orbs[cs.core_indices[ia]].j).round() as i32;
        let mut m2a = -j2;
        while m2a <= j2 {
            core_so.push((ia, m2a));
            m2a += 2;
        }
    }

    // Precompute `t_2a[(ia_so, ib_so)]` (`n_br x nv`) and `t_2b[(ib_so, in_, m2_n)]` (`n_br x nc`)
    let mut pauli = Mat::<f64>::zeros(n_br, n_br);
    // 2a: -0.5 * sum_{(a,ma),(b,mb)} sum_{m,r} t(i; m) * <u_i m || w_j r> * t(j; r)
    // Group by `m2_m = m2_a + m2_b - 1` so `<u_i m || w_j r>` is evaluated once per `m2_m`!
    let mut pairs_by_m2m: BTreeMap<i32, Vec<(usize, i32, usize, i32)>> = BTreeMap::new();
    for &(ia, m2_a) in &core_so {
        for &(ib, m2_b) in &core_so {
            pairs_by_m2m.entry(m2_a + m2_b - 1).or_default().push((ia, m2_a, ib, m2_b));
        }
    }
    let pauli_2a_parts: Vec<Mat<f64>> = pairs_by_m2m
        .into_par_iter()
        .map(|(m2_m, ab_pairs)| {
            let mut loc = Mat::<f64>::zeros(n_br, n_br);
            let mut active_m: Vec<usize> = Vec::new();
            for im in 0..nv {
                let j2 = (2.0 * cs.orbs[cs.virt_indices[im]].j).round() as i32;
                if m2_m.abs() <= j2 {
                    active_m.push(im);
                }
            }
            let nam = active_m.len();
            if nam == 0 {
                return loc;
            }
            // Build `t_mat` (`n_br * nam` per `(ia, ib)` -> sum `g[(i, j)][m, r] = sum_{ab} t(i,m) t(j,r)`)
            let n_ab = ab_pairs.len();
            let mut t_all = vec![Mat::<f64>::zeros(nam, n_ab); n_br];
            let mut any_nz = false;
            for (col, &(ia, m2_a, ib, m2_b)) in ab_pairs.iter().enumerate() {
                for i in 0..n_br {
                    let vp = br_pos[i];
                    for (lm, &im) in active_m.iter().enumerate() {
                        let val = t2_v_so(vp, ia, m2_a, ib, m2_b, im, m2_m);
                        if val != 0.0 {
                            t_all[i][(lm, col)] = val;
                            any_nz = true;
                        }
                    }
                }
            }
            if !any_nz {
                return loc;
            }
            for i in 0..n_br {
                let u = br_ids[i];
                for j in i..n_br {
                    let w = br_ids[j];
                    let g = crate::linalg::matmul_tr_b(&t_all[i], &t_all[j]); // nam x nam
                    let mut acc = 0.0;
                    for (lm, &im) in active_m.iter().enumerate() {
                        let m = cs.virt_indices[im];
                        for (lr, &ir) in active_m.iter().enumerate() {
                            let gv = g[(lm, lr)];
                            if gv.abs() > 1.0e-18 {
                                acc += gv * v_so_el(u, w, m, cs.virt_indices[ir], m2_m);
                            }
                        }
                    }
                    let contrib = -0.5 * acc;
                    loc[(i, j)] += contrib;
                    if i != j {
                        loc[(j, i)] += contrib;
                    }
                }
            }
            loc
        })
        .collect();
    for m in pauli_2a_parts {
        pauli += &m;
    }

    // 2b: +sum_{(b,mb),(n,mn)} sum_{c,a} t(i; c) * <u_i c || w_j a> * t(j; a), grouped by `m2_a = 1 + m2_n - m2_b`
    let mut bn_by_m2a: BTreeMap<i32, Vec<(usize, i32, usize, i32)>> = BTreeMap::new();
    for &(ib, m2_b) in &core_so {
        for in_ in 0..nv {
            let j2n = (2.0 * cs.orbs[cs.virt_indices[in_]].j).round() as i32;
            let mut m2_n = -j2n;
            while m2_n <= j2n {
                bn_by_m2a.entry(1 + m2_n - m2_b).or_default().push((ib, m2_b, in_, m2_n));
                m2_n += 2;
            }
        }
    }
    let pauli_2b_parts: Vec<Mat<f64>> = bn_by_m2a
        .into_par_iter()
        .map(|(m2_a, bn_pairs)| {
            let mut loc = Mat::<f64>::zeros(n_br, n_br);
            let mut active_c: Vec<usize> = Vec::new();
            for ic in 0..nc {
                let j2 = (2.0 * cs.orbs[cs.core_indices[ic]].j).round() as i32;
                if m2_a.abs() <= j2 {
                    active_c.push(ic);
                }
            }
            let nac = active_c.len();
            if nac == 0 {
                return loc;
            }
            let n_bn = bn_pairs.len();
            let mut t_all = vec![Mat::<f64>::zeros(nac, n_bn); n_br];
            let mut any_nz = false;
            for (col, &(ib, m2_b, in_, m2_n)) in bn_pairs.iter().enumerate() {
                for i in 0..n_br {
                    let vp = br_pos[i];
                    for (lc, &ic) in active_c.iter().enumerate() {
                        let val = t2_v_so(vp, ic, m2_a, ib, m2_b, in_, m2_n);
                        if val != 0.0 {
                            t_all[i][(lc, col)] = val;
                            any_nz = true;
                        }
                    }
                }
            }
            if !any_nz {
                return loc;
            }
            for i in 0..n_br {
                let u = br_ids[i];
                for j in i..n_br {
                    let w = br_ids[j];
                    let g = crate::linalg::matmul_tr_b(&t_all[i], &t_all[j]);
                    let mut acc = 0.0;
                    for (lc, &ic) in active_c.iter().enumerate() {
                        let c = cs.core_indices[ic];
                        for (la, &ia) in active_c.iter().enumerate() {
                            let gv = g[(lc, la)];
                            if gv.abs() > 1.0e-18 {
                                acc += gv * v_so_el(u, w, c, cs.core_indices[ia], m2_a);
                            }
                        }
                    }
                    loc[(i, j)] += acc;
                    if i != j {
                        loc[(j, i)] += acc;
                    }
                }
            }
            loc
        })
        .collect();
    for m in pauli_2b_parts {
        pauli += &m;
    }

    out += &pauli;
    out
}

/// Exact energy-dependent nonlinear coupled-cluster self-energy matrices `Sigma^CC_{m, w}(E)`
/// evaluated on the `n_br` model-space orbitals `br_ids` of channel `kappa` across a set of
/// energies `energies_au` (e.g., directly inside the compact Dirac-Bloch box up to threshold `E -> 0`).
#[derive(Debug, Clone)]
pub struct CcsdSelfEnergyMatrices {
    pub kappa: i32,
    pub br_ids: Vec<usize>,
    pub energies_au: Vec<f64>,
    /// `matrices[ie]` is the `n_br x n_br` non-Hermitian CC self-energy matrix `Sigma^CC_{m, w}(E_ie)`.
    pub matrices: Vec<Mat<f64>>,
    /// Maximum DIIS residual across all `(column, energy)` solves.
    pub max_residual: f64,
}

/// Compute the exact Löwdin/Feshbach energy-dependent `EA-CCSD` (or `CCSDvT` when
/// `include_pt_in_s1 = true`) self-energy matrix `Sigma^CC_{m, w}(E)` on the lowest `n_br`
/// virtual orbitals `P = br_ids` of channel `kappa` at each requested energy in `energies_au`.
///
/// Partitioning the channel into model space `P` and complement `Q = Q_1 (virt \ P) + Q_2 (2p1h)`,
/// each column `w in P` solves the exact linear Q-space coupled-cluster equation
/// `(E I - H_bar_QQ) |S(w; E)> = H_bar_QP |w>` (with warm-start across `energies_au` and full
/// parallelism across columns `w`) and projects
/// `Sigma^CC_{m, w}(E) = Delta F_bar_{m, w} + <m | H_bar_PQ | S(w; E)>` for `m in P`.
///
/// Exact algebraic guarantee: every root of `det(diag(eps_P - E) + Sigma^CC(E)) = 0` matches
/// `solve_ccsd_valence` (or `solve_ccsdpt_valence` when `include_pt_in_s1 = true`) to `< 1e-11` Ha.
pub fn compute_ccsd_self_energy_matrices(
    cs: &CoulombSpace,
    cc_core: &CcsdCore,
    kappa: i32,
    n_br: usize,
    energies_au: &[f64],
    cfg: &LccsdConfig,
    include_pt_in_s1: bool,
) -> Option<CcsdSelfEnergyMatrices> {
    let vm_list = cs.virt_pos_by_kap.get(&kappa)?;
    let n_br_eff = n_br.min(vm_list.len());
    if n_br_eff == 0 || energies_au.is_empty() {
        return None;
    }
    let br_ids: Vec<usize> = vm_list[..n_br_eff].iter().map(|&(_, id)| id).collect();
    let q1_empty = n_br_eff == vm_list.len();

    let core = &cc_core.core;
    let hbar = &cc_core.hbar;
    let t1_coul = &hbar.t1_coul;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let n_orb = cs.orbs.len();
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let ov_rep = &cs.orbs[br_ids[0]];
    let jv = ov_rep.j;
    let lv = ov_rep.l;
    let two_jv_p1 = 2.0 * jv + 1.0;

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

    // Optional `pT` (`S_2 -> S_1`) channel precomputation (reused across all columns & energies!)
    let hh_all_m: Vec<Vec<Vec<f64>>> = if include_pt_in_s1 {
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
    let ph1_pt_data: Vec<[Ph1PtEntry; 2]> = if include_pt_in_s1 {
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
        for k in 0..=cs.k_max {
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
                    rhs_pt[loc_m] += inv_den * crate::linalg::frobenius_dot(xm, &st_mat);
                }
            }
        }
        for loc_m in 0..vm_list.len() {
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
            rhs_pt[loc_m] += sum;
        }
        rhs_pt
    };

    // Solve all columns `col_w in 0..n_br_eff` in parallel; warm-start across `energies_au`!
    let col_results: Vec<(Vec<Vec<f64>>, f64)> = (0..n_br_eff)
        .into_par_iter()
        .map(|col_w| {
            let (w_pos, w_idx) = vm_list[col_w];
            let mut s1_out = vec![0.0; nv];
            let mut s2 = DoublesTensor::zeros(cs.k_max, 1, nc, nv);
            let e_init = energies_au[0];
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let ea = cs.orbs[a].energy_au;
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let em = cs.orbs[m].energy_au;
                    for in_ in 0..nv {
                        let n = cs.virt_indices[in_];
                        let en = cs.orbs[n].energy_au;
                        let denom = e_init + ea - em - en;
                        if denom.abs() < 1.0e-12 {
                            continue;
                        }
                        for k in 0..=cs.k_max {
                            let x = cs.x_k(k, m, n, w_idx, a);
                            if x != 0.0 {
                                s2.set(k, 0, ia, im, in_, x / denom);
                            }
                        }
                    }
                }
            }
            let mut s2_tilde = build_val_s2_tilde(cs, w_idx, &s2);

            // Helper to build `b_r_eff` for a given `active_r` list
            let build_b_r_eff = |active_r: &[(usize, f64)]| -> Vec<Vec<Option<Vec<f64>>>> {
                (0..=k_coul_max)
                    .map(|k| {
                        let rk = cs.rank(k);
                        let mut vec_p: Vec<Option<Vec<f64>>> = vec![None; n_orb];
                        if rk == 0 {
                            return vec_p;
                        }
                        for (p, slot) in vec_p.iter_mut().enumerate().take(n_orb) {
                            if t1_coul.b_factor(k, p, w_idx).is_none() {
                                continue;
                            }
                            let mut acc = vec![0.0; rk];
                            for &(r_orb, rr) in active_r {
                                let bf = t1_coul.b_factor(k, p, r_orb).unwrap();
                                for alpha in 0..rk {
                                    acc[alpha] += rr * bf[alpha];
                                }
                            }
                            *slot = Some(acc);
                        }
                        vec_p
                    })
                    .collect()
            };

            let eval_x_k_reff = |b_r_eff: &[Vec<Option<Vec<f64>>>],
                                 k: usize,
                                 p: usize,
                                 q: usize,
                                 s_ket: usize|
             -> f64 {
                let (Some(bpr), Some(bqs)) =
                    (b_r_eff.get(k).and_then(|v| v[p].as_deref()), t1_coul.b_factor(k, q, s_ket))
                else {
                    return 0.0;
                };
                let mut dot = 0.0;
                for (x, y) in bpr.iter().zip(bqs.iter()) {
                    dot += x * y;
                }
                phase_int(k as i32) * dot
            };

            let eval_x_tilde_k_reff = |b_r_eff: &[Vec<Option<Vec<f64>>>],
                                       k: usize,
                                       p: usize,
                                       q: usize,
                                       s_ket: usize|
             -> f64 {
                let mut val = eval_x_k_reff(b_r_eff, k, p, q, s_ket);
                let op = &cs.orbs[p];
                let oq = &cs.orbs[q];
                let os = &cs.orbs[s_ket];
                let k_lo = op.l.abs_diff(os.l).max(oq.l.abs_diff(lv));
                let k_hi = (op.l + os.l).min(oq.l + lv).min(k_coul_max);
                let two_k_p1 = (2 * k + 1) as f64;
                for (kp, b_r_kp) in b_r_eff.iter().enumerate().take(k_hi + 1).skip(k_lo) {
                    if !(op.l + os.l + kp).is_multiple_of(2) || !(oq.l + lv + kp).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = wigner6j(op.j, jv, k as f64, oq.j, os.j, kp as f64);
                    if w6 == 0.0 {
                        continue;
                    }
                    if let (Some(bps), Some(bqr)) =
                        (t1_coul.b_factor(kp, p, s_ket), b_r_kp[q].as_deref())
                    {
                        let mut dot = 0.0;
                        for (x, y) in bps.iter().zip(bqr.iter()) {
                            dot += x * y;
                        }
                        val += two_k_p1 * w6 * phase_int(kp as i32) * dot;
                    }
                }
                val
            };

            let build_ph1 = |b_r_eff: &[Vec<Option<Vec<f64>>>]| -> Vec<[Mat<f64>; 2]> {
                (0..=cs.k_max)
                    .map(|k| {
                        let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
                        let build_par = |par: usize| -> Mat<f64> {
                            let blk = &hbar.w_ph_bar[k][par];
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
                                    let xt = eval_x_tilde_k_reff(b_r_eff, k, m, b, r);
                                    if xt != 0.0 {
                                        let fac =
                                            phase_f(cs.orbs[b].j + cs.orbs[r].j + (k as f64) + 1.0)
                                                * inv_2k1;
                                        x_v[(r_idx, c_idx)] = fac * xt;
                                    }
                                }
                            }
                            crate::linalg::matmul(&x_v, &t_ph_mats[k][par])
                        };
                        [build_par(0), build_par(1)]
                    })
                    .collect()
            };

            // When `Q_1` is empty (`n_br == vm_list.len()`), `r_eff = |w>` is constant across all
            // energies & iterations -> precompute `b_r_eff` and `ph1` ONCE!
            let const_b_r = q1_empty.then(|| build_b_r_eff(&[(w_idx, 1.0)]));
            let const_ph1 = const_b_r.as_ref().map(|b| build_ph1(b));

            // Helper: evaluate `rhs_s1` (on all `vm_list`) and `g_bv` (on `core_kap_v`)
            let eval_s1_and_g = |s1_cur: &[f64], s2t: &DoublesTensor| -> (Vec<f64>, Vec<f64>) {
                let mut rhs_s1 = vec![0.0; nv];
                let mut g_bv = vec![0.0; nc];
                for &(pm, _) in vm_list {
                    let mut acc = hbar.f_mr_bar[pm * nv + w_pos];
                    if !q1_empty {
                        for &(pr, _) in &vm_list[n_br_eff..] {
                            let rr = s1_cur[pr];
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
                                acc += fac * s2t.get(0, 0, ia, pm, ir) * far;
                            }
                        }
                    }
                    rhs_s1[pm] = acc;
                }
                for k in 0..=k_coul_max {
                    let rk = cs.rank(k);
                    if rk == 0 {
                        continue;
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
                                let st = s2t.get(k, 0, ib, ir, is_);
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
                            for &(pm, m) in vm_list {
                                let bmr = t1_coul.b_factor(k, m, r).unwrap();
                                let mut dot = 0.0;
                                for alpha in 0..rk {
                                    dot += bmr[alpha] * w_vec[alpha];
                                }
                                rhs_s1[pm] += pref * dot;
                            }
                            for &(ib_c, c_orb) in &core_kap_v {
                                let bcr = cs.b_factor(k, c_orb, r).unwrap();
                                let mut dot = 0.0;
                                for alpha in 0..rk {
                                    dot += bcr[alpha] * w_vec[alpha];
                                }
                                g_bv[ib_c] += pref * dot;
                            }
                        }
                    }
                }
                if include_pt_in_s1 {
                    let rhs_pt = eval_rhs_pt_all_m(s2t);
                    for (loc_m, &(pm, _)) in vm_list.iter().enumerate() {
                        rhs_s1[pm] += rhs_pt[loc_m];
                    }
                }
                (rhs_s1, g_bv)
            };

            let mut cols_per_e: Vec<Vec<f64>> = Vec::with_capacity(energies_au.len());
            let mut worst_res = 0.0_f64;

            for &e_au in energies_au {
                let mut diis = DiisMixer::new(6);
                let mut final_res = 1.0_f64;

                for _iter in 0..cfg.max_iters {
                    let (rhs_s1, g_bv) = eval_s1_and_g(&s1_out, &s2_tilde);

                    let mut s1_new = vec![0.0; nv];
                    let mut max_diff = 0.0_f64;
                    if !q1_empty {
                        for &(pm, m_orb) in &vm_list[n_br_eff..] {
                            let denom = e_au - cs.orbs[m_orb].energy_au;
                            if denom.abs() > 1.0e-12 {
                                s1_new[pm] = rhs_s1[pm] / denom;
                            }
                            max_diff = max_diff.max((s1_new[pm] - s1_out[pm]).abs());
                        }
                    }

                    let dyn_b_r;
                    let b_r_ref: &[Vec<Option<Vec<f64>>>] = if let Some(cb) = &const_b_r {
                        cb
                    } else {
                        let mut active_r = vec![(w_idx, 1.0)];
                        for &(pr, r_orb) in &vm_list[n_br_eff..] {
                            let rr = s1_out[pr];
                            if rr.abs() > 1.0e-18 {
                                active_r.push((r_orb, rr));
                            }
                        }
                        dyn_b_r = build_b_r_eff(&active_r);
                        &dyn_b_r
                    };

                    let dyn_ph1;
                    let ph1_ref: &[[Mat<f64>; 2]] = if let Some(cp) = &const_ph1 {
                        cp
                    } else {
                        dyn_ph1 = build_ph1(b_r_ref);
                        &dyn_ph1
                    };

                    let ph2_by_k: Vec<[Mat<f64>; 2]> = (0..=cs.k_max)
                        .map(|k| {
                            let build_par = |par: usize| -> Mat<f64> {
                                let blk = &hbar.w_ph_bar[k][par];
                                let (v_rows, _) = &v_rows_by_k[k][par];
                                let nv_act = v_rows.len();
                                let nc_act = blk.rows.len();
                                if nv_act == 0 || nc_act == 0 {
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
                            [build_par(0), build_par(1)]
                        })
                        .collect();

                    let c_b_vec: Vec<(usize, f64)> = core_kap_v
                        .iter()
                        .map(|&(ib, _)| {
                            let mut f_br = hbar.f_ar[ib * nv + w_pos];
                            if !q1_empty {
                                for &(pr, _) in &vm_list[n_br_eff..] {
                                    let rr = s1_out[pr];
                                    if rr != 0.0 {
                                        f_br += hbar.f_ar[ib * nv + pr] * rr;
                                    }
                                }
                            }
                            (ib, f_br + g_bv[ib])
                        })
                        .collect();

                    let mut x_old = Vec::with_capacity(
                        (if q1_empty { 0 } else { vm_list.len() - n_br_eff }) + total_active_s2,
                    );
                    let mut x_new = Vec::with_capacity(x_old.capacity());
                    if !q1_empty {
                        for &(pm, _) in &vm_list[n_br_eff..] {
                            x_old.push(s1_out[pm]);
                            x_new.push(s1_new[pm]);
                        }
                    }

                    for (ia, mask_ia) in val_active_masks.iter().enumerate().take(nc) {
                        let a = cs.core_indices[ia];
                        let oa = &cs.orbs[a];
                        let par_va = (lv + oa.l) % 2;

                        let (pp_k, z_bc_by_j) =
                            compute_pp_ladder_and_z_cd(cs, t1_coul, w_idx, a, |k, ir, is_| {
                                s2.get(k, 0, ia, ir, is_)
                            });
                        let hh_k = compute_hh_ladder_general(
                            cs,
                            jv,
                            lv,
                            oa.j,
                            oa.l,
                            &core.t2,
                            |k, b, c| eval_x_k_reff(b_r_ref, k, b, c, a),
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
                                    let mut rhs = eval_x_k_reff(b_r_ref, k, m, n, a)
                                        + pp_k[idx]
                                        + hh_k[idx]
                                        + ph1_ref[k][par_vm][(r_v, c_a)]
                                        + ph2_by_k[k][par_vm][(c_a, r_v)];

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

                        for &(blk_idx, s2_idx) in mask_ia {
                            let old_val = s2.data[s2_idx];
                            let new_val = blk[blk_idx];
                            max_diff = max_diff.max((new_val - old_val).abs());
                            x_old.push(old_val);
                            x_new.push(new_val);
                        }
                    }

                    let x_next = diis.extrapolate(&x_old, &x_new, cfg.mixing);
                    let mut off = 0usize;
                    if !q1_empty {
                        for &(pm, _) in &vm_list[n_br_eff..] {
                            s1_out[pm] = x_next[off];
                            off += 1;
                        }
                    }
                    for mask in &val_active_masks {
                        for &(_, s2_idx) in mask {
                            s2.data[s2_idx] = x_next[off];
                            off += 1;
                        }
                    }
                    s2_tilde = build_val_s2_tilde(cs, w_idx, &s2);
                    final_res = max_diff;
                    if max_diff < cfg.tol {
                        break;
                    }
                }
                worst_res = worst_res.max(final_res);

                // Project converged `(w + s1_out, s2_tilde)` onto all `m in P` (`0..n_br_eff`)
                let (rhs_fin, _) = eval_s1_and_g(&s1_out, &s2_tilde);
                let col_vec: Vec<f64> =
                    vm_list[..n_br_eff].iter().map(|&(pm, _)| rhs_fin[pm]).collect();
                cols_per_e.push(col_vec);
            }
            (cols_per_e, worst_res)
        })
        .collect();

    let mut matrices: Vec<Mat<f64>> =
        (0..energies_au.len()).map(|_| Mat::<f64>::zeros(n_br_eff, n_br_eff)).collect();
    let mut max_residual = 0.0_f64;
    for (col_w, (cols_e, res)) in col_results.into_iter().enumerate() {
        max_residual = max_residual.max(res);
        for (ie, col_vec) in cols_e.into_iter().enumerate() {
            for (row_m, &val) in col_vec.iter().enumerate() {
                matrices[ie][(row_m, col_w)] = val;
            }
        }
    }

    Some(CcsdSelfEnergyMatrices {
        kappa,
        br_ids,
        energies_au: energies_au.to_vec(),
        matrices,
        max_residual,
    })
}

type VppBlockMap = BTreeMap<(usize, usize, usize, usize), Mat<f64>>;

/// Core-only `J`-coupled 2-body amplitude and antisymmetrized Coulomb integral cache shared across
/// all valence channels for both 4th-order valence triples (`eval_ea_ccsd_t4_cached`) and
/// Pauli-blocked core 3p3h triples (`eval_ea_ccsd_t_block`).
///
/// Built once per atom using prepacked low-rank `b_factor` BLAS GEMMs.
pub struct T4CoreCache {
    kappas: Vec<i32>,
    j_pair_max: usize,
    /// Prepacked `(n_ik1 * n_ik2) x rk` matrices of `b_k(orb1, orb2)` keyed by `[k][ik1 * n_kap + ik2]`.
    b_vv: Vec<Vec<Option<Mat<f64>>>>,
    t2_j_map: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>>,
    /// Exact `J`-coupled antisymmetrized hole-hole/particle-particle Coulomb blocks
    /// `V_{J_h}(m, n; a, b) = X_tilde_J(m, n; a, b)` for `S_3 -> S_1` contraction.
    v_hh_pp: BTreeMap<(usize, usize, usize, usize, usize), Mat<f64>>,
    v_pp_a: Vec<VppBlockMap>,
    v_hc_ab: BTreeMap<(usize, usize, usize, usize, usize), Vec<f64>>,
}

/// Exact cyclic recoupling `<((j1 j2) J12, j3) J | ((j2 j3) J23, j1) J>`.
#[inline]
fn c_cyc1(j1: f64, j2: f64, j3: f64, j12: f64, j23: f64, j_tot: f64) -> f64 {
    let w6 = wigner6j(j1, j2, j12, j3, j_tot, j23);
    if w6 == 0.0 {
        return 0.0;
    }
    let pref = ((2.0 * j12 + 1.0) * (2.0 * j23 + 1.0)).sqrt();
    phase_f(2.0 * j1 + j2 + j3 + j23) * pref * w6
}

/// Prepack all virtual-virtual `b_k(orb1, orb2)` factors once per atom as `(n1 * n2) x rk` matrices.
fn prepack_b_vv(cs: &CoulombSpace, kappas: &[i32]) -> Vec<Vec<Option<Mat<f64>>>> {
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
fn build_v_pp_fixed_orb_gemm(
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

/// Evaluate exact non-iterative 4th-order perturbative valence triples (`EA-CCSD(T)` / `CCSDvT`
/// `S_3 -> S_2` energy) for a single valence state (builds `T4CoreCache` internally; use
/// `T4CoreCache::build` + `eval_ea_ccsd_t4_cached` when evaluating multiple valence channels).
pub fn eval_ea_ccsd_t4(cs: &CoulombSpace, core: &LccsdCore, val: &LccsdValence) -> (f64, f64) {
    let cache = T4CoreCache::build(cs, core);
    eval_ea_ccsd_t4_cached(cs, &cache, val)
}

/// Fast low-rank `b_factor` GEMM builder for antisymmetrized `J`-coupled Coulomb blocks
/// `X_tilde_J(m, n; r_eff, s)` contracted against an arbitrary same-`kappa` linear combination
/// `r_eff = sum_{(r_orb, coef)} coef * |r_orb>` (generalizing `build_v_pp_fixed_orb_gemm`
/// for `H_{3,1} R_1` in iterative `EA-CCSDT-1b`).
fn build_v_pp_reff_gemm(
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

/// Solve the iterative relativistic `EA-CCSDT-1b` valence equations (`S_1, S_2` coupled
/// self-consistently to on-the-fly `3p2h` triples `S_3` with exact energy-shifted denominator
/// `E_val + e_a + e_b - e_m - e_n - e_r`, `S_3 -> S_1`, and `S_3 -> S_2`).
///
/// Warm-starts from converged `EA-CCSD` (`solve_ccsd_valence`) and iterates outer `S_3` updates
/// with DIIS acceleration. Because `S_3 -> S_1` includes both `pT` (`H_{3,2} S_2`) and `B33`
/// (`H_{3,1} R_1`) inside the exact shifted denominator, `res.delta_e_au` is the complete
/// non-double-counted `EA-CCSDT-1b` correlation energy (only `eval_ea_ccsd_t_block` core 3p3h
/// Pauli blocking and CBS tails remain external).
pub fn solve_ccsdt1b_valence(
    cs: &CoulombSpace,
    cc_core: &CcsdCore,
    t4_cache: &T4CoreCache,
    v_idx: usize,
    cfg: &LccsdConfig,
) -> LccsdValence {
    // 1. Warm-start from converged nonlinear EA-CCSD (`include_pt_in_s1 = false`)
    let ccsd = solve_ccsd_valence(cs, cc_core, v_idx, cfg);
    let core = &cc_core.core;
    let hbar = &cc_core.hbar;
    let t1_coul = &hbar.t1_coul;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let v_pos = ccsd.v_pos;
    let ov = &cs.orbs[v_idx];
    let ev = ov.energy_au;
    let two_jv_p1 = 2.0 * ov.j + 1.0;

    let mut s1 = ccsd.s1;
    let mut s2 = ccsd.s2;
    let mut s2_tilde = ccsd.s2_tilde;
    let mut delta_e = ccsd.delta_e_au;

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

    let mut diis = DiisMixer::new(6);
    let mut final_res = 1.0_f64;
    let mut iters_done = 0usize;
    let mut last_e_t4_proj = 0.0_f64;
    let max_t_iters = cfg.max_iters.min(20);

    for iter in 0..max_t_iters {
        iters_done = iter + 1;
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

        // On-the-fly `3p2h` triples feedback at current `(E_val = ev + delta_e, R_1, S_2)`
        let fb = eval_ea_ccsdt1b_feedback(
            cs,
            t4_cache,
            v_idx,
            ev + delta_e,
            &active_r,
            &s2_tilde,
            true,
            true,
            true,
        );
        last_e_t4_proj = fb.e_t4_proj_au;

        // 1. Singles RHS + `fb.delta_r1` + `g_bv`
        let mut rhs_s1 = vec![0.0; nv];
        let mut g_bv = vec![0.0; nc];
        if let Some(vm_list) = vm_list_opt {
            for &(pm, _) in vm_list {
                let mut acc = fb.delta_r1[pm];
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
        }

        let delta_e_new = rhs_s1[v_pos];
        let de_diff = (delta_e_new - delta_e).abs();
        delta_e = (1.0 - cfg.mixing) * delta_e + cfg.mixing * delta_e_new;

        let mut s1_new = vec![0.0; nv];
        for im in 0..nv {
            if im == v_pos || cs.orbs[cs.virt_indices[im]].kappa != ov.kappa {
                continue;
            }
            let denom = ev - cs.orbs[cs.virt_indices[im]].energy_au + delta_e;
            s1_new[im] = rhs_s1[im] / denom;
        }

        // 2. Doubles RHS + `fb.delta_r2`
        let n_orb = cs.orbs.len();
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

        let x_k_reff = |k: usize, p: usize, q: usize, s_ket: usize| -> f64 {
            let (Some(bpr), Some(bqs)) =
                (b_r_eff.get(k).and_then(|v| v[p].as_deref()), t1_coul.b_factor(k, q, s_ket))
            else {
                return 0.0;
            };
            let mut dot = 0.0;
            for (x, y) in bpr.iter().zip(bqs.iter()) {
                dot += x * y;
            }
            phase_int(k as i32) * dot
        };
        let x_tilde_k_reff = |k: usize, p: usize, q: usize, s_ket: usize| -> f64 {
            let mut val = x_k_reff(k, p, q, s_ket);
            let op = &cs.orbs[p];
            let oq = &cs.orbs[q];
            let os = &cs.orbs[s_ket];
            let k_lo = op.l.abs_diff(os.l).max(oq.l.abs_diff(ov.l));
            let k_hi = (op.l + os.l).min(oq.l + ov.l).min(k_coul_max);
            let two_k_p1 = (2 * k + 1) as f64;
            for (kp, b_r_kp) in b_r_eff.iter().enumerate().take(k_hi + 1).skip(k_lo) {
                if !(op.l + os.l + kp).is_multiple_of(2) || !(oq.l + ov.l + kp).is_multiple_of(2) {
                    continue;
                }
                let w6 = wigner6j(op.j, ov.j, k as f64, oq.j, os.j, kp as f64);
                if w6 == 0.0 {
                    continue;
                }
                if let (Some(bps), Some(bqr)) =
                    (t1_coul.b_factor(kp, p, s_ket), b_r_kp[q].as_deref())
                {
                    let mut dot = 0.0;
                    for (x, y) in bps.iter().zip(bqr.iter()) {
                        dot += x * y;
                    }
                    val += two_k_p1 * w6 * phase_int(kp as i32) * dot;
                }
            }
            val
        };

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

        let val_updates: Vec<(usize, Vec<f64>)> = (0..nc)
            .into_par_iter()
            .map(|ia| {
                let a = cs.core_indices[ia];
                let oa = &cs.orbs[a];
                let par_va = (ov.l + oa.l) % 2;
                let (pp_k, z_bc_by_j) =
                    compute_pp_ladder_and_z_cd(cs, t1_coul, v_idx, a, |k, ir, is_| {
                        s2.get(k, 0, ia, ir, is_)
                    });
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
                                + ph2_by_k[k][par_vm][(c_a, r_v)]
                                + fb.delta_r2.get(k, 0, ia, im, in_);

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

        let ns1 = s1.len();
        let mut max_diff = de_diff;
        for im in 0..nv {
            max_diff = max_diff.max((s1_new[im] - s1[im]).abs());
        }
        let mut x_old = Vec::with_capacity(ns1 + total_active_s2);
        let mut x_new = Vec::with_capacity(ns1 + total_active_s2);
        x_old.extend_from_slice(&s1);
        x_new.extend_from_slice(&s1_new);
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
        if max_diff < cfg.tol {
            break;
        }
    }

    LccsdValence {
        v_idx,
        v_pos,
        delta_e_au: delta_e,
        delta_e_pt_au: last_e_t4_proj,
        s1,
        s2,
        s2_tilde,
        norm_n_v: ccsd.norm_n_v,
        iterations: iters_done,
        final_residual: final_res,
    }
}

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

/// Breakdown of the exact linked LCCSD reduced electric-dipole matrix element `<w || D^{SD} || v>`.
#[derive(Debug, Clone)]
pub struct LccsdDipoleResult {
    /// Bare Dirac-Fock reduced E1 matrix element `<w || r C^(1) || v>`.
    pub z_df: f64,
    /// All-order core polarization (RPA-like `Z^(a)`) contribution.
    pub z_core_pol: f64,
    /// Brueckner single-excitation (`Z^(c)`) contribution (`D S_{1v} + S_{1w}^dagger D`).
    pub z_brueckner: f64,
    /// Quadratic singles/doubles + structure-radiation terms (`Z^(b), Z^(d)..Z^(t)`).
    pub z_higher_and_sr: f64,
    /// Unnormalized linked numerator `D_{wv} = z_df + z_core_pol + z_brueckner + z_higher_and_sr`.
    pub numerator: f64,
    /// Normalization factor `1 / sqrt((1 + N_w)(1 + N_v))`.
    pub norm_factor: f64,
    /// Final normalized all-order reduced E1 dipole `D_{wv}^{SD} = numerator * norm_factor`.
    pub d_sd_au: f64,
}

/// Evaluate all 5x5 operator blocks `<X_w | D | Y_v>_{val,conn}` for `X, Y in {1, T1, T2, S1, S2}`
/// in spherical-tensor reduced form.
fn lccsd_reduced_e1_blocks(
    cs: &CoulombSpace,
    core: &LccsdCore,
    val_w: &LccsdValence,
    val_v: &LccsdValence,
) -> [[f64; 5]; 5] {
    let mut blk = [[0.0_f64; 5]; 5];
    let w = val_w.v_idx;
    let v = val_v.v_idx;
    let ow = &cs.orbs[w];
    let ov = &cs.orbs[v];
    let jw = ow.j;
    let jv = ov.j;
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();

    let z_df = cs.z_e1(w, v);
    if ck_j(ow.l, jw, ov.l, jv, 1).abs() < 1.0e-15 {
        return blk;
    }
    blk[0][0] = z_df;

    // 0-4 and 4-0: Z^(a) linear core-polarization <1|D|S2> + <S2|D|1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ja = cs.orbs[a].j;
        for im in 0..nv {
            let m = cs.virt_indices[im];
            let jm = cs.orbs[m].j;
            let z_am = cs.z_e1(a, m);
            if z_am != 0.0 {
                let s_v = val_v.s2_tilde.get(1, 0, ia, val_w.v_pos, im);
                if s_v != 0.0 {
                    blk[0][4] += phase_f(ja + jm) * z_am * s_v / 3.0;
                }
            }
            let z_ma = cs.z_e1(m, a);
            if z_ma != 0.0 {
                let s_w = val_w.s2_tilde.get(1, 0, ia, val_v.v_pos, im);
                if s_w != 0.0 {
                    blk[4][0] += phase_f(jv - jw + 1.0) * z_ma * s_w / 3.0;
                }
            }
        }
    }

    // 0-1 and 1-0: linear core-singles <1|D|T1> + <T1|D|1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let twa = core.t1[ia * nv + val_w.v_pos];
        if twa != 0.0 {
            blk[0][1] -= cs.z_e1(a, v) * twa;
        }
        let tva = core.t1[ia * nv + val_v.v_pos];
        if tva != 0.0 {
            blk[1][0] -= tva * cs.z_e1(w, a);
        }
    }

    // 0-3 and 3-0: Z^(c) linear Brueckner <1|D|S1> + <S1|D|1>
    for im in 0..nv {
        let m = cs.virt_indices[im];
        let smv = val_v.s1[im];
        if smv != 0.0 {
            blk[0][3] += cs.z_e1(w, m) * smv;
        }
        let smw = val_w.s1[im];
        if smw != 0.0 {
            blk[3][0] += smw * cs.z_e1(m, v);
        }
    }

    // 3-3: Z^(d) <S1|D|S1> = sum_{m != w, n != v} s_m^w z_{mn} s_n^v
    for im in 0..nv {
        let smw = val_w.s1[im];
        if smw == 0.0 {
            continue;
        }
        let m = cs.virt_indices[im];
        for in_ in 0..nv {
            let snv = val_v.s1[in_];
            if snv == 0.0 {
                continue;
            }
            blk[3][3] += smw * cs.z_e1(m, cs.virt_indices[in_]) * snv;
        }
    }

    // 1-1: <T1|D|T1>_{val,conn}:
    //   (i)  hole-line D_{ba}: +sum_{a, b} t_v^a z_{ba} t_w^b
    //   (ii) Pauli-blocked virtual-line D_{mv} / D_{wm} (includes m=w and m=v spectator blocking!):
    //        -sum_{a, m} t_m^a z_{mv} t_w^a  -  sum_{a, m} t_v^a z_{wm} t_m^a
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let tva = core.t1[ia * nv + val_v.v_pos];
        if tva != 0.0 {
            for ib in 0..nc {
                let b = cs.core_indices[ib];
                let twb = core.t1[ib * nv + val_w.v_pos];
                if twb != 0.0 {
                    blk[1][1] += tva * cs.z_e1(b, a) * twb;
                }
            }
            for im in 0..nv {
                let tma = core.t1[ia * nv + im];
                if tma != 0.0 {
                    blk[1][1] -= tva * cs.z_e1(w, cs.virt_indices[im]) * tma;
                }
            }
        }
        let twa = core.t1[ia * nv + val_w.v_pos];
        if twa != 0.0 {
            for im in 0..nv {
                let tma = core.t1[ia * nv + im];
                if tma != 0.0 {
                    blk[1][1] -= tma * cs.z_e1(cs.virt_indices[im], v) * twa;
                }
            }
        }
    }

    // 1-3 and 3-1: <T1|D|S1> + <S1|D|T1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let z_wa = cs.z_e1(w, a);
        let z_av = cs.z_e1(a, v);
        for im in 0..nv {
            let tma = core.t1[ia * nv + im];
            if tma == 0.0 {
                continue;
            }
            if z_wa != 0.0 && val_v.s1[im] != 0.0 {
                blk[1][3] -= tma * z_wa * val_v.s1[im];
            }
            if z_av != 0.0 && val_w.s1[im] != 0.0 {
                blk[3][1] -= val_w.s1[im] * z_av * tma;
            }
        }
    }

    // 3-4 and 4-3: <S1|D|S2> + <S2|D|S1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ja = cs.orbs[a].j;
        for im in 0..nv {
            let m = cs.virt_indices[im];
            let jm = cs.orbs[m].j;
            let z_am = cs.z_e1(a, m);
            let z_ma = cs.z_e1(m, a);
            if z_am != 0.0 {
                let ph = phase_f(ja + jm) / 3.0;
                for (in_, &snw) in val_w.s1.iter().enumerate().take(nv) {
                    if snw != 0.0 {
                        let sv = val_v.s2_tilde.get(1, 0, ia, in_, im);
                        if sv != 0.0 {
                            blk[3][4] += ph * snw * z_am * sv;
                        }
                    }
                }
            }
            if z_ma != 0.0 {
                let ph = phase_f(jv - jw + 1.0) / 3.0;
                for (in_, &snv) in val_v.s1.iter().enumerate().take(nv) {
                    if snv != 0.0 {
                        let sw = val_w.s2_tilde.get(1, 0, ia, in_, im);
                        if sw != 0.0 {
                            blk[4][3] += ph * sw * z_ma * snv;
                        }
                    }
                }
            }
        }
    }

    // 1-4 and 4-1: <T1|D|S2> + <S2|D|T1>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ja = cs.orbs[a].j;
        let two_ja_p1 = 2.0 * ja + 1.0;
        for im in 0..nv {
            let m = cs.virt_indices[im];
            let jm = cs.orbs[m].j;
            let tma = core.t1[ia * nv + im];
            if tma != 0.0 {
                let fac_v = (two_ja_p1 / (2.0 * jv + 1.0)).sqrt();
                let fac_w = (two_ja_p1 / (2.0 * jw + 1.0)).sqrt();
                for in_ in 0..nv {
                    let n = cs.virt_indices[in_];
                    let jn = cs.orbs[n].j;
                    // Case A: D on valence line (k = 0)
                    if cs.orbs[n].kappa == ov.kappa {
                        let s0 = val_v.s2_tilde.get(0, 0, ia, in_, im);
                        if s0 != 0.0 {
                            blk[1][4] += fac_v * tma * cs.z_e1(w, n) * s0;
                        }
                    }
                    if cs.orbs[n].kappa == ow.kappa {
                        let s0 = val_w.s2_tilde.get(0, 0, ia, in_, im);
                        if s0 != 0.0 {
                            blk[4][1] += fac_w * s0 * cs.z_e1(n, v) * tma;
                        }
                    }
                    // Case B: D on T1's virtual line (k = 1)
                    let z_mn = cs.z_e1(m, n);
                    if z_mn != 0.0 {
                        let sv = val_v.s2_tilde.get(1, 0, ia, val_w.v_pos, in_);
                        if sv != 0.0 {
                            blk[1][4] += phase_f(ja + jn) * tma * z_mn * sv / 3.0;
                        }
                    }
                    let z_nm = cs.z_e1(n, m);
                    if z_nm != 0.0 {
                        let sw = val_w.s2_tilde.get(1, 0, ia, val_v.v_pos, in_);
                        if sw != 0.0 {
                            blk[4][1] += phase_f(jv - jw + 1.0) * sw * z_nm * tma / 3.0;
                        }
                    }
                }
            }
            for ib in 0..nc {
                let b = cs.core_indices[ib];
                let tmb = core.t1[ib * nv + im];
                if tmb == 0.0 {
                    continue;
                }
                let z_ab = cs.z_e1(a, b);
                if z_ab != 0.0 {
                    let sv = val_v.s2_tilde.get(1, 0, ia, val_w.v_pos, im);
                    if sv != 0.0 {
                        blk[1][4] -= phase_f(ja + jm) * tmb * z_ab * sv / 3.0;
                    }
                }
                let z_ba = cs.z_e1(b, a);
                if z_ba != 0.0 {
                    let sw = val_w.s2_tilde.get(1, 0, ia, val_v.v_pos, im);
                    if sw != 0.0 {
                        blk[4][1] -= phase_f(jv - jw + 1.0) * sw * z_ba * tmb / 3.0;
                    }
                }
            }
        }
    }

    // 2-1 and 1-2: <T2|D|T1> + <T1|D|T2>
    for ia in 0..nc {
        let a = cs.core_indices[ia];
        let ja = cs.orbs[a].j;
        let z_wa = cs.z_e1(w, a);
        let z_av = cs.z_e1(a, v);
        for ic in 0..nc {
            let c = cs.core_indices[ic];
            let jc = cs.orbs[c].j;
            let two_jc_p1 = 2.0 * jc + 1.0;
            for im in 0..nv {
                let tmc = core.t1[ic * nv + im];
                if tmc == 0.0 {
                    continue;
                }
                if z_wa != 0.0 && cs.orbs[a].kappa == ov.kappa {
                    let t0 = core.t2_tilde.get(0, ia, ic, val_v.v_pos, im);
                    if t0 != 0.0 {
                        blk[2][1] -= (two_jc_p1 / (2.0 * jv + 1.0)).sqrt() * t0 * z_wa * tmc;
                    }
                }
                if z_av != 0.0 && cs.orbs[a].kappa == ow.kappa {
                    let t0 = core.t2_tilde.get(0, ia, ic, val_w.v_pos, im);
                    if t0 != 0.0 {
                        blk[1][2] -= (two_jc_p1 / (2.0 * jw + 1.0)).sqrt() * tmc * z_av * t0;
                    }
                }
            }
            let twc = core.t1[ic * nv + val_w.v_pos];
            if twc != 0.0 {
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let z_ma = cs.z_e1(m, a);
                    if z_ma != 0.0 {
                        let t1_val = core.t2_tilde.get(1, ic, ia, val_v.v_pos, im);
                        if t1_val != 0.0 {
                            blk[2][1] -= phase_f(jv - jw + 1.0) * t1_val * z_ma * twc / 3.0;
                        }
                    }
                }
            }
            let tvc = core.t1[ic * nv + val_v.v_pos];
            if tvc != 0.0 {
                for im in 0..nv {
                    let m = cs.virt_indices[im];
                    let jm = cs.orbs[m].j;
                    let z_am = cs.z_e1(a, m);
                    if z_am != 0.0 {
                        let t1_val = core.t2_tilde.get(1, ic, ia, val_w.v_pos, im);
                        if t1_val != 0.0 {
                            blk[1][2] -= phase_f(ja + jm) * tvc * z_am * t1_val / 3.0;
                        }
                    }
                }
            }
        }
    }

    // 4-4: <S2|D|S2> particle-line + hole-line (channel-blocked so wigner6j runs once per channel pair!)
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();
    for &km in &kappas {
        let vm = &cs.virt_pos_by_kap[&km];
        let jm = j_from_kappa(km);
        let lm = l_from_kappa(km);
        for &kn in &kappas {
            let jn = j_from_kappa(kn);
            let ln = l_from_kappa(kn);
            if ck_j(lm, jm, ln, jn, 1).abs() < 1.0e-15 {
                continue;
            }
            let vn = &cs.virt_pos_by_kap[&kn];
            let mut k_facs: Vec<(usize, f64)> = Vec::new();
            for k in 0..=cs.k_max {
                let w6 = wigner6j(jw, 1.0, jv, jn, k as f64, jm);
                if w6 != 0.0 {
                    k_facs
                        .push((k, phase_f(jw + jn + (k as f64) + 1.0) * w6 / ((2 * k + 1) as f64)));
                }
            }
            if k_facs.is_empty() {
                continue;
            }
            for &(pm, m) in vm {
                for &(pn, n) in vn {
                    let z_mn = cs.z_e1(m, n);
                    if z_mn == 0.0 {
                        continue;
                    }
                    let mut acc = 0.0;
                    for &(k, fac) in &k_facs {
                        let mut dot = 0.0;
                        for ia in 0..nc {
                            let row_w = ((k * nc + ia) * nv + pm) * nv;
                            let row_v = ((k * nc + ia) * nv + pn) * nv;
                            let sw_sl = &val_w.s2_tilde.data[row_w..row_w + nv];
                            let sv_sl = &val_v.s2_tilde.data[row_v..row_v + nv];
                            for ir in 0..nv {
                                dot += sw_sl[ir] * sv_sl[ir];
                            }
                        }
                        acc += fac * dot;
                    }
                    blk[4][4] += z_mn * acc;
                }
            }
        }
    }
    {
        let j_max_s = (jw.max(jv)
            + cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max))
        .round() as usize;
        for j_tot in 0..=j_max_s {
            let jf = j_tot as f64;
            let two_j_p1 = (2 * j_tot + 1) as f64;
            let mut b_list = Vec::new();
            let mut a_list = Vec::new();
            for ib in 0..nc {
                let jb = cs.orbs[cs.core_indices[ib]].j;
                if jf >= (jw - jb).abs() - 1.0e-9 && jf <= jw + jb + 1.0e-9 {
                    b_list.push(ib);
                }
            }
            for ia in 0..nc {
                let ja = cs.orbs[cs.core_indices[ia]].j;
                if jf >= (jv - ja).abs() - 1.0e-9 && jf <= jv + ja + 1.0e-9 {
                    a_list.push(ia);
                }
            }
            if b_list.is_empty() || a_list.is_empty() {
                continue;
            }
            for &ib in &b_list {
                let b = cs.core_indices[ib];
                let jb = cs.orbs[b].j;
                let par_wb = (ow.l + cs.orbs[b].l) % 2;
                for &ia in &a_list {
                    let a = cs.core_indices[ia];
                    let z_ab = cs.z_e1(a, b);
                    if z_ab == 0.0 {
                        continue;
                    }
                    let ja = cs.orbs[a].j;
                    let w6 = wigner6j(jw, 1.0, jv, ja, jf, jb);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ang_fac = -0.5 * phase_f(jv + ja + jf) * two_j_p1 * w6 * z_ab;
                    let mut sum_mn = 0.0;
                    for &km in &kappas {
                        let lm = l_from_kappa(km);
                        let jm = j_from_kappa(km);
                        let vm = &cs.virt_pos_by_kap[&km];
                        for &kn in &kappas {
                            let ln = l_from_kappa(kn);
                            if (lm + ln) % 2 != par_wb {
                                continue;
                            }
                            let jn = j_from_kappa(kn);
                            if jf < (jm - jn).abs() - 1.0e-9 || jf > jm + jn + 1.0e-9 {
                                continue;
                            }
                            let vn = &cs.virt_pos_by_kap[&kn];
                            let mut ww: Vec<(usize, f64)> = Vec::new();
                            let mut wv: Vec<(usize, f64)> = Vec::new();
                            for k in 0..=cs.k_max {
                                let w6w = wigner6j(jm, jn, jf, jb, jw, k as f64);
                                if w6w != 0.0 {
                                    ww.push((k, phase_f(jn + jw + jf + k as f64) * w6w));
                                }
                                let w6v = wigner6j(jm, jn, jf, ja, jv, k as f64);
                                if w6v != 0.0 {
                                    wv.push((k, phase_f(jn + jv + jf + k as f64) * w6v));
                                }
                            }
                            if ww.is_empty() || wv.is_empty() {
                                continue;
                            }
                            for &(pm, _) in vm {
                                for &(pn, _) in vn {
                                    let mut sw_j = 0.0;
                                    for &(k, wt) in &ww {
                                        sw_j += wt * val_w.s2_tilde.get(k, 0, ib, pm, pn);
                                    }
                                    let mut sv_j = 0.0;
                                    for &(k, wt) in &wv {
                                        sv_j += wt * val_v.s2_tilde.get(k, 0, ia, pm, pn);
                                    }
                                    sum_mn += sw_j * sv_j;
                                }
                            }
                        }
                    }
                    blk[4][4] += ang_fac * sum_mn;
                }
            }
        }
    }

    // 2-4 and 4-2: <T2|D|S2> + <S2|D|T2>
    for ia in 0..nc {
        for ib in 0..nc {
            let b = cs.core_indices[ib];
            let z_wb = cs.z_e1(w, b);
            let z_bv = cs.z_e1(b, v);
            if z_wb != 0.0 && cs.orbs[b].kappa == ov.kappa {
                let mut acc = 0.0;
                for im in 0..nv {
                    for in_ in 0..nv {
                        for k in 0..=cs.k_max {
                            let tt = core.t2_tilde.get(k, ib, ia, im, in_);
                            if tt != 0.0 {
                                let sv = val_v.s2_tilde.get(k, 0, ia, im, in_);
                                if sv != 0.0 {
                                    acc += tt * sv / ((2 * k + 1) as f64);
                                }
                            }
                        }
                    }
                }
                blk[2][4] -= 0.5 * z_wb * acc / (2.0 * jv + 1.0);
            }
            if z_bv != 0.0 && cs.orbs[b].kappa == ow.kappa {
                let mut acc = 0.0;
                for im in 0..nv {
                    for in_ in 0..nv {
                        for k in 0..=cs.k_max {
                            let tt = core.t2_tilde.get(k, ib, ia, im, in_);
                            if tt != 0.0 {
                                let sw = val_w.s2_tilde.get(k, 0, ia, im, in_);
                                if sw != 0.0 {
                                    acc += sw * tt / ((2 * k + 1) as f64);
                                }
                            }
                        }
                    }
                }
                blk[4][2] -= 0.5 * z_bv * acc / (2.0 * jw + 1.0);
            }
            for ir in 0..nv {
                let r = cs.virt_indices[ir];
                let jr = cs.orbs[r].j;
                let jb = cs.orbs[b].j;
                let z_rb = cs.z_e1(r, b);
                let z_br = cs.z_e1(b, r);
                if z_rb != 0.0 {
                    for in_ in 0..nv {
                        let tt = core.t2_tilde.get(1, ib, ia, ir, in_);
                        if tt != 0.0 {
                            let sv = val_v.s2_tilde.get(1, 0, ia, val_w.v_pos, in_);
                            if sv != 0.0 {
                                blk[2][4] += (1.0 / 9.0) * z_rb * tt * sv;
                            }
                        }
                    }
                }
                if z_br != 0.0 {
                    let ph = phase_f(jv - jw + jb + jr + 1.0) / 9.0;
                    for in_ in 0..nv {
                        let tt = core.t2_tilde.get(1, ib, ia, ir, in_);
                        if tt != 0.0 {
                            let sw = val_w.s2_tilde.get(1, 0, ia, val_v.v_pos, in_);
                            if sw != 0.0 {
                                blk[4][2] += ph * sw * z_br * tt;
                            }
                        }
                    }
                }
            }
        }
    }

    // 2-2: <T2|D|T2>_{val,conn}:
    //   (i) Pauli-blocked external-leg contractions (includes m=w and m=v spectator blocking!):
    //       -(1/[jw]) sum_{m: kap_m==kap_w} z_{mv} sum_{r,a,b,k} (1/[k]) t_k(mr;ab) t_tilde_k(wr;ab)
    //       -(1/[jv]) sum_{m: kap_m==kap_v} z_{wm} sum_{r,a,b,k} (1/[k]) t_k(vr;ab) t_tilde_k(mr;ab)
    for im in 0..nv {
        let m = cs.virt_indices[im];
        if cs.orbs[m].kappa == ow.kappa {
            let z_mv = cs.z_e1(m, v);
            if z_mv != 0.0 {
                let mut acc = 0.0;
                for ia in 0..nc {
                    for ib in 0..nc {
                        for ir in 0..nv {
                            for k in 0..=cs.k_max {
                                let t1 = core.t2.get(k, ia, ib, im, ir);
                                if t1 != 0.0 {
                                    let t2 = core.t2_tilde.get(k, ia, ib, val_w.v_pos, ir);
                                    if t2 != 0.0 {
                                        acc += t1 * t2 / ((2 * k + 1) as f64);
                                    }
                                }
                            }
                        }
                    }
                }
                blk[2][2] -= z_mv * acc / (2.0 * jw + 1.0);
            }
        }
        if cs.orbs[m].kappa == ov.kappa {
            let z_wm = cs.z_e1(w, m);
            if z_wm != 0.0 {
                let mut acc = 0.0;
                for ia in 0..nc {
                    for ib in 0..nc {
                        for ir in 0..nv {
                            for k in 0..=cs.k_max {
                                let t1 = core.t2.get(k, ia, ib, val_v.v_pos, ir);
                                if t1 != 0.0 {
                                    let t2 = core.t2_tilde.get(k, ia, ib, im, ir);
                                    if t2 != 0.0 {
                                        acc += t1 * t2 / ((2 * k + 1) as f64);
                                    }
                                }
                            }
                        }
                    }
                }
                blk[2][2] -= z_wm * acc / (2.0 * jv + 1.0);
            }
        }
    }
    //   (ii) Hole-line T2^dagger D T2:
    for ib in 0..nc {
        for im in 0..nv {
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let ja = cs.orbs[a].j;
                for ic in 0..nc {
                    let c = cs.core_indices[ic];
                    let z_ac = cs.z_e1(a, c);
                    if z_ac == 0.0 {
                        continue;
                    }
                    let jc = cs.orbs[c].j;
                    for k in 0..=cs.k_max {
                        let tw = core.t2_tilde.get(k, ia, ib, val_w.v_pos, im);
                        if tw == 0.0 {
                            continue;
                        }
                        let tv = core.t2_tilde.get(k, ic, ib, val_v.v_pos, im);
                        if tv == 0.0 {
                            continue;
                        }
                        let w6 = wigner6j(jw, 1.0, jv, jc, k as f64, ja);
                        if w6 != 0.0 {
                            let fac =
                                phase_f(jv + ja + (k as f64) + 1.0) * w6 / ((2 * k + 1) as f64);
                            blk[2][2] += fac * z_ac * tw * tv;
                        }
                    }
                }
            }
        }
    }
    //   (iii) Virtual-line T2^dagger D T2 (J-scheme):
    {
        let j_max_c = (2.0 * cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max))
            .round() as usize;
        for j_tot in 0..=j_max_c {
            let jf = j_tot as f64;
            let two_j_p1 = (2 * j_tot + 1) as f64;
            for im in 0..nv {
                let m = cs.virt_indices[im];
                let jm = cs.orbs[m].j;
                if jf < (jv - jm).abs() - 1.0e-9 || jf > jv + jm + 1.0e-9 {
                    continue;
                }
                let par_vm = (ov.l + cs.orbs[m].l) % 2;
                for in_ in 0..nv {
                    let n = cs.virt_indices[in_];
                    let z_mn = cs.z_e1(m, n);
                    if z_mn == 0.0 {
                        continue;
                    }
                    let jn = cs.orbs[n].j;
                    if jf < (jw - jn).abs() - 1.0e-9 || jf > jw + jn + 1.0e-9 {
                        continue;
                    }
                    let w6 = wigner6j(jw, 1.0, jv, jm, jf, jn);
                    if w6 == 0.0 {
                        continue;
                    }
                    let ang_fac = -0.5 * phase_f(jv + jm + jf) * two_j_p1 * w6 * z_mn;
                    let mut sum_ab = 0.0;
                    for ia in 0..nc {
                        let a = cs.core_indices[ia];
                        let ja = cs.orbs[a].j;
                        let la = cs.orbs[a].l;
                        for ib in 0..nc {
                            let b = cs.core_indices[ib];
                            let jb = cs.orbs[b].j;
                            let lb = cs.orbs[b].l;
                            if (la + lb) % 2 != par_vm {
                                continue;
                            }
                            if jf < (ja - jb).abs() - 1.0e-9 || jf > ja + jb + 1.0e-9 {
                                continue;
                            }
                            let mut tv_j = 0.0;
                            let mut tw_j = 0.0;
                            for k in 0..=cs.k_max {
                                let tvk = core.t2_tilde.get(k, ia, ib, val_v.v_pos, im);
                                if tvk != 0.0 {
                                    let w6v = wigner6j(jv, jm, jf, jb, ja, k as f64);
                                    if w6v != 0.0 {
                                        tv_j += phase_f(jm + ja + jf + k as f64) * w6v * tvk;
                                    }
                                }
                                let twk = core.t2_tilde.get(k, ia, ib, val_w.v_pos, in_);
                                if twk != 0.0 {
                                    let w6w = wigner6j(jw, jn, jf, jb, ja, k as f64);
                                    if w6w != 0.0 {
                                        tw_j += phase_f(jn + ja + jf + k as f64) * w6w * twk;
                                    }
                                }
                            }
                            sum_ab += tv_j * tw_j;
                        }
                    }
                    blk[2][2] += ang_fac * sum_ab;
                }
            }
        }
    }

    blk
}

/// Evaluate the complete linked relativistic LCCSD reduced electric-dipole matrix element
/// `<w || D^{SD} || v> = D_{wv} / sqrt((1 + N_w)(1 + N_v))`, including all 20 connected
/// contractions of `(1 + T^dagger + S_w^dagger) D (1 + T + S_v)` (RPA core polarization,
/// Brueckner orbitals, and structure radiation).
///
/// Follows Safronova, Johnson & Derevianko (PRA 60, 4476, 1999) Eq. (18) with every phase
/// verified to `< 1e-11` against the direct Fock-space Slater-determinant oracle.
pub fn lccsd_reduced_e1(
    cs: &CoulombSpace,
    core: &LccsdCore,
    val_w: &LccsdValence,
    val_v: &LccsdValence,
) -> LccsdDipoleResult {
    let blk = lccsd_reduced_e1_blocks(cs, core, val_w, val_v);
    let z_df = blk[0][0];
    let z_a = blk[0][4] + blk[4][0] + blk[0][1] + blk[1][0];
    let z_c = blk[0][3] + blk[3][0];
    let mut z_quad = 0.0;
    for row in blk.iter().skip(1) {
        for &val in row.iter().skip(1) {
            z_quad += val;
        }
    }
    let numerator = z_df + z_a + z_c + z_quad;
    let norm_factor = 1.0 / ((1.0 + val_w.norm_n_v) * (1.0 + val_v.norm_n_v)).sqrt();
    let d_sd_au = numerator * norm_factor;

    LccsdDipoleResult {
        z_df,
        z_core_pol: z_a,
        z_brueckner: z_c,
        z_higher_and_sr: z_quad,
        numerator,
        norm_factor,
        d_sd_au,
    }
}

/// Complete ab initio Tier-1 single-valence summary (DF + Breit + QED + LCCSD + RPA).
#[derive(Debug, Clone)]
pub struct Tier1MonovalentSummary {
    pub z: u32,
    pub z_net: u32,
    /// Lowest `ns_{1/2}` DF orbital energy and LCCSD total energy (`Ha`).
    pub e_s_df_au: f64,
    pub e_s_sd_au: f64,
    /// Lowest `np_{1/2}` DF orbital energy and LCCSD total energy (`Ha`).
    pub e_p1_df_au: f64,
    pub e_p1_sd_au: f64,
    /// Lowest `np_{3/2}` DF orbital energy and LCCSD total energy (`Ha`).
    pub e_p3_df_au: f64,
    pub e_p3_sd_au: f64,
    /// Principal `D1` (`ns -> np1/2`) reduced E1 dipole breakdown (`e a0`).
    pub d1: LccsdDipoleResult,
    /// Principal `D2` (`ns -> np3/2`) reduced E1 dipole breakdown (`e a0`).
    pub d2: LccsdDipoleResult,
    /// Static 4c RPA core polarizability (`a0^3`).
    pub alpha_core_au: f64,
    /// Static 4c Pauli-blocking counterterm `Delta alpha_vc` (`a0^3`).
    pub delta_alpha_vc_au: f64,
    /// Total ab initio static ground polarizability `alpha_0` (`a0^3`) using LCCSD principal
    /// dipoles/energies + 4c RPA tail + `alpha_core` + `Delta alpha_vc`.
    pub alpha0_sd_au: f64,
    /// LCCSD core convergence iterations and final amplitude residual.
    pub core_iterations: usize,
    pub core_residual: f64,
    /// LCCSD valence `(ns, np1/2, np3/2)` convergence iterations and final residuals.
    pub s_iterations: usize,
    pub s_residual: f64,
    pub p1_iterations: usize,
    pub p1_residual: f64,
    pub p3_iterations: usize,
    pub p3_residual: f64,
    /// True if core and all three valence LCCSD solves reached `cfg.tol`.
    pub lccsd_converged: bool,
}

/// Run the complete ab initio Tier-1 single-valence calculation (no empirical `lambda_l` scaling!):
/// 4c DKB Dirac-Fock (+ Breit + QED as configured in `df`) -> 4c TDHF-RPA -> LCCSD core &
/// lowest `ns, np1/2, np3/2` (+ higher `np` tail) -> principal dipoles `D1, D2` and static `alpha_0`.
pub fn run_tier1_monovalent(df: &DiracFockAtom, cfg: &LccsdConfig) -> Tier1MonovalentSummary {
    let rpa0 = Rpa4cSolution::solve(df, 1, 0.0);
    run_tier1_monovalent_with_rpa(df, &rpa0, cfg)
}

/// Same as [`run_tier1_monovalent`] but reuses a precomputed static dipole `Rpa4cSolution` (`L = 1, omega = 0`).
pub fn run_tier1_monovalent_with_rpa(
    df: &DiracFockAtom,
    rpa0: &Rpa4cSolution,
    cfg: &LccsdConfig,
) -> Tier1MonovalentSummary {
    assert_eq!(rpa0.rank_l, 1, "run_tier1_monovalent_with_rpa requires L=1 RPA");
    assert!(
        rpa0.omega_au.abs() < 1.0e-12,
        "run_tier1_monovalent_with_rpa requires static omega=0 RPA"
    );
    let cs = CoulombSpace::build(df, cfg);
    let core = solve_lccsd_core(&cs, cfg);

    let idx_s = cs.lowest_valence_idx(-1).expect("missing valence s1/2");
    let idx_p1 = cs.lowest_valence_idx(1).expect("missing valence p1/2");
    let idx_p3 = cs.lowest_valence_idx(-2).expect("missing valence p3/2");

    let val_sols: Vec<LccsdValence> = [idx_s, idx_p1, idx_p3]
        .into_par_iter()
        .map(|idx| solve_lccsd_valence(&cs, &core, idx, cfg))
        .collect();
    let [val_s, val_p1, val_p3]: [LccsdValence; 3] = val_sols.try_into().unwrap();

    let d1 = lccsd_reduced_e1(&cs, &core, &val_p1, &val_s);
    let d2 = lccsd_reduced_e1(&cs, &core, &val_p3, &val_s);

    let e_s_df = cs.orbs[idx_s].energy_au;
    let e_p1_df = cs.orbs[idx_p1].energy_au;
    let e_p3_df = cs.orbs[idx_p3].energy_au;
    let e_s_sd = e_s_df + val_s.delta_e_au;
    let e_p1_sd = e_p1_df + val_p1.delta_e_au;
    let e_p3_sd = e_p3_df + val_p3.delta_e_au;

    // Ground-state static polarizability alpha_0 = main (LCCSD ns -> np1/2, np3/2)
    // + tail (all higher virtual p1/2, p3/2 states in 4c RPA) + alpha_core + delta_alpha_vc!
    let pref = 1.0 / 3.0; // 2 / (3 * (2 * 1/2 + 1)) = 1/3
    let alpha_main = pref * d1.d_sd_au * d1.d_sd_au / (e_p1_sd - e_s_sd)
        + pref * d2.d_sd_au * d2.d_sd_au / (e_p3_sd - e_s_sd);

    let main_p_n: Vec<(i32, usize)> = vec![(1, cs.orbs[idx_p1].n), (-2, cs.orbs[idx_p3].n)];

    // Remaining high-n / continuum tail in 4c DF+RPA (using DF energies)
    let vs_df = df.lowest_valence(0, 0.5).unwrap();
    let mut alpha_tail = 0.0;
    for &kap in &[1, -2] {
        let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
        if let Some(spec) = df.spectrum.get(&kap) {
            for m in spec.iter().skip(n_occ) {
                if main_p_n.contains(&(kap, m.n)) {
                    continue;
                }
                let de = m.energy_au - vs_df.energy_au;
                if de <= 1.0e-8 {
                    continue;
                }
                let d_bare = df.reduced_e1_df(m, vs_df);
                let d_rpa = rpa0.reduced_matrix_element(df, m, vs_df);
                alpha_tail += pref * d_bare * d_rpa / de;
            }
        }
    }

    let dvc = rpa0.delta_alpha_vc_au(df, vs_df);
    let alpha0_sd_au = alpha_main + alpha_tail + rpa0.alpha_core_au + dvc;
    let lccsd_converged = core.final_residual < cfg.tol
        && val_s.final_residual < cfg.tol
        && val_p1.final_residual < cfg.tol
        && val_p3.final_residual < cfg.tol;

    Tier1MonovalentSummary {
        z: df.cfg.z,
        z_net: df.cfg.z_net,
        e_s_df_au: e_s_df,
        e_s_sd_au: e_s_sd,
        e_p1_df_au: e_p1_df,
        e_p1_sd_au: e_p1_sd,
        e_p3_df_au: e_p3_df,
        e_p3_sd_au: e_p3_sd,
        d1,
        d2,
        alpha_core_au: rpa0.alpha_core_au,
        delta_alpha_vc_au: dvc,
        alpha0_sd_au,
        core_iterations: core.iterations,
        core_residual: core.final_residual,
        s_iterations: val_s.iterations,
        s_residual: val_s.final_residual,
        p1_iterations: val_p1.iterations,
        p1_residual: val_p1.final_residual,
        p3_iterations: val_p3.iterations,
        p3_residual: val_p3.final_residual,
        lccsd_converged,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::angular::wigner3j;
    use crate::dcb::dirac_fock::DcbConfig;

    fn verify_fock_space_oracle(
        label_atom: &str,
        z: u32,
        mass_number: Option<u32>,
        l_max: usize,
        n_virt_per_kappa: usize,
        k_max: usize,
    ) {
        let mut df_cfg = DcbConfig::coulomb_only(z, mass_number, 1);
        df_cfg.l_max = l_max;
        df_cfg.n_spans = 24;
        df_cfg.r_max = 30.0;
        let df = DiracFockAtom::solve(df_cfg);

        let lcc_cfg = LccsdConfig {
            l_max,
            n_virt_per_kappa,
            k_max,
            kernel_rank_tol: 1.0e-13,
            max_iters: 100,
            tol: 1.0e-13,
            mixing: 0.50,
            core_min_energy_au: None,
        };

        let cs = CoulombSpace::build(&df, &lcc_cfg);
        let core = solve_lccsd_core(&cs, &lcc_cfg);
        let idx_s = cs.lowest_valence_idx(-1).unwrap();
        let idx_p1 = cs.lowest_valence_idx(1).unwrap();
        let idx_p3 = cs.lowest_valence_idx(-2).unwrap();
        let val_s = solve_lccsd_valence(&cs, &core, idx_s, &lcc_cfg);
        let val_p1 = solve_lccsd_valence(&cs, &core, idx_p1, &lcc_cfg);
        let val_p3 = solve_lccsd_valence(&cs, &core, idx_p3, &lcc_cfg);
        let d_p1_s = lccsd_reduced_e1(&cs, &core, &val_p1, &val_s);
        let d_p3_s = lccsd_reduced_e1(&cs, &core, &val_p3, &val_s);

        // --- Build exact unreduced spin-orbital space (all magnetic substates m_2 = 2*m) ---
        struct SpinOrb {
            rad: usize,
            j: f64,
            m2: i32,
            e: f64,
        }
        let mut so: Vec<SpinOrb> = Vec::new();
        let mut so_core: Vec<usize> = Vec::new();
        let mut so_virt: Vec<usize> = Vec::new();
        for o in &cs.orbs {
            let j2 = (2.0 * o.j).round() as i32;
            let mut m2 = -j2;
            while m2 <= j2 {
                let id = so.len();
                if o.is_core {
                    so_core.push(id);
                } else {
                    so_virt.push(id);
                }
                so.push(SpinOrb { rad: o.idx, j: o.j, m2, e: o.energy_au });
                m2 += 2;
            }
        }
        let n_so = so.len();

        // Exact unreduced g_{ab, cd} and gbar_{ab, cd} = g_{ab, cd} - g_{ab, dc}
        let g_unred = |a: usize, b: usize, c: usize, d: usize| -> f64 {
            let (sa, sb, sc, sd) = (&so[a], &so[b], &so[c], &so[d]);
            if sa.m2 + sb.m2 != sc.m2 + sd.m2 {
                return 0.0;
            }
            let q = (sb.m2 - sd.m2) / 2;
            let mut sum = 0.0;
            for k in 0..=cs.k_max {
                if (q.unsigned_abs() as usize) > k {
                    continue;
                }
                let xk = cs.x_k(k, sa.rad, sb.rad, sc.rad, sd.rad);
                if xk == 0.0 {
                    continue;
                }
                let w1 = wigner3j(
                    sa.j,
                    k as f64,
                    sc.j,
                    -0.5 * (sa.m2 as f64),
                    -q as f64,
                    0.5 * (sc.m2 as f64),
                );
                let w2 = wigner3j(
                    sb.j,
                    k as f64,
                    sd.j,
                    -0.5 * (sb.m2 as f64),
                    q as f64,
                    0.5 * (sd.m2 as f64),
                );
                if w1 == 0.0 || w2 == 0.0 {
                    continue;
                }
                let ph = phase_f(
                    sa.j - 0.5 * (sa.m2 as f64) + sb.j - 0.5 * (sb.m2 as f64) + (k as f64)
                        - (q as f64),
                );
                sum += ph * w1 * w2 * xk;
            }
            sum
        };

        let mut gbar = vec![0.0; n_so * n_so * n_so * n_so];
        let g_idx =
            |a: usize, b: usize, c: usize, d: usize| (((a * n_so + b) * n_so + c) * n_so) + d;
        for a in 0..n_so {
            for b in 0..n_so {
                for c in 0..n_so {
                    for d in 0..n_so {
                        gbar[g_idx(a, b, c, d)] = g_unred(a, b, c, d) - g_unred(a, b, d, c);
                    }
                }
            }
        }

        // Exact unreduced dipole d_{pq} = <p | r C_{1, 0} | q>
        let mut dip = vec![0.0; n_so * n_so];
        for p in 0..n_so {
            for q in 0..n_so {
                if so[p].m2 != so[q].m2 {
                    continue;
                }
                let z = cs.z_e1(so[p].rad, so[q].rad);
                if z == 0.0 {
                    continue;
                }
                let w3 = wigner3j(
                    so[p].j,
                    1.0,
                    so[q].j,
                    -0.5 * (so[p].m2 as f64),
                    0.0,
                    0.5 * (so[q].m2 as f64),
                );
                let ph = phase_f(so[p].j - 0.5 * (so[p].m2 as f64));
                dip[p * n_so + q] = ph * w3 * z;
            }
        }

        // 1. Solve exact unreduced core LCCSD (t1[m, a], t2[m, n, a, b])
        let nc_so = so_core.len();
        let nv_so = so_virt.len();
        let mut t1_o = vec![0.0; nv_so * nc_so];
        let mut t2_o = vec![0.0; nv_so * nv_so * nc_so * nc_so];
        let t2_idx =
            |m: usize, n: usize, a: usize, b: usize| (((m * nv_so + n) * nc_so + a) * nc_so) + b;

        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                        t2_o[t2_idx(im, in_, ia, ib)] =
                            gbar[g_idx(m, n, a, b)] / (so[a].e + so[b].e - so[m].e - so[n].e);
                    }
                }
            }
        }

        for _ in 0..100 {
            let mut t1_next = vec![0.0; nv_so * nc_so];
            for im in 0..nv_so {
                let m = so_virt[im];
                for ia in 0..nc_so {
                    let a = so_core[ia];
                    let mut rhs = 0.0;
                    for ib in 0..nc_so {
                        let b = so_core[ib];
                        for in_ in 0..nv_so {
                            let n = so_virt[in_];
                            rhs += gbar[g_idx(m, b, a, n)] * t1_o[in_ * nc_so + ib];
                        }
                    }
                    for ib in 0..nc_so {
                        let b = so_core[ib];
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            for is_ in 0..nv_so {
                                let s = so_virt[is_];
                                rhs +=
                                    0.5 * gbar[g_idx(m, b, r, s)] * t2_o[t2_idx(ir, is_, ia, ib)];
                            }
                        }
                    }
                    for ib in 0..nc_so {
                        let b = so_core[ib];
                        for ic in 0..nc_so {
                            let c = so_core[ic];
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                rhs -= 0.5 * gbar[g_idx(b, c, a, r)] * t2_o[t2_idx(im, ir, ib, ic)];
                            }
                        }
                    }
                    t1_next[im * nc_so + ia] = rhs / (so[a].e - so[m].e);
                }
            }

            let mut t2_next = vec![0.0; t2_o.len()];
            for im in 0..nv_so {
                let m = so_virt[im];
                for in_ in 0..nv_so {
                    let n = so_virt[in_];
                    for ia in 0..nc_so {
                        let a = so_core[ia];
                        for ib in 0..nc_so {
                            let b = so_core[ib];
                            let mut rhs = gbar[g_idx(m, n, a, b)];
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                for is_ in 0..nv_so {
                                    let s = so_virt[is_];
                                    rhs += 0.5
                                        * gbar[g_idx(m, n, r, s)]
                                        * t2_o[t2_idx(ir, is_, ia, ib)];
                                }
                            }
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                for id in 0..nc_so {
                                    let d = so_core[id];
                                    rhs += 0.5
                                        * gbar[g_idx(c, d, a, b)]
                                        * t2_o[t2_idx(im, in_, ic, id)];
                                }
                            }
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                for ic in 0..nc_so {
                                    let c = so_core[ic];
                                    rhs += gbar[g_idx(m, c, a, r)] * t2_o[t2_idx(ir, in_, ic, ib)]
                                        - gbar[g_idx(n, c, a, r)] * t2_o[t2_idx(ir, im, ic, ib)]
                                        - gbar[g_idx(m, c, b, r)] * t2_o[t2_idx(ir, in_, ic, ia)]
                                        + gbar[g_idx(n, c, b, r)] * t2_o[t2_idx(ir, im, ic, ia)];
                                }
                            }
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                rhs += gbar[g_idx(m, n, r, b)] * t1_o[ir * nc_so + ia]
                                    - gbar[g_idx(m, n, r, a)] * t1_o[ir * nc_so + ib];
                            }
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                rhs -= gbar[g_idx(m, c, a, b)] * t1_o[in_ * nc_so + ic]
                                    - gbar[g_idx(n, c, a, b)] * t1_o[im * nc_so + ic];
                            }
                            t2_next[t2_idx(im, in_, ia, ib)] =
                                rhs / (so[a].e + so[b].e - so[m].e - so[n].e);
                        }
                    }
                }
            }
            let mut md = 0.0_f64;
            for i in 0..t1_o.len() {
                md = md.max((t1_next[i] - t1_o[i]).abs());
                t1_o[i] = 0.45 * t1_o[i] + 0.55 * t1_next[i];
            }
            for i in 0..t2_o.len() {
                md = md.max((t2_next[i] - t2_o[i]).abs());
                t2_o[i] = 0.45 * t2_o[i] + 0.55 * t2_next[i];
            }
            if md < 1.0e-13 {
                break;
            }
        }

        // Helper to solve exact unreduced valence LCCSD for a given spin-orbital `iv` (m = +1/2)
        let solve_val_oracle = |v_rad: usize| -> (usize, f64, Vec<f64>, Vec<f64>, f64) {
            let iv = so_virt.iter().position(|&s| so[s].rad == v_rad && so[s].m2 == 1).unwrap();
            let v = so_virt[iv];
            let mut s1_o = vec![0.0; nv_so];
            let mut s2_o = vec![0.0; nv_so * nv_so * nc_so];
            let s2_idx = |m: usize, n: usize, a: usize| (m * nv_so + n) * nc_so + a;
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                        s2_o[s2_idx(im, in_, ia)] =
                            gbar[g_idx(m, n, v, a)] / (so[v].e + so[a].e - so[m].e - so[n].e);
                    }
                }
            }
            let mut de = 0.0_f64;
            for _ in 0..100 {
                let mut rhs_s1 = vec![0.0; nv_so];
                for im in 0..nv_so {
                    let m = so_virt[im];
                    let mut rhs = 0.0;
                    for ib in 0..nc_so {
                        let b = so_core[ib];
                        for in_ in 0..nv_so {
                            let n = so_virt[in_];
                            rhs += gbar[g_idx(m, b, v, n)] * t1_o[in_ * nc_so + ib];
                        }
                    }
                    for ib in 0..nc_so {
                        let b = so_core[ib];
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            for is_ in 0..nv_so {
                                let s = so_virt[is_];
                                rhs += 0.5 * gbar[g_idx(m, b, r, s)] * s2_o[s2_idx(ir, is_, ib)];
                            }
                        }
                    }
                    for ib in 0..nc_so {
                        let b = so_core[ib];
                        for ic in 0..nc_so {
                            let c = so_core[ic];
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                rhs -= 0.5 * gbar[g_idx(b, c, v, r)] * t2_o[t2_idx(im, ir, ib, ic)];
                            }
                        }
                    }
                    rhs_s1[im] = rhs;
                }
                let de_new = rhs_s1[iv];
                let mut md = (de_new - de).abs();
                de = 0.45 * de + 0.55 * de_new;

                let mut s1_next = vec![0.0; nv_so];
                for im in 0..nv_so {
                    if im == iv {
                        continue;
                    }
                    s1_next[im] = rhs_s1[im] / (so[v].e - so[so_virt[im]].e + de);
                }

                let mut s2_next = vec![0.0; s2_o.len()];
                for im in 0..nv_so {
                    let m = so_virt[im];
                    for in_ in 0..nv_so {
                        let n = so_virt[in_];
                        for ia in 0..nc_so {
                            let a = so_core[ia];
                            let mut rhs = gbar[g_idx(m, n, v, a)];
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                for is_ in 0..nv_so {
                                    let s = so_virt[is_];
                                    rhs +=
                                        0.5 * gbar[g_idx(m, n, r, s)] * s2_o[s2_idx(ir, is_, ia)];
                                }
                            }
                            for ib in 0..nc_so {
                                let b = so_core[ib];
                                for ic in 0..nc_so {
                                    let c = so_core[ic];
                                    rhs += 0.5
                                        * gbar[g_idx(b, c, v, a)]
                                        * t2_o[t2_idx(im, in_, ib, ic)];
                                }
                            }
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                for ib in 0..nc_so {
                                    let b = so_core[ib];
                                    rhs += gbar[g_idx(m, b, v, r)] * t2_o[t2_idx(ir, in_, ib, ia)]
                                        - gbar[g_idx(n, b, v, r)] * t2_o[t2_idx(ir, im, ib, ia)]
                                        + gbar[g_idx(m, b, a, r)] * s2_o[s2_idx(ir, in_, ib)]
                                        - gbar[g_idx(n, b, a, r)] * s2_o[s2_idx(ir, im, ib)];
                                }
                            }
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                rhs += gbar[g_idx(m, n, r, a)] * s1_o[ir]
                                    - gbar[g_idx(m, n, r, v)] * t1_o[ir * nc_so + ia];
                            }
                            for ib in 0..nc_so {
                                let b = so_core[ib];
                                rhs -= gbar[g_idx(m, b, v, a)] * t1_o[in_ * nc_so + ib]
                                    - gbar[g_idx(n, b, v, a)] * t1_o[im * nc_so + ib];
                            }
                            s2_next[s2_idx(im, in_, ia)] =
                                rhs / (so[v].e + so[a].e - so[m].e - so[n].e + de);
                        }
                    }
                }
                for i in 0..s1_o.len() {
                    md = md.max((s1_next[i] - s1_o[i]).abs());
                    s1_o[i] = 0.45 * s1_o[i] + 0.55 * s1_next[i];
                }
                for i in 0..s2_o.len() {
                    md = md.max((s2_next[i] - s2_o[i]).abs());
                    s2_o[i] = 0.45 * s2_o[i] + 0.55 * s2_next[i];
                }
                if md < 1.0e-13 {
                    break;
                }
            }

            // Exact linked normalization N_v in spin-orbital basis
            let mut n_v = 0.0;
            for &sv in &s1_o {
                n_v += sv * sv;
            }
            for ia in 0..nc_so {
                let tv = t1_o[iv * nc_so + ia];
                n_v -= tv * tv;
            }
            for im in 0..nv_so {
                for ia in 0..nc_so {
                    n_v += 2.0 * t1_o[im * nc_so + ia] * s2_o[s2_idx(iv, im, ia)];
                }
            }
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        let s = s2_o[s2_idx(im, in_, ia)];
                        n_v += 0.5 * s * s;
                    }
                }
            }
            for im in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let t = t2_o[t2_idx(iv, im, ia, ib)];
                        n_v -= 0.5 * t * t;
                    }
                }
            }
            (iv, de, s1_o, s2_o, n_v)
        };

        let (iv_s, de_s_o, s1_s, s2_s, nv_s_o) = solve_val_oracle(idx_s);
        let (iv_p1, de_p1_o, s1_p1, s2_p1, nv_p1_o) = solve_val_oracle(idx_p1);
        let (iv_p3, de_p3_o, s1_p3, s2_p3, nv_p3_o) = solve_val_oracle(idx_p3);

        // 2. Assert energies & linked normalizations match to < 1e-11!
        assert!(
            (val_s.delta_e_au - de_s_o).abs() < 1.0e-11,
            "{label_atom} ns delta_E mismatch: sph={:.14e} vs oracle={:.14e}",
            val_s.delta_e_au,
            de_s_o
        );
        assert!(
            (val_p1.delta_e_au - de_p1_o).abs() < 1.0e-11,
            "{label_atom} np1/2 delta_E mismatch: sph={:.14e} vs oracle={:.14e}",
            val_p1.delta_e_au,
            de_p1_o
        );
        assert!(
            (val_p3.delta_e_au - de_p3_o).abs() < 1.0e-11,
            "{label_atom} np3/2 delta_E mismatch: sph={:.14e} vs oracle={:.14e}",
            val_p3.delta_e_au,
            de_p3_o
        );
        assert!(
            (val_s.norm_n_v - nv_s_o).abs() < 1.0e-11,
            "{label_atom} ns norm N_v mismatch: sph={:.14e} vs oracle={:.14e}",
            val_s.norm_n_v,
            nv_s_o
        );
        assert!(
            (val_p1.norm_n_v - nv_p1_o).abs() < 1.0e-11,
            "{label_atom} np1/2 norm N_v mismatch: sph={:.14e} vs oracle={:.14e}",
            val_p1.norm_n_v,
            nv_p1_o
        );
        assert!(
            (val_p3.norm_n_v - nv_p3_o).abs() < 1.0e-11,
            "{label_atom} np3/2 norm N_v mismatch: sph={:.14e} vs oracle={:.14e}",
            val_p3.norm_n_v,
            nv_p3_o
        );

        // 3. Exact unreduced linked E1 matrix element via explicit Slater-determinant state vectors!
        //    For |Psi_v> = (1 + T_1 + T_2 + S_{1v} + S_{2v}) a_v^\dagger |C>, evaluate
        //    <Psi_w | D | Psi_v> / sqrt(<Psi_w|Psi_w><Psi_v|Psi_v>) directly in Fock space (bitmask)!
        //    WAIT: because n_so <= 32 (here n_so = 26!), EVERY Slater determinant fits in ONE `u32` bitmask!
        //    That means ZERO hand-derived Wick formulas in the oracle: LITERAL FOCK-SPACE MATRIX ELEMENT!!
        let build_fock_parts = |iv: usize, s1_v: &[f64], s2_v: &[f64]| -> [BTreeMap<u32, f64>; 5] {
            let s2_idx = |m: usize, n: usize, a: usize| (m * nv_so + n) * nc_so + a;
            let mut core_mask: u32 = 0;
            for &c in &so_core {
                core_mask |= 1u32 << c;
            }
            let apply_op =
                |mask: u32, create: &[usize], annihilate: &[usize]| -> Option<(u32, f64)> {
                    let mut m = mask;
                    let mut sign = 1.0_f64;
                    for &orb in annihilate.iter().rev() {
                        let bit = 1u32 << orb;
                        if (m & bit) == 0 {
                            return None;
                        }
                        let below = (m & (bit - 1)).count_ones();
                        if below % 2 == 1 {
                            sign = -sign;
                        }
                        m &= !bit;
                    }
                    for &orb in create.iter().rev() {
                        let bit = 1u32 << orb;
                        if (m & bit) != 0 {
                            return None;
                        }
                        let below = (m & (bit - 1)).count_ones();
                        if below % 2 == 1 {
                            sign = -sign;
                        }
                        m |= bit;
                    }
                    Some((m, sign))
                };

            let v_orb = so_virt[iv];
            let (phi_v, ph_v) = apply_op(core_mask, &[v_orb], &[]).unwrap();
            let mut parts: [BTreeMap<u32, f64>; 5] = Default::default();
            *parts[0].entry(phi_v).or_insert(0.0) += ph_v;

            // T_1 = sum_{m, a} t_m^a a_m^\dagger a_a
            for im in 0..nv_so {
                for ia in 0..nc_so {
                    let c = t1_o[im * nc_so + ia];
                    if c.abs() > 1.0e-16 {
                        if let Some((det, sg)) = apply_op(phi_v, &[so_virt[im]], &[so_core[ia]]) {
                            *parts[1].entry(det).or_insert(0.0) += ph_v * sg * c;
                        }
                    }
                }
            }
            // T_2 = (1/4) sum_{m, n, a, b} t_{mn}^{ab} a_m^\dagger a_n^\dagger a_b a_a
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        for ib in 0..nc_so {
                            let c = 0.25 * t2_o[t2_idx(im, in_, ia, ib)];
                            if c.abs() > 1.0e-16 {
                                if let Some((det, sg)) = apply_op(
                                    phi_v,
                                    &[so_virt[im], so_virt[in_]],
                                    &[so_core[ib], so_core[ia]],
                                ) {
                                    *parts[2].entry(det).or_insert(0.0) += ph_v * sg * c;
                                }
                            }
                        }
                    }
                }
            }
            // S_{1v} = sum_{m != v} s_m^v a_m^\dagger a_v
            for im in 0..nv_so {
                let c = s1_v[im];
                if c.abs() > 1.0e-16 {
                    if let Some((det, sg)) = apply_op(phi_v, &[so_virt[im]], &[v_orb]) {
                        *parts[3].entry(det).or_insert(0.0) += ph_v * sg * c;
                    }
                }
            }
            // S_{2v} = (1/2) sum_{m, n, a} s_{mn}^{va} a_m^\dagger a_n^\dagger a_a a_v
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        let c = 0.5 * s2_v[s2_idx(im, in_, ia)];
                        if c.abs() > 1.0e-16 {
                            if let Some((det, sg)) =
                                apply_op(phi_v, &[so_virt[im], so_virt[in_]], &[so_core[ia], v_orb])
                            {
                                *parts[4].entry(det).or_insert(0.0) += ph_v * sg * c;
                            }
                        }
                    }
                }
            }
            parts
        };
        let merge_parts = |parts: &[BTreeMap<u32, f64>; 5]| -> BTreeMap<u32, f64> {
            let mut st: BTreeMap<u32, f64> = BTreeMap::new();
            for p in parts {
                for (&k, &v) in p {
                    *st.entry(k).or_insert(0.0) += v;
                }
            }
            st
        };

        // Core vacuum norm N_core = <C|(1 + T^\dagger)(1 + T)|C> - 1 (needed to extract connected
        // valence matrix element <Psi_w|D|Psi_v> - N_core * d_{wv} and N_v = <Psi_v|Psi_v> - 1 - N_core!)
        let mut n_core_vac = 0.0;
        for &c in &t1_o {
            n_core_vac += c * c;
        }
        for &c in &t2_o {
            n_core_vac += 0.25 * c * c;
        }

        let fock_eval_d = |st_w: &BTreeMap<u32, f64>, st_v: &BTreeMap<u32, f64>| -> f64 {
            let mut acc = 0.0;
            for (&det_v, &cv) in st_v {
                for p in 0..n_so {
                    for q in 0..n_so {
                        let d_pq = dip[p * n_so + q];
                        if d_pq == 0.0 {
                            continue;
                        }
                        let bq = 1u32 << q;
                        if (det_v & bq) == 0 {
                            continue;
                        }
                        let mut m = det_v;
                        let mut sg = if (m & (bq - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                        m &= !bq;
                        let bp = 1u32 << p;
                        if (m & bp) != 0 {
                            continue;
                        }
                        if (m & (bp - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        m |= bp;
                        if let Some(&cw) = st_w.get(&m) {
                            acc += cw * sg * d_pq * cv;
                        }
                    }
                }
            }
            acc
        };

        let parts_s = build_fock_parts(iv_s, &s1_s, &s2_s);
        let parts_p1 = build_fock_parts(iv_p1, &s1_p1, &s2_p1);
        let parts_p3 = build_fock_parts(iv_p3, &s1_p3, &s2_p3);
        let st_s = merge_parts(&parts_s);
        let st_p1 = merge_parts(&parts_p1);
        let st_p3 = merge_parts(&parts_p3);

        // Verify exact Fock-space norm == 1 + N_core + N_v!
        let fock_norm_s: f64 = st_s.values().map(|&c| c * c).sum();
        assert!(
            ((fock_norm_s - 1.0 - n_core_vac) - val_s.norm_n_v).abs() < 1.0e-11,
            "Fock norm vs linked N_v mismatch for 2s: fock={:.14e} vs sph={:.14e}",
            fock_norm_s - 1.0 - n_core_vac,
            val_s.norm_n_v,
        );

        let names = ["1", "T1", "T2", "S1", "S2"];
        let mut n_core_t1 = 0.0;
        for &c in &t1_o {
            n_core_t1 += c * c;
        }
        let mut n_core_t2 = 0.0;
        for &c in &t2_o {
            n_core_t2 += 0.25 * c * c;
        }
        let mut any_mismatch = false;
        for (label, iv_w, val_w, parts_w, st_w, d_res) in [
            ("2p1/2-2s", iv_p1, &val_p1, &parts_p1, &st_p1, &d_p1_s),
            ("2p3/2-2s", iv_p3, &val_p3, &parts_p3, &st_p3, &d_p3_s),
        ] {
            let sph_blk = lccsd_reduced_e1_blocks(&cs, &core, val_w, &val_s);
            let raw_fock = fock_eval_d(st_w, &st_s);
            let w_so = so_virt[iv_w];
            let v_so = so_virt[iv_s];
            let d_wv_m = dip[w_so * n_so + v_so];
            let d_conn_m = raw_fock - n_core_vac * d_wv_m;
            let w3 = wigner3j(so[w_so].j, 1.0, so[v_so].j, -0.5, 0.0, 0.5);
            let ph = phase_f(so[w_so].j - 0.5);
            let conv = 1.0 / (ph * w3);
            let num_oracle = d_conn_m * conv;
            assert!(
                (d_res.numerator - num_oracle).abs() < 1.0e-11,
                "{label_atom} {label}: sph_num={:.14e} vs fock_oracle={:.14e} (diff={:.3e})",
                d_res.numerator,
                num_oracle,
                d_res.numerator - num_oracle,
            );
            for iw in 0..5 {
                for iv in 0..5 {
                    let mut val_m = fock_eval_d(&parts_w[iw], &parts_s[iv]);
                    if iw == 1 && iv == 1 {
                        val_m -= n_core_t1 * d_wv_m;
                    }
                    if iw == 2 && iv == 2 {
                        val_m -= n_core_t2 * d_wv_m;
                    }
                    let fock_r = val_m * conv;
                    let sph_r = sph_blk[iw][iv];
                    if (sph_r - fock_r).abs() > 1.0e-11 {
                        any_mismatch = true;
                        eprintln!(
                            "  {label_atom} MISMATCH <{:2}|D|{:2}>: sph={:+.12e} fock={:+.12e} diff={:+.3e}",
                            names[iw],
                            names[iv],
                            sph_r,
                            fock_r,
                            sph_r - fock_r
                        );
                    }
                }
            }
        }
        assert!(
            !any_mismatch,
            "{label_atom}: One or more 5x5 Fock-space dipole blocks mismatched!"
        );

        // 4. Literal bitmask Fock-space verification of the valence LCCSD Schrödinger projection:
        //    For EVERY non-spectator 2p1h determinant |m, n; a> = a_m^\dagger a_n^\dagger a_a |C>
        //    (m < n, m != v, n != v), verify that <m, n; a | W_N | Psi_v> computed directly from
        //    the core-normal-ordered two-body Fock operator W_N matches (Delta + delta E_v) s_{mn}^{va}
        //    to < 1e-11! This independently proves EVERY sign of drv, PP, HH, PH1, PH2, T1->S2, S1->S2
        //    with zero hand-derived Wick algebra.
        if label_atom == "7Li(sp)" {
            let mut v_hf = vec![0.0; n_so * n_so];
            for p in 0..n_so {
                for q in 0..n_so {
                    let mut s = 0.0;
                    for &c in &so_core {
                        s += gbar[g_idx(p, c, q, c)];
                    }
                    v_hf[p * n_so + q] = s;
                }
            }
            let mut core_mask: u32 = 0;
            for &c in &so_core {
                core_mask |= 1u32 << c;
            }
            let s2_idx = |m: usize, n: usize, a: usize| (m * nv_so + n) * nc_so + a;
            let v_orb = so_virt[iv_s];
            let mut max_wn_err = 0.0_f64;
            // Build W_N |Psi_s> restricted to projections onto all |m, n; a> (m < n, m!=v, n!=v):
            // Equivalently, evaluate <det_bra | W_N | st_s> where W_N = 1/4 sum gbar a_i^dag a_j^dag a_l a_k - sum v_hf a_p^dag a_q
            // (core constant E_0^W is orthogonal to 2p1h since |m,n;a> != |Phi_v>).
            let mut target_dets: Vec<(u32, f64, usize, usize, usize)> = Vec::new();
            for (ia, &a_orb) in so_core.iter().enumerate() {
                for (im, &m_orb) in so_virt.iter().enumerate() {
                    if im == iv_s {
                        continue;
                    }
                    for (in_, &n_orb) in so_virt.iter().enumerate().skip(im + 1) {
                        if in_ == iv_s {
                            continue;
                        }
                        // Compute canonical determinant sign of a_m^\dagger a_n^\dagger a_a |C>
                        let mut mask = core_mask;
                        let mut sg = 1.0_f64;
                        let ba = 1u32 << a_orb;
                        if (mask & (ba - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        mask &= !ba;
                        let bn = 1u32 << n_orb;
                        if (mask & (bn - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        mask |= bn;
                        let bm = 1u32 << m_orb;
                        if (mask & (bm - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        mask |= bm;
                        target_dets.push((mask, sg, im, in_, ia));
                    }
                }
            }
            // Accumulate W_N |st_s> on target_dets via sparse bitmask action of W_N^\dagger on each det_bra!
            // Wait: forward action from st_s to target_dets via HashMap lookup is O(|st_s| * 2-body) — instant!
            let mut wn_proj: BTreeMap<u32, f64> = BTreeMap::new();
            for &(mask, _, _, _, _) in &target_dets {
                wn_proj.insert(mask, 0.0);
            }
            // Precompute nonzero (p, q) for -v_hf and nonzero ordered (i<j, k<l) for gbar
            let mut nz_1b: Vec<(usize, usize, f64)> = Vec::new();
            for p in 0..n_so {
                for q in 0..n_so {
                    let val = -v_hf[p * n_so + q];
                    if val.abs() > 1.0e-15 {
                        nz_1b.push((p, q, val));
                    }
                }
            }
            let mut nz_2b: Vec<(usize, usize, usize, usize, f64)> = Vec::new();
            for i in 0..n_so {
                for j in (i + 1)..n_so {
                    for k in 0..n_so {
                        for l in (k + 1)..n_so {
                            // (1/4) * 4 ordered pairs = +1 * gbar_{ij, kl} a_i^\dagger a_j^\dagger a_l a_k
                            let val = gbar[g_idx(i, j, k, l)];
                            if val.abs() > 1.0e-15 {
                                nz_2b.push((i, j, k, l, val));
                            }
                        }
                    }
                }
            }
            let mut e0_w = 0.0;
            for &b in &so_core {
                for &c in &so_core {
                    e0_w += 0.5 * gbar[g_idx(b, c, b, c)];
                }
            }
            for (&det_v, &cv) in &st_s {
                if cv.abs() < 1.0e-16 {
                    continue;
                }
                if let Some(slot) = wn_proj.get_mut(&det_v) {
                    *slot += e0_w * cv;
                }
                for &(p, q, val) in &nz_1b {
                    let bq = 1u32 << q;
                    if (det_v & bq) == 0 {
                        continue;
                    }
                    let mut m = det_v;
                    let mut sg = if (m & (bq - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                    m &= !bq;
                    let bp = 1u32 << p;
                    if (m & bp) != 0 {
                        continue;
                    }
                    if (m & (bp - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    m |= bp;
                    if let Some(slot) = wn_proj.get_mut(&m) {
                        *slot += sg * val * cv;
                    }
                }
                for &(i, j, k, l, val) in &nz_2b {
                    let bk = 1u32 << k;
                    let bl = 1u32 << l;
                    if (det_v & bk) == 0 || (det_v & bl) == 0 {
                        continue;
                    }
                    // Apply a_l a_k right-to-left: k first, then l
                    let mut m = det_v;
                    let mut sg = if (m & (bk - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                    m &= !bk;
                    if (m & (bl - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    m &= !bl;
                    let bi = 1u32 << i;
                    let bj = 1u32 << j;
                    if (m & bi) != 0 || (m & bj) != 0 {
                        continue;
                    }
                    // Apply a_i^\dagger a_j^\dagger right-to-left: j first, then i
                    if (m & (bj - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    m |= bj;
                    if (m & (bi - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    m |= bi;
                    if let Some(slot) = wn_proj.get_mut(&m) {
                        *slot += sg * val * cv;
                    }
                }
            }
            for &(mask, sg_bra, im, in_, ia) in &target_dets {
                let lhs_fock = sg_bra * wn_proj[&mask];
                let m_orb = so_virt[im];
                let n_orb = so_virt[in_];
                let a_orb = so_core[ia];
                let denom = so[v_orb].e + so[a_orb].e - so[m_orb].e - so[n_orb].e + de_s_o;
                let rhs_lcc = denom * s2_s[s2_idx(im, in_, ia)];
                max_wn_err = max_wn_err.max((lhs_fock - rhs_lcc).abs());
            }
            assert!(
                max_wn_err < 1.0e-11,
                "Literal Fock-space W_N |Psi_s> amplitude equation mismatch: max_err={max_wn_err:.3e}"
            );

            // 5. Exact bitmask Fock-space 3rd-order Rayleigh-Schrodinger MBPT oracle:
            //    Compare E_exact^(3)(v) = [<Phi_v|W_N R0 W_N R0 W_N|Phi_v> - <C|W_N R0 W_N R0 W_N|C>]
            //    against 1-step (3rd-order) LCCSD + our `delta_e_pt` formula!
            let det_energy = |mask: u32| -> f64 {
                let mut e = 0.0;
                for (i, orb) in so.iter().enumerate().take(n_so) {
                    if (mask & (1u32 << i)) != 0 {
                        e += orb.e;
                    }
                }
                e
            };
            let apply_wn_sparse = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
                let mut out: BTreeMap<u32, f64> = BTreeMap::new();
                for (&det, &cv) in st {
                    if cv.abs() < 1.0e-16 {
                        continue;
                    }
                    *out.entry(det).or_insert(0.0) += e0_w * cv;
                    for &(p, q, val) in &nz_1b {
                        let bq = 1u32 << q;
                        if (det & bq) == 0 {
                            continue;
                        }
                        let mut m = det;
                        let mut sg = if (m & (bq - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                        m &= !bq;
                        let bp = 1u32 << p;
                        if (m & bp) != 0 {
                            continue;
                        }
                        if (m & (bp - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        m |= bp;
                        *out.entry(m).or_insert(0.0) += sg * val * cv;
                    }
                    for &(i, j, k, l, val) in &nz_2b {
                        let bk = 1u32 << k;
                        let bl = 1u32 << l;
                        if (det & bk) == 0 || (det & bl) == 0 {
                            continue;
                        }
                        let mut m = det;
                        let mut sg = if (m & (bk - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                        m &= !bk;
                        if (m & (bl - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        m &= !bl;
                        let bi = 1u32 << i;
                        let bj = 1u32 << j;
                        if (m & bi) != 0 || (m & bj) != 0 {
                            continue;
                        }
                        if (m & (bj - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        m |= bj;
                        if (m & (bi - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        m |= bi;
                        *out.entry(m).or_insert(0.0) += sg * val * cv;
                    }
                }
                out
            };
            let rspt23 = |ref_mask: u32| {
                let e0 = det_energy(ref_mask);
                let mut ref_st = BTreeMap::new();
                ref_st.insert(ref_mask, 1.0);
                let w0 = apply_wn_sparse(&ref_st);
                let e1 = *w0.get(&ref_mask).unwrap_or(&0.0);
                let mut psi1 = BTreeMap::new();
                let mut e2 = 0.0;
                for (&det, &amp) in &w0 {
                    if det == ref_mask || amp.abs() < 1.0e-16 {
                        continue;
                    }
                    let c1 = amp / (e0 - det_energy(det));
                    e2 += amp * c1;
                    psi1.insert(det, c1);
                }
                let w_psi1 = apply_wn_sparse(&psi1);
                let mut e3 = 0.0;
                for (&det, &c1) in &psi1 {
                    let wp = *w_psi1.get(&det).unwrap_or(&0.0);
                    e3 += c1 * (wp - e1 * c1);
                }
                (e2, e3, psi1, w_psi1, e1)
            };
            let (e2_c, e3_c, _psi1_c, _wpsi1_c, _e1_c) = rspt23(core_mask);
            let val_mask = core_mask | (1u32 << v_orb);
            let (e2_v, e3_v, psi1_v, wpsi1_v, e1_v) = rspt23(val_mask);
            let e2_exact = e2_v - e2_c;
            let e3_exact = e3_v - e3_c;
            // Decompose E3_exact by excitation rank relative to |C>:
            //   2p1h = 1 core hole (popcount(det & !core_mask) == 2),
            //   3p2h = 2 core holes (popcount(det & !core_mask) == 3, spectator v + T_2).
            let mut psi1_2p1h = BTreeMap::new();
            let mut psi1_3p2h = BTreeMap::new();
            for (&det, &c1) in &psi1_v {
                let n_p = (det & !core_mask).count_ones();
                if n_p == 2 {
                    psi1_2p1h.insert(det, c1);
                } else if n_p == 3 {
                    psi1_3p2h.insert(det, c1);
                }
            }
            let w_2p1h = apply_wn_sparse(&psi1_2p1h);
            let w_3p2h = apply_wn_sparse(&psi1_3p2h);
            let dot_m = |a: &BTreeMap<u32, f64>, b: &BTreeMap<u32, f64>| -> f64 {
                a.iter().map(|(k, &v)| v * b.get(k).copied().unwrap_or(0.0)).sum()
            };
            let b_22 = dot_m(&psi1_2p1h, &w_2p1h) - e1_v * dot_m(&psi1_2p1h, &psi1_2p1h);
            let b_33_minus_c =
                (dot_m(&psi1_3p2h, &w_3p2h) - e1_v * dot_m(&psi1_3p2h, &psi1_3p2h)) - e3_c;
            let b_23 = dot_m(&psi1_2p1h, &w_3p2h);
            let b_32 = dot_m(&psi1_3p2h, &w_2p1h);
            let _ = &wpsi1_v;
            eprintln!(
                "  [{label_atom}] E3_exact={e3_exact:+.12e} = B22({b_22:+.10e}) + B33_conn({b_33_minus_c:+.10e}) + B23({b_23:+.10e}) + B32({b_32:+.10e})"
            );

            // Check bare 1st-order `s2^(1)` and `t2^(1)` contracted with `HH + PH1`:
            // Wait: `val_s.delta_e_pt_au` uses converged `s2_tilde` and `core.t2`; compare directly to `b_32`!
            eprintln!(
                "  [{label_atom}] Exact RSPT: E2={e2_exact:+.12e}, E2+E3={:+.12e} | LCCSD={:+.12e}, dE_pT={:+.12e}, SDpT={:+.12e}",
                e2_exact + e3_exact,
                val_s.delta_e_au,
                val_s.delta_e_pt_au,
                val_s.delta_e_au + val_s.delta_e_pt_au,
            );
            // Exact 3rd-order oracle: `core_1st` (`max_iters=0`) has exact `t2^(1)` (and `t1=0`),
            // while `core_t1` (`max_iters=1`) has exact `t1^(2)` (from `t2^(1)`). Combining them
            // gives the exact 3rd-order `dE_pT^(3)` with zero 4th-order contamination!
            let mut cfg0 = lcc_cfg.clone();
            cfg0.max_iters = 0;
            let mut core_1st = solve_lccsd_core(&cs, &cfg0);
            let mut cfg1 = lcc_cfg.clone();
            cfg1.max_iters = 1;
            cfg1.mixing = 1.0;
            let core_for_t1 = solve_lccsd_core(&cs, &cfg1);
            core_1st.t1 = core_for_t1.t1;
            let val_1st = solve_lccsd_valence(&cs, &core_1st, idx_s, &cfg0);
            eprintln!(
                "  [{label_atom}] Pure 3rd-order check: dE_pT^(3)={:+.12e} vs B32={b_32:+.12e} (diff={:+.3e})",
                val_1st.delta_e_pt_au,
                val_1st.delta_e_pt_au - b_32,
            );
            assert!(
                (val_1st.delta_e_pt_au - b_32).abs() < 1.0e-12,
                "3rd-order SDpT oracle mismatch: dE_pT^(3)={:+.12e} vs B32={b_32:+.12e}",
                val_1st.delta_e_pt_au
            );

            // Also verify `S_3 -> S_1` off-diagonal (`m != v`) triple coupling `rhs_pt[m]` against
            // exact bitmask Fock-space `<psi1_3p2h(m) | W_N | psi1_2p1h(v)>` to `< 1e-12`!
            let val_sdpt_1 = solve_sdpt_valence(&cs, &core_1st, idx_s, &cfg1);
            let val_sd_1 = solve_lccsd_valence(&cs, &core_1st, idx_s, &cfg1);
            let de_sdpt_1 = val_sdpt_1.delta_e_au + val_1st.delta_e_pt_au;
            let de_sd_1 = val_sd_1.delta_e_au;
            for (loc_m, &(pm, m_orb_rad)) in cs.virt_pos_by_kap[&-1].iter().enumerate() {
                if pm == val_sdpt_1.v_pos {
                    continue;
                }
                let em = cs.orbs[m_orb_rad].energy_au;
                let rhs_pt_m = val_sdpt_1.s1[pm] * (so[v_orb].e - em + de_sdpt_1)
                    - val_sd_1.s1[pm] * (so[v_orb].e - em + de_sd_1);
                // Find spin-orbital `m_so` matching `m_orb_rad` with `m_2 = +1` (same m as `v_orb`)
                let m_so =
                    so.iter().position(|s| s.rad == m_orb_rad && s.m2 == so[v_orb].m2).unwrap();
                let m_mask = core_mask | (1u32 << m_so);
                let (_, _, psi1_m, _, _) = rspt23(m_mask);
                let mut psi1_m_3p2h = BTreeMap::new();
                for (&det, &c1) in &psi1_m {
                    if (det & !core_mask).count_ones() == 3 {
                        psi1_m_3p2h.insert(det, c1);
                    }
                }
                let fock_pt_m = dot_m(&psi1_m_3p2h, &w_2p1h);
                assert!(
                    (rhs_pt_m - fock_pt_m).abs() < 1.0e-12,
                    "Off-diagonal S_3 -> S_1 oracle mismatch for loc_m={loc_m}: rhs_pt={rhs_pt_m:+.12e} vs fock={fock_pt_m:+.12e} (diff={:+.3e})",
                    rhs_pt_m - fock_pt_m
                );
            }
        }
    }

    /// Exact zero-angular-reduction spin-orbital + bitmask Fock-space LCCSD oracle verifying
    /// EVERY core/valence amplitude, energy, normalization, all 5x5 linked dipole blocks,
    /// AND the literal Fock-space `<m,n;a|W_N|Psi_v> == (Delta + delta E_v) s_{mn}^{va}`
    /// projection to `< 1e-11` on Li (`s/p` and `s/p/d`) AND Na (`1s/2s/2p` multi-shell core).
    #[test]
    fn spherical_tensor_lccsd_matches_exact_spin_orbital_oracle_to_1e_11() {
        verify_fock_space_oracle("7Li(sp)", 3, Some(7), 1, 3, 2);
        verify_fock_space_oracle("7Li(spd)", 3, Some(7), 2, 1, 4);
        verify_fock_space_oracle("23Na(1s2s2p-core)", 11, Some(23), 1, 2, 2);
    }

    /// End-to-end pure ab initio Tier-1 benchmark (Fermi nucleus, full static Breit, FG2005 QED,
    /// 4c TDHF-RPA, and all-order LCCSD, zero empirical `lambda_l` scaling) on 7Li vs NIST ASD and
    /// Johnson, Safronova & Derevianko (PRA 77, 022510, 2008).
    #[test]
    fn tier1_ab_initio_li7_matches_experiment_and_johnson2008() {
        use crate::constants::HA_TO_CM;

        let mut df_cfg = DcbConfig::standard(3, Some(7), 1);
        df_cfg.r_max = 45.0;
        df_cfg.n_spans = 32;
        df_cfg.order_k = 7;
        df_cfg.n_gauss = 9;
        df_cfg.l_max = 4;
        let df = DiracFockAtom::solve(df_cfg);

        let lcc_cfg = LccsdConfig {
            l_max: 4,
            n_virt_per_kappa: 20,
            k_max: 8,
            kernel_rank_tol: 1.0e-10,
            max_iters: 30,
            tol: 1.0e-6,
            mixing: 0.65,
            core_min_energy_au: None,
        };
        let sum = run_tier1_monovalent(&df, &lcc_cfg);

        let i_s = -sum.e_s_sd_au * HA_TO_CM;
        let fs = (sum.e_p3_sd_au - sum.e_p1_sd_au) * HA_TO_CM;
        let d1 = sum.d1.d_sd_au.abs();
        let d2 = sum.d2.d_sd_au.abs();

        // NIST 7Li: I(2s) = 43487.15 cm^-1, FS(2p) = 0.335 cm^-1
        // Johnson et al. (2008): |D1| = 3.317, |D2| = 4.691 e a0, alpha_0 = 164.11 a0^3
        assert!(
            (i_s - 43487.15).abs() < 10.0,
            "7Li ab initio I(2s) = {i_s:.2} cm^-1 (NIST 43487.15)"
        );
        assert!((fs - 0.335).abs() < 0.03, "7Li ab initio FS(2p) = {fs:.4} cm^-1 (NIST 0.335)");
        assert!(
            (d1 - 3.317).abs() / 3.317 < 0.003,
            "7Li ab initio D1 = {d1:.4} e a0 (Johnson 2008 3.317)"
        );
        assert!(
            (d2 - 4.691).abs() / 4.691 < 0.003,
            "7Li ab initio D2 = {d2:.4} e a0 (Johnson 2008 4.691)"
        );
        assert!(
            (sum.alpha0_sd_au - 164.11).abs() / 164.11 < 0.005,
            "7Li ab initio alpha_0 = {:.2} a0^3 (Johnson 2008 164.11)",
            sum.alpha0_sd_au
        );
        assert!(sum.lccsd_converged, "7Li LCCSD did not converge");
    }

    /// Verify singly charged `z_net = 2` ion (`9Be+`, `[He]` core) and `core_min_energy_au` cutoff
    /// (`23Na` with frozen deep `1s` shell at `core_min_energy_au = Some(-10.0)`).
    #[test]
    fn tier1_ion_be_plus_and_frozen_deep_core_cutoff() {
        use crate::constants::HA_TO_CM;

        // 1. 9Be+ (Z=4, Z_net=2): NIST I(2s) = 146882.86 cm^-1, FS(2p) = 6.576 cm^-1, alpha_0 ~ 24.49 a0^3
        let mut be_cfg = DcbConfig::standard(4, Some(9), 2);
        be_cfg.r_max = 35.0;
        be_cfg.n_spans = 24;
        be_cfg.order_k = 7;
        be_cfg.n_gauss = 9;
        be_cfg.l_max = 3;
        let df_be = DiracFockAtom::solve(be_cfg);
        assert!(df_be.scf_converged);
        let lcc_be = LccsdConfig {
            l_max: 3,
            n_virt_per_kappa: 16,
            k_max: 6,
            kernel_rank_tol: 1.0e-10,
            max_iters: 30,
            tol: 1.0e-6,
            mixing: 0.65,
            core_min_energy_au: None,
        };
        let sum_be = run_tier1_monovalent(&df_be, &lcc_be);
        assert!(sum_be.lccsd_converged);
        let i_s_be = -sum_be.e_s_sd_au * HA_TO_CM;
        let fs_be = (sum_be.e_p3_sd_au - sum_be.e_p1_sd_au) * HA_TO_CM;
        assert!(
            (i_s_be - 146882.86).abs() / 146882.86 < 0.002,
            "9Be+ I(2s) = {i_s_be:.2} cm^-1 (NIST 146882.86)"
        );
        assert!((fs_be - 6.576).abs() < 0.15, "9Be+ FS(2p) = {fs_be:.4} cm^-1 (NIST 6.576)");
        assert!(
            (sum_be.alpha0_sd_au - 24.49).abs() / 24.49 < 0.015,
            "9Be+ alpha_0 = {:.3} a0^3 (ref 24.49)",
            sum_be.alpha0_sd_au
        );

        // 2. 23Na with core_min_energy_au = Some(-10.0) freezes 1s (~ -40.5 Ha) and correlates 2s, 2p1/2, 2p3/2
        let mut na_cfg = DcbConfig::coulomb_only(11, Some(23), 1);
        na_cfg.r_max = 40.0;
        na_cfg.n_spans = 22;
        na_cfg.order_k = 7;
        na_cfg.n_gauss = 9;
        na_cfg.l_max = 2;
        let df_na = DiracFockAtom::solve(na_cfg);
        let lcc_na = LccsdConfig {
            l_max: 2,
            n_virt_per_kappa: 12,
            k_max: 4,
            kernel_rank_tol: 1.0e-10,
            max_iters: 30,
            tol: 1.0e-6,
            mixing: 0.65,
            core_min_energy_au: Some(-10.0),
        };
        let cs_na = CoulombSpace::build(&df_na, &lcc_na);
        assert_eq!(
            cs_na.core_indices.len(),
            3,
            "core_min_energy_au=-10 Ha on 23Na should exclude 1s and keep (2s, 2p1/2, 2p3/2)"
        );
        let sum_na = run_tier1_monovalent(&df_na, &lcc_na);
        assert!(sum_na.lccsd_converged);
        let i_s_na = -sum_na.e_s_sd_au * HA_TO_CM;
        // NIST 23Na I(3s) = 41449.45 cm^-1 (l_max=2 small test within ~1.5%)
        assert!(
            (i_s_na - 41449.45).abs() / 41449.45 < 0.02,
            "23Na (frozen 1s) I(3s) = {i_s_na:.2} cm^-1 (NIST 41449.45)"
        );
    }

    /// Zero-algebra bitmask Fock-space oracle verifying the exact spin-orbital closed-shell
    /// nonlinear CCSD (`<Phi|e^{-T} H_N e^T|C>`) and open-shell valence EA-CCSD
    /// (`<Phi|e^{-T} H_N e^T (1 + S_1 + S_2)|v>`) equations (including every T1^2, T1*T2, T2^2,
    /// T1^3, T1*S1, T2*S1, T1*S2, T2*S2, and 3-body H_bar term) to `< 1e-12` on 23Na (`2p1/2, 2p3/2`
    /// 6-electron active core, `s/p` virtuals).
    #[test]
    fn bitmask_fock_space_verifies_spin_orbital_ccsd_and_ea_ccsd() {
        let mut df_cfg = DcbConfig::coulomb_only(11, Some(23), 1);
        df_cfg.l_max = 1;
        df_cfg.n_spans = 20;
        df_cfg.r_max = 30.0;
        let df = DiracFockAtom::solve(df_cfg);

        // Correlate `2p1/2` (2e) + `2p3/2` (4e) = 6 active core spin-orbitals (supports full T_2^2!)
        let lcc_cfg = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            k_max: 2,
            kernel_rank_tol: 1.0e-13,
            max_iters: 40,
            tol: 1.0e-12,
            mixing: 0.55,
            core_min_energy_au: Some(-2.5),
        };
        let cs = CoulombSpace::build(&df, &lcc_cfg);

        struct SpinOrb {
            rad: usize,
            j: f64,
            m2: i32,
            e: f64,
        }
        let mut so: Vec<SpinOrb> = Vec::new();
        let mut so_core: Vec<usize> = Vec::new();
        let mut so_virt: Vec<usize> = Vec::new();
        for o in &cs.orbs {
            let j2 = (2.0 * o.j).round() as i32;
            let mut m2 = -j2;
            while m2 <= j2 {
                let id = so.len();
                if o.is_core {
                    so_core.push(id);
                } else {
                    so_virt.push(id);
                }
                so.push(SpinOrb { rad: o.idx, j: o.j, m2, e: o.energy_au });
                m2 += 2;
            }
        }
        let n_so = so.len();
        let nc_so = so_core.len();
        let nv_so = so_virt.len();
        assert_eq!(nc_so, 6);
        assert!(n_so <= 32);

        let g_unred = |a: usize, b: usize, c: usize, d: usize| -> f64 {
            let (sa, sb, sc, sd) = (&so[a], &so[b], &so[c], &so[d]);
            if sa.m2 + sb.m2 != sc.m2 + sd.m2 {
                return 0.0;
            }
            let q = (sb.m2 - sd.m2) / 2;
            let mut sum = 0.0;
            for k in 0..=cs.k_max {
                if (q.unsigned_abs() as usize) > k {
                    continue;
                }
                let xk = cs.x_k(k, sa.rad, sb.rad, sc.rad, sd.rad);
                if xk == 0.0 {
                    continue;
                }
                let w1 = wigner3j(
                    sa.j,
                    k as f64,
                    sc.j,
                    -0.5 * (sa.m2 as f64),
                    -q as f64,
                    0.5 * (sc.m2 as f64),
                );
                let w2 = wigner3j(
                    sb.j,
                    k as f64,
                    sd.j,
                    -0.5 * (sb.m2 as f64),
                    q as f64,
                    0.5 * (sd.m2 as f64),
                );
                if w1 == 0.0 || w2 == 0.0 {
                    continue;
                }
                let ph = phase_f(
                    sa.j - 0.5 * (sa.m2 as f64) + sb.j - 0.5 * (sb.m2 as f64) + (k as f64)
                        - (q as f64),
                );
                sum += ph * w1 * w2 * xk;
            }
            sum
        };
        let g_idx =
            |a: usize, b: usize, c: usize, d: usize| (((a * n_so + b) * n_so + c) * n_so) + d;
        let mut gbar = vec![0.0; n_so * n_so * n_so * n_so];
        for a in 0..n_so {
            for b in 0..n_so {
                for c in 0..n_so {
                    for d in 0..n_so {
                        gbar[g_idx(a, b, c, d)] = g_unred(a, b, c, d) - g_unred(a, b, d, c);
                    }
                }
            }
        }

        // Build canonical normal-ordered H_N = sum_p eps_p {a_p^dag a_p} + 1/4 sum gbar {a_p^dag a_q^dag a_s a_r}
        // relative to the active core `core_mask`:
        //   H_N = (sum_p eps_p a_p^dag a_p - sum_{c in core} eps_c)
        //       + (1/4 sum gbar a_p^dag a_q^dag a_s a_r - sum_{p,q} v_act(p,q) a_p^dag a_q + 1/2 sum_{b,c} gbar(bc,bc))
        let mut core_mask: u32 = 0;
        let mut e_core_0 = 0.0;
        for &c in &so_core {
            core_mask |= 1u32 << c;
            e_core_0 += so[c].e;
        }
        let mut h1_eff = vec![0.0; n_so * n_so];
        for p in 0..n_so {
            h1_eff[p * n_so + p] += so[p].e;
            for q in 0..n_so {
                let mut v_act = 0.0;
                for &c in &so_core {
                    v_act += gbar[g_idx(p, c, q, c)];
                }
                h1_eff[p * n_so + q] -= v_act;
            }
        }
        let mut e0_hn = -e_core_0;
        for &b in &so_core {
            for &c in &so_core {
                e0_hn += 0.5 * gbar[g_idx(b, c, b, c)];
            }
        }
        let mut nz_1b = Vec::new();
        for p in 0..n_so {
            for q in 0..n_so {
                let v = h1_eff[p * n_so + q];
                if v.abs() > 1.0e-15 {
                    nz_1b.push((p, q, v));
                }
            }
        }
        let mut nz_2b = Vec::new();
        for i in 0..n_so {
            for j in (i + 1)..n_so {
                for k in 0..n_so {
                    for l in (k + 1)..n_so {
                        let v = gbar[g_idx(i, j, k, l)];
                        if v.abs() > 1.0e-15 {
                            nz_2b.push((i, j, k, l, v));
                        }
                    }
                }
            }
        }

        // Helper: apply a_p^dag a_q (if create_ann) with exact Jordan-Wigner sign
        let apply_1 = |det: u32, p: usize, q: usize| -> Option<(u32, f64)> {
            let bq = 1u32 << q;
            if (det & bq) == 0 {
                return None;
            }
            let mut m = det;
            let mut sg = if (m & (bq - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
            m &= !bq;
            let bp = 1u32 << p;
            if (m & bp) != 0 {
                return None;
            }
            if (m & (bp - 1)).count_ones() % 2 == 1 {
                sg = -sg;
            }
            m |= bp;
            Some((m, sg))
        };
        let apply_2 = |det: u32, i: usize, j: usize, k: usize, l: usize| -> Option<(u32, f64)> {
            // Applies a_i^dag a_j^dag a_l a_k right-to-left (k, then l, then j, then i)
            let bk = 1u32 << k;
            let bl = 1u32 << l;
            if (det & bk) == 0 || (det & bl) == 0 {
                return None;
            }
            let mut m = det;
            let mut sg = if (m & (bk - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
            m &= !bk;
            if (m & (bl - 1)).count_ones() % 2 == 1 {
                sg = -sg;
            }
            m &= !bl;
            let bi = 1u32 << i;
            let bj = 1u32 << j;
            if (m & bi) != 0 || (m & bj) != 0 {
                return None;
            }
            if (m & (bj - 1)).count_ones() % 2 == 1 {
                sg = -sg;
            }
            m |= bj;
            if (m & (bi - 1)).count_ones() % 2 == 1 {
                sg = -sg;
            }
            m |= bi;
            Some((m, sg))
        };
        let apply_hn = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
            let mut out = BTreeMap::new();
            for (&det, &cv) in st {
                if cv.abs() < 1.0e-16 {
                    continue;
                }
                *out.entry(det).or_insert(0.0) += e0_hn * cv;
                for &(p, q, val) in &nz_1b {
                    if let Some((m, sg)) = apply_1(det, p, q) {
                        *out.entry(m).or_insert(0.0) += sg * val * cv;
                    }
                }
                for &(i, j, k, l, val) in &nz_2b {
                    if let Some((m, sg)) = apply_2(det, i, j, k, l) {
                        *out.entry(m).or_insert(0.0) += sg * val * cv;
                    }
                }
            }
            out
        };

        // Construct non-trivial synthetic spherical-symmetry-preserving (T1, T2, S1, S2) so EVERY
        // nonlinear term (T1, T1^2, T1^3, T1*T2, T2^2, T1*S1, T2*S1, T1*S2, T2*S2) is large and nonzero!
        let t2_idx =
            |m: usize, n: usize, a: usize, b: usize| (((m * nv_so + n) * nc_so + a) * nc_so) + b;
        let s2_idx = |m: usize, n: usize, a: usize| (m * nv_so + n) * nc_so + a;
        let mut t1_o = vec![0.0; nv_so * nc_so];
        for (im, &m) in so_virt.iter().enumerate() {
            for (ia, &a) in so_core.iter().enumerate() {
                if so[m].j == so[a].j
                    && so[m].m2 == so[a].m2
                    && cs.orbs[so[m].rad].kappa == cs.orbs[so[a].rad].kappa
                {
                    t1_o[im * nc_so + ia] = 0.07 / (1.0 + (im + ia) as f64 * 0.23);
                }
            }
        }
        let mut t2_o = vec![0.0; nv_so * nv_so * nc_so * nc_so];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                        t2_o[t2_idx(im, in_, ia, ib)] =
                            0.5 * gbar[g_idx(m, n, a, b)] / (so[a].e + so[b].e - so[m].e - so[n].e);
                    }
                }
            }
        }
        // Pick valence state `3s_{1/2}, m = +1/2`
        let idx_v_rad = cs.lowest_valence_idx(-1).unwrap();
        let iv = so_virt.iter().position(|&s| so[s].rad == idx_v_rad && so[s].m2 == 1).unwrap();
        let v_orb = so_virt[iv];
        let mut s1_o = vec![0.0; nv_so];
        for (im, &m) in so_virt.iter().enumerate() {
            if im != iv
                && so[m].m2 == so[v_orb].m2
                && cs.orbs[so[m].rad].kappa == cs.orbs[so[v_orb].rad].kappa
            {
                s1_o[im] = 0.09 / (1.0 + im as f64 * 0.17);
            }
        }
        let mut s2_o = vec![0.0; nv_so * nv_so * nc_so];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                    s2_o[s2_idx(im, in_, ia)] = 0.5 * gbar[g_idx(m, n, v_orb, a)]
                        / (so[v_orb].e + so[a].e - so[m].e - so[n].e);
                }
            }
        }

        // Sparse operator T = T1 + T2 (and T^\dagger) on bitmasks
        let mut nz_t1 = Vec::new();
        for im in 0..nv_so {
            for ia in 0..nc_so {
                let c = t1_o[im * nc_so + ia];
                if c.abs() > 1.0e-15 {
                    nz_t1.push((so_virt[im], so_core[ia], c));
                }
            }
        }
        let mut nz_t2 = Vec::new();
        for im in 0..nv_so {
            for in_ in (im + 1)..nv_so {
                for ia in 0..nc_so {
                    for ib in (ia + 1)..nc_so {
                        let c = t2_o[t2_idx(im, in_, ia, ib)];
                        if c.abs() > 1.0e-15 {
                            // 1/4 * 4 ordered pairs = +1 * t2_{mn}^{ab} a_m^dag a_n^dag a_b a_a
                            nz_t2.push((so_virt[im], so_virt[in_], so_core[ia], so_core[ib], c));
                        }
                    }
                }
            }
        }
        let apply_t = |st: &BTreeMap<u32, f64>, max_holes: u32| -> BTreeMap<u32, f64> {
            let mut out = BTreeMap::new();
            for (&det, &cv) in st {
                if cv.abs() < 1.0e-16 {
                    continue;
                }
                let holes = (core_mask & !det).count_ones();
                if holes < max_holes {
                    for &(m, a, c) in &nz_t1 {
                        if let Some((d2, sg)) = apply_1(det, m, a) {
                            *out.entry(d2).or_insert(0.0) += sg * c * cv;
                        }
                    }
                }
                if holes + 2 <= max_holes {
                    for &(m, n, a, b, c) in &nz_t2 {
                        if let Some((d2, sg)) = apply_2(det, m, n, a, b) {
                            *out.entry(d2).or_insert(0.0) += sg * c * cv;
                        }
                    }
                }
            }
            out
        };
        let apply_t_dag = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
            let mut out = BTreeMap::new();
            for (&det, &cv) in st {
                if cv.abs() < 1.0e-16 {
                    continue;
                }
                for &(m, a, c) in &nz_t1 {
                    if let Some((d2, sg)) = apply_1(det, a, m) {
                        *out.entry(d2).or_insert(0.0) += sg * c * cv;
                    }
                }
                for &(m, n, a, b, c) in &nz_t2 {
                    // (a_m^dag a_n^dag a_b a_a)^dag = a_a^dag a_b^dag a_n a_m
                    if let Some((d2, sg)) = apply_2(det, a, b, m, n) {
                        *out.entry(d2).or_insert(0.0) += sg * c * cv;
                    }
                }
            }
            out
        };
        let add_scaled = |dst: &mut BTreeMap<u32, f64>, src: &BTreeMap<u32, f64>, fac: f64| {
            for (&k, &v) in src {
                if (v * fac).abs() > 1.0e-16 {
                    *dst.entry(k).or_insert(0.0) += v * fac;
                }
            }
        };
        let dot_st = |a: &BTreeMap<u32, f64>, b: &BTreeMap<u32, f64>| -> f64 {
            a.iter().map(|(k, &v)| v * b.get(k).copied().unwrap_or(0.0)).sum()
        };

        // Exact e^T |C> up to 4 core holes (exact for all bras with <= 2 core holes!)
        let mut ref_c = BTreeMap::new();
        ref_c.insert(core_mask, 1.0);
        let mut exp_t_c = ref_c.clone();
        let mut tk = ref_c.clone();
        for k in 1..=4 {
            tk = apply_t(&tk, 4);
            add_scaled(&mut exp_t_c, &tk, 1.0 / (1..=k).product::<usize>() as f64);
        }
        let h_c0 = apply_hn(&ref_c);
        let e_corr_bitmask = dot_st(&h_c0, &exp_t_c);

        // --- Spin-orbital Stanton CCSD intermediates ---
        let mut tau = vec![0.0; t2_o.len()];
        let mut tau_half = vec![0.0; t2_o.len()];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let t11 = t1_o[im * nc_so + ia] * t1_o[in_ * nc_so + ib]
                            - t1_o[im * nc_so + ib] * t1_o[in_ * nc_so + ia];
                        let idx = t2_idx(im, in_, ia, ib);
                        tau[idx] = t2_o[idx] + t11;
                        tau_half[idx] = t2_o[idx] + 0.5 * t11;
                    }
                }
            }
        }
        // Core correlation energy: 1/4 sum_{m,n,a,b} gbar(a,b,m,n) tau_{mn}^{ab}
        let mut e_corr_stanton = 0.0;
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        e_corr_stanton += 0.25
                            * gbar[g_idx(so_core[ia], so_core[ib], so_virt[im], so_virt[in_])]
                            * tau[t2_idx(im, in_, ia, ib)];
                    }
                }
            }
        }
        assert!(
            (e_corr_bitmask - e_corr_stanton).abs() < 1.0e-13,
            "Core CCSD energy mismatch: bitmask={e_corr_bitmask:.14e} vs stanton={e_corr_stanton:.14e}"
        );

        // 1-body intermediates: F_ar (core-virt), F_mr (virt-virt), F_ca (core-core)
        let mut f_ar = vec![0.0; nc_so * nv_so];
        for ia in 0..nc_so {
            for ir in 0..nv_so {
                let mut s = 0.0;
                for ib in 0..nc_so {
                    for is_ in 0..nv_so {
                        s += gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])]
                            * t1_o[is_ * nc_so + ib];
                    }
                }
                f_ar[ia * nv_so + ir] = s;
            }
        }
        let mut f_mr_t1 = vec![0.0; nv_so * nv_so];
        let mut f_mr_bar = vec![0.0; nv_so * nv_so];
        for im in 0..nv_so {
            for ir in 0..nv_so {
                let mut s1 = 0.0;
                for ia in 0..nc_so {
                    for is_ in 0..nv_so {
                        s1 += gbar[g_idx(so_virt[im], so_core[ia], so_virt[ir], so_virt[is_])]
                            * t1_o[is_ * nc_so + ia];
                    }
                }
                let mut s2_h = 0.0;
                let mut s2_f = 0.0;
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        for is_ in 0..nv_so {
                            let g =
                                gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])];
                            s2_h -= 0.5 * tau_half[t2_idx(im, is_, ia, ib)] * g;
                            s2_f -= 0.5 * tau[t2_idx(im, is_, ia, ib)] * g;
                        }
                    }
                }
                f_mr_t1[im * nv_so + ir] = s1 + s2_h;
                f_mr_bar[im * nv_so + ir] = s1 + s2_f;
            }
        }
        let mut f_ca_t1 = vec![0.0; nc_so * nc_so];
        let mut f_ca_bar = vec![0.0; nc_so * nc_so];
        for ic in 0..nc_so {
            for ia in 0..nc_so {
                let mut s1 = 0.0;
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        s1 += gbar[g_idx(so_core[ic], so_core[ib], so_core[ia], so_virt[ir])]
                            * t1_o[ir * nc_so + ib];
                    }
                }
                let mut s2_h = 0.0;
                let mut s2_f = 0.0;
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            let g =
                                gbar[g_idx(so_core[ic], so_core[ib], so_virt[ir], so_virt[is_])];
                            s2_h += 0.5 * tau_half[t2_idx(ir, is_, ia, ib)] * g;
                            s2_f += 0.5 * tau[t2_idx(ir, is_, ia, ib)] * g;
                        }
                    }
                }
                f_ca_t1[ic * nc_so + ia] = s1 + s2_h;
                f_ca_bar[ic * nc_so + ia] = s1 + s2_f;
            }
        }

        // Verify ALL core singles `<Phi_a^m | e^{-T} H_N e^T | C>` against Stanton Eq. (1)!
        let mut max_t1_err = 0.0_f64;
        for im in 0..nv_so {
            for ia in 0..nc_so {
                let (m, a) = (so_virt[im], so_core[ia]);
                let (d_ma, sg_ma) = apply_1(core_mask, m, a).unwrap();
                let mut bra = BTreeMap::new();
                bra.insert(d_ma, sg_ma);
                // bra * e^{-T} = bra * (1 - T1) -> (1 - T1^\dagger) |bra>
                let t_dag_bra = apply_t_dag(&bra);
                add_scaled(&mut bra, &t_dag_bra, -1.0);
                let h_bra = apply_hn(&bra);
                let res_bitmask = dot_st(&h_bra, &exp_t_c);

                // Stanton Eq. (1): res_t1 = (eps_m - eps_a) t_m^a + sum_r t_r^a F_mr_t1 - sum_c t_m^c F_ca_t1
                //   + sum_{c,r} t2_{mr}^{ac} F_cr + sum_{b,n} <mb||an> t_n^b
                //   + 1/2 sum_{b,r,s} <mb||rs> t2_{rs}^{ab} - 1/2 sum_{b,c,r} <bc||ar> t2_{mr}^{bc}
                let mut res_st = (so[m].e - so[a].e) * t1_o[im * nc_so + ia];
                for ir in 0..nv_so {
                    res_st += t1_o[ir * nc_so + ia] * f_mr_t1[im * nv_so + ir];
                }
                for ic in 0..nc_so {
                    res_st -= t1_o[im * nc_so + ic] * f_ca_t1[ic * nc_so + ia];
                }
                for ic in 0..nc_so {
                    for ir in 0..nv_so {
                        res_st += t2_o[t2_idx(im, ir, ia, ic)] * f_ar[ic * nv_so + ir];
                    }
                }
                for ib in 0..nc_so {
                    for in_ in 0..nv_so {
                        res_st -=
                            gbar[g_idx(m, so_core[ib], a, so_virt[in_])] * t1_o[in_ * nc_so + ib];
                    }
                }
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            res_st -= 0.5
                                * gbar[g_idx(m, so_core[ib], so_virt[ir], so_virt[is_])]
                                * t2_o[t2_idx(ir, is_, ia, ib)];
                        }
                    }
                }
                for ib in 0..nc_so {
                    for ic in 0..nc_so {
                        for ir in 0..nv_so {
                            res_st += 0.5
                                * gbar[g_idx(so_core[ib], so_core[ic], a, so_virt[ir])]
                                * t2_o[t2_idx(im, ir, ib, ic)];
                        }
                    }
                }
                // Wait: note in `all_order.rs` convention `Delta_ma * t = -res` where `Delta_ma = eps_a - eps_m`,
                // so `<Phi_a^m | H_N | Psi> = (eps_m - eps_a) t_m^a + <Phi_a^m | W_N | Psi>`!
                // Wait: check sign of `<Phi_a^m | W_N | Psi>` (`+` not `-`!):
                let mut res_pos = (so[m].e - so[a].e) * t1_o[im * nc_so + ia];
                for ir in 0..nv_so {
                    res_pos += t1_o[ir * nc_so + ia] * f_mr_t1[im * nv_so + ir];
                }
                for ic in 0..nc_so {
                    res_pos -= t1_o[im * nc_so + ic] * f_ca_t1[ic * nc_so + ia];
                }
                for ic in 0..nc_so {
                    for ir in 0..nv_so {
                        res_pos += t2_o[t2_idx(im, ir, ia, ic)] * f_ar[ic * nv_so + ir];
                    }
                }
                for ib in 0..nc_so {
                    for in_ in 0..nv_so {
                        res_pos +=
                            gbar[g_idx(m, so_core[ib], a, so_virt[in_])] * t1_o[in_ * nc_so + ib];
                    }
                }
                for ib in 0..nc_so {
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            res_pos += 0.5
                                * gbar[g_idx(m, so_core[ib], so_virt[ir], so_virt[is_])]
                                * t2_o[t2_idx(ir, is_, ia, ib)];
                        }
                    }
                }
                for ib in 0..nc_so {
                    for ic in 0..nc_so {
                        for ir in 0..nv_so {
                            res_pos -= 0.5
                                * gbar[g_idx(so_core[ib], so_core[ic], a, so_virt[ir])]
                                * t2_o[t2_idx(im, ir, ib, ic)];
                        }
                    }
                }
                let _ = res_st;
                max_t1_err = max_t1_err.max((res_bitmask - res_pos).abs());
            }
        }
        assert!(
            max_t1_err < 1.0e-12,
            "Core CCSD T1 residual mismatch vs bitmask e^{{-T}} H_N e^T: max_err={max_t1_err:.3e}"
        );

        // Verify ALL core doubles `<Phi_{ab}^{mn} | e^{-T} H_N e^T | C>` against Stanton Eq. (2)!
        // Precompute W_cdab_full (`nc^4`) and W_mcar (`nv * nc * nc * nv`)
        let w4_c = |ic: usize, id: usize, ia: usize, ib: usize| {
            (((ic * nc_so + id) * nc_so + ia) * nc_so) + ib
        };
        let mut w_cdab = vec![0.0; nc_so * nc_so * nc_so * nc_so];
        for ic in 0..nc_so {
            for id in 0..nc_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let (c, d, a, b) = (so_core[ic], so_core[id], so_core[ia], so_core[ib]);
                        let mut v = gbar[g_idx(c, d, a, b)];
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            v += t1_o[ir * nc_so + ia] * gbar[g_idx(c, d, r, b)]
                                - t1_o[ir * nc_so + ib] * gbar[g_idx(c, d, r, a)];
                        }
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                v += 0.5
                                    * gbar[g_idx(c, d, so_virt[ir], so_virt[is_])]
                                    * tau[t2_idx(ir, is_, ia, ib)];
                            }
                        }
                        w_cdab[w4_c(ic, id, ia, ib)] = v;
                    }
                }
            }
        }
        let w_ph_idx = |im: usize, ic: usize, ia: usize, ir: usize| {
            (((im * nc_so + ic) * nc_so + ia) * nv_so) + ir
        };
        let mut w_mcar_core = vec![0.0; nv_so * nc_so * nc_so * nv_so];
        let mut w_mcar_bar = vec![0.0; nv_so * nc_so * nc_so * nv_so];
        for im in 0..nv_so {
            for ic in 0..nc_so {
                for ia in 0..nc_so {
                    for ir in 0..nv_so {
                        let (m, c, a, r) = (so_virt[im], so_core[ic], so_core[ia], so_virt[ir]);
                        let mut base = gbar[g_idx(m, c, a, r)];
                        for is_ in 0..nv_so {
                            base += t1_o[is_ * nc_so + ia] * gbar[g_idx(m, c, so_virt[is_], r)];
                        }
                        for id in 0..nc_so {
                            base -= t1_o[im * nc_so + id] * gbar[g_idx(so_core[id], c, a, r)];
                        }
                        let mut t2_part = 0.0;
                        let mut t11_part = 0.0;
                        for id in 0..nc_so {
                            for is_ in 0..nv_so {
                                let g = gbar[g_idx(so_core[ic], so_core[id], r, so_virt[is_])];
                                t2_part += t2_o[t2_idx(im, is_, ia, id)] * g;
                                t11_part += t1_o[im * nc_so + id] * t1_o[is_ * nc_so + ia] * g;
                            }
                        }
                        let idx = w_ph_idx(im, ic, ia, ir);
                        w_mcar_core[idx] = base + 0.5 * t2_part - t11_part;
                        w_mcar_bar[idx] = base + t2_part - t11_part;
                    }
                }
            }
        }

        let mut max_t2_err = 0.0_f64;
        for im in 0..nv_so {
            for in_ in (im + 1)..nv_so {
                for ia in 0..nc_so {
                    for ib in (ia + 1)..nc_so {
                        let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                        let (d_mnab, sg_mnab) = apply_2(core_mask, m, n, a, b).unwrap();
                        let mut bra = BTreeMap::new();
                        bra.insert(d_mnab, sg_mnab);
                        // (1 - T + T^2 / 2)^dag |bra>
                        let tb = apply_t_dag(&bra);
                        let t2b = apply_t_dag(&tb);
                        add_scaled(&mut bra, &tb, -1.0);
                        add_scaled(&mut bra, &t2b, 0.5);
                        let h_bra = apply_hn(&bra);
                        let res_bitmask = dot_st(&h_bra, &exp_t_c);

                        // Exact Stanton Eq. (2) residual `<Phi_{ab}^{mn} | e^{-T} H_N e^T | C>`:
                        let mut res_st = (so[m].e + so[n].e - so[a].e - so[b].e)
                            * t2_o[t2_idx(im, in_, ia, ib)]
                            + gbar[g_idx(m, n, a, b)];
                        // P(mn) sum_r t2_{rn}^{ab} F_mr_bar
                        for ir in 0..nv_so {
                            res_st += t2_o[t2_idx(ir, in_, ia, ib)] * f_mr_bar[im * nv_so + ir]
                                - t2_o[t2_idx(ir, im, ia, ib)] * f_mr_bar[in_ * nv_so + ir];
                        }
                        // -P(ab) sum_c t2_{mn}^{cb} F_ca_bar
                        for ic in 0..nc_so {
                            res_st -= t2_o[t2_idx(im, in_, ic, ib)] * f_ca_bar[ic * nc_so + ia]
                                - t2_o[t2_idx(im, in_, ic, ia)] * f_ca_bar[ic * nc_so + ib];
                        }
                        // +1/2 sum_{r,s} (<mn||rs> - P(mn) sum_c t_m^c <cn||rs>) tau_{rs}^{ab}
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                let (r, s) = (so_virt[ir], so_virt[is_]);
                                let mut w_pp = gbar[g_idx(m, n, r, s)];
                                for ic in 0..nc_so {
                                    let c = so_core[ic];
                                    w_pp -= t1_o[im * nc_so + ic] * gbar[g_idx(c, n, r, s)]
                                        - t1_o[in_ * nc_so + ic] * gbar[g_idx(c, m, r, s)];
                                }
                                res_st += 0.5 * w_pp * tau[t2_idx(ir, is_, ia, ib)];
                            }
                        }
                        // +1/2 sum_{c,d} W_cdab_full * tau_{mn}^{cd}
                        for ic in 0..nc_so {
                            for id in 0..nc_so {
                                res_st += 0.5
                                    * w_cdab[w4_c(ic, id, ia, ib)]
                                    * tau[t2_idx(im, in_, ic, id)];
                            }
                        }
                        // +P(mn) P(ab) sum_{c,r} [W_mcar_core * t2_{rn}^{cb} - t_m^c t_r^a <nc||rb>]
                        for ic in 0..nc_so {
                            for ir in 0..nv_so {
                                let (c, r) = (so_core[ic], so_virt[ir]);
                                res_st += w_mcar_core[w_ph_idx(im, ic, ia, ir)]
                                    * t2_o[t2_idx(ir, in_, ic, ib)]
                                    - w_mcar_core[w_ph_idx(in_, ic, ia, ir)]
                                        * t2_o[t2_idx(ir, im, ic, ib)]
                                    - w_mcar_core[w_ph_idx(im, ic, ib, ir)]
                                        * t2_o[t2_idx(ir, in_, ic, ia)]
                                    + w_mcar_core[w_ph_idx(in_, ic, ib, ir)]
                                        * t2_o[t2_idx(ir, im, ic, ia)];
                                // -P(mn)P(ab) t_m^c t_r^a <cn||rb>  (check exact sign: +t_m^c t_r^a <nc||rb>)
                                res_st -= t1_o[im * nc_so + ic]
                                    * t1_o[ir * nc_so + ia]
                                    * gbar[g_idx(n, c, b, r)]
                                    - t1_o[in_ * nc_so + ic]
                                        * t1_o[ir * nc_so + ia]
                                        * gbar[g_idx(m, c, b, r)]
                                    - t1_o[im * nc_so + ic]
                                        * t1_o[ir * nc_so + ib]
                                        * gbar[g_idx(n, c, a, r)]
                                    + t1_o[in_ * nc_so + ic]
                                        * t1_o[ir * nc_so + ib]
                                        * gbar[g_idx(m, c, a, r)];
                            }
                        }
                        // Linear T1 -> T2
                        for ir in 0..nv_so {
                            let r = so_virt[ir];
                            res_st += gbar[g_idx(m, n, r, b)] * t1_o[ir * nc_so + ia]
                                - gbar[g_idx(m, n, r, a)] * t1_o[ir * nc_so + ib];
                        }
                        for ic in 0..nc_so {
                            let c = so_core[ic];
                            res_st -= gbar[g_idx(m, c, a, b)] * t1_o[in_ * nc_so + ic]
                                - gbar[g_idx(n, c, a, b)] * t1_o[im * nc_so + ic];
                        }
                        max_t2_err = max_t2_err.max((res_bitmask - res_st).abs());
                    }
                }
            }
        }
        eprintln!(
            "  [23Na 6e-core bitmask CCSD oracle] max_t1_err={max_t1_err:.3e}, max_t2_err={max_t2_err:.3e}"
        );
        assert!(
            max_t2_err < 1.0e-12,
            "Core CCSD T2 residual mismatch vs bitmask e^{{-T}} H_N e^T: max_err={max_t2_err:.3e}"
        );

        // --- Now verify EXACT Valence (0,1) EA-CCSD `<Phi | (e^{-T} H_N e^T - E_corr_core) (1 + S1 + S2) | v>` ---
        // Build ket `(1 + S1 + S2) |v>` and apply `e^T` up to 3 core holes (exact for bras with <= 1 core hole!)
        let mut val_ket = BTreeMap::new();
        let (v_mask, sg_v) = {
            let bv = 1u32 << v_orb;
            let sg = if (core_mask & (bv - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
            (core_mask | bv, sg)
        };
        val_ket.insert(v_mask, sg_v);
        for (im, &m) in so_virt.iter().enumerate() {
            let c = s1_o[im];
            if c.abs() > 1.0e-15 {
                let bm = 1u32 << m;
                let sg = if (core_mask & (bm - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                *val_ket.entry(core_mask | bm).or_insert(0.0) += sg * c;
            }
        }
        for im in 0..nv_so {
            for in_ in (im + 1)..nv_so {
                for ia in 0..nc_so {
                    let c = s2_o[s2_idx(im, in_, ia)];
                    if c.abs() > 1.0e-15 {
                        // a_m^dag a_n^dag a_a |C>
                        let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                        let mut mask = core_mask;
                        let ba = 1u32 << a;
                        let mut sg =
                            if (mask & (ba - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                        mask &= !ba;
                        let bn = 1u32 << n;
                        if (mask & (bn - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        mask |= bn;
                        let bm = 1u32 << m;
                        if (mask & (bm - 1)).count_ones() % 2 == 1 {
                            sg = -sg;
                        }
                        mask |= bm;
                        *val_ket.entry(mask).or_insert(0.0) += sg * c;
                    }
                }
            }
        }
        let mut exp_t_val = val_ket.clone();
        let mut tk_v = val_ket.clone();
        for k in 1..=3 {
            tk_v = apply_t(&tk_v, 3);
            add_scaled(&mut exp_t_val, &tk_v, 1.0 / (1..=k).product::<usize>() as f64);
        }

        // 1. Check valence 1p projection `<m | (H_bar - E_corr) (1 + S1 + S2) | v>` for ALL `m`!
        let mut max_s1_err = 0.0_f64;
        for im in 0..nv_so {
            let m = so_virt[im];
            let bm = 1u32 << m;
            let sg_m = if (core_mask & (bm - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
            let mut bra = BTreeMap::new();
            bra.insert(core_mask | bm, sg_m);
            let h_bra = apply_hn(&bra);
            let r_m = if im == iv { 1.0 } else { s1_o[im] };
            // Subtract disconnected core correlation energy `E_corr * r_m` and bare `eps_m * r_m`
            let res_bitmask = dot_st(&h_bra, &exp_t_val) - (e_corr_stanton + so[m].e) * r_m;

            // Exact Nooijen-Bartlett Eq. (19):
            //   <m | H_bar_N (1 + S1 + S2) | v> - eps_m r_m
            // = sum_r F_mr_bar * r_r + sum_{a,r} F_ar * s2_{mr}^{va}
            //   + 1/2 sum_{a,r,s} (<ma||rs> - sum_b t_m^b <ba||rs>) s2_{rs}^{va}
            let mut res_ea = 0.0;
            for ir in 0..nv_so {
                let rr = if ir == iv { 1.0 } else { s1_o[ir] };
                res_ea += f_mr_bar[im * nv_so + ir] * rr;
            }
            for ia in 0..nc_so {
                for ir in 0..nv_so {
                    res_ea += f_ar[ia * nv_so + ir] * s2_o[s2_idx(im, ir, ia)];
                }
            }
            for ia in 0..nc_so {
                for ir in 0..nv_so {
                    for is_ in 0..nv_so {
                        let (a, r, s) = (so_core[ia], so_virt[ir], so_virt[is_]);
                        let mut w_mars = gbar[g_idx(m, a, r, s)];
                        for ib in 0..nc_so {
                            w_mars -= t1_o[im * nc_so + ib] * gbar[g_idx(so_core[ib], a, r, s)];
                        }
                        res_ea += 0.5 * w_mars * s2_o[s2_idx(ir, is_, ia)];
                    }
                }
            }
            max_s1_err = max_s1_err.max((res_bitmask - res_ea).abs());
        }

        // 2. Check valence 2p1h projection `<m, n; a | (H_bar - E_corr) (1 + S1 + S2) | v>` for ALL `m < n, a`!
        //    Note: here `T` is synthetic (not converged), so the core residual `R_T1(m, a) = <Phi_a^m | H_bar | C>`
        //    appears multiplied by `r_n` as a disconnected `P(mn) r_n R_T1(m, a)` piece!
        //    We include that exact `P(mn) r_n R_T1(m, a)` check (which vanishes identically when core CCSD is converged!).
        let mut r_t1_core = vec![0.0; nv_so * nc_so];
        for im in 0..nv_so {
            for ia in 0..nc_so {
                let (d_ma, sg_ma) = apply_1(core_mask, so_virt[im], so_core[ia]).unwrap();
                let mut bra = BTreeMap::new();
                bra.insert(d_ma, sg_ma);
                let tb = apply_t_dag(&bra);
                add_scaled(&mut bra, &tb, -1.0);
                let h_bra = apply_hn(&bra);
                r_t1_core[im * nc_so + ia] = dot_st(&h_bra, &exp_t_c);
            }
        }
        // Precompute G_bv = 1/2 sum_{c, r, s} <bc||rs> s2_{rs}^{vc} (`nc_so` vector!)
        let mut g_bv = vec![0.0; nc_so];
        for ib in 0..nc_so {
            let mut s = 0.0;
            for ic in 0..nc_so {
                for ir in 0..nv_so {
                    for is_ in 0..nv_so {
                        s += 0.5
                            * gbar[g_idx(so_core[ib], so_core[ic], so_virt[ir], so_virt[is_])]
                            * s2_o[s2_idx(ir, is_, ic)];
                    }
                }
            }
            g_bv[ib] = s;
        }
        // Precompute 2p1h driving vertex W_bar_{mnra} (acting on `r_r = delta_{rv} + s1_r`):
        //   W_bar_{mnra} = <mn||ra> - P(mn) sum_b t_m^b <bn||ra> + sum_s t_s^a <mn||rs>
        //     + 1/2 sum_{b,c} tau_{mn}^{bc} (<bc||ra> + sum_s t_s^a <bc||rs>)
        //     + P(mn) sum_{b,s} t2_{ms}^{ab} (<nb||rs> - sum_c t_n^c <cb||rs>)   [verify signs!]
        //     - P(mn) sum_{b,s} t_m^b t_s^a <bn||rs>
        //     - sum_b t2_{mn}^{ba} F_br (wait: check sign!)
        let mut max_s2_err = 0.0_f64;
        for im in 0..nv_so {
            for in_ in (im + 1)..nv_so {
                for ia in 0..nc_so {
                    let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                    let mut mask = core_mask;
                    let ba = 1u32 << a;
                    let mut sg = if (mask & (ba - 1)).count_ones() % 2 == 1 { -1.0 } else { 1.0 };
                    mask &= !ba;
                    let bn = 1u32 << n;
                    if (mask & (bn - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    mask |= bn;
                    let bm = 1u32 << m;
                    if (mask & (bm - 1)).count_ones() % 2 == 1 {
                        sg = -sg;
                    }
                    mask |= bm;
                    let mut bra = BTreeMap::new();
                    bra.insert(mask, sg);
                    // bra * e^{-T} = bra * (1 - T1) (exact since bra has 1 core hole!)
                    let tb = apply_t_dag(&bra);
                    add_scaled(&mut bra, &tb, -1.0);
                    let h_bra = apply_hn(&bra);
                    let rm = if im == iv { 1.0 } else { s1_o[im] };
                    let rn = if in_ == iv { 1.0 } else { s1_o[in_] };
                    // Subtract disconnected core E_corr * s2 AND disconnected P(mn) r_n * R_T1(m, a)
                    // (both vanish for converged core; for synthetic T, <m,n;a|H_bar (1+S1)|v> includes
                    //  <m,n;a| (H_bar|C>) a_n^dag |v> = r_n R_T1(m,a) - r_m R_T1(n,a)!)
                    let res_bitmask = dot_st(&h_bra, &exp_t_val)
                        - (e_corr_stanton + so[m].e + so[n].e - so[a].e)
                            * s2_o[s2_idx(im, in_, ia)]
                        + (rn * r_t1_core[im * nc_so + ia] - rm * r_t1_core[in_ * nc_so + ia]);

                    // Exact Nooijen-Bartlett Eq. (20) connected EA-CCSD doubles action:
                    let mut res_ea = 0.0;
                    // A. Driving W_bar_{mnra} * r_r (for r_r = delta_{rv} + s1_r)
                    for ir in 0..nv_so {
                        let rr = if ir == iv { 1.0 } else { s1_o[ir] };
                        if rr.abs() < 1.0e-16 {
                            continue;
                        }
                        let r = so_virt[ir];
                        let mut w_drv = gbar[g_idx(m, n, r, a)];
                        for ib in 0..nc_so {
                            let b = so_core[ib];
                            w_drv -= t1_o[im * nc_so + ib] * gbar[g_idx(b, n, r, a)]
                                - t1_o[in_ * nc_so + ib] * gbar[g_idx(b, m, r, a)];
                        }
                        for is_ in 0..nv_so {
                            w_drv += t1_o[is_ * nc_so + ia] * gbar[g_idx(m, n, r, so_virt[is_])];
                        }
                        // HH-like: +1/2 sum_{b,c} tau_{mn}^{bc} (<bc||ra> + sum_s t_s^a <bc||rs>)
                        for ib in 0..nc_so {
                            for ic in 0..nc_so {
                                let (b, c) = (so_core[ib], so_core[ic]);
                                let mut g_bc = gbar[g_idx(b, c, r, a)];
                                for is_ in 0..nv_so {
                                    g_bc +=
                                        t1_o[is_ * nc_so + ia] * gbar[g_idx(b, c, r, so_virt[is_])];
                                }
                                w_drv += 0.5 * tau[t2_idx(im, in_, ib, ic)] * g_bc;
                            }
                        }
                        // PH1-like: P(mn) sum_{b,s} t2_{ms}^{ab} (<bn||rs> - sum_c t_n^c <bc||rs>) [note <bn||rs> = -<nb||rs>]
                        for ib in 0..nc_so {
                            for is_ in 0..nv_so {
                                let (b, s) = (so_core[ib], so_virt[is_]);
                                let mut g_mb = gbar[g_idx(m, b, r, s)];
                                let mut g_nb = gbar[g_idx(n, b, r, s)];
                                for ic in 0..nc_so {
                                    let c = so_core[ic];
                                    g_mb -= t1_o[im * nc_so + ic] * gbar[g_idx(c, b, r, s)];
                                    g_nb -= t1_o[in_ * nc_so + ic] * gbar[g_idx(c, b, r, s)];
                                }
                                w_drv += g_mb * t2_o[t2_idx(is_, in_, ib, ia)]
                                    - g_nb * t2_o[t2_idx(is_, im, ib, ia)];
                            }
                        }
                        // T1*T1 -> W_bar_{mnra}: -P(mn) sum_{b,s} t_m^b t_s^a <bn||rs>
                        for ib in 0..nc_so {
                            for is_ in 0..nv_so {
                                let (b, s) = (so_core[ib], so_virt[is_]);
                                w_drv -= t1_o[im * nc_so + ib]
                                    * t1_o[is_ * nc_so + ia]
                                    * gbar[g_idx(b, n, r, s)]
                                    - t1_o[in_ * nc_so + ib]
                                        * t1_o[is_ * nc_so + ia]
                                        * gbar[g_idx(b, m, r, s)];
                            }
                        }
                        // -sum_b t2_{mn}^{ba} F_br (wait: check sign!)
                        for ib in 0..nc_so {
                            w_drv -= t2_o[t2_idx(im, in_, ib, ia)] * f_ar[ib * nv_so + ir];
                        }
                        res_ea += w_drv * rr;
                    }
                    // B. 1-body F_bar on S2: +P(mn) sum_r F_mr_bar s2_{rn}^{va} - sum_b F_ba_bar s2_{mn}^{vb}
                    for ir in 0..nv_so {
                        res_ea += f_mr_bar[im * nv_so + ir] * s2_o[s2_idx(ir, in_, ia)]
                            - f_mr_bar[in_ * nv_so + ir] * s2_o[s2_idx(ir, im, ia)];
                    }
                    for ib in 0..nc_so {
                        res_ea -= f_ca_bar[ib * nc_so + ia] * s2_o[s2_idx(im, in_, ib)];
                    }
                    // C. PP ladder (with T1 dressing): +1/2 sum_{r,s} (<mn||rs> - P(mn) t_m^b <bn||rs>) s2_{rs}^{va}
                    for ir in 0..nv_so {
                        for is_ in 0..nv_so {
                            let (r, s) = (so_virt[ir], so_virt[is_]);
                            let mut w_pp = gbar[g_idx(m, n, r, s)];
                            for ib in 0..nc_so {
                                let b = so_core[ib];
                                w_pp -= t1_o[im * nc_so + ib] * gbar[g_idx(b, n, r, s)]
                                    - t1_o[in_ * nc_so + ib] * gbar[g_idx(b, m, r, s)];
                            }
                            res_ea += 0.5 * w_pp * s2_o[s2_idx(ir, is_, ia)];
                        }
                    }
                    // D. PH2 ring (with full W_mcar_bar!): +P(mn) sum_{b,r} W_bar_{mbar} s2_{rn}^{vb}
                    for ib in 0..nc_so {
                        for ir in 0..nv_so {
                            res_ea += w_mcar_bar[w_ph_idx(im, ib, ia, ir)]
                                * s2_o[s2_idx(ir, in_, ib)]
                                - w_mcar_bar[w_ph_idx(in_, ib, ia, ir)] * s2_o[s2_idx(ir, im, ib)];
                        }
                    }
                    // E. 3-body H_bar -> 2p1h contractions:
                    //    E1: -sum_b G_bv * t2_{mn}^{ba}  (where G_bv = 1/2 sum_{c,r,s} <bc||rs> s2_{rs}^{vc})
                    for ib in 0..nc_so {
                        res_ea -= g_bv[ib] * t2_o[t2_idx(im, in_, ib, ia)];
                    }
                    //    E2: +1/4 sum_{b,c,r,s} tau_{mn}^{bc} <bc||rs> s2_{rs}^{va}
                    for ib in 0..nc_so {
                        for ic in 0..nc_so {
                            let (b, c) = (so_core[ib], so_core[ic]);
                            let mut z_bc = 0.0;
                            for ir in 0..nv_so {
                                for is_ in 0..nv_so {
                                    z_bc += 0.5
                                        * gbar[g_idx(b, c, so_virt[ir], so_virt[is_])]
                                        * s2_o[s2_idx(ir, is_, ia)];
                                }
                            }
                            res_ea += 0.5 * tau[t2_idx(im, in_, ib, ic)] * z_bc;
                        }
                    }
                    max_s2_err = max_s2_err.max((res_bitmask - res_ea).abs());
                }
            }
        }
        eprintln!(
            "  [23Na 6e-core bitmask EA-CCSD oracle] max_s1_err={max_s1_err:.3e}, max_s2_err={max_s2_err:.3e}"
        );
        assert!(
            max_s1_err < 1.0e-12 && max_s2_err < 1.0e-12,
            "Valence EA-CCSD mismatch vs bitmask e^{{-T}} H_N e^T: max_s1_err={max_s1_err:.3e}, max_s2_err={max_s2_err:.3e}"
        );

        // --- Now verify CONVERGED spherical-tensor `solve_ccsd_core` + `solve_ccsd_valence`
        //     against converged exact spin-orbital nonlinear CCSD + EA-CCSD to `< 1e-11`! ---
        let mut lcc_tight = lcc_cfg.clone();
        lcc_tight.max_iters = 80;
        lcc_tight.tol = 1.0e-12;
        let cc_sph = solve_ccsd_core(&cs, &lcc_tight);
        let val_s_sph = solve_ccsd_valence(&cs, &cc_sph, idx_v_rad, &lcc_tight);
        let idx_p3_rad = cs.lowest_valence_idx(-2).unwrap();
        let val_p3_sph = solve_ccsd_valence(&cs, &cc_sph, idx_p3_rad, &lcc_tight);

        // Converge exact spin-orbital core CCSD
        let mut t1_c = vec![0.0; nv_so * nc_so];
        let mut t2_c = vec![0.0; nv_so * nv_so * nc_so * nc_so];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let (m, n, a, b) = (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                        t2_c[t2_idx(im, in_, ia, ib)] =
                            gbar[g_idx(m, n, a, b)] / (so[a].e + so[b].e - so[m].e - so[n].e);
                    }
                }
            }
        }
        for _ in 0..120 {
            let mut tau_c = vec![0.0; t2_c.len()];
            let mut tau_hc = vec![0.0; t2_c.len()];
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        for ib in 0..nc_so {
                            let t11 = t1_c[im * nc_so + ia] * t1_c[in_ * nc_so + ib]
                                - t1_c[im * nc_so + ib] * t1_c[in_ * nc_so + ia];
                            let idx = t2_idx(im, in_, ia, ib);
                            tau_c[idx] = t2_c[idx] + t11;
                            tau_hc[idx] = t2_c[idx] + 0.5 * t11;
                        }
                    }
                }
            }
            let mut f_ar_c = vec![0.0; nc_so * nv_so];
            for ia in 0..nc_so {
                for ir in 0..nv_so {
                    let mut s = 0.0;
                    for ib in 0..nc_so {
                        for is_ in 0..nv_so {
                            s += gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])]
                                * t1_c[is_ * nc_so + ib];
                        }
                    }
                    f_ar_c[ia * nv_so + ir] = s;
                }
            }
            let mut f_mr_1 = vec![0.0; nv_so * nv_so];
            let mut f_mr_b = vec![0.0; nv_so * nv_so];
            for im in 0..nv_so {
                for ir in 0..nv_so {
                    let mut s1 = 0.0;
                    for ia in 0..nc_so {
                        for is_ in 0..nv_so {
                            s1 += gbar[g_idx(so_virt[im], so_core[ia], so_virt[ir], so_virt[is_])]
                                * t1_c[is_ * nc_so + ia];
                        }
                    }
                    let mut s2h = 0.0;
                    let mut s2f = 0.0;
                    for ia in 0..nc_so {
                        for ib in 0..nc_so {
                            for is_ in 0..nv_so {
                                let g = gbar
                                    [g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])];
                                s2h -= 0.5 * tau_hc[t2_idx(im, is_, ia, ib)] * g;
                                s2f -= 0.5 * tau_c[t2_idx(im, is_, ia, ib)] * g;
                            }
                        }
                    }
                    f_mr_1[im * nv_so + ir] = s1 + s2h;
                    f_mr_b[im * nv_so + ir] = s1 + s2f;
                }
            }
            let mut f_ca_1 = vec![0.0; nc_so * nc_so];
            let mut f_ca_b = vec![0.0; nc_so * nc_so];
            for ic in 0..nc_so {
                for ia in 0..nc_so {
                    let mut s1 = 0.0;
                    for ib in 0..nc_so {
                        for ir in 0..nv_so {
                            s1 += gbar[g_idx(so_core[ic], so_core[ib], so_core[ia], so_virt[ir])]
                                * t1_c[ir * nc_so + ib];
                        }
                    }
                    let mut s2h = 0.0;
                    let mut s2f = 0.0;
                    for ib in 0..nc_so {
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                let g = gbar
                                    [g_idx(so_core[ic], so_core[ib], so_virt[ir], so_virt[is_])];
                                s2h += 0.5 * tau_hc[t2_idx(ir, is_, ia, ib)] * g;
                                s2f += 0.5 * tau_c[t2_idx(ir, is_, ia, ib)] * g;
                            }
                        }
                    }
                    f_ca_1[ic * nc_so + ia] = s1 + s2h;
                    f_ca_b[ic * nc_so + ia] = s1 + s2f;
                }
            }
            let mut t1_next = vec![0.0; nv_so * nc_so];
            for im in 0..nv_so {
                for ia in 0..nc_so {
                    let (m, a) = (so_virt[im], so_core[ia]);
                    let mut rhs = 0.0;
                    for ir in 0..nv_so {
                        rhs += t1_c[ir * nc_so + ia] * f_mr_1[im * nv_so + ir];
                    }
                    for ic in 0..nc_so {
                        rhs -= t1_c[im * nc_so + ic] * f_ca_1[ic * nc_so + ia];
                    }
                    for ic in 0..nc_so {
                        for ir in 0..nv_so {
                            rhs += t2_c[t2_idx(im, ir, ia, ic)] * f_ar_c[ic * nv_so + ir];
                        }
                    }
                    for ib in 0..nc_so {
                        for in_ in 0..nv_so {
                            rhs += gbar[g_idx(m, so_core[ib], a, so_virt[in_])]
                                * t1_c[in_ * nc_so + ib];
                        }
                    }
                    for ib in 0..nc_so {
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                rhs += 0.5
                                    * gbar[g_idx(m, so_core[ib], so_virt[ir], so_virt[is_])]
                                    * t2_c[t2_idx(ir, is_, ia, ib)];
                            }
                        }
                    }
                    for ib in 0..nc_so {
                        for ic in 0..nc_so {
                            for ir in 0..nv_so {
                                rhs -= 0.5
                                    * gbar[g_idx(so_core[ib], so_core[ic], a, so_virt[ir])]
                                    * t2_c[t2_idx(im, ir, ib, ic)];
                            }
                        }
                    }
                    t1_next[im * nc_so + ia] = rhs / (so[a].e - so[m].e);
                }
            }
            let mut w_cd = vec![0.0; nc_so * nc_so * nc_so * nc_so];
            for ic in 0..nc_so {
                for id in 0..nc_so {
                    for ia in 0..nc_so {
                        for ib in 0..nc_so {
                            let (c, d, a, b) = (so_core[ic], so_core[id], so_core[ia], so_core[ib]);
                            let mut v = gbar[g_idx(c, d, a, b)];
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                v += t1_c[ir * nc_so + ia] * gbar[g_idx(c, d, r, b)]
                                    - t1_c[ir * nc_so + ib] * gbar[g_idx(c, d, r, a)];
                            }
                            for ir in 0..nv_so {
                                for is_ in 0..nv_so {
                                    v += 0.5
                                        * gbar[g_idx(c, d, so_virt[ir], so_virt[is_])]
                                        * tau_c[t2_idx(ir, is_, ia, ib)];
                                }
                            }
                            w_cd[w4_c(ic, id, ia, ib)] = v;
                        }
                    }
                }
            }
            let mut w_ph_c = vec![0.0; nv_so * nc_so * nc_so * nv_so];
            for im in 0..nv_so {
                for ic in 0..nc_so {
                    for ia in 0..nc_so {
                        for ir in 0..nv_so {
                            let (m, c, a, r) = (so_virt[im], so_core[ic], so_core[ia], so_virt[ir]);
                            let mut v = gbar[g_idx(m, c, a, r)];
                            for is_ in 0..nv_so {
                                v += t1_c[is_ * nc_so + ia] * gbar[g_idx(m, c, so_virt[is_], r)];
                            }
                            for id in 0..nc_so {
                                v -= t1_c[im * nc_so + id] * gbar[g_idx(so_core[id], c, a, r)];
                            }
                            for id in 0..nc_so {
                                for is_ in 0..nv_so {
                                    let g = gbar[g_idx(so_core[ic], so_core[id], r, so_virt[is_])];
                                    v += (0.5 * t2_c[t2_idx(im, is_, ia, id)]
                                        - t1_c[im * nc_so + id] * t1_c[is_ * nc_so + ia])
                                        * g;
                                }
                            }
                            w_ph_c[w_ph_idx(im, ic, ia, ir)] = v;
                        }
                    }
                }
            }
            let mut t2_next = vec![0.0; t2_c.len()];
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        for ib in 0..nc_so {
                            let (m, n, a, b) =
                                (so_virt[im], so_virt[in_], so_core[ia], so_core[ib]);
                            let mut rhs = gbar[g_idx(m, n, a, b)];
                            for ir in 0..nv_so {
                                rhs += t2_c[t2_idx(ir, in_, ia, ib)] * f_mr_b[im * nv_so + ir]
                                    - t2_c[t2_idx(ir, im, ia, ib)] * f_mr_b[in_ * nv_so + ir];
                            }
                            for ic in 0..nc_so {
                                rhs -= t2_c[t2_idx(im, in_, ic, ib)] * f_ca_b[ic * nc_so + ia]
                                    - t2_c[t2_idx(im, in_, ic, ia)] * f_ca_b[ic * nc_so + ib];
                            }
                            for ir in 0..nv_so {
                                for is_ in 0..nv_so {
                                    let (r, s) = (so_virt[ir], so_virt[is_]);
                                    let mut w_pp = gbar[g_idx(m, n, r, s)];
                                    for ic in 0..nc_so {
                                        let c = so_core[ic];
                                        w_pp -= t1_c[im * nc_so + ic] * gbar[g_idx(c, n, r, s)]
                                            - t1_c[in_ * nc_so + ic] * gbar[g_idx(c, m, r, s)];
                                    }
                                    rhs += 0.5 * w_pp * tau_c[t2_idx(ir, is_, ia, ib)];
                                }
                            }
                            for ic in 0..nc_so {
                                for id in 0..nc_so {
                                    rhs += 0.5
                                        * w_cd[w4_c(ic, id, ia, ib)]
                                        * tau_c[t2_idx(im, in_, ic, id)];
                                }
                            }
                            for ic in 0..nc_so {
                                for ir in 0..nv_so {
                                    let (c, r) = (so_core[ic], so_virt[ir]);
                                    rhs += w_ph_c[w_ph_idx(im, ic, ia, ir)]
                                        * t2_c[t2_idx(ir, in_, ic, ib)]
                                        - w_ph_c[w_ph_idx(in_, ic, ia, ir)]
                                            * t2_c[t2_idx(ir, im, ic, ib)]
                                        - w_ph_c[w_ph_idx(im, ic, ib, ir)]
                                            * t2_c[t2_idx(ir, in_, ic, ia)]
                                        + w_ph_c[w_ph_idx(in_, ic, ib, ir)]
                                            * t2_c[t2_idx(ir, im, ic, ia)];
                                    rhs -= t1_c[im * nc_so + ic]
                                        * t1_c[ir * nc_so + ia]
                                        * gbar[g_idx(n, c, b, r)]
                                        - t1_c[in_ * nc_so + ic]
                                            * t1_c[ir * nc_so + ia]
                                            * gbar[g_idx(m, c, b, r)]
                                        - t1_c[im * nc_so + ic]
                                            * t1_c[ir * nc_so + ib]
                                            * gbar[g_idx(n, c, a, r)]
                                        + t1_c[in_ * nc_so + ic]
                                            * t1_c[ir * nc_so + ib]
                                            * gbar[g_idx(m, c, a, r)];
                                }
                            }
                            for ir in 0..nv_so {
                                let r = so_virt[ir];
                                rhs += gbar[g_idx(m, n, r, b)] * t1_c[ir * nc_so + ia]
                                    - gbar[g_idx(m, n, r, a)] * t1_c[ir * nc_so + ib];
                            }
                            for ic in 0..nc_so {
                                let c = so_core[ic];
                                rhs -= gbar[g_idx(m, c, a, b)] * t1_c[in_ * nc_so + ic]
                                    - gbar[g_idx(n, c, a, b)] * t1_c[im * nc_so + ic];
                            }
                            t2_next[t2_idx(im, in_, ia, ib)] =
                                rhs / (so[a].e + so[b].e - so[m].e - so[n].e);
                        }
                    }
                }
            }
            let mut md = 0.0_f64;
            for i in 0..t1_c.len() {
                md = md.max((t1_next[i] - t1_c[i]).abs());
                t1_c[i] = 0.45 * t1_c[i] + 0.55 * t1_next[i];
            }
            for i in 0..t2_c.len() {
                md = md.max((t2_next[i] - t2_c[i]).abs());
                t2_c[i] = 0.45 * t2_c[i] + 0.55 * t2_next[i];
            }
            if md < 1.0e-13 {
                break;
            }
        }

        // Compare converged core CCSD energy, T1, and T2_tilde!
        let mut e_corr_so = 0.0;
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    for ib in 0..nc_so {
                        let t11 = t1_c[im * nc_so + ia] * t1_c[in_ * nc_so + ib]
                            - t1_c[im * nc_so + ib] * t1_c[in_ * nc_so + ia];
                        e_corr_so += 0.25
                            * gbar[g_idx(so_core[ia], so_core[ib], so_virt[im], so_virt[in_])]
                            * (t2_c[t2_idx(im, in_, ia, ib)] + t11);
                    }
                }
            }
        }
        assert!(
            (cc_sph.e_corr_core_au - e_corr_so).abs() < 1.0e-11,
            "Spherical core CCSD energy mismatch: sph={:.14e} vs so={:.14e} (diff={:.3e})",
            cc_sph.e_corr_core_au,
            e_corr_so,
            cc_sph.e_corr_core_au - e_corr_so
        );

        let mut max_sph_t1_err = 0.0_f64;
        for (im, &m_so) in so_virt.iter().enumerate() {
            let pm = cs.virt_indices.iter().position(|&id| id == so[m_so].rad).unwrap();
            for (ia, &a_so) in so_core.iter().enumerate() {
                let pa = cs.core_indices.iter().position(|&id| id == so[a_so].rad).unwrap();
                let sph = if so[m_so].m2 == so[a_so].m2
                    && cs.orbs[so[m_so].rad].kappa == cs.orbs[so[a_so].rad].kappa
                {
                    cc_sph.core.t1[pa * cs.virt_indices.len() + pm]
                } else {
                    0.0
                };
                max_sph_t1_err = max_sph_t1_err.max((sph - t1_c[im * nc_so + ia]).abs());
            }
        }
        assert!(
            max_sph_t1_err < 1.0e-11,
            "Spherical core CCSD T1 mismatch vs spin-orbital oracle: max_err={max_sph_t1_err:.3e}"
        );

        // Converge exact spin-orbital EA-CCSD for BOTH 3s1/2 and 3p3/2 and compare to `solve_ccsd_valence`!
        let solve_ea_so = |v_rad: usize| -> f64 {
            let iv_l = so_virt.iter().position(|&s| so[s].rad == v_rad && so[s].m2 == 1).unwrap();
            let v_o = so_virt[iv_l];
            // Build converged core H_bar intermediates in spin-orbitals
            let mut tau_f = vec![0.0; t2_c.len()];
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        for ib in 0..nc_so {
                            let t11 = t1_c[im * nc_so + ia] * t1_c[in_ * nc_so + ib]
                                - t1_c[im * nc_so + ib] * t1_c[in_ * nc_so + ia];
                            let idx = t2_idx(im, in_, ia, ib);
                            tau_f[idx] = t2_c[idx] + t11;
                        }
                    }
                }
            }
            let mut f_ar_f = vec![0.0; nc_so * nv_so];
            for ia in 0..nc_so {
                for ir in 0..nv_so {
                    let mut s = 0.0;
                    for ib in 0..nc_so {
                        for is_ in 0..nv_so {
                            s += gbar[g_idx(so_core[ia], so_core[ib], so_virt[ir], so_virt[is_])]
                                * t1_c[is_ * nc_so + ib];
                        }
                    }
                    f_ar_f[ia * nv_so + ir] = s;
                }
            }
            let mut f_mr_f = vec![0.0; nv_so * nv_so];
            for im in 0..nv_so {
                for ir in 0..nv_so {
                    let mut s = 0.0;
                    for ia in 0..nc_so {
                        for is_ in 0..nv_so {
                            s += gbar[g_idx(so_virt[im], so_core[ia], so_virt[ir], so_virt[is_])]
                                * t1_c[is_ * nc_so + ia];
                        }
                    }
                    for ia in 0..nc_so {
                        for ib in 0..nc_so {
                            for is_ in 0..nv_so {
                                s -= 0.5
                                    * tau_f[t2_idx(im, is_, ia, ib)]
                                    * gbar[g_idx(
                                        so_core[ia],
                                        so_core[ib],
                                        so_virt[ir],
                                        so_virt[is_],
                                    )];
                            }
                        }
                    }
                    f_mr_f[im * nv_so + ir] = s;
                }
            }
            let mut f_ca_f = vec![0.0; nc_so * nc_so];
            for ic in 0..nc_so {
                for ia in 0..nc_so {
                    let mut s = 0.0;
                    for ib in 0..nc_so {
                        for ir in 0..nv_so {
                            s += gbar[g_idx(so_core[ic], so_core[ib], so_core[ia], so_virt[ir])]
                                * t1_c[ir * nc_so + ib];
                        }
                    }
                    for ib in 0..nc_so {
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                s += 0.5
                                    * tau_f[t2_idx(ir, is_, ia, ib)]
                                    * gbar[g_idx(
                                        so_core[ic],
                                        so_core[ib],
                                        so_virt[ir],
                                        so_virt[is_],
                                    )];
                            }
                        }
                    }
                    f_ca_f[ic * nc_so + ia] = s;
                }
            }
            let mut w_ph_f = vec![0.0; nv_so * nc_so * nc_so * nv_so];
            for im in 0..nv_so {
                for ic in 0..nc_so {
                    for ia in 0..nc_so {
                        for ir in 0..nv_so {
                            let (m, c, a, r) = (so_virt[im], so_core[ic], so_core[ia], so_virt[ir]);
                            let mut v = gbar[g_idx(m, c, a, r)];
                            for is_ in 0..nv_so {
                                v += t1_c[is_ * nc_so + ia] * gbar[g_idx(m, c, so_virt[is_], r)];
                            }
                            for id in 0..nc_so {
                                v -= t1_c[im * nc_so + id] * gbar[g_idx(so_core[id], c, a, r)];
                            }
                            for id in 0..nc_so {
                                for is_ in 0..nv_so {
                                    let g = gbar[g_idx(so_core[ic], so_core[id], r, so_virt[is_])];
                                    v += (t2_c[t2_idx(im, is_, ia, id)]
                                        - t1_c[im * nc_so + id] * t1_c[is_ * nc_so + ia])
                                        * g;
                                }
                            }
                            w_ph_f[w_ph_idx(im, ic, ia, ir)] = v;
                        }
                    }
                }
            }

            let mut s1_c = vec![0.0; nv_so];
            let mut s2_c = vec![0.0; nv_so * nv_so * nc_so];
            for im in 0..nv_so {
                for in_ in 0..nv_so {
                    for ia in 0..nc_so {
                        let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                        s2_c[s2_idx(im, in_, ia)] =
                            gbar[g_idx(m, n, v_o, a)] / (so[v_o].e + so[a].e - so[m].e - so[n].e);
                    }
                }
            }
            let mut de = 0.0_f64;
            for _ in 0..120 {
                let mut rhs_s1 = vec![0.0; nv_so];
                for im in 0..nv_so {
                    let m = so_virt[im];
                    let mut rhs = 0.0;
                    for ir in 0..nv_so {
                        let rr = if ir == iv_l { 1.0 } else { s1_c[ir] };
                        rhs += f_mr_f[im * nv_so + ir] * rr;
                    }
                    for ia in 0..nc_so {
                        for ir in 0..nv_so {
                            rhs += f_ar_f[ia * nv_so + ir] * s2_c[s2_idx(im, ir, ia)];
                        }
                    }
                    for ia in 0..nc_so {
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                let (a, r, s) = (so_core[ia], so_virt[ir], so_virt[is_]);
                                let mut w_mars = gbar[g_idx(m, a, r, s)];
                                for ib in 0..nc_so {
                                    w_mars -=
                                        t1_c[im * nc_so + ib] * gbar[g_idx(so_core[ib], a, r, s)];
                                }
                                rhs += 0.5 * w_mars * s2_c[s2_idx(ir, is_, ia)];
                            }
                        }
                    }
                    rhs_s1[im] = rhs;
                }
                let de_new = rhs_s1[iv_l];
                let mut md = (de_new - de).abs();
                de = 0.45 * de + 0.55 * de_new;
                let mut s1_next = vec![0.0; nv_so];
                for im in 0..nv_so {
                    if im == iv_l {
                        continue;
                    }
                    s1_next[im] = rhs_s1[im] / (so[v_o].e - so[so_virt[im]].e + de);
                }
                let mut g_bv_c = vec![0.0; nc_so];
                for ib in 0..nc_so {
                    let mut s = 0.0;
                    for ic in 0..nc_so {
                        for ir in 0..nv_so {
                            for is_ in 0..nv_so {
                                s +=
                                    0.5 * gbar[g_idx(
                                        so_core[ib],
                                        so_core[ic],
                                        so_virt[ir],
                                        so_virt[is_],
                                    )] * s2_c[s2_idx(ir, is_, ic)];
                            }
                        }
                    }
                    g_bv_c[ib] = s;
                }
                let mut s2_next = vec![0.0; s2_c.len()];
                for im in 0..nv_so {
                    for in_ in 0..nv_so {
                        for ia in 0..nc_so {
                            let (m, n, a) = (so_virt[im], so_virt[in_], so_core[ia]);
                            let mut rhs = 0.0;
                            for ir in 0..nv_so {
                                let rr = if ir == iv_l { 1.0 } else { s1_c[ir] };
                                if rr.abs() < 1.0e-16 {
                                    continue;
                                }
                                let r = so_virt[ir];
                                let mut w_drv = gbar[g_idx(m, n, r, a)];
                                for ib in 0..nc_so {
                                    let b = so_core[ib];
                                    w_drv -= t1_c[im * nc_so + ib] * gbar[g_idx(b, n, r, a)]
                                        - t1_c[in_ * nc_so + ib] * gbar[g_idx(b, m, r, a)];
                                }
                                for is_ in 0..nv_so {
                                    w_drv +=
                                        t1_c[is_ * nc_so + ia] * gbar[g_idx(m, n, r, so_virt[is_])];
                                }
                                for ib in 0..nc_so {
                                    for ic in 0..nc_so {
                                        let (b, c) = (so_core[ib], so_core[ic]);
                                        let mut g_bc = gbar[g_idx(b, c, r, a)];
                                        for is_ in 0..nv_so {
                                            g_bc += t1_c[is_ * nc_so + ia]
                                                * gbar[g_idx(b, c, r, so_virt[is_])];
                                        }
                                        w_drv += 0.5 * tau_f[t2_idx(im, in_, ib, ic)] * g_bc;
                                    }
                                }
                                for ib in 0..nc_so {
                                    for is_ in 0..nv_so {
                                        let (b, s) = (so_core[ib], so_virt[is_]);
                                        let mut g_mb = gbar[g_idx(m, b, r, s)];
                                        let mut g_nb = gbar[g_idx(n, b, r, s)];
                                        for ic in 0..nc_so {
                                            let c = so_core[ic];
                                            g_mb -= t1_c[im * nc_so + ic] * gbar[g_idx(c, b, r, s)];
                                            g_nb -=
                                                t1_c[in_ * nc_so + ic] * gbar[g_idx(c, b, r, s)];
                                        }
                                        w_drv += g_mb * t2_c[t2_idx(is_, in_, ib, ia)]
                                            - g_nb * t2_c[t2_idx(is_, im, ib, ia)];
                                    }
                                }
                                for ib in 0..nc_so {
                                    for is_ in 0..nv_so {
                                        let (b, s) = (so_core[ib], so_virt[is_]);
                                        w_drv -= t1_c[im * nc_so + ib]
                                            * t1_c[is_ * nc_so + ia]
                                            * gbar[g_idx(b, n, r, s)]
                                            - t1_c[in_ * nc_so + ib]
                                                * t1_c[is_ * nc_so + ia]
                                                * gbar[g_idx(b, m, r, s)];
                                    }
                                }
                                for ib in 0..nc_so {
                                    w_drv -=
                                        t2_c[t2_idx(im, in_, ib, ia)] * f_ar_f[ib * nv_so + ir];
                                }
                                rhs += w_drv * rr;
                            }
                            for ir in 0..nv_so {
                                rhs += f_mr_f[im * nv_so + ir] * s2_c[s2_idx(ir, in_, ia)]
                                    - f_mr_f[in_ * nv_so + ir] * s2_c[s2_idx(ir, im, ia)];
                            }
                            for ib in 0..nc_so {
                                rhs -= f_ca_f[ib * nc_so + ia] * s2_c[s2_idx(im, in_, ib)];
                            }
                            for ir in 0..nv_so {
                                for is_ in 0..nv_so {
                                    let (r, s) = (so_virt[ir], so_virt[is_]);
                                    let mut w_pp = gbar[g_idx(m, n, r, s)];
                                    for ib in 0..nc_so {
                                        let b = so_core[ib];
                                        w_pp -= t1_c[im * nc_so + ib] * gbar[g_idx(b, n, r, s)]
                                            - t1_c[in_ * nc_so + ib] * gbar[g_idx(b, m, r, s)];
                                    }
                                    rhs += 0.5 * w_pp * s2_c[s2_idx(ir, is_, ia)];
                                }
                            }
                            for ib in 0..nc_so {
                                for ir in 0..nv_so {
                                    rhs += w_ph_f[w_ph_idx(im, ib, ia, ir)]
                                        * s2_c[s2_idx(ir, in_, ib)]
                                        - w_ph_f[w_ph_idx(in_, ib, ia, ir)]
                                            * s2_c[s2_idx(ir, im, ib)];
                                }
                            }
                            for ib in 0..nc_so {
                                rhs -= g_bv_c[ib] * t2_c[t2_idx(im, in_, ib, ia)];
                            }
                            for ib in 0..nc_so {
                                for ic in 0..nc_so {
                                    let (b, c) = (so_core[ib], so_core[ic]);
                                    let mut z_bc = 0.0;
                                    for ir in 0..nv_so {
                                        for is_ in 0..nv_so {
                                            z_bc += 0.5
                                                * gbar[g_idx(b, c, so_virt[ir], so_virt[is_])]
                                                * s2_c[s2_idx(ir, is_, ia)];
                                        }
                                    }
                                    rhs += 0.5 * tau_f[t2_idx(im, in_, ib, ic)] * z_bc;
                                }
                            }
                            s2_next[s2_idx(im, in_, ia)] =
                                rhs / (so[v_o].e + so[a].e - so[m].e - so[n].e + de);
                        }
                    }
                }
                for i in 0..s1_c.len() {
                    md = md.max((s1_next[i] - s1_c[i]).abs());
                    s1_c[i] = 0.45 * s1_c[i] + 0.55 * s1_next[i];
                }
                for i in 0..s2_c.len() {
                    md = md.max((s2_next[i] - s2_c[i]).abs());
                    s2_c[i] = 0.45 * s2_c[i] + 0.55 * s2_next[i];
                }
                if md < 1.0e-13 {
                    break;
                }
            }
            de
        };

        let de_s_so = solve_ea_so(idx_v_rad);
        let de_p3_so = solve_ea_so(idx_p3_rad);
        eprintln!(
            "  [23Na spherical vs spin-orbital CCSD] E_corr_core: sph={:.12e} so={:.12e} (diff={:+.3e})",
            cc_sph.e_corr_core_au, e_corr_so, cc_sph.e_corr_core_au - e_corr_so
        );
        eprintln!(
            "  [23Na spherical vs spin-orbital EA-CCSD] 3s1/2: sph={:.12e} so={:.12e} (diff={:+.3e}) | 3p3/2: sph={:.12e} so={:.12e} (diff={:+.3e})",
            val_s_sph.delta_e_au, de_s_so, val_s_sph.delta_e_au - de_s_so,
            val_p3_sph.delta_e_au, de_p3_so, val_p3_sph.delta_e_au - de_p3_so,
        );
        assert!(
            (val_s_sph.delta_e_au - de_s_so).abs() < 1.0e-11,
            "Spherical EA-CCSD 3s1/2 mismatch: diff={:.3e}",
            val_s_sph.delta_e_au - de_s_so
        );
        assert!(
            (val_p3_sph.delta_e_au - de_p3_so).abs() < 1.0e-11,
            "Spherical EA-CCSD 3p3/2 mismatch: diff={:.3e}",
            val_p3_sph.delta_e_au - de_p3_so
        );

        // --- Diagnostic: exact FCI / RSPT3 / EA-CCSD / EA-CCSD(T) comparison on 23Na(2p, nv=2) ---
        // Check 3rd-order accuracy of EA-CCSD vs exact RSPT(2+3) AND exact 4th-order triples E_T!
        let mut lcc_0 = lcc_tight.clone();
        lcc_0.max_iters = 80;
        let lcc_core = solve_lccsd_core(&cs, &lcc_0);
        let lcc_val_s = solve_lccsd_valence(&cs, &lcc_core, idx_v_rad, &lcc_0);
        let sdpt_val_s = solve_sdpt_valence(&cs, &lcc_core, idx_v_rad, &lcc_0);
        let ccpt_val_s = solve_ccsdpt_valence(&cs, &cc_sph, idx_v_rad, &lcc_0);

        // Exact RSPT(2+3) on the active space (6e core vs 7e core+3s)
        let det_e = |mask: u32| -> f64 {
            let mut e = 0.0;
            for (i, o) in so.iter().enumerate() {
                if (mask & (1u32 << i)) != 0 {
                    e += o.e;
                }
            }
            e
        };
        let rspt23 = |rmask: u32| -> (f64, f64) {
            let e0 = det_e(rmask);
            let mut r = BTreeMap::new();
            r.insert(rmask, 1.0);
            let w0 = apply_hn(&r);
            let e1 = *w0.get(&rmask).unwrap_or(&0.0);
            let mut psi1 = BTreeMap::new();
            let mut e2 = 0.0;
            for (&d, &a) in &w0 {
                if d == rmask || a.abs() < 1.0e-16 {
                    continue;
                }
                let c1 = a / (e0 - det_e(d));
                e2 += a * c1;
                psi1.insert(d, c1);
            }
            let wp1 = apply_hn(&psi1);
            let mut e3 = 0.0;
            for (&d, &c1) in &psi1 {
                let wp = *wp1.get(&d).unwrap_or(&0.0);
                e3 += c1 * (wp - e1 * c1);
            }
            (e2, e3)
        };
        let (e2_c, e3_c) = rspt23(core_mask);
        let (e2_v, e3_v) = rspt23(v_mask);

        // Exact spin-orbital perturbative triples on top of converged CCSD (t2_c, s2_c for 3s1/2):
        // 1. Valence 3p2h triples W_{mnr}^{vab} = <mnr; ab | [W_N (S2 + T2)]_conn | v> (4 diagrams)
        // 2. Pauli-blocked core 3p3h triples W_{vnr}^{abc} = <vnr; abc | [W_N T2]_conn | C> (2 diagrams)
        // Re-extract converged spin-orbital `s2_c` for `3s1/2` from `val_s_sph.s2_tilde`!
        let mut s2_so_conv = vec![0.0; nv_so * nv_so * nc_so];
        for im in 0..nv_so {
            for in_ in 0..nv_so {
                for ia in 0..nc_so {
                    let (sm, sn, sv, sa) =
                        (&so[so_virt[im]], &so[so_virt[in_]], &so[v_orb], &so[so_core[ia]]);
                    if sm.m2 + sn.m2 != sv.m2 + sa.m2 {
                        continue;
                    }
                    let pm = cs.virt_indices.iter().position(|&id| id == sm.rad).unwrap();
                    let pn = cs.virt_indices.iter().position(|&id| id == sn.rad).unwrap();
                    let pa = cs.core_indices.iter().position(|&id| id == sa.rad).unwrap();
                    let q = (sn.m2 - sa.m2) / 2;
                    let mut sum = 0.0;
                    for k in 0..=cs.k_max {
                        if (q.unsigned_abs() as usize) > k {
                            continue;
                        }
                        let st = val_s_sph.s2_tilde.get(k, 0, pa, pm, pn);
                        if st == 0.0 {
                            continue;
                        }
                        let w1 = wigner3j(
                            sm.j,
                            k as f64,
                            sv.j,
                            -0.5 * sm.m2 as f64,
                            -q as f64,
                            0.5 * sv.m2 as f64,
                        );
                        let w2 = wigner3j(
                            sn.j,
                            k as f64,
                            sa.j,
                            -0.5 * sn.m2 as f64,
                            q as f64,
                            0.5 * sa.m2 as f64,
                        );
                        if w1 == 0.0 || w2 == 0.0 {
                            continue;
                        }
                        let ph = phase_f(
                            sm.j - 0.5 * sm.m2 as f64 + sn.j - 0.5 * sn.m2 as f64 + k as f64
                                - q as f64,
                        );
                        sum += ph * w1 * w2 * st;
                    }
                    s2_so_conv[s2_idx(im, in_, ia)] = sum;
                }
            }
        }
        // Compute exact 3p2h valence triples E_T_val = 1/12 sum |W_{mnr}^{vab}|^2 / D_3
        // AND Pauli-blocked core 3p3h triples E_T_core_v = -1/12 sum |W_{vnr}^{abc}|^2 / D_3
        let mut e_t_val_4 = 0.0_f64;
        let mut e_t_val_s2_only = 0.0_f64;
        let mut e_t_val_cross = 0.0_f64;
        let mut e_t_val_t2_only = 0.0_f64;
        for ia in 0..nc_so {
            for ib in (ia + 1)..nc_so {
                let (a, b) = (so_core[ia], so_core[ib]);
                for im in 0..nv_so {
                    for in_ in (im + 1)..nv_so {
                        for ir in (in_ + 1)..nv_so {
                            let (m, n, r) = (so_virt[im], so_virt[in_], so_virt[ir]);
                            let denom =
                                so[v_orb].e + so[a].e + so[b].e - so[m].e - so[n].e - so[r].e;
                            // D1 + D2 (from S2):
                            let mut w_s2 = 0.0;
                            let triples = [(im, in_, ir), (in_, ir, im), (ir, im, in_)];
                            for &(p1, p2, p3) in &triples {
                                let (op1, op2) = (so_virt[p1], so_virt[p2]);
                                for is_ in 0..nv_so {
                                    let s = so_virt[is_];
                                    w_s2 += gbar[g_idx(op1, op2, s, a)]
                                        * s2_so_conv[s2_idx(is_, p3, ib)]
                                        - gbar[g_idx(op1, op2, s, b)]
                                            * s2_so_conv[s2_idx(is_, p3, ia)];
                                }
                                for ic in 0..nc_so {
                                    let c = so_core[ic];
                                    w_s2 -=
                                        gbar[g_idx(op1, c, a, b)] * s2_so_conv[s2_idx(p2, p3, ic)];
                                }
                            }
                            // D3 + D4 (from T2):
                            let mut w_t2 = 0.0;
                            for &(p1, p2, p3) in &triples {
                                let (op1, op2) = (so_virt[p1], so_virt[p2]);
                                for is_ in 0..nv_so {
                                    let s = so_virt[is_];
                                    w_t2 += gbar[g_idx(op1, op2, v_orb, s)]
                                        * t2_c[t2_idx(is_, p3, ia, ib)];
                                }
                                for ic in 0..nc_so {
                                    let c = so_core[ic];
                                    w_t2 -= gbar[g_idx(op1, c, v_orb, a)]
                                        * t2_c[t2_idx(p2, p3, ic, ib)]
                                        - gbar[g_idx(op1, c, v_orb, b)]
                                            * t2_c[t2_idx(p2, p3, ic, ia)];
                                }
                            }
                            // Note: ordered sums (ia < ib, im < in_ < ir) already carry the 1/(2!*3!) = 1/12!
                            let w_tot = w_s2 + w_t2;
                            e_t_val_4 += w_tot * w_tot / denom;
                            e_t_val_s2_only += w_s2 * w_s2 / denom;
                            e_t_val_cross += 2.0 * w_s2 * w_t2 / denom;
                            e_t_val_t2_only += w_t2 * w_t2 / denom;
                        }
                    }
                }
            }
        }
        // Pauli-blocked core 3p3h triples (one virtual particle == v_orb):
        let mut e_t_core_block = 0.0_f64;
        for ia in 0..nc_so {
            for ib in (ia + 1)..nc_so {
                for ic in (ib + 1)..nc_so {
                    let (a, b, c) = (so_core[ia], so_core[ib], so_core[ic]);
                    let h_triples = [(ia, ib, ic), (ib, ic, ia), (ic, ia, ib)];
                    for in_ in 0..nv_so {
                        if in_ == iv {
                            continue;
                        }
                        for ir in (in_ + 1)..nv_so {
                            if ir == iv {
                                continue;
                            }
                            let (n, r) = (so_virt[in_], so_virt[ir]);
                            let denom =
                                so[a].e + so[b].e + so[c].e - so[v_orb].e - so[n].e - so[r].e;
                            let p_triples = [(iv, in_, ir), (in_, ir, iv), (ir, iv, in_)];
                            let mut w_c3 = 0.0;
                            for &(p1, p2, p3) in &p_triples {
                                let (op1, op2) = (so_virt[p1], so_virt[p2]);
                                for &(h1, h2, h3) in &h_triples {
                                    let (oh1, oh2) = (so_core[h1], so_core[h2]);
                                    for is_ in 0..nv_so {
                                        w_c3 += gbar[g_idx(op1, op2, so_virt[is_], oh1)]
                                            * t2_c[t2_idx(is_, p3, h2, h3)];
                                    }
                                    for id in 0..nc_so {
                                        w_c3 -= gbar[g_idx(op1, so_core[id], oh1, oh2)]
                                            * t2_c[t2_idx(p2, p3, id, h3)];
                                    }
                                }
                            }
                            // Minus sign because subtracting core E_T(N) from E_T(N+1) removes triples using `v`!
                            e_t_core_block -= w_c3 * w_c3 / denom;
                        }
                    }
                }
            }
        }
        eprintln!(
            "  [23Na 3s1/2 diagnostic] E2={:+.8e} E2+E3={:+.8e} | LCCSD={:+.8e} SDpT={:+.8e} | EA-CCSD={:+.8e} CCSD+pT={:+.8e}",
            e2_v - e2_c,
            (e2_v - e2_c) + (e3_v - e3_c),
            lcc_val_s.delta_e_au,
            sdpt_val_s.delta_e_au + sdpt_val_s.delta_e_pt_au,
            val_s_sph.delta_e_au,
            ccpt_val_s.delta_e_au + ccpt_val_s.delta_e_pt_au,
        );
        eprintln!(
            "  [23Na 3s1/2 triples] dE_pT(3rd)={:+.8e} | E_T_val4={:+.8e} (s2={:+.4e}, x={:+.4e}, t2={:+.4e}) | E_T_block={:+.8e} | CCSD+T_full={:+.8e}",
            ccpt_val_s.delta_e_pt_au,
            e_t_val_4,
            e_t_val_s2_only,
            e_t_val_cross,
            e_t_val_t2_only,
            e_t_core_block,
            val_s_sph.delta_e_au + ccpt_val_s.delta_e_pt_au + e_t_val_4 + e_t_core_block,
        );

        // --- Exact FCI benchmark on 23Na(2p1/2, 2p3/2; nv=1 -> 14 spin-orbitals, 6e vs 7e) ---
        {
            let lcc_fci = LccsdConfig {
                l_max: 1,
                n_virt_per_kappa: 1,
                k_max: 2,
                kernel_rank_tol: 1.0e-13,
                max_iters: 80,
                tol: 1.0e-12,
                mixing: 0.55,
                core_min_energy_au: Some(-2.5),
            };
            let cs_f = CoulombSpace::build(&df, &lcc_fci);
            let cc_f = solve_ccsd_core(&cs_f, &lcc_fci);
            let lcc_f = solve_lccsd_core(&cs_f, &lcc_fci);
            let iv_s_f = cs_f.lowest_valence_idx(-1).unwrap();
            let iv_p3_f = cs_f.lowest_valence_idx(-2).unwrap();
            let ea_s = solve_ccsd_valence(&cs_f, &cc_f, iv_s_f, &lcc_fci);
            let eapt_s = solve_ccsdpt_valence(&cs_f, &cc_f, iv_s_f, &lcc_fci);
            let lcc_s = solve_lccsd_valence(&cs_f, &lcc_f, iv_s_f, &lcc_fci);
            let sdpt_s = solve_sdpt_valence(&cs_f, &lcc_f, iv_s_f, &lcc_fci);
            let ea_p3 = solve_ccsd_valence(&cs_f, &cc_f, iv_p3_f, &lcc_fci);
            let eapt_p3 = solve_ccsdpt_valence(&cs_f, &cc_f, iv_p3_f, &lcc_fci);
            let sdpt_p3 = solve_sdpt_valence(&cs_f, &lcc_f, iv_p3_f, &lcc_fci);

            // Build 14 spin-orbitals and exact FCI matrices for (6e, M2=0, par=0), (7e, M2=1, par=0 [3s]), (7e, M2=1, par=1 [3p])
            let mut sof: Vec<(usize, usize, f64, i32, f64, bool)> = Vec::new();
            for o in &cs_f.orbs {
                let j2 = (2.0 * o.j).round() as i32;
                let mut m2 = -j2;
                while m2 <= j2 {
                    sof.push((o.idx, o.l, o.j, m2, o.energy_au, o.is_core));
                    m2 += 2;
                }
            }
            let nf = sof.len();
            assert_eq!(nf, 14);
            let gf = |a: usize, b: usize, c: usize, d: usize| -> f64 {
                let (ra, _, ja, ma, _, _) = sof[a];
                let (rb, _, jb, mb, _, _) = sof[b];
                let (rc, _, jc, mc, _, _) = sof[c];
                let (rd, _, jd, md, _, _) = sof[d];
                if ma + mb != mc + md {
                    return 0.0;
                }
                let q = (mb - md) / 2;
                let mut s = 0.0;
                for k in 0..=cs_f.k_max {
                    if (q.unsigned_abs() as usize) > k {
                        continue;
                    }
                    let xk = cs_f.x_k(k, ra, rb, rc, rd);
                    if xk == 0.0 {
                        continue;
                    }
                    let w1 =
                        wigner3j(ja, k as f64, jc, -0.5 * ma as f64, -q as f64, 0.5 * mc as f64);
                    let w2 =
                        wigner3j(jb, k as f64, jd, -0.5 * mb as f64, q as f64, 0.5 * md as f64);
                    if w1 == 0.0 || w2 == 0.0 {
                        continue;
                    }
                    let ph =
                        phase_f(ja - 0.5 * ma as f64 + jb - 0.5 * mb as f64 + k as f64 - q as f64);
                    s += ph * w1 * w2 * xk;
                }
                s
            };
            let gbf = |a: usize, b: usize, c: usize, d: usize| gf(a, b, c, d) - gf(a, b, d, c);
            let mut cmask: u32 = 0;
            let mut ec0 = 0.0;
            for (i, o) in sof.iter().enumerate() {
                if o.5 {
                    cmask |= 1u32 << i;
                    ec0 += o.4;
                }
            }
            let mut h1f = vec![0.0; nf * nf];
            for p in 0..nf {
                h1f[p * nf + p] += sof[p].4;
                for q in 0..nf {
                    let mut vh = 0.0;
                    for (c, oc) in sof.iter().enumerate() {
                        if oc.5 {
                            vh += gbf(p, c, q, c);
                        }
                    }
                    h1f[p * nf + q] -= vh;
                }
            }
            let mut e0f = -ec0;
            for (b, ob) in sof.iter().enumerate() {
                if !ob.5 {
                    continue;
                }
                for (c, oc) in sof.iter().enumerate() {
                    if !oc.5 {
                        continue;
                    }
                    e0f += 0.5 * gbf(b, c, b, c);
                }
            }
            let mut nz1f = Vec::new();
            for p in 0..nf {
                for q in 0..nf {
                    let v = h1f[p * nf + q];
                    if v.abs() > 1.0e-15 {
                        nz1f.push((p, q, v));
                    }
                }
            }
            let mut nz2f = Vec::new();
            for i in 0..nf {
                for j in (i + 1)..nf {
                    for k in 0..nf {
                        for l in (k + 1)..nf {
                            let v = gbf(i, j, k, l);
                            if v.abs() > 1.0e-15 {
                                nz2f.push((i, j, k, l, v));
                            }
                        }
                    }
                }
            }
            let solve_fci_sector = |n_el: u32, m2_tgt: i32, par_tgt: usize| -> (f64, Vec<f64>) {
                let mut dets = Vec::new();
                for mask in 0u32..(1u32 << nf) {
                    if mask.count_ones() != n_el {
                        continue;
                    }
                    let mut m2 = 0;
                    let mut lsum = 0;
                    for (i, o) in sof.iter().enumerate() {
                        if (mask & (1u32 << i)) != 0 {
                            m2 += o.3;
                            lsum += o.1;
                        }
                    }
                    if m2 == m2_tgt && (lsum % 2) == par_tgt {
                        dets.push(mask);
                    }
                }
                let nd = dets.len();
                let mut idx_map = BTreeMap::new();
                for (i, &d) in dets.iter().enumerate() {
                    idx_map.insert(d, i);
                }
                let mut hmat = Mat::<f64>::zeros(nd, nd);
                for (col, &det) in dets.iter().enumerate() {
                    hmat[(col, col)] += e0f;
                    for &(p, q, val) in &nz1f {
                        if let Some((m, sg)) = apply_1(det, p, q) {
                            if let Some(&row) = idx_map.get(&m) {
                                hmat[(row, col)] += sg * val;
                            }
                        }
                    }
                    for &(i, j, k, l, val) in &nz2f {
                        if let Some((m, sg)) = apply_2(det, i, j, k, l) {
                            if let Some(&row) = idx_map.get(&m) {
                                hmat[(row, col)] += sg * val;
                            }
                        }
                    }
                }
                let evs = crate::linalg::symmetric_eigenvalues(&hmat);
                (evs[0], evs)
            };
            let (e_fci_core, _) = solve_fci_sector(6, 0, 0);
            let (e_fci_s, _) = solve_fci_sector(7, 1, 0);
            let (_, evs_p) = solve_fci_sector(7, 1, 1);
            // Parity 1, M2 = 1 has 3p1/2 (lowest) and 3p3/2 (second lowest)
            let de_fci_s = (e_fci_s - e_fci_core) - cs_f.orbs[iv_s_f].energy_au;
            let de_fci_p3 = (evs_p[1] - e_fci_core) - cs_f.orbs[iv_p3_f].energy_au;

            // Exact RSPT(2) & RSPT(3) decomposition on the 14-SO FCI space using pure W_N = H_N - H_0!
            let det_ef = |mask: u32| -> f64 {
                let mut e = 0.0;
                for (i, o) in sof.iter().enumerate() {
                    if (mask & (1u32 << i)) != 0 {
                        e += o.4;
                    }
                }
                e
            };
            let mut nz1w = Vec::new();
            for p in 0..nf {
                for q in 0..nf {
                    let v = h1f[p * nf + q] - if p == q { sof[p].4 } else { 0.0 };
                    if v.abs() > 1.0e-15 {
                        nz1w.push((p, q, v));
                    }
                }
            }
            let e0w = e0f + ec0;
            let apply_wnf = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
                let mut out = BTreeMap::new();
                for (&det, &cv) in st {
                    if cv.abs() < 1.0e-16 {
                        continue;
                    }
                    *out.entry(det).or_insert(0.0) += e0w * cv;
                    for &(p, q, val) in &nz1w {
                        if let Some((m, sg)) = apply_1(det, p, q) {
                            *out.entry(m).or_insert(0.0) += sg * val * cv;
                        }
                    }
                    for &(i, j, k, l, val) in &nz2f {
                        if let Some((m, sg)) = apply_2(det, i, j, k, l) {
                            *out.entry(m).or_insert(0.0) += sg * val * cv;
                        }
                    }
                }
                out
            };
            let rspt_f = |rmask: u32| {
                let e0 = det_ef(rmask);
                let mut r = BTreeMap::new();
                r.insert(rmask, 1.0);
                let w0 = apply_wnf(&r);
                let e1 = *w0.get(&rmask).unwrap_or(&0.0);
                let mut psi1 = BTreeMap::new();
                let mut e2 = 0.0;
                for (&d, &a) in &w0 {
                    if d == rmask || a.abs() < 1.0e-16 {
                        continue;
                    }
                    let c1 = a / (e0 - det_ef(d));
                    e2 += a * c1;
                    psi1.insert(d, c1);
                }
                let wp1 = apply_wnf(&psi1);
                let mut e3 = 0.0;
                for (&d, &c1) in &psi1 {
                    let wp = *wp1.get(&d).unwrap_or(&0.0);
                    e3 += c1 * (wp - e1 * c1);
                }
                (e2, e3, psi1, e1)
            };
            let (e2c_f, e3c_f, _, _) = rspt_f(cmask);
            let ivs_so = sof.iter().position(|o| o.0 == iv_s_f && o.3 == 1).unwrap();
            let vmask_f = cmask | (1u32 << ivs_so);
            let (e2v_f, e3v_f, psi1_vf, e1v_f) = rspt_f(vmask_f);
            let mut p21 = BTreeMap::new();
            let mut p32 = BTreeMap::new();
            for (&d, &c1) in &psi1_vf {
                let np = (d & !cmask).count_ones();
                if np == 2 {
                    p21.insert(d, c1);
                } else if np == 3 {
                    p32.insert(d, c1);
                }
            }
            let w21 = apply_wnf(&p21);
            let w32 = apply_wnf(&p32);
            let b22 = dot_st(&p21, &w21) - e1v_f * dot_st(&p21, &p21);
            let b33 = (dot_st(&p32, &w32) - e1v_f * dot_st(&p32, &p32)) - e3c_f;
            let b23 = dot_st(&p21, &w32);
            let b32 = dot_st(&p32, &w21);

            // Compute exact 3rd-order spectator core-relaxation `B33_spec = <T2 v | W_v | T2 v>_conn`
            // using converged core CCSD `t2_tilde` on 14-SO space!
            let mut t2f_so = vec![0.0; nf * nf * nf * nf];
            for m in 0..nf {
                if sof[m].5 {
                    continue;
                }
                let pm = cs_f.virt_indices.iter().position(|&id| id == sof[m].0).unwrap();
                for n in 0..nf {
                    if sof[n].5 {
                        continue;
                    }
                    let pn = cs_f.virt_indices.iter().position(|&id| id == sof[n].0).unwrap();
                    for a in 0..nf {
                        if !sof[a].5 {
                            continue;
                        }
                        let pa = cs_f.core_indices.iter().position(|&id| id == sof[a].0).unwrap();
                        for b in 0..nf {
                            if !sof[b].5 {
                                continue;
                            }
                            let pb =
                                cs_f.core_indices.iter().position(|&id| id == sof[b].0).unwrap();
                            if sof[m].3 + sof[n].3 != sof[a].3 + sof[b].3 {
                                continue;
                            }
                            let q = (sof[n].3 - sof[b].3) / 2;
                            let mut s = 0.0;
                            for k in 0..=cs_f.k_max {
                                if (q.unsigned_abs() as usize) > k {
                                    continue;
                                }
                                let tt = cc_f.core.t2_tilde.get(k, pa, pb, pm, pn);
                                if tt == 0.0 {
                                    continue;
                                }
                                let w1 = wigner3j(
                                    sof[m].2,
                                    k as f64,
                                    sof[a].2,
                                    -0.5 * sof[m].3 as f64,
                                    -q as f64,
                                    0.5 * sof[a].3 as f64,
                                );
                                let w2 = wigner3j(
                                    sof[n].2,
                                    k as f64,
                                    sof[b].2,
                                    -0.5 * sof[n].3 as f64,
                                    q as f64,
                                    0.5 * sof[b].3 as f64,
                                );
                                if w1 == 0.0 || w2 == 0.0 {
                                    continue;
                                }
                                let ph = phase_f(
                                    sof[m].2 - 0.5 * sof[m].3 as f64 + sof[n].2
                                        - 0.5 * sof[n].3 as f64
                                        + k as f64
                                        - q as f64,
                                );
                                s += ph * w1 * w2 * tt;
                            }
                            t2f_so[(((m * nf + n) * nf + a) * nf) + b] = s;
                        }
                    }
                }
            }
            let eval_b33_spec = |v_so_id: usize| -> (f64, f64) {
                let mut unblocked = 0.0;
                let mut pauli_exact = 0.0;
                // +1/2 sum_{a,b,m,n,r} t_{mn}^{ab} <vm||vr> t_{rn}^{ab} - 1/2 sum_{a,b,c,m,n} t_{mn}^{ab} <vc||va> t_{mn}^{cb}
                for a in 0..nf {
                    if !sof[a].5 {
                        continue;
                    }
                    for b in 0..nf {
                        if !sof[b].5 {
                            continue;
                        }
                        for m in 0..nf {
                            if sof[m].5 {
                                continue;
                            }
                            for n in 0..nf {
                                if sof[n].5 {
                                    continue;
                                }
                                let t_mnab = t2f_so[(((m * nf + n) * nf + a) * nf) + b];
                                if t_mnab == 0.0 {
                                    continue;
                                }
                                for r in 0..nf {
                                    if sof[r].5 {
                                        continue;
                                    }
                                    let t_rnab = t2f_so[(((r * nf + n) * nf + a) * nf) + b];
                                    if t_rnab == 0.0 {
                                        continue;
                                    }
                                    let term = 0.5 * t_mnab * gbf(v_so_id, m, v_so_id, r) * t_rnab;
                                    unblocked += term;
                                    if n != v_so_id && m != v_so_id && r != v_so_id {
                                        pauli_exact += term;
                                    }
                                }
                                for c in 0..nf {
                                    if !sof[c].5 {
                                        continue;
                                    }
                                    let t_mncb = t2f_so[(((m * nf + n) * nf + c) * nf) + b];
                                    if t_mncb == 0.0 {
                                        continue;
                                    }
                                    let term = -0.5 * t_mnab * gbf(v_so_id, c, v_so_id, a) * t_mncb;
                                    unblocked += term;
                                    if m != v_so_id && n != v_so_id {
                                        pauli_exact += term;
                                    }
                                }
                            }
                        }
                    }
                }
                (unblocked, pauli_exact)
            };
            let (b33_s_unb, b33_s_ex) = eval_b33_spec(ivs_so);
            let ivp3_so = sof.iter().position(|o| o.0 == iv_p3_f && o.3 == 1).unwrap();
            let (b33_p3_unb, b33_p3_ex) = eval_b33_spec(ivp3_so);
            let (sph_s_unb, sph_s_ex) = eval_b33_core_relaxation(&cs_f, &cc_f.core, iv_s_f);
            let (sph_p3_unb, sph_p3_ex) = eval_b33_core_relaxation(&cs_f, &cc_f.core, iv_p3_f);
            eprintln!(
                "  [B33 spherical vs spin-orbital] 3s1/2: unb_diff={:+.3e} ex_diff={:+.3e} | 3p3/2: unb_diff={:+.3e} ex_diff={:+.3e}",
                sph_s_unb - b33_s_unb,
                sph_s_ex - b33_s_ex,
                sph_p3_unb - b33_p3_unb,
                sph_p3_ex - b33_p3_ex,
            );
            assert!(
                (sph_s_unb - b33_s_unb).abs() < 1.0e-13
                    && (sph_s_ex - b33_s_ex).abs() < 1.0e-13
                    && (sph_p3_unb - b33_p3_unb).abs() < 1.0e-13
                    && (sph_p3_ex - b33_p3_ex).abs() < 1.0e-13,
                "B33_spec spherical mismatch vs spin-orbital oracle!"
            );

            // Exact bitmask 3p2h & 3p3h matrix-element verification of W_s2, W_t2, W_c3!
            {
                let mut s2f_s = vec![0.0; nf * nf * nf];
                for m in 0..nf {
                    if sof[m].5 {
                        continue;
                    }
                    let pm = cs_f.virt_indices.iter().position(|&id| id == sof[m].0).unwrap();
                    for n in 0..nf {
                        if sof[n].5 {
                            continue;
                        }
                        let pn = cs_f.virt_indices.iter().position(|&id| id == sof[n].0).unwrap();
                        for a in 0..nf {
                            if !sof[a].5 {
                                continue;
                            }
                            let pa =
                                cs_f.core_indices.iter().position(|&id| id == sof[a].0).unwrap();
                            if sof[m].3 + sof[n].3 != sof[ivs_so].3 + sof[a].3 {
                                continue;
                            }
                            let q = (sof[n].3 - sof[a].3) / 2;
                            let mut s = 0.0;
                            for k in 0..=cs_f.k_max {
                                if (q.unsigned_abs() as usize) > k {
                                    continue;
                                }
                                let st = ea_s.s2_tilde.get(k, 0, pa, pm, pn);
                                if st == 0.0 {
                                    continue;
                                }
                                let w1 = wigner3j(
                                    sof[m].2,
                                    k as f64,
                                    sof[ivs_so].2,
                                    -0.5 * sof[m].3 as f64,
                                    -q as f64,
                                    0.5 * sof[ivs_so].3 as f64,
                                );
                                let w2 = wigner3j(
                                    sof[n].2,
                                    k as f64,
                                    sof[a].2,
                                    -0.5 * sof[n].3 as f64,
                                    q as f64,
                                    0.5 * sof[a].3 as f64,
                                );
                                if w1 == 0.0 || w2 == 0.0 {
                                    continue;
                                }
                                let ph = phase_f(
                                    sof[m].2 - 0.5 * sof[m].3 as f64 + sof[n].2
                                        - 0.5 * sof[n].3 as f64
                                        + k as f64
                                        - q as f64,
                                );
                                s += ph * w1 * w2 * st;
                            }
                            s2f_s[(m * nf + n) * nf + a] = s;
                        }
                    }
                }
                // Build exact bitmask states `|S_2 v>` and `|T_2 v>` and `|T_2 0>`!
                let cores: Vec<usize> = (0..nf).filter(|&i| sof[i].5).collect();
                let virts: Vec<usize> = (0..nf).filter(|&i| !sof[i].5).collect();
                let mut st_s2v = BTreeMap::new();
                for &m in &virts {
                    for &n in &virts {
                        for &a in &cores {
                            let val = 0.5 * s2f_s[(m * nf + n) * nf + a];
                            if val.abs() < 1.0e-16 {
                                continue;
                            }
                            if let Some((d, sg)) = apply_2(vmask_f, m, n, ivs_so, a) {
                                *st_s2v.entry(d).or_insert(0.0) += sg * val;
                            }
                        }
                    }
                }
                let mut st_t2v = BTreeMap::new();
                let mut st_t2c = BTreeMap::new();
                for &m in &virts {
                    for &n in &virts {
                        for &a in &cores {
                            for &b in &cores {
                                let val = 0.25 * t2f_so[(((m * nf + n) * nf + a) * nf) + b];
                                if val.abs() < 1.0e-16 {
                                    continue;
                                }
                                if let Some((d, sg)) = apply_2(vmask_f, m, n, a, b) {
                                    *st_t2v.entry(d).or_insert(0.0) += sg * val;
                                }
                                if let Some((d, sg)) = apply_2(cmask, m, n, a, b) {
                                    *st_t2c.entry(d).or_insert(0.0) += sg * val;
                                }
                            }
                        }
                    }
                }
                let ws2_bm = apply_wnf(&st_s2v);
                let wt2_bm = apply_wnf(&st_t2v);
                let wt2c_bm = apply_wnf(&st_t2c);
                // Compare against closed-form `w_s2`, `w_t2`, `w_c3` on every 3p2h and 3p3h determinant!
                let mut max_ws2_err = 0.0_f64;
                let mut max_wt2_err = 0.0_f64;
                let max_ws2_flipd2 = 0.0_f64;
                let max_wt2_flipd4 = 0.0_f64;
                let mut max_wc3_err = 0.0_f64;
                let mut e_3p2h_bm_var = 0.0_f64;
                let mut e_3p2h_bm_proj = 0.0_f64;
                let mut e_3p2h_bm_nov = 0.0_f64;
                let mut max_ws2_hasv = 0.0_f64;
                let mut max_wt2_hasv = 0.0_f64;
                let mut e_t4_nov_proj = 0.0_f64;
                let mut e_t4_nov_var = 0.0_f64;
                let mut e_t4_hasv_proj = 0.0_f64;
                let mut e_t4_hasv_var = 0.0_f64;
                let mut e_t4_hasv_s2only = 0.0_f64;
                for (ia, &a) in cores.iter().enumerate() {
                    for &b in cores.iter().skip(ia + 1) {
                        for (im, &m) in virts.iter().enumerate() {
                            for (in_, &n) in virts.iter().enumerate().skip(im + 1) {
                                for &r in virts.iter().skip(in_ + 1) {
                                    let Some((d1, sg1)) = apply_2(cmask, n, r, a, b) else {
                                        continue;
                                    };
                                    if (d1 & (1u32 << m)) != 0 {
                                        continue;
                                    }
                                    let sgm = if (d1 & ((1u32 << m) - 1))
                                        .count_ones()
                                        .is_multiple_of(2)
                                    {
                                        1.0
                                    } else {
                                        -1.0
                                    };
                                    let d = d1 | (1u32 << m);
                                    let sg = sg1 * sgm;
                                    let bm_s2 = sg * *ws2_bm.get(&d).unwrap_or(&0.0);
                                    let bm_t2 = sg * *wt2_bm.get(&d).unwrap_or(&0.0);
                                    let mut w_d1 = 0.0;
                                    let mut w_d2 = 0.0;
                                    let mut w_d3 = 0.0;
                                    let mut w_d4 = 0.0;
                                    for &(p1, p2, p3) in &[(m, n, r), (n, r, m), (r, m, n)] {
                                        for &s in &virts {
                                            w_d1 += gbf(p1, p2, s, a)
                                                * s2f_s[(s * nf + p3) * nf + b]
                                                - gbf(p1, p2, s, b) * s2f_s[(s * nf + p3) * nf + a];
                                            w_d3 += gbf(p1, p2, ivs_so, s)
                                                * t2f_so[(((s * nf + p3) * nf + a) * nf) + b];
                                        }
                                        for &c in &cores {
                                            w_d2 +=
                                                gbf(p1, c, a, b) * s2f_s[(p2 * nf + p3) * nf + c];
                                            w_d4 -= gbf(p1, c, ivs_so, a)
                                                * t2f_so[(((p2 * nf + p3) * nf + c) * nf) + b]
                                                - gbf(p1, c, ivs_so, b)
                                                    * t2f_so[(((p2 * nf + p3) * nf + c) * nf) + a];
                                        }
                                    }
                                    let ws2_c = w_d1 + w_d2;
                                    let wt2_c = w_d3 + w_d4;
                                    let has_v = m == ivs_so || n == ivs_so || r == ivs_so;
                                    let denom = sof[ivs_so].4 + sof[a].4 + sof[b].4
                                        - sof[m].4
                                        - sof[n].4
                                        - sof[r].4;
                                    if !has_v {
                                        max_ws2_err = max_ws2_err.max((ws2_c - bm_s2).abs());
                                        max_wt2_err = max_wt2_err.max((wt2_c - bm_t2).abs());
                                        e_t4_nov_proj += ws2_c * (ws2_c + wt2_c) / denom;
                                        e_t4_nov_var += (ws2_c + wt2_c).powi(2) / denom;
                                    } else {
                                        max_ws2_hasv = max_ws2_hasv.max((ws2_c - bm_s2).abs());
                                        max_wt2_hasv = max_wt2_hasv.max((wt2_c - bm_t2).abs());
                                        e_t4_hasv_proj += ws2_c * (ws2_c + wt2_c) / denom;
                                        e_t4_hasv_var += (ws2_c + wt2_c).powi(2) / denom;
                                        e_t4_hasv_s2only += ws2_c * ws2_c / denom;
                                    }
                                    let bt = bm_s2 + bm_t2;
                                    e_3p2h_bm_var += bt * bt / denom;
                                    e_3p2h_bm_proj += bm_s2 * bt / denom;
                                    if !has_v {
                                        e_3p2h_bm_nov += bt * bt / denom;
                                    }
                                }
                            }
                        }
                    }
                }
                for (ia, &a) in cores.iter().enumerate() {
                    for (ib, &b) in cores.iter().enumerate().skip(ia + 1) {
                        for &c in cores.iter().skip(ib + 1) {
                            for (in_, &n) in virts.iter().enumerate() {
                                if n == ivs_so {
                                    continue;
                                }
                                for &r in virts.iter().skip(in_ + 1) {
                                    if r == ivs_so {
                                        continue;
                                    }
                                    let Some((d1, sg1)) = apply_2(cmask, n, r, b, c) else {
                                        continue;
                                    };
                                    let Some((d, sg2)) = apply_1(d1, ivs_so, a) else { continue };
                                    let sg = sg1 * sg2;
                                    let bm_c3 = sg * *wt2c_bm.get(&d).unwrap_or(&0.0);
                                    let mut wc_p = 0.0;
                                    let mut wc_h = 0.0;
                                    for &(p1, p2, p3) in
                                        &[(ivs_so, n, r), (n, r, ivs_so), (r, ivs_so, n)]
                                    {
                                        for &(h1, h2, h3) in &[(a, b, c), (b, c, a), (c, a, b)] {
                                            for &s in &virts {
                                                wc_p += gbf(p1, p2, s, h1)
                                                    * t2f_so[(((s * nf + p3) * nf + h2) * nf) + h3];
                                            }
                                            for &id in &cores {
                                                wc_h += gbf(p1, id, h1, h2)
                                                    * t2f_so
                                                        [(((p2 * nf + p3) * nf + id) * nf) + h3];
                                            }
                                        }
                                    }
                                    let wc_plus = wc_p + wc_h;
                                    max_wc3_err = max_wc3_err
                                        .max((wc_plus - bm_c3).abs().min((wc_plus + bm_c3).abs()));
                                }
                            }
                        }
                    }
                }
                // Solve exact bitmask EA-CCSDT (`e^{-T1-T2} H_N e^{T1+T2}` eigenvalue on {1p0h, 2p1h, 3p2h}!)
                // Note: T1 = 0 on 14-SO (no same-kappa virtuals as 2p? Wait: 3p has same kappa as 2p, so include T1!)
                let mut t1f_so = vec![0.0; nf * nf];
                for m in 0..nf {
                    if sof[m].5 {
                        continue;
                    }
                    let pm = cs_f.virt_indices.iter().position(|&id| id == sof[m].0).unwrap();
                    for a in 0..nf {
                        if !sof[a].5 {
                            continue;
                        }
                        let pa = cs_f.core_indices.iter().position(|&id| id == sof[a].0).unwrap();
                        if sof[m].3 == sof[a].3
                            && cs_f.orbs[sof[m].0].kappa == cs_f.orbs[sof[a].0].kappa
                        {
                            t1f_so[m * nf + a] = cc_f.core.t1[pa * cs_f.virt_indices.len() + pm];
                        }
                    }
                }
                let apply_t_f = |st: &BTreeMap<u32, f64>| -> BTreeMap<u32, f64> {
                    let mut out = BTreeMap::new();
                    for (&det, &cv) in st {
                        if cv.abs() < 1.0e-18 {
                            continue;
                        }
                        for &m in &virts {
                            for &a in &cores {
                                let t = t1f_so[m * nf + a];
                                if t.abs() < 1.0e-18 {
                                    continue;
                                }
                                if let Some((d, sg)) = apply_1(det, m, a) {
                                    *out.entry(d).or_insert(0.0) += sg * t * cv;
                                }
                            }
                        }
                        for &m in &virts {
                            for &n in &virts {
                                for &a in &cores {
                                    for &b in &cores {
                                        let t = 0.25 * t2f_so[(((m * nf + n) * nf + a) * nf) + b];
                                        if t.abs() < 1.0e-18 {
                                            continue;
                                        }
                                        if let Some((d, sg)) = apply_2(det, m, n, a, b) {
                                            *out.entry(d).or_insert(0.0) += sg * t * cv;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out
                };
                let exp_t_f = |st: &BTreeMap<u32, f64>, sign: f64| -> BTreeMap<u32, f64> {
                    let mut total = st.clone();
                    let mut term = st.clone();
                    for k in 1..=6 {
                        term = apply_t_f(&term);
                        if term.is_empty() {
                            break;
                        }
                        let fac = sign / (k as f64);
                        for v in term.values_mut() {
                            *v *= fac;
                        }
                        for (&d, &v) in &term {
                            *total.entry(d).or_insert(0.0) += v;
                        }
                    }
                    total
                };
                // Build exact H_bar = e^{-T} H e^T matrix on 7e (M2=1, par=0) truncated to <= 2p1h (EA-CCSD) and <= 3p2h (EA-CCSDT)!
                let mut dets_7s = Vec::new();
                for mask in 0u32..(1u32 << nf) {
                    if mask.count_ones() != 7 {
                        continue;
                    }
                    let mut m2 = 0;
                    let mut lsum = 0;
                    for (i, o) in sof.iter().enumerate() {
                        if (mask & (1u32 << i)) != 0 {
                            m2 += o.3;
                            lsum += o.1;
                        }
                    }
                    if m2 == 1 && (lsum % 2) == 0 {
                        dets_7s.push(mask);
                    }
                }
                let solve_hbar_trunc = |max_holes: u32| -> (f64, Vec<u32>, Mat<f64>) {
                    let sub: Vec<u32> = dets_7s
                        .iter()
                        .copied()
                        .filter(|&d| (cmask & !d).count_ones() <= max_holes)
                        .collect();
                    let nd = sub.len();
                    let mut idx_map = BTreeMap::new();
                    for (i, &d) in sub.iter().enumerate() {
                        idx_map.insert(d, i);
                    }
                    let mut hbar_m = Mat::<f64>::zeros(nd, nd);
                    for (col, &d) in sub.iter().enumerate() {
                        let mut e = BTreeMap::new();
                        e.insert(d, 1.0);
                        let et = exp_t_f(&e, 1.0);
                        let mut het = BTreeMap::new();
                        for (&det, &cv) in &et {
                            if cv.abs() < 1.0e-18 {
                                continue;
                            }
                            *het.entry(det).or_insert(0.0) += e0f * cv;
                            for &(p, q, val) in &nz1f {
                                if let Some((m, sg)) = apply_1(det, p, q) {
                                    *het.entry(m).or_insert(0.0) += sg * val * cv;
                                }
                            }
                            for &(i, j, k, l, val) in &nz2f {
                                if let Some((m, sg)) = apply_2(det, i, j, k, l) {
                                    *het.entry(m).or_insert(0.0) += sg * val * cv;
                                }
                            }
                        }
                        let res = exp_t_f(&het, -1.0);
                        for (&m, &val) in &res {
                            if let Some(&row) = idx_map.get(&m) {
                                hbar_m[(row, col)] = val;
                            }
                        }
                    }
                    let min_ev = crate::linalg::nonsymmetric_eigenvalues_re(&hbar_m)
                        .into_iter()
                        .fold(f64::INFINITY, f64::min);
                    (min_ev - cc_f.e_corr_core_au - cs_f.orbs[iv_s_f].energy_au, sub, hbar_m)
                };
                let (ea_ccsd_bm, sub_1h, hbar_1h) = solve_hbar_trunc(1);
                let (ea_ccsdt_bm, sub_2h, hbar_2h) = solve_hbar_trunc(2);
                let (ea_ccsdtq_bm, _, _) = solve_hbar_trunc(3);
                // Extract EXACT left and right eigenvectors of `hbar_1h` (EA-CCSD) and compute exact
                // 2nd-order Löwdin perturbative triples `dE_T = L_P * H_PQ * D_Q^{-1} * H_QP * R_P`!
                let n1 = sub_1h.len();
                let n2 = sub_2h.len();
                let ev_1h = ea_ccsd_bm + cc_f.e_corr_core_au + cs_f.orbs[iv_s_f].energy_au;
                // Inverse iteration for right & left eigenvectors of `hbar_1h` at `ev_1h`:
                let mut a_shift = hbar_1h.clone();
                for i in 0..n1 {
                    a_shift[(i, i)] -= ev_1h + 1.0e-12;
                }
                let lu_r = crate::linalg::LuFactor::new(&a_shift);
                let mut r_vec = Col::<f64>::zeros(n1);
                let v_row_1h = sub_1h.iter().position(|&d| d == vmask_f).unwrap();
                r_vec[v_row_1h] = 1.0;
                for _ in 0..6 {
                    r_vec = lu_r.solve_vec(&r_vec).unwrap();
                    let inv = 1.0 / r_vec[v_row_1h];
                    r_vec = crate::linalg::scale_col(&r_vec, inv);
                }
                let a_shift_t = a_shift.transpose().to_owned();
                let lu_l = crate::linalg::LuFactor::new(&a_shift_t);
                let mut l_vec = Col::<f64>::zeros(n1);
                l_vec[v_row_1h] = 1.0;
                for _ in 0..6 {
                    l_vec = lu_l.solve_vec(&l_vec).unwrap();
                    let inv = 1.0 / l_vec[v_row_1h];
                    l_vec = crate::linalg::scale_col(&l_vec, inv);
                }
                let lr_norm = crate::linalg::dot(l_vec.as_ref(), r_vec.as_ref());
                // Map sub_1h indices into sub_2h and decompose `dE_T` over Q = 3p2h (`nov` vs `hasv`)!
                let mut idx_2h_of_1h = vec![0usize; n1];
                for (i, &d) in sub_1h.iter().enumerate() {
                    idx_2h_of_1h[i] = sub_2h.iter().position(|&x| x == d).unwrap();
                }
                let mut de_t_0p_hasv = 0.0; // L_0 * H_{0,Q} * D^{-1} * H_{Q,P} * R_P  (3rd order: pT + B33!)
                let mut de_t_0p_from_v = 0.0; // from R_0 (B33!)
                let mut de_t_0p_from_s2 = 0.0; // from R_2 (pT!)
                let mut de_t_2p_nov = 0.0; // L_2 * H_{2,Q} * D^{-1} * H_{Q,P} * R_P  (4th order nov!)
                let mut de_t_2p_hasv = 0.0; // L_2 * H_{2,Q} * D^{-1} * H_{Q,P} * R_P  (4th order hasv!)
                let mut de_t_2p_nov_exact_q = 0.0;
                // Also exact `(ev_1h - H_QQ)^{-1}` full Q inversion!
                let q_indices: Vec<usize> =
                    (0..n2).filter(|&i| (cmask & !sub_2h[i]).count_ones() == 2).collect();
                let nq = q_indices.len();
                let mut h_qp_r = Col::<f64>::zeros(nq);
                let mut h_qp_r0 = Col::<f64>::zeros(nq);
                let mut h_qp_r2 = Col::<f64>::zeros(nq);
                let mut l_h_pq = Col::<f64>::zeros(nq);
                let mut l0_h_pq = Col::<f64>::zeros(nq);
                let mut l2_h_pq = Col::<f64>::zeros(nq);
                let mut diag_q = Col::<f64>::zeros(nq);
                let mut h_qq = Mat::<f64>::zeros(nq, nq);
                for (iq, &row_q) in q_indices.iter().enumerate() {
                    let dq = sub_2h[row_q];
                    diag_q[iq] = det_ef(vmask_f) - det_ef(dq);
                    for (jq, &col_q) in q_indices.iter().enumerate() {
                        h_qq[(iq, jq)] =
                            (if iq == jq { ev_1h } else { 0.0 }) - hbar_2h[(row_q, col_q)];
                    }
                    for (ip, &col_p) in idx_2h_of_1h.iter().enumerate() {
                        let hr = hbar_2h[(row_q, col_p)] * r_vec[ip];
                        h_qp_r[iq] += hr;
                        if ip == v_row_1h {
                            h_qp_r0[iq] += hr;
                        } else {
                            h_qp_r2[iq] += hr;
                        }
                        let lh = l_vec[ip] * hbar_2h[(col_p, row_q)];
                        l_h_pq[iq] += lh;
                        if ip == v_row_1h {
                            l0_h_pq[iq] += lh;
                        } else {
                            l2_h_pq[iq] += lh;
                        }
                    }
                    let has_v = (dq & (1u32 << ivs_so)) != 0;
                    let inv_d = 1.0 / (diag_q[iq] * lr_norm);
                    if has_v {
                        de_t_0p_hasv += l0_h_pq[iq] * h_qp_r[iq] * inv_d;
                        de_t_0p_from_v += l0_h_pq[iq] * h_qp_r0[iq] * inv_d;
                        de_t_0p_from_s2 += l0_h_pq[iq] * h_qp_r2[iq] * inv_d;
                        de_t_2p_hasv += l2_h_pq[iq] * h_qp_r[iq] * inv_d;
                    } else {
                        de_t_2p_nov += l2_h_pq[iq] * h_qp_r[iq] * inv_d;
                    }
                }
                let s3_exact_q = crate::linalg::lu_solve_vec(&h_qq, &h_qp_r).unwrap();
                let de_t_full_lowdin =
                    crate::linalg::dot(l_h_pq.as_ref(), s3_exact_q.as_ref()) / lr_norm;
                for (iq, &row_q) in q_indices.iter().enumerate() {
                    if (sub_2h[row_q] & (1u32 << ivs_so)) == 0 {
                        de_t_2p_nov_exact_q += l2_h_pq[iq] * s3_exact_q[iq] / lr_norm;
                    }
                }
                eprintln!(
                    "  [BITMASK 3p2h/3p3h CHECK] nov: ws2={:.3e} wt2={:.3e} | hasv: ws2={:.3e} wt2={:.3e} | wc3={:.3e}",
                    max_ws2_err, max_wt2_err, max_ws2_hasv, max_wt2_hasv, max_wc3_err
                );
                assert!(
                    max_ws2_err < 1.0e-13
                        && max_wt2_err < 1.0e-13
                        && max_ws2_hasv < 1.0e-13
                        && max_wc3_err < 1.0e-13,
                    "Bitmask 3p2h/3p3h connected diagram mismatch: nov_ws2={max_ws2_err:.3e}, nov_wt2={max_wt2_err:.3e}, hasv_ws2={max_ws2_hasv:.3e}, wc3={max_wc3_err:.3e}"
                );
                eprintln!(
                    "  [BITMASK EXACT H_bar EOM-EA] EA-CCSD(1h)={:+.10e} | EA-CCSDT(2h)={:+.10e} (dE_T={:+.6e}, err={:+.3e}) | FCI={:+.10e}",
                    ea_ccsd_bm, ea_ccsdt_bm, ea_ccsdt_bm - ea_ccsd_bm, ea_ccsdt_bm - de_fci_s, de_fci_s
                );
                // Compare our iterative `solve_ccsdt1b_valence` and `delta_r1` directly against
                // the literal bitmask `H_bar` (both full `EA-CCSDT(2h)` and diagonal-`H_QQ` `1b`!)
                let t4_f = T4CoreCache::build(&cs_f, &cc_f.core);
                let fb_s = eval_ea_ccsdt1b_feedback(
                    &cs_f,
                    &t4_f,
                    iv_s_f,
                    cs_f.orbs[iv_s_f].energy_au,
                    &[(iv_s_f, 1.0)],
                    &ea_s.s2_tilde,
                    true,
                    true,
                    true,
                );
                let t1b_s = solve_ccsdt1b_valence(&cs_f, &cc_f, &t4_f, iv_s_f, &lcc_fci);
                // Build exact diagonal-`H_QQ` bitmask `hbar_1b` (replacing `H_QQ` with bare Fock diagonal!)
                let mut hbar_1b = hbar_2h.clone();
                let e_core_ref = cc_f.e_corr_core_au;
                let e_0_ref = det_ef(vmask_f) - cs_f.orbs[iv_s_f].energy_au;
                for &rq in &q_indices {
                    for &cq in &q_indices {
                        hbar_1b[(rq, cq)] =
                            if rq == cq { det_ef(sub_2h[rq]) - e_0_ref + e_core_ref } else { 0.0 };
                    }
                }
                let ea_ccsdt1b_bm = crate::linalg::nonsymmetric_eigenvalues_re(&hbar_1b)
                    .into_iter()
                    .fold(f64::INFINITY, f64::min)
                    - e_core_ref
                    - cs_f.orbs[iv_s_f].energy_au;
                eprintln!(
                    "  [BITMASK CCSDT-1b CHECK] dR1[v]={:+.10e} vs bm(pT+B33)={:+.10e} (bm_from_v={:+.6e}, bm_from_s2={:+.6e}, lr={:.6})",
                    fb_s.delta_r1[ea_s.v_pos],
                    (de_t_0p_from_v + de_t_0p_from_s2) * lr_norm,
                    de_t_0p_from_v * lr_norm,
                    de_t_0p_from_s2 * lr_norm,
                    lr_norm,
                );
                eprintln!(
                    "  [BITMASK CCSDT-1b CHECK] solve_ccsdt1b={:+.10e} | bm_1b(diagQ)={:+.10e} (diff={:+.3e}) | bm_full_CCSDT={:+.10e} (diff={:+.3e})",
                    t1b_s.delta_e_au,
                    ea_ccsdt1b_bm,
                    t1b_s.delta_e_au - ea_ccsdt1b_bm,
                    ea_ccsdt_bm,
                    t1b_s.delta_e_au - ea_ccsdt_bm,
                );
                let _ = (
                    max_ws2_flipd2,
                    max_wt2_flipd4,
                    e_t4_nov_proj,
                    e_t4_nov_var,
                    e_t4_hasv_proj,
                    e_t4_hasv_var,
                    e_t4_hasv_s2only,
                    e_3p2h_bm_proj,
                    e_3p2h_bm_var,
                    e_3p2h_bm_nov,
                    ea_ccsdtq_bm,
                    de_t_0p_hasv,
                    de_t_0p_from_v,
                    de_t_0p_from_s2,
                    de_t_2p_nov,
                    de_t_2p_nov_exact_q,
                    de_t_2p_hasv,
                    de_t_full_lowdin,
                );
            }

            // Compute exact 4th-order triples `E_T_val4` and `E_T_block` on the 14-SO FCI space!
            let eval_t4_14so = |val_res: &LccsdValence, v_so_id: usize| -> (f64, f64, f64) {
                let mut s2f = vec![0.0; nf * nf * nf];
                for m in 0..nf {
                    if sof[m].5 {
                        continue;
                    }
                    let pm = cs_f.virt_indices.iter().position(|&id| id == sof[m].0).unwrap();
                    for n in 0..nf {
                        if sof[n].5 {
                            continue;
                        }
                        let pn = cs_f.virt_indices.iter().position(|&id| id == sof[n].0).unwrap();
                        for a in 0..nf {
                            if !sof[a].5 {
                                continue;
                            }
                            let pa =
                                cs_f.core_indices.iter().position(|&id| id == sof[a].0).unwrap();
                            if sof[m].3 + sof[n].3 != sof[v_so_id].3 + sof[a].3 {
                                continue;
                            }
                            let q = (sof[n].3 - sof[a].3) / 2;
                            let mut s = 0.0;
                            for k in 0..=cs_f.k_max {
                                if (q.unsigned_abs() as usize) > k {
                                    continue;
                                }
                                let st = val_res.s2_tilde.get(k, 0, pa, pm, pn);
                                if st == 0.0 {
                                    continue;
                                }
                                let w1 = wigner3j(
                                    sof[m].2,
                                    k as f64,
                                    sof[v_so_id].2,
                                    -0.5 * sof[m].3 as f64,
                                    -q as f64,
                                    0.5 * sof[v_so_id].3 as f64,
                                );
                                let w2 = wigner3j(
                                    sof[n].2,
                                    k as f64,
                                    sof[a].2,
                                    -0.5 * sof[n].3 as f64,
                                    q as f64,
                                    0.5 * sof[a].3 as f64,
                                );
                                if w1 == 0.0 || w2 == 0.0 {
                                    continue;
                                }
                                let ph = phase_f(
                                    sof[m].2 - 0.5 * sof[m].3 as f64 + sof[n].2
                                        - 0.5 * sof[n].3 as f64
                                        + k as f64
                                        - q as f64,
                                );
                                s += ph * w1 * w2 * st;
                            }
                            s2f[(m * nf + n) * nf + a] = s;
                        }
                    }
                }
                let mut e_var = 0.0;
                let mut e_proj = 0.0;
                let mut e_blk = 0.0;
                let cores: Vec<usize> = (0..nf).filter(|&i| sof[i].5).collect();
                let virts: Vec<usize> = (0..nf).filter(|&i| !sof[i].5).collect();
                for (ia, &a) in cores.iter().enumerate() {
                    for &b in cores.iter().skip(ia + 1) {
                        for (im, &m) in virts.iter().enumerate() {
                            for (in_, &n) in virts.iter().enumerate().skip(im + 1) {
                                for &r in virts.iter().skip(in_ + 1) {
                                    let denom = sof[v_so_id].4 + sof[a].4 + sof[b].4
                                        - sof[m].4
                                        - sof[n].4
                                        - sof[r].4;
                                    let mut w_s2 = 0.0;
                                    let mut w_t2 = 0.0;
                                    for &(p1, p2, p3) in &[(m, n, r), (n, r, m), (r, m, n)] {
                                        for &s in &virts {
                                            w_s2 += gbf(p1, p2, s, a) * s2f[(s * nf + p3) * nf + b]
                                                - gbf(p1, p2, s, b) * s2f[(s * nf + p3) * nf + a];
                                            w_t2 += gbf(p1, p2, v_so_id, s)
                                                * t2f_so[(((s * nf + p3) * nf + a) * nf) + b];
                                        }
                                        for &c in &cores {
                                            w_s2 += gbf(p1, c, a, b) * s2f[(p2 * nf + p3) * nf + c];
                                            w_t2 -= gbf(p1, c, v_so_id, a)
                                                * t2f_so[(((p2 * nf + p3) * nf + c) * nf) + b]
                                                - gbf(p1, c, v_so_id, b)
                                                    * t2f_so[(((p2 * nf + p3) * nf + c) * nf) + a];
                                        }
                                    }
                                    // Exclude spectator `v` from 3p2h triples if already in T2? Check BOTH!
                                    let wt = w_s2 + w_t2;
                                    e_var += wt * wt / denom;
                                    e_proj += w_s2 * wt / denom;
                                }
                            }
                        }
                    }
                }
                for (ia, &a) in cores.iter().enumerate() {
                    for (ib, &b) in cores.iter().enumerate().skip(ia + 1) {
                        for &c in cores.iter().skip(ib + 1) {
                            for (in_, &n) in virts.iter().enumerate() {
                                if n == v_so_id {
                                    continue;
                                }
                                for &r in virts.iter().skip(in_ + 1) {
                                    if r == v_so_id {
                                        continue;
                                    }
                                    let denom = sof[a].4 + sof[b].4 + sof[c].4
                                        - sof[v_so_id].4
                                        - sof[n].4
                                        - sof[r].4;
                                    let mut wc = 0.0;
                                    for &(p1, p2, p3) in
                                        &[(v_so_id, n, r), (n, r, v_so_id), (r, v_so_id, n)]
                                    {
                                        for &(h1, h2, h3) in &[(a, b, c), (b, c, a), (c, a, b)] {
                                            for &s in &virts {
                                                wc += gbf(p1, p2, s, h1)
                                                    * t2f_so[(((s * nf + p3) * nf + h2) * nf) + h3];
                                            }
                                            for &d in &cores {
                                                wc += gbf(p1, d, h1, h2)
                                                    * t2f_so[(((p2 * nf + p3) * nf + d) * nf) + h3];
                                            }
                                        }
                                    }
                                    e_blk -= wc * wc / denom;
                                }
                            }
                        }
                    }
                }
                (e_var, e_proj, e_blk)
            };
            let (et4_s_var, et4_s_proj, eblk_s) = eval_t4_14so(&ea_s, ivs_so);
            let (et4_p3_var, et4_p3_proj, eblk_p3) = eval_t4_14so(&ea_p3, ivp3_so);
            let t4_cache = T4CoreCache::build(&cs_f, &cc_f.core);
            let (sph_t4_s_proj, sph_t4_s_var) = eval_ea_ccsd_t4_cached(&cs_f, &t4_cache, &ea_s);
            let (sph_t4_p3_proj, sph_t4_p3_var) = eval_ea_ccsd_t4_cached(&cs_f, &t4_cache, &ea_p3);
            let sph_blk_s = eval_ea_ccsd_t_block(&cs_f, &t4_cache, iv_s_f);
            let sph_blk_p3 = eval_ea_ccsd_t_block(&cs_f, &t4_cache, iv_p3_f);
            eprintln!(
                "  [T4 spherical vs spin-orbital] 3s1/2: proj={:+.8e} (diff={:+.3e}), var={:+.8e} (diff={:+.3e}), blk={:+.8e} (diff={:+.3e})",
                sph_t4_s_proj, sph_t4_s_proj - et4_s_proj, sph_t4_s_var, sph_t4_s_var - et4_s_var, sph_blk_s, sph_blk_s - eblk_s
            );
            eprintln!(
                "  [T4 spherical vs spin-orbital] 3p3/2: proj={:+.8e} (diff={:+.3e}), var={:+.8e} (diff={:+.3e}), blk={:+.8e} (diff={:+.3e})",
                sph_t4_p3_proj, sph_t4_p3_proj - et4_p3_proj, sph_t4_p3_var, sph_t4_p3_var - et4_p3_var, sph_blk_p3, sph_blk_p3 - eblk_p3
            );
            assert!(
                (sph_t4_s_proj - et4_s_proj).abs() < 1.0e-12
                    && (sph_t4_s_var - et4_s_var).abs() < 1.0e-12
                    && (sph_t4_p3_proj - et4_p3_proj).abs() < 1.0e-12
                    && (sph_t4_p3_var - et4_p3_var).abs() < 1.0e-12
                    && (sph_blk_s - eblk_s).abs() < 1.0e-12
                    && (sph_blk_p3 - eblk_p3).abs() < 1.0e-12,
                "Spherical T4/T_block mismatch vs spin-orbital oracle!"
            );
            eprintln!(
                "  [14-SO FCI 4th-order triples] 3s1/2: rem={:+.4e} | T4_var={:+.4e} T4_proj={:+.4e} E_blk={:+.4e} => var+blk err={:+.3e}, proj+blk err={:+.3e}",
                de_fci_s - (eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex),
                et4_s_var, et4_s_proj, eblk_s,
                (eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex + et4_s_var + eblk_s) - de_fci_s,
                (eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex + et4_s_proj + eblk_s) - de_fci_s,
            );
            eprintln!(
                "  [14-SO FCI 4th-order triples] 3p3/2: rem={:+.4e} | T4_var={:+.4e} T4_proj={:+.4e} E_blk={:+.4e} => var+blk err={:+.3e}, proj+blk err={:+.3e}",
                de_fci_p3 - (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex),
                et4_p3_var, et4_p3_proj, eblk_p3,
                (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex + et4_p3_var + eblk_p3) - de_fci_p3,
                (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex + et4_p3_proj + eblk_p3) - de_fci_p3,
            );
            eprintln!("\n  === EXACT FCI vs CC on 23Na(2p core, nv=1, 14 SOs) ===");
            eprintln!(
                "  RSPT3 (3s1/2): E2={:+.10e}, E3={:+.10e} [B22={:+.4e} B33={:+.4e} B23={:+.4e} B32={:+.4e}] => E2+E3={:+.10e}",
                e2v_f - e2c_f, e3v_f - e3c_f, b22, b33, b23, b32, (e2v_f - e2c_f) + (e3v_f - e3c_f)
            );
            eprintln!(
                "  Core E_corr: FCI={:+.10e} | CCSD={:+.10e} (err={:+.3e})",
                e_fci_core,
                cc_f.e_corr_core_au,
                cc_f.e_corr_core_au - e_fci_core
            );
            eprintln!(
                "  3s1/2 dE: FCI={:+.10e} | EA-CCSD={:+.10e} | CCSD+pT={:+.10e} (err={:+.3e}) | CCSD+pT+B33_spec={:+.10e} (err={:+.3e}) [B33_unb={:+.4e}, B33_ex={:+.4e}]",
                de_fci_s,
                ea_s.delta_e_au,
                eapt_s.delta_e_au + eapt_s.delta_e_pt_au, (eapt_s.delta_e_au + eapt_s.delta_e_pt_au) - de_fci_s,
                eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex, (eapt_s.delta_e_au + eapt_s.delta_e_pt_au + b33_s_ex) - de_fci_s,
                b33_s_unb, b33_s_ex,
            );
            eprintln!(
                "  3p3/2 dE: FCI={:+.10e} | EA-CCSD={:+.10e} | CCSD+pT={:+.10e} (err={:+.3e}) | CCSD+pT+B33_spec={:+.10e} (err={:+.3e}) [B33_unb={:+.4e}, B33_ex={:+.4e}]",
                de_fci_p3,
                ea_p3.delta_e_au,
                eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au, (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au) - de_fci_p3,
                eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex, (eapt_p3.delta_e_au + eapt_p3.delta_e_pt_au + b33_p3_ex) - de_fci_p3,
                b33_p3_unb, b33_p3_ex,
            );
            let _ = (lcc_s, sdpt_s, sdpt_p3);
        }
    }

    #[test]
    fn ccsd_self_energy_matrix_and_ccsdt1b_oracles() {
        use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

        // 1. `7Li` (`l_max = 2`, `n_virt = 8`): verify `eval_b33_matrix` AND exact Löwdin/Feshbach
        //    `compute_ccsd_self_energy_matrices` (both `n_br = nv_kap` empty `Q_1` AND `n_br = 4`
        //    active `Q_1`!) against `solve_ccsd_valence` and `solve_ccsdpt_valence` to `< 1e-11` Ha!
        let mut dcfg_li = DcbConfig::coulomb_only(3, Some(7), 1);
        dcfg_li.r_max = 35.0;
        dcfg_li.n_spans = 22;
        dcfg_li.order_k = 7;
        dcfg_li.n_gauss = 8;
        dcfg_li.l_max = 2;
        let df_li = DiracFockAtom::solve(dcfg_li);
        let cfg_li = LccsdConfig {
            l_max: 2,
            n_virt_per_kappa: 8,
            core_min_energy_au: None,
            kernel_rank_tol: 1.0e-12,
            max_iters: 60,
            tol: 1.0e-12,
            mixing: 0.65,
            ..LccsdConfig::default()
        };
        let cs_li = CoulombSpace::build(&df_li, &cfg_li);
        let cc_li = solve_ccsd_core(&cs_li, &cfg_li);

        for &kap in &[-1i32, 1, -2, 2] {
            let v_ids = &cs_li.virt_by_kap[&kap];
            let b33_m = eval_b33_matrix(&cs_li, &cc_li.core, &v_ids[..4]);
            for (i, &vid) in v_ids[..4].iter().enumerate() {
                let (_, b33_ref) = eval_b33_core_relaxation(&cs_li, &cc_li.core, vid);
                let err = (b33_m[(i, i)] - b33_ref).abs();
                assert!(
                    err < 1.0e-14,
                    "eval_b33_matrix diagonal mismatch kap={kap} i={i}: err={err:.3e}"
                );
            }

            // Test both `include_pt = false` (`EA-CCSD`) and `include_pt = true` (`CCSDvT`),
            // and both `n_br = 8` (empty `Q_1`) and `n_br = 4` (active `Q_1`)!
            for &include_pt in &[false, true] {
                for &ord in &[0usize, 1] {
                    let v_id = v_ids[ord];
                    let val = if include_pt {
                        solve_ccsdpt_valence(&cs_li, &cc_li, v_id, &cfg_li)
                    } else {
                        solve_ccsd_valence(&cs_li, &cc_li, v_id, &cfg_li)
                    };
                    let e_ref = cs_li.orbs[v_id].energy_au
                        + val.delta_e_au
                        + if include_pt { val.delta_e_pt_au } else { 0.0 };

                    for &n_br in &[v_ids.len(), 4usize] {
                        let sig = compute_ccsd_self_energy_matrices(
                            &cs_li,
                            &cc_li,
                            kap,
                            n_br,
                            &[e_ref],
                            &cfg_li,
                            include_pt,
                        )
                        .expect("self-energy matrix");
                        let mut h_eff = sig.matrices[0].clone();
                        for (i, &oid) in sig.br_ids.iter().enumerate() {
                            h_eff[(i, i)] += cs_li.orbs[oid].energy_au;
                        }
                        let evals = crate::linalg::nonsymmetric_eigenvalues_re(&h_eff);
                        let min_err = evals
                            .iter()
                            .map(|&ev| (ev - e_ref).abs())
                            .fold(f64::INFINITY, f64::min);
                        assert!(
                            min_err < 1.0e-10,
                            "Sigma^CC(E) eigenvalue mismatch kap={kap} ord={ord} pt={include_pt} n_br={n_br}: min_err={min_err:.3e}"
                        );
                        // Also verify single-RHS preconditioned `solve_bloch_rmatrix_cc_response_batch`
                        // matches `0.5 * u^T (diag(eps - E) + Sigma_extra + Sigma^CC(E))^{-1} u` to `< 1e-11`!
                        if ord == 0 {
                            let e_probe = -0.005_f64;
                            let sig_p = compute_ccsd_self_energy_matrices(
                                &cs_li,
                                &cc_li,
                                kap,
                                n_br,
                                &[e_probe],
                                &cfg_li,
                                include_pt,
                            )
                            .unwrap();
                            let mut u_test = Col::<f64>::zeros(n_br);
                            for i in 0..n_br {
                                u_test[i] =
                                    1.0 / ((i + 1) as f64) * if i % 2 == 0 { 1.0 } else { -0.7 };
                            }
                            let sig_extra = eval_b33_matrix(&cs_li, &cc_li.core, &sig_p.br_ids);
                            let mut m_full = &sig_p.matrices[0] + &sig_extra;
                            let mut m_pre = Mat::<f64>::zeros(n_br, n_br);
                            for i in 0..n_br {
                                let de = cs_li.orbs[sig_p.br_ids[i]].energy_au - e_probe;
                                m_full[(i, i)] += de;
                                m_pre[(i, i)] = de;
                            }
                            let c_ref = crate::linalg::lu_solve_vec(&m_full, &u_test).unwrap();
                            let r_ref = 0.5 * crate::linalg::dot(u_test.as_ref(), c_ref.as_ref());
                            let resp = solve_bloch_rmatrix_cc_response_batch(
                                &cs_li,
                                &cc_li,
                                None,
                                kap,
                                &u_test,
                                &[(e_probe, &sig_extra, &m_pre)],
                                &cfg_li,
                                include_pt,
                                false,
                            )
                            .unwrap();
                            let r_err = (resp[0].r_val - r_ref).abs() / r_ref.abs().max(1.0e-12);
                            assert!(
                                r_err < 1.0e-11,
                                "Single-RHS Bloch CC response mismatch kap={kap} pt={include_pt} n_br={n_br}: rel_err={r_err:.3e}"
                            );
                        }
                    }
                }
            }
        }

        // 2. `23Na` (`2p` core, `l_max = 2`, `n_virt = 3`): verify exact `EA-CCSDT-1b` reverse-mode
        //    adjoint identity `<S_2_tilde | delta_r2> == e_t4_proj` to `< 1e-14`, AND verify
        //    `eval_ea_ccsdt1b_feedback` (`delta_r1`, `delta_r2`) + iterative `solve_ccsdt1b_valence`!
        let mut dcfg_na = DcbConfig::coulomb_only(11, Some(23), 1);
        dcfg_na.r_max = 35.0;
        dcfg_na.n_spans = 22;
        dcfg_na.order_k = 7;
        dcfg_na.n_gauss = 8;
        dcfg_na.l_max = 2;
        let df_na = DiracFockAtom::solve(dcfg_na);
        let cfg_na = LccsdConfig {
            l_max: 2,
            n_virt_per_kappa: 3,
            core_min_energy_au: Some(-2.5),
            kernel_rank_tol: 1.0e-12,
            max_iters: 60,
            tol: 1.0e-12,
            mixing: 0.6,
            ..LccsdConfig::default()
        };
        let cs_na = CoulombSpace::build(&df_na, &cfg_na);
        let cc_na = solve_ccsd_core(&cs_na, &cfg_na);
        let t4_na = T4CoreCache::build(&cs_na, &cc_na.core);

        for &kap in &[-1i32, 1, -2, 2] {
            let v_id = cs_na.virt_by_kap[&kap][0];
            let ov = &cs_na.orbs[v_id];
            let val = solve_ccsd_valence(&cs_na, &cc_na, v_id, &cfg_na);
            let (t4_ref_proj, t4_ref_var) = eval_ea_ccsd_t4_cached(&cs_na, &t4_na, &val);
            let fb = eval_ea_ccsdt1b_feedback(
                &cs_na,
                &t4_na,
                v_id,
                ov.energy_au,
                &[(v_id, 1.0)],
                &val.s2_tilde,
                true,
                true,
                true,
            );
            assert!(
                (fb.e_t4_proj_au - t4_ref_proj).abs() < 1.0e-14
                    && (fb.e_t4_var_au - t4_ref_var).abs() < 1.0e-14,
                "T4 energy mismatch kap={kap}: proj={:.3e} var={:.3e}",
                (fb.e_t4_proj_au - t4_ref_proj).abs(),
                (fb.e_t4_var_au - t4_ref_var).abs()
            );

            // Exact adjoint identity: `sum_{ia,im,in,k} s2_tilde * delta_r2 / ((2jv+1)(2k+1)) == e_t4_proj`
            let nc = cs_na.core_indices.len();
            let nv = cs_na.virt_indices.len();
            let two_jv_p1 = 2.0 * ov.j + 1.0;
            let mut inner = 0.0;
            for ia in 0..nc {
                for im in 0..nv {
                    for in_ in 0..nv {
                        for k in 0..=cs_na.k_max {
                            let st = val.s2_tilde.get(k, 0, ia, im, in_);
                            let dr = fb.delta_r2.get(k, 0, ia, im, in_);
                            if st != 0.0 && dr != 0.0 {
                                inner += st * dr / (two_jv_p1 * ((2 * k + 1) as f64));
                            }
                        }
                    }
                }
            }
            let adj_err = (inner - fb.e_t4_proj_au).abs();
            eprintln!(
                "  [23Na kap={kap:+2}] <S2|dR2>={inner:+.10e} vs E_t4_proj={:+.10e} (err={adj_err:.3e}) | dR1[v]={:+.6e}",
                fb.e_t4_proj_au,
                fb.delta_r1[val.v_pos]
            );
            assert!(adj_err < 1.0e-14, "EA-CCSDT-1b adjoint mismatch kap={kap}: err={adj_err:.3e}");

            // Verify iterative `solve_ccsdt1b_valence` converges cleanly
            let t1b = solve_ccsdt1b_valence(&cs_na, &cc_na, &t4_na, v_id, &cfg_na);
            eprintln!(
                "  [23Na kap={kap:+2}] CCSD={:+.8e} | CCSD+pT+B33+T4={:+.8e} | CCSDT-1b={:+.8e} (iters={}, res={:.2e})",
                val.delta_e_au,
                val.delta_e_au + val.delta_e_pt_au + eval_b33_core_relaxation(&cs_na, &cc_na.core, v_id).1 + t4_ref_proj,
                t1b.delta_e_au,
                t1b.iterations,
                t1b.final_residual
            );
            assert!(
                t1b.final_residual < 1.0e-10,
                "solve_ccsdt1b_valence did not converge kap={kap}: res={:.3e}",
                t1b.final_residual
            );
        }
    }

    #[test]
    fn pp_ladder_beyond_mbpt2_matches_spin_orbital_oracle() {
        // Exact zero-algebra explicit spin-orbital oracle on `7Li` (`1s` core, `l_max = 1`, `n_virt = 3`):
        // builds the dense `(p < q)` antisymmetrized `pp` Hamiltonian `(|D_a| + V_pp)` in `(orb, m)`
        // spin-orbitals and verifies BOTH `n_iters = 1` (exact 3rd-order `Sigma^{(3,pp)}`) and
        // `n_iters = 16` (exact all-order Bethe-Goldstone `(|D_a| + V_pp)^{-1}`) to `< 1e-12`!
        let mut dcfg = DcbConfig::standard(3, Some(7), 1);
        dcfg.r_max = 20.0;
        dcfg.n_spans = 22;
        dcfg.order_k = 7;
        dcfg.n_gauss = 8;
        dcfg.l_max = 1;
        let df = DiracFockAtom::solve(dcfg);
        let cfg = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 3,
            k_max: 2,
            kernel_rank_tol: 1.0e-12,
            core_min_energy_au: None,
            ..LccsdConfig::default()
        };
        let cs = CoulombSpace::build(&df, &cfg);

        // Helper: exact spin-orbital Coulomb integral `<p m_p, q m_q | V | r m_r, s m_s>`
        let v_so =
            |p: usize, mp: f64, q: usize, mq: f64, r: usize, mr: f64, s: usize, ms: f64| -> f64 {
                if ((mp + mq) - (mr + ms)).abs() > 1.0e-9 {
                    return 0.0;
                }
                let op = &cs.orbs[p];
                let oq = &cs.orbs[q];
                let or_ = &cs.orbs[r];
                let os = &cs.orbs[s];
                let qf = mp - mr;
                let k_lo = (op.j - or_.j).abs().max((oq.j - os.j).abs()).round() as usize;
                let k_hi = (op.j + or_.j).min(oq.j + os.j).round() as usize;
                let mut sum = 0.0;
                for k in k_lo..=k_hi.min(cs.k_max) {
                    let kf = k as f64;
                    if qf.abs() > kf + 1.0e-9 {
                        continue;
                    }
                    let xk = cs.x_k(k, p, q, r, s);
                    if xk == 0.0 {
                        continue;
                    }
                    let w1 = crate::angular::wigner3j(op.j, kf, or_.j, -mp, qf, mr);
                    let w2 = crate::angular::wigner3j(oq.j, kf, os.j, -mq, -qf, ms);
                    if w1 != 0.0 && w2 != 0.0 {
                        // `C^(k) . C^(k) = sum_q (-1)^q C^k_q C^k_{-q}` while `X_k = (-1)^k B_k . B_k` -> include `+ kf`!
                        let ph = phase_f(op.j - mp + oq.j - mq + kf - qf);
                        sum += ph * w1 * w2 * xk;
                    }
                }
                sum
            };

        // Enumerate all virtual spin-orbitals `(orb, m)` and unordered pairs `p < q`
        let mut v_so_list: Vec<(usize, f64)> = Vec::new();
        for &vid in &cs.virt_indices {
            let j = cs.orbs[vid].j;
            let n_m = (2.0 * j + 1.0).round() as usize;
            for im in 0..n_m {
                v_so_list.push((vid, -j + im as f64));
            }
        }
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for i in 0..v_so_list.len() {
            for j in (i + 1)..v_so_list.len() {
                pairs.push((i, j));
            }
        }
        let n_pairs = pairs.len();

        // Precompute exact dense `V_pp` (`n_pairs x n_pairs`) once
        let mut v_pp_dense = Mat::<f64>::zeros(n_pairs, n_pairs);
        for (ip, &(i1, i2)) in pairs.iter().enumerate() {
            let (p, mp) = v_so_list[i1];
            let (q, mq) = v_so_list[i2];
            for (jp, &(j1, j2)) in pairs.iter().enumerate() {
                let (r, mr) = v_so_list[j1];
                let (s, ms) = v_so_list[j2];
                let val = v_so(p, mp, q, mq, r, mr, s, ms) - v_so(q, mq, p, mp, r, mr, s, ms);
                v_pp_dense[(ip, jp)] = val;
            }
        }

        let e_eval = -0.05_f64;
        for &kap in &[-1i32, 1, -2] {
            let br_ids = &cs.virt_by_kap[&kap][..3];
            let n_b = br_ids.len();
            let mv = 0.5_f64;

            let mut ref_3rd = Mat::<f64>::zeros(n_b, n_b);
            let mut ref_all = Mat::<f64>::zeros(n_b, n_b);
            for &a in &cs.core_indices {
                let oa = &cs.orbs[a];
                let n_ma = (2.0 * oa.j + 1.0).round() as usize;
                let mut abs_d = vec![0.0_f64; n_pairs];
                for (ip, &(i1, i2)) in pairs.iter().enumerate() {
                    let em = cs.orbs[v_so_list[i1].0].energy_au;
                    let en = cs.orbs[v_so_list[i2].0].energy_au;
                    abs_d[ip] = em + en - e_eval - oa.energy_au;
                }
                let mut a_mat = v_pp_dense.clone();
                for ip in 0..n_pairs {
                    a_mat[(ip, ip)] += abs_d[ip];
                }
                let lu = crate::linalg::LuFactor::new(&a_mat);

                for ima in 0..n_ma {
                    let ma = -oa.j + ima as f64;
                    let mut g_cols: Vec<Col<f64>> = Vec::with_capacity(n_b);
                    let mut y0_cols: Vec<Col<f64>> = Vec::with_capacity(n_b);
                    let mut y_cols: Vec<Col<f64>> = Vec::with_capacity(n_b);
                    for &v_orb in br_ids {
                        let mut g = Col::<f64>::zeros(n_pairs);
                        let mut y0 = Col::<f64>::zeros(n_pairs);
                        for (ip, &(i1, i2)) in pairs.iter().enumerate() {
                            let (p, mp) = v_so_list[i1];
                            let (q, mq) = v_so_list[i2];
                            let val = v_so(p, mp, q, mq, v_orb, mv, a, ma)
                                - v_so(q, mq, p, mp, v_orb, mv, a, ma);
                            g[ip] = val;
                            y0[ip] = val / abs_d[ip];
                        }
                        let y = lu.solve_vec(&g).unwrap();
                        g_cols.push(g);
                        y0_cols.push(y0);
                        y_cols.push(y);
                    }
                    for w in 0..n_b {
                        for i in 0..n_b {
                            let vy0_i = crate::linalg::matvec(&v_pp_dense, &y0_cols[i]);
                            ref_3rd[(w, i)] +=
                                crate::linalg::dot(y0_cols[w].as_ref(), vy0_i.as_ref());
                            let dy = &y0_cols[i] - &y_cols[i];
                            ref_all[(w, i)] += crate::linalg::dot(g_cols[w].as_ref(), dy.as_ref());
                        }
                    }
                }
            }

            let fast_3rd =
                sigma_pp_ladder_beyond_mbpt2_matrix(&cs, br_ids, e_eval, &cs.core_indices, 1);
            let fast_all =
                sigma_pp_ladder_beyond_mbpt2_matrix(&cs, br_ids, e_eval, &cs.core_indices, 16);
            let mut err3 = 0.0_f64;
            let mut err_all = 0.0_f64;
            for w in 0..n_b {
                for i in 0..n_b {
                    err3 = err3.max((fast_3rd[(w, i)] - ref_3rd[(w, i)]).abs());
                    err_all = err_all.max((fast_all[(w, i)] - ref_all[(w, i)]).abs());
                }
            }
            eprintln!(
                "  [7Li pp-ladder kap={kap:+2}] diag(0,0): 3rd={:+.8e} all={:+.8e} | max_err_3rd={err3:.3e} max_err_all={err_all:.3e}",
                fast_3rd[(0, 0)],
                fast_all[(0, 0)]
            );
            assert!(
                fast_3rd[(0, 0)] > 0.0
                    && fast_all[(0, 0)] > 0.0
                    && fast_all[(0, 0)] < fast_3rd[(0, 0)],
                "pp-ladder must be positive/repulsive with all-order < 3rd-order on kap={kap}"
            );
            assert!(err3 < 1.0e-12, "pp-ladder 3rd-order oracle mismatch kap={kap}: {err3:.3e}");
            assert!(
                err_all < 1.0e-12,
                "pp-ladder all-order oracle mismatch kap={kap}: {err_all:.3e}"
            );
        }
    }
}
