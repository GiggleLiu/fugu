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

use nalgebra::{DMatrix, DMatrixView, DVector};
use rayon::prelude::*;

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
    /// Flattened `(n_orb * n_orb)` -> `Option<Vec<f64>>` of length `rank_k` storing
    /// `ck_j(p, q, k) * sum_iq (P_p P_q + Q_p Q_q)[iq] * L_k[iq, alpha]`.
    /// Only allocated for parity/triangle-allowed `(p, q, k)` pairs!
    b_tensors: Vec<Vec<Option<Vec<f64>>>>,
    /// Pre-packed virtual-virtual Coulomb factor matrices for zero-copy PP-ladder GEMMs:
    /// `b_vv_col[k][(km, kr)]` has shape `nr x (rk * nm)` with `(ir, im * rk + alpha) = B^(k)_{m, r, alpha}`.
    b_vv_col: Vec<BTreeMap<(i32, i32), DMatrix<f64>>>,
    /// `b_vv_row[k][(kn, ks)]` has shape `nn x (ns * rk)` with `(in_, is_ + ns * alpha) = B^(k)_{n, s, alpha}`.
    b_vv_row: Vec<BTreeMap<(i32, i32), DMatrix<f64>>>,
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
        let l_factors: Vec<DMatrix<f64>> = (0..=k_max_coul)
            .into_par_iter()
            .map(|k| {
                let gk = if k < df.g_w.len() {
                    df.g_w[k].clone()
                } else {
                    df.grid.weighted_coulomb_kernel(k)
                };
                let g_sym = 0.5 * (&gk + gk.transpose());
                let eig = g_sym.symmetric_eigen();
                let lam_max = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
                let cut = lam_max * cfg.kernel_rank_tol;
                let mut kept: Vec<(f64, usize)> = eig
                    .eigenvalues
                    .iter()
                    .enumerate()
                    .filter(|(_, &lam)| lam > cut)
                    .map(|(i, &lam)| (lam, i))
                    .collect();
                kept.sort_by(|a, b| b.0.total_cmp(&a.0));
                let rank = kept.len();
                let mut l_mat = DMatrix::<f64>::zeros(nq, rank);
                for (col, &(lam, ev_idx)) in kept.iter().enumerate() {
                    let s = lam.sqrt();
                    for row in 0..nq {
                        l_mat[(row, col)] = s * eig.eigenvectors[(row, ev_idx)];
                    }
                }
                l_mat
            })
            .collect();

        // Precompute B^{(k)}_{p q, alpha} = ck_j(p, q, k) * (rho_{p q}^T * L_k)[alpha]
        // and apply exact orbital-pair Gram SVD compression (`G = V V^T`), collapsing raw
        // quadrature rank (`~360`) down to the smooth pair-density rank (`~40..80`) with
        // guaranteed `< kernel_rank_tol` accuracy on EVERY Coulomb integral R^k(ab; cd)!
        type BFactorTable = Vec<Option<Vec<f64>>>;
        let (b_tensors, ranks): (Vec<BFactorTable>, Vec<usize>) = (0..=k_max_coul)
            .into_par_iter()
            .map(|k| {
                let l_mat = &l_factors[k];
                let rk_raw = l_mat.ncols();
                let mut pairs: Vec<(usize, usize, f64)> = Vec::new();
                for (p, op) in orbs.iter().enumerate() {
                    for (q, oq) in orbs.iter().enumerate().skip(p) {
                        let ck = ck_j(op.l, op.j, oq.l, oq.j, k);
                        if ck.abs() >= 1.0e-15 {
                            pairs.push((p, q, ck));
                        }
                    }
                }
                let np = pairs.len();
                let mut table: Vec<Option<Vec<f64>>> = vec![None; n_orb * n_orb];
                if np == 0 || rk_raw == 0 {
                    return (table, 0usize);
                }
                // Assemble pair-density matrix R (nq x np) and project V = L_k^T * R (rk_raw x np)
                let mut r_mat = DMatrix::<f64>::zeros(nq, np);
                for (col, &(p, q, ck)) in pairs.iter().enumerate() {
                    let op = &orbs[p];
                    let oq = &orbs[q];
                    for iq in 0..nq {
                        r_mat[(iq, col)] = ck * (op.p[iq] * oq.p[iq] + op.q[iq] * oq.q[iq]);
                    }
                }
                let v_raw = l_mat.transpose() * r_mat; // rk_raw x np
                                                       // Exact Gram matrix G = V V^T (rk_raw x rk_raw) -> optimal pair-density subspace
                let g_raw = &v_raw * v_raw.transpose();
                let g_sym = 0.5 * (&g_raw + g_raw.transpose());
                let eig = g_sym.symmetric_eigen();
                let lam_max = eig.eigenvalues.iter().copied().fold(0.0_f64, f64::max);
                // Keep all eigenvalues > lam_max * kernel_rank_tol * 1e-2 (strictly preserving
                // individual R^k(ab; cd) integrals to < kernel_rank_tol!)
                let cut = lam_max * (cfg.kernel_rank_tol * 1.0e-2);
                let mut kept: Vec<(f64, usize)> = eig
                    .eigenvalues
                    .iter()
                    .enumerate()
                    .filter(|(_, &lam)| lam > cut)
                    .map(|(i, &lam)| (lam, i))
                    .collect();
                kept.sort_by(|a, b| b.0.total_cmp(&a.0));
                let r_eff = kept.len();
                let mut q_kept = DMatrix::<f64>::zeros(rk_raw, r_eff);
                for (col, &(_, ev_idx)) in kept.iter().enumerate() {
                    for row in 0..rk_raw {
                        q_kept[(row, col)] = eig.eigenvectors[(row, ev_idx)];
                    }
                }
                let v_comp = q_kept.transpose() * v_raw; // r_eff x np

                for (col, &(p, q, _)) in pairs.iter().enumerate() {
                    let mut v = vec![0.0; r_eff];
                    for a in 0..r_eff {
                        v[a] = v_comp[(a, col)];
                    }
                    if p != q {
                        let ph = phase_f(orbs[p].j - orbs[q].j);
                        let v_qp: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                        table[q * n_orb + p] = Some(v_qp);
                    }
                    table[p * n_orb + q] = Some(v);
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

        // Pre-pack virtual-virtual B matrices for zero-copy PP-ladder GEMMs
        type KappaBlockMap = BTreeMap<(i32, i32), DMatrix<f64>>;
        let kappas: Vec<i32> = virt_pos_by_kap.keys().copied().collect();
        let (b_vv_col, b_vv_row): (Vec<KappaBlockMap>, Vec<KappaBlockMap>) = (0..=k_max_coul)
            .into_par_iter()
            .map(|k| {
                let rk = ranks[k];
                let mut col_map = BTreeMap::new();
                let mut row_map = BTreeMap::new();
                for &km in &kappas {
                    let vm = &virt_pos_by_kap[&km];
                    let lm = l_from_kappa(km);
                    let jm = j_from_kappa(km);
                    let nm = vm.len();
                    for &kr in &kappas {
                        let lr = l_from_kappa(kr);
                        let jr = j_from_kappa(kr);
                        if ck_j(lm, jm, lr, jr, k).abs() < 1.0e-15 {
                            continue;
                        }
                        let vr = &virt_pos_by_kap[&kr];
                        let nr = vr.len();
                        let mut mc = DMatrix::<f64>::zeros(nr, rk * nm);
                        let mut mr = DMatrix::<f64>::zeros(nm, nr * rk);
                        for (im, &(_, om)) in vm.iter().enumerate() {
                            for (ir, &(_, or_)) in vr.iter().enumerate() {
                                let bf = b_tensors[k][om * n_orb + or_].as_ref().unwrap();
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

        Self {
            orbs,
            core_indices,
            virt_indices,
            k_max,
            virt_by_kap,
            virt_pos_by_kap,
            core_by_kap,
            ranks,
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
    mat: DMatrix<f64>,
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

/// Converged valence LCCSD amplitudes `S_v = S_{1v} + S_{2v}` and correlation energy `delta_e_v`.
#[derive(Debug, Clone)]
pub struct LccsdValence {
    /// Active orbital index of valence state `v` inside `CoulombSpace::orbs`.
    pub v_idx: usize,
    /// Position of `v` inside `CoulombSpace::virt_indices`.
    pub v_pos: usize,
    /// Converged valence correlation energy `delta E_v` in Hartrees (`E_tot = eps_v + delta E_v`).
    pub delta_e_au: f64,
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

/// Fast particle-particle ladder `PP_k(m, n; h1, h2)` using exact `J`-scheme + zero-copy
/// low-rank two-GEMM contraction (`T = rho_J^T * B_col`, `PP_J += (B_row * view(T))^T`)
/// with `T` reused across all output `kn` channels.
fn compute_pp_ladder_for_hole_pair(
    cs: &CoulombSpace,
    h1_orb: usize,
    h2_orb: usize,
    rho_slice: impl Fn(usize, usize, usize) -> f64,
) -> Vec<f64> {
    let nv = cs.virt_indices.len();
    let j1 = cs.orbs[h1_orb].j;
    let j2 = cs.orbs[h2_orb].j;
    let par_h = (cs.orbs[h1_orb].l + cs.orbs[h2_orb].l) % 2;

    let j_lo = (j1 - j2).abs().round() as usize;
    let j_hi = (j1 + j2).round() as usize;
    let k_coul_max = cs.b_tensors.len().saturating_sub(1);
    let kappas: Vec<i32> = cs.virt_pos_by_kap.keys().copied().collect();

    let mut pp_k = vec![0.0; (cs.k_max + 1) * nv * nv];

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

        // Index output pairs by km so we reuse T(km, kr, ks, k1) across all kn!
        let mut by_km: BTreeMap<i32, Vec<(usize, i32)>> = BTreeMap::new();
        for (im_pair, &(km, kn)) in ch_pairs.iter().enumerate() {
            by_km.entry(km).or_default().push((im_pair, kn));
        }

        // Step 1: transform rho_k(r, s) -> rho_J^T(s, r) for every valid (kr, ks)
        let mut rho_jt_blocks: Vec<Option<DMatrix<f64>>> = Vec::with_capacity(ch_pairs.len());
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
            let mut mat_t = DMatrix::<f64>::zeros(vs.len(), vr.len());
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

        // Step 2: contract PP_J(m, n) = sum_{r, s} V_J(mn; rs) rho_J(r, s)
        // Reusing tmp = rho_J^T * b_col[k1][(km, kr)] across all kn!
        let mut pp_j_blocks: Vec<DMatrix<f64>> = ch_pairs
            .iter()
            .map(|&(km, kn)| {
                DMatrix::<f64>::zeros(cs.virt_pos_by_kap[&km].len(), cs.virt_pos_by_kap[&kn].len())
            })
            .collect();

        for (ir_pair, &(kr, ks)) in ch_pairs.iter().enumerate() {
            let Some(rho_jt) = &rho_jt_blocks[ir_pair] else {
                continue;
            };
            let lr = l_from_kappa(kr);
            let ls = l_from_kappa(ks);
            let jr = j_from_kappa(kr);
            let js = j_from_kappa(ks);
            let ns = cs.virt_pos_by_kap[&ks].len();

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
                    let Some(b_col) = cs.b_vv_col[k1].get(&(km, kr)) else {
                        continue;
                    };
                    // Check whether ANY kn in kn_list has nonzero angular factor for this k1
                    let mut active_kns: Vec<(usize, i32, f64)> = Vec::new();
                    for &(im_pair, kn) in kn_list {
                        let ln = l_from_kappa(kn);
                        if !(ln + ls + k1).is_multiple_of(2) || k1 < ln.abs_diff(ls) || k1 > ln + ls
                        {
                            continue;
                        }
                        if !cs.b_vv_row[k1].contains_key(&(kn, ks)) {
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
                    // GEMM 1: tmp = rho_J^T (ns x nr) * b_col (nr x (rk * nm)) => ns x (rk * nm)
                    let tmp = rho_jt * b_col;
                    // Zero-copy column-major view as (ns * rk) x nm!
                    let tmp_view = DMatrixView::from_slice(tmp.as_slice(), ns * rk, nm);
                    for (im_pair, kn, ang_fac) in active_kns {
                        let b_row = &cs.b_vv_row[k1][&(kn, ks)]; // nn x (ns * rk)
                                                                 // GEMM 2: prod = b_row (nn x (ns * rk)) * tmp_view ((ns * rk) x nm) => nn x nm
                        let prod = b_row * tmp_view;
                        let target = &mut pp_j_blocks[im_pair];
                        let nn = prod.nrows();
                        for in_ in 0..nn {
                            for im in 0..nm {
                                target[(im, in_)] += ang_fac * prod[(in_, im)];
                            }
                        }
                    }
                }
            }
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

    pp_k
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
            let mut b = DMatrix::<f64>::zeros(m + 1, m + 1);
            let mut rhs = DVector::<f64>::zeros(m + 1);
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
            if let Some(sol) = b.lu().solve(&rhs) {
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

/// Solve the closed-core relativistic LCCSD equations `Delta * T = [W (1 + T)]_{core, conn}`
/// in spherical-tensor Pandya dual-scheme.
pub fn solve_lccsd_core(cs: &CoulombSpace, cfg: &LccsdConfig) -> LccsdCore {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let mut t1 = vec![0.0; nc * nv];
    let mut t2 = DoublesTensor::zeros(cs.k_max, nc, nc, nv);

    // Precompute driving term X_k(m, n, a, b) and initialize t2^{(1)} = X_k(mnab) / (ea + eb - em - en)
    let mut drv = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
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
                            drv.set(k, ia, ib, im, in_, x);
                            t2.set(k, ia, ib, im, in_, x / denom);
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
                let mut mat = DMatrix::<f64>::zeros(na, na);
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
        let ph1_by_k: Vec<[DMatrix<f64>; 2]> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let mul_par = |par: usize| -> DMatrix<f64> {
                    let blk = &x_tilde_ph[k][par];
                    let na = blk.rows.len();
                    if na == 0 {
                        return DMatrix::<f64>::zeros(0, 0);
                    }
                    let mut t_mat = DMatrix::<f64>::zeros(na, na);
                    for (r_idx, &(ic, ir)) in blk.rows.iter().enumerate() {
                        for (c_idx, &(ib, in_)) in blk.rows.iter().enumerate() {
                            let v = t2_tilde.get(k, ic, ib, ir, in_);
                            if v != 0.0 {
                                t_mat[(r_idx, c_idx)] = v;
                            }
                        }
                    }
                    &blk.mat * t_mat
                };
                [mul_par(0), mul_par(1)]
            })
            .collect();

        // 3. Update core doubles t2[k, ia, ib, im, in_] in parallel over unique hole pairs (ia <= ib)
        let unique_pairs: Vec<(usize, usize)> =
            (0..nc).flat_map(|ia| (ia..nc).map(move |ib| (ia, ib))).collect();

        let pair_updates: Vec<(usize, usize, Vec<f64>)> = unique_pairs
            .par_iter()
            .map(|&(ia, ib)| {
                let a = cs.core_indices[ia];
                let b = cs.core_indices[ib];
                let ea = cs.orbs[a].energy_au;
                let eb = cs.orbs[b].energy_au;
                let la = cs.orbs[a].l;
                let lb = cs.orbs[b].l;
                let par_ab = (la + lb) % 2;

                let pp_k = compute_pp_ladder_for_hole_pair(cs, a, b, |k, ir, is_| {
                    t2.get(k, ia, ib, ir, is_)
                });
                let hh_k = compute_hh_ladder_for_hole_pair(cs, a, b, &t2);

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
                            // Singles -> doubles (channel-sparse: only kappa_r == kappa_a / kappa_b):
                            if k <= k_coul_max {
                                if let Some(vr_a) = cs.virt_pos_by_kap.get(&cs.orbs[a].kappa) {
                                    for &(ir, r) in vr_a {
                                        let tra = t1[ia * nv + ir];
                                        if tra != 0.0 {
                                            rhs += cs.x_k(k, m, n, r, b) * tra;
                                        }
                                    }
                                }
                                if let Some(vr_b) = cs.virt_pos_by_kap.get(&cs.orbs[b].kappa) {
                                    for &(ir, r) in vr_b {
                                        let trb = t1[ib * nv + ir];
                                        if trb != 0.0 {
                                            rhs += cs.x_k(k, m, n, a, r) * trb;
                                        }
                                    }
                                }
                                for ic in 0..nc {
                                    let c = cs.core_indices[ic];
                                    let tnc = t1[ic * nv + in_];
                                    if tnc != 0.0 {
                                        rhs -= cs.x_k(k, m, c, a, b) * tnc;
                                    }
                                    let tmc = t1[ic * nv + im];
                                    if tmc != 0.0 {
                                        rhs -= cs.x_k(k, c, n, a, b) * tmc;
                                    }
                                }
                            }
                            blk[idx] = rhs / denom;
                        }
                    }
                }
                (ia, ib, blk)
            })
            .collect();

        // Assemble full unmixed x_new, measure max residual, and apply Pulay DIIS!
        let mut t2_new = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
        for (ia, ib, blk) in pair_updates {
            for k in 0..=cs.k_max {
                for im in 0..nv {
                    for in_ in 0..nv {
                        let new_val = blk[(k * nv + im) * nv + in_];
                        t2_new.set(k, ia, ib, im, in_, new_val);
                        if ia != ib {
                            // Exact symmetry: rho_k(n, m, b, a) == rho_k(m, n, a, b)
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

    let ph1_static: Vec<[DMatrix<f64>; 2]> = (0..=cs.k_max)
        .into_par_iter()
        .map(|k| {
            let inv_2k1 = 1.0 / ((2 * k + 1) as f64);
            let build_par = |par: usize| -> DMatrix<f64> {
                let blk = &x_tilde_ph[k][par];
                let (v_rows, _) = &v_rows_by_k[k][par];
                let nv_act = v_rows.len();
                let nc_act = blk.rows.len();
                if nv_act == 0 || nc_act == 0 {
                    return DMatrix::<f64>::zeros(nv_act, nc_act);
                }
                let mut x_v = DMatrix::<f64>::zeros(nv_act, nc_act);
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
                let mut t_mat = DMatrix::<f64>::zeros(nc_act, nc_act);
                for (r_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                    for (c_idx, &(ia, in_)) in blk.rows.iter().enumerate() {
                        let val = core.t2_tilde.get(k, ib, ia, ir, in_);
                        if val != 0.0 {
                            t_mat[(r_idx, c_idx)] = val;
                        }
                    }
                }
                x_v * t_mat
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

    // 5. Static core-T_1 contributions to valence doubles (channel-sparse in r!):
    let t1_to_s2_static: Vec<Vec<f64>> = (0..nc)
        .into_par_iter()
        .map(|ia| {
            let a = cs.core_indices[ia];
            let vr_a = cs.virt_pos_by_kap.get(&cs.orbs[a].kappa);
            let mut blk = vec![0.0; (cs.k_max + 1) * nv * nv];
            for im in 0..nv {
                let m = cs.virt_indices[im];
                for in_ in 0..nv {
                    let n = cs.virt_indices[in_];
                    for k in 0..=k_coul_max {
                        let mut acc = 0.0;
                        if let Some(vr) = vr_a {
                            for &(ir, r) in vr {
                                let tra = core.t1[ia * nv + ir];
                                if tra != 0.0 {
                                    acc += cs.x_k(k, m, n, v_idx, r) * tra;
                                }
                            }
                        }
                        for ib in 0..nc {
                            let b = cs.core_indices[ib];
                            let tnb = core.t1[ib * nv + in_];
                            if tnb != 0.0 {
                                acc -= cs.x_k(k, m, b, v_idx, a) * tnb;
                            }
                            let tmb = core.t1[ib * nv + im];
                            if tmb != 0.0 {
                                acc -= cs.x_k(k, b, n, v_idx, a) * tmb;
                            }
                        }
                        blk[(k * nv + im) * nv + in_] = acc;
                    }
                }
            }
            blk
        })
        .collect();

    let mut s2_tilde = build_val_s2_tilde(cs, v_idx, &s2);
    let mut delta_e = 0.0_f64;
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
        let delta_e_new = rhs_s1[v_pos];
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
            s1_new[im] = rhs_s1[im] / denom;
        }

        // 2. Ring 2 (PH2) via compact parity+triangle-blocked GEMMs:
        //    PH2_{mn}^{va}(k) = sum_{b,r} X_tilde_ph[k]((a,n),(b,r)) * s2_tilde[k](m,r; v,b),
        //    where `x_tilde_ph[k]` already absorbs the angular recoupling phase and 1/[k], and the
        //    overall `+1` sign relative to `s2_tilde[k](m,r; v,b)` is verified to < 1e-11 by the
        //    literal bitmask Fock-space `<m,n;a|W_N|Psi_s>` projection oracle in tests.
        let ph2_by_k: Vec<[DMatrix<f64>; 2]> = (0..=cs.k_max)
            .into_par_iter()
            .map(|k| {
                let mul_par = |par: usize| -> DMatrix<f64> {
                    let blk = &x_tilde_ph[k][par];
                    let (v_rows, _) = &v_rows_by_k[k][par];
                    let nc_act = blk.rows.len();
                    let nv_act = v_rows.len();
                    if nc_act == 0 || nv_act == 0 {
                        return DMatrix::<f64>::zeros(nc_act, nv_act);
                    }
                    let mut s_mat = DMatrix::<f64>::zeros(nc_act, nv_act);
                    for (r_idx, &(ib, ir)) in blk.rows.iter().enumerate() {
                        for (c_idx, &im) in v_rows.iter().enumerate() {
                            let val = s2_tilde.get(k, 0, ib, im, ir);
                            if val != 0.0 {
                                s_mat[(r_idx, c_idx)] = val;
                            }
                        }
                    }
                    &blk.mat * s_mat
                };
                [mul_par(0), mul_par(1)]
            })
            .collect();

        // 3. Update valence doubles s2[k, 0, ia, im, in_] in parallel over ia in 0..nc
        let val_updates: Vec<(usize, Vec<f64>)> = (0..nc)
            .into_par_iter()
            .map(|ia| {
                let a = cs.core_indices[ia];
                let ea = cs.orbs[a].energy_au;
                let la = cs.orbs[a].l;
                let par_va = (ov.l + la) % 2;
                let pp_k = compute_pp_ladder_for_hole_pair(cs, v_idx, a, |k, ir, is_| {
                    s2.get(k, 0, ia, ir, is_)
                });
                let hh_k = &hh_by_a[ia];
                let t1_stat = &t1_to_s2_static[ia];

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
                            // S_{1v} -> S_{2v}: +sum_{r != v, kap_r == kap_v} X_k(mn; ra) s_r^v
                            if k <= k_coul_max {
                                if let Some(vr_v) = cs.virt_pos_by_kap.get(&ov.kappa) {
                                    for &(ir, r) in vr_v {
                                        let srv = s1[ir];
                                        if srv != 0.0 {
                                            rhs += cs.x_k(k, m, n, r, a) * srv;
                                        }
                                    }
                                }
                            }
                            blk[idx] = rhs / denom;
                        }
                    }
                }
                (ia, blk)
            })
            .collect();

        let mut s2_new = DoublesTensor::zeros(cs.k_max, 1, nc, nv);
        for (ia, blk) in val_updates {
            for k in 0..=cs.k_max {
                let src = k * nv * nv;
                let dst = (k * nc + ia) * nv * nv;
                s2_new.data[dst..dst + nv * nv].copy_from_slice(&blk[src..src + nv * nv]);
            }
        }
        let mut max_diff = de_diff;
        for im in 0..nv {
            max_diff = max_diff.max((s1_new[im] - s1[im]).abs());
        }
        for i in 0..s2.data.len() {
            max_diff = max_diff.max((s2_new.data[i] - s2.data[i]).abs());
        }
        let mut x_old = Vec::with_capacity(s1.len() + s2.data.len());
        x_old.extend_from_slice(&s1);
        x_old.extend_from_slice(&s2.data);
        let mut x_new = Vec::with_capacity(s1.len() + s2.data.len());
        x_new.extend_from_slice(&s1_new);
        x_new.extend_from_slice(&s2_new.data);
        let x_next = diis.extrapolate(&x_old, &x_new, cfg.mixing);
        let ns1 = s1.len();
        s1.copy_from_slice(&x_next[..ns1]);
        s2.data.copy_from_slice(&x_next[ns1..]);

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

    LccsdValence {
        v_idx,
        v_pos,
        delta_e_au: delta_e,
        s1,
        s2,
        s2_tilde,
        norm_n_v,
        iterations: iters_done,
        final_residual: final_res,
    }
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
                for in_ in 0..nv {
                    let snw = val_w.s1[in_];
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
                for in_ in 0..nv {
                    let snv = val_v.s1[in_];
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

    let val_s = solve_lccsd_valence(&cs, &core, idx_s, cfg);
    let val_p1 = solve_lccsd_valence(&cs, &core, idx_p1, cfg);
    let val_p3 = solve_lccsd_valence(&cs, &core, idx_p3, cfg);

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
}
