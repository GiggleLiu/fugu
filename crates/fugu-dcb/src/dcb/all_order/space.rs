//! Core `CoulombSpace`, `DoublesTensor`, `CcsdCore`, and `LccsdValence` data structures.

use super::*;
use crate::dcb::breit::{gaunt_reduced_spinor_ang, spinor_phase_sl, BreitMode};
use crate::dcb::breit::{reduced_nabla_slices, reduced_shabaev_d_slices, RecoilSpinor};
use crate::dcb::sms::RecoilMode;
use crate::linalg::{
    mat_col_as_slice, mat_col_as_slice_mut, matmul, matmul_tr_a, matmul_tr_a_add, matmul_tr_b,
    matmul_tr_b_add, symmetric_eigen_presym, symmetrize_in_place,
};

type BFactorTable = Vec<Option<Vec<f64>>>;
type KappaBlockMap = BTreeMap<(i32, i32), Mat<f64>>;

/// Lazily-constructed virtual-virtual compressed factor matrices for bare LCCSD / Bloch PP ladders.
/// Nonlinear CCSD builds its own `T1CoulombFactors` and FNO/CBS spaces never read bare `b_vv`,
/// so deferring this avoids allocating hundreds of MB of unused VV matrices on uncontracted spaces.
pub(super) struct VvPacked {
    pub(super) ranks_vv: Vec<usize>,
    pub(super) b_vv_col: Vec<KappaBlockMap>,
    pub(super) b_vv_row: Vec<KappaBlockMap>,
}

#[inline]
pub(crate) fn signed_dot(r_pos: usize, u: &[f64], v: &[f64]) -> f64 {
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(x, y)| x * y).sum::<f64>();
    let pos = dot(&u[..r_pos], &v[..r_pos]);
    if r_pos == u.len() {
        pos
    } else {
        pos - dot(&u[r_pos..], &v[r_pos..])
    }
}

pub(crate) fn signed_matmul_tr_b(r_pos: usize, a: &Mat<f64>, b: &Mat<f64>) -> Mat<f64> {
    if r_pos == b.ncols() {
        return matmul_tr_b(a, b);
    }
    let mut signed_b = b.clone();
    for c in r_pos..b.ncols() {
        for x in mat_col_as_slice_mut(&mut signed_b, c) {
            *x = -*x;
        }
    }
    matmul_tr_b(a, &signed_b)
}

/// Apply the channel metric to column-packed factors before a transposed-left GEMM.
pub(crate) fn signed_matmul_tr_a_add(
    dst: &mut Mat<f64>,
    alpha: f64,
    r_pos: usize,
    a: &Mat<f64>,
    b: &Mat<f64>,
) {
    if r_pos == b.nrows() {
        crate::linalg::matmul_tr_a_add(dst, alpha, a, b);
    } else {
        let mut signed = b.clone();
        for c in 0..b.ncols() {
            for x in &mut mat_col_as_slice_mut(&mut signed, c)[r_pos..] {
                *x = -*x;
            }
        }
        crate::linalg::matmul_tr_a_add(dst, alpha, a, &signed);
    }
}

fn normalize_columns_in_place(mat: &mut Mat<f64>) {
    for c in 0..mat.ncols() {
        let col = mat_col_as_slice_mut(mat, c);
        let norm = col.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1.0e-30 {
            for x in col {
                *x /= norm;
            }
        } else {
            col.fill(0.0);
        }
    }
}

fn basis_from_gram(mut gram: Mat<f64>, tol: f64) -> Mat<f64> {
    let n = gram.nrows();
    if n == 0 {
        return Mat::zeros(0, 0);
    }
    symmetrize_in_place(&mut gram);
    let (eig, vecs) = symmetric_eigen_presym(&gram);
    drop(gram);
    let cutoff = eig.iter().copied().fold(0.0_f64, f64::max) * tol;
    let mut kept: Vec<_> = (0..eig.len()).filter(|&i| eig[i] > cutoff).collect();
    kept.sort_by(|&a, &b| eig[b].total_cmp(&eig[a]));
    Mat::from_fn(n, kept.len(), |r, c| vecs[(r, kept[c])])
}

fn project_pair_rows(factors: &Mat<f64>, tol: f64, normalize: bool) -> Mat<f64> {
    if factors.nrows() == 0 || factors.ncols() == 0 {
        return Mat::zeros(0, factors.ncols());
    }
    // For small active spaces the pair Gram is substantially smaller than the radial Gram.
    let pair_gram = !normalize && factors.ncols() < factors.nrows();
    if pair_gram {
        let mut gram = matmul_tr_a(factors, factors);
        symmetrize_in_place(&mut gram);
        let (eig, vecs) = symmetric_eigen_presym(&gram);
        drop(gram);
        let cutoff = eig.iter().copied().fold(0.0_f64, f64::max) * tol;
        let mut kept: Vec<_> = (0..eig.len()).filter(|&i| eig[i] > cutoff).collect();
        kept.sort_by(|&a, &b| eig[b].total_cmp(&eig[a]));
        return Mat::from_fn(kept.len(), factors.ncols(), |r, c| {
            vecs[(c, kept[r])] * eig[kept[r]].sqrt()
        });
    }
    let gram = if normalize {
        // Stream column-normalized Gram accumulation in cache-sized chunks to avoid cloning `factors`.
        const CHUNK: usize = 256;
        let mut g = Mat::<f64>::zeros(factors.nrows(), factors.nrows());
        let mut start = 0;
        while start < factors.ncols() {
            let len = (factors.ncols() - start).min(CHUNK);
            let mut blk = Mat::from_fn(factors.nrows(), len, |r, c| factors[(r, start + c)]);
            normalize_columns_in_place(&mut blk);
            matmul_tr_b_add(&mut g, 1.0, &blk, &blk);
            start += len;
        }
        g
    } else {
        matmul_tr_b(factors, factors)
    };
    let basis = basis_from_gram(gram, tol);
    if basis.ncols() == 0 {
        return Mat::zeros(0, factors.ncols());
    }
    matmul_tr_a(&basis, factors)
}

/// Project one Gaunt parity and both signs of the retardation kernel onto active pairs.
///
/// Streams in two block passes (matching the pure-Coulomb Gram/projector construction) so peak
/// memory scales only with the radial Gram `O(rank^2)` rather than allocating full `rank x n_pairs`
/// intermediate matrices across concurrent multipoles. Only one orientation is projected; the
/// reverse leg uses the tensor's own swap phase.
fn breit_pair_factors(
    orbs: &[ActiveOrb],
    groups: &[&[usize]],
    k: usize,
    parity: usize,
    gaunt: &[Mat<f64>],
    retardation: Option<&(Mat<f64>, Mat<f64>)>,
    rank_tol: f64,
) -> (BFactorTable, usize, usize) {
    let n = orbs.len();
    let mut table = vec![None; n * n];
    if parity == 1 && k == 0 {
        return (table, 0, 0);
    }
    let ls = match (parity, k) {
        (1, k) => k..=k,
        (0, 0) => 1..=1,
        (0, k) => (k - 1)..=(k + 1),
        _ => unreachable!(),
    };
    let gaunt_kernels: Vec<_> =
        ls.filter(|&l| parity == 1 || l != k).map(|l| (l, &gaunt[l])).collect();
    let (ret_pos, ret_neg) =
        retardation.filter(|_| parity == 0).map_or((None, None), |(p, m)| (Some(p), Some(m)));
    let gaunt_rank = gaunt_kernels.iter().map(|(_, m)| m.ncols()).sum::<usize>();
    let pos_rank = if parity == 0 { gaunt_rank + ret_pos.map_or(0, Mat::ncols) } else { 0 };
    let neg_rank = if parity == 0 { ret_neg.map_or(0, Mat::ncols) } else { gaunt_rank };

    let mut pairs = Vec::new();
    let mut blocks = Vec::new();
    for (i, &left) in groups.iter().enumerate() {
        let a = &orbs[left[0]];
        for (j, &right) in groups.iter().enumerate().skip(i) {
            let c = &orbs[right[0]];
            if (a.l + c.l + k) % 2 != parity || !j_multipoles(a, c).contains(&k) {
                continue;
            }
            let phase = spinor_phase_sl(a.kappa) * spinor_phase_sl(c.kappa);
            let angular: Vec<_> = gaunt_kernels
                .iter()
                .map(|&(l, _)| {
                    (
                        phase * gaunt_reduced_spinor_ang(a.kappa, -c.kappa, l, k),
                        phase * gaunt_reduced_spinor_ang(-a.kappa, c.kappa, l, k),
                    )
                })
                .collect();
            let ck = ret_pos.map_or(0.0, |_| ck_j(a.l, a.j, c.l, c.j, k));
            if ck == 0.0 && angular.iter().all(|&(pq, qp)| pq == 0.0 && qp == 0.0) {
                continue;
            }
            let start = pairs.len();
            for (ia, &a) in left.iter().enumerate() {
                let first = if i == j { ia } else { 0 };
                pairs.extend(right[first..].iter().map(|&c| (a, c)));
            }
            if start < pairs.len() {
                blocks.push((start..pairs.len(), angular, ck));
            }
        }
    }
    if blocks.is_empty() || (pos_rank == 0 && neg_rank == 0) {
        return (table, 0, 0);
    }

    let nq = gaunt[0].nrows();
    let build_gaunt_rho = |block: &[(usize, usize)], pq: f64, qp: f64| {
        Mat::from_fn(nq, block.len(), |r, c| {
            let (a, c) = block[c];
            if parity == 0 && a == c {
                0.0
            } else {
                pq * orbs[a].p[r] * orbs[c].q[r] - qp * orbs[a].q[r] * orbs[c].p[r]
            }
        })
    };
    let build_ret_rho = |block: &[(usize, usize)], ck: f64| {
        Mat::from_fn(nq, block.len(), |r, c| {
            let (a, c) = block[c];
            let (a, c) = (&orbs[a], &orbs[c]);
            ck * (-a.p[r] * c.dq_minus[r] + a.dq_minus[r] * c.p[r] + a.q[r] * c.dp_plus[r]
                - a.dp_plus[r] * c.q[r])
        })
    };

    // Pass 1: accumulate column-normalized radial Gram matrices block-by-block so deep-core and
    // nuclear B-spline pairs cannot truncate long-range valence Breit modes, with zero O(rank*n_pairs) storage.
    let mut gram_pos = Mat::<f64>::zeros(pos_rank, pos_rank);
    let mut gram_neg = Mat::<f64>::zeros(neg_rank, neg_rank);
    for (range, angular, ck) in &blocks {
        let block = &pairs[range.clone()];
        let nb = block.len();
        let mut pos_blk = Mat::<f64>::zeros(pos_rank, nb);
        let mut neg_blk = Mat::<f64>::zeros(neg_rank, nb);
        let mut offset = 0;
        for ((_, kernel), &(pq, qp)) in gaunt_kernels.iter().zip(angular.iter()) {
            if pq != 0.0 || qp != 0.0 {
                let rho = build_gaunt_rho(block, pq, qp);
                let projection = matmul_tr_a(kernel, &rho);
                let dst = if parity == 0 { &mut pos_blk } else { &mut neg_blk };
                for local in 0..nb {
                    mat_col_as_slice_mut(dst, local)[offset..offset + kernel.ncols()]
                        .copy_from_slice(mat_col_as_slice(&projection, local));
                }
            }
            offset += kernel.ncols();
        }
        if *ck != 0.0 {
            let rho = build_ret_rho(block, *ck);
            for (kernel, dst, off) in [(ret_pos, &mut pos_blk, offset), (ret_neg, &mut neg_blk, 0)]
            {
                let kernel = kernel.unwrap();
                if kernel.ncols() != 0 {
                    let projection = matmul_tr_a(kernel, &rho);
                    for local in 0..nb {
                        mat_col_as_slice_mut(dst, local)[off..off + kernel.ncols()]
                            .copy_from_slice(mat_col_as_slice(&projection, local));
                    }
                }
            }
        }
        if pos_rank > 0 {
            normalize_columns_in_place(&mut pos_blk);
            matmul_tr_b_add(&mut gram_pos, 1.0, &pos_blk, &pos_blk);
        }
        if neg_rank > 0 {
            normalize_columns_in_place(&mut neg_blk);
            matmul_tr_b_add(&mut gram_neg, 1.0, &neg_blk, &neg_blk);
        }
    }

    let basis_pos = basis_from_gram(gram_pos, rank_tol);
    let basis_neg = basis_from_gram(gram_neg, rank_tol);
    let (r_pos, r_neg) = (basis_pos.ncols(), basis_neg.ncols());
    if r_pos + r_neg == 0 {
        return (table, 0, 0);
    }

    // Collapse optimal radial projectors P_eff = L * Q_slice (`nq x r_eff`) once per kernel.
    let collapse = |kernel: &Mat<f64>, basis: &Mat<f64>, off: usize| -> Option<Mat<f64>> {
        if kernel.ncols() == 0 || basis.ncols() == 0 {
            return None;
        }
        let slice = Mat::from_fn(kernel.ncols(), basis.ncols(), |r, c| basis[(off + r, c)]);
        Some(matmul(kernel, &slice))
    };
    let mut p_eff_gaunt = Vec::with_capacity(gaunt_kernels.len());
    let mut offset = 0;
    for &(_, kernel) in &gaunt_kernels {
        let basis = if parity == 0 { &basis_pos } else { &basis_neg };
        p_eff_gaunt.push(collapse(kernel, basis, offset));
        offset += kernel.ncols();
    }
    let p_eff_ret_pos = ret_pos.and_then(|k_mat| collapse(k_mat, &basis_pos, offset));
    let p_eff_ret_neg = ret_neg.and_then(|k_mat| collapse(k_mat, &basis_neg, 0));

    // Pass 2: project each kappa-pair block directly onto the collapsed radial projectors.
    for (range, angular, ck) in blocks {
        let block = &pairs[range];
        let nb = block.len();
        let mut pos_out = Mat::<f64>::zeros(r_pos, nb);
        let mut neg_out = Mat::<f64>::zeros(r_neg, nb);
        for (p_eff, (pq, qp)) in p_eff_gaunt.iter().zip(angular) {
            if let Some(p_eff) = p_eff {
                if pq != 0.0 || qp != 0.0 {
                    let rho = build_gaunt_rho(block, pq, qp);
                    let dst = if parity == 0 { &mut pos_out } else { &mut neg_out };
                    matmul_tr_a_add(dst, 1.0, p_eff, &rho);
                }
            }
        }
        if ck != 0.0 && (p_eff_ret_pos.is_some() || p_eff_ret_neg.is_some()) {
            let rho = build_ret_rho(block, ck);
            if let Some(p_eff) = &p_eff_ret_pos {
                matmul_tr_a_add(&mut pos_out, 1.0, p_eff, &rho);
            }
            if let Some(p_eff) = &p_eff_ret_neg {
                matmul_tr_a_add(&mut neg_out, 1.0, p_eff, &rho);
            }
        }
        for (local, &(a, c)) in block.iter().enumerate() {
            let mut values = Vec::with_capacity(r_pos + r_neg);
            if r_pos > 0 {
                values.extend_from_slice(mat_col_as_slice(&pos_out, local));
            }
            if r_neg > 0 {
                values.extend_from_slice(mat_col_as_slice(&neg_out, local));
            }
            if a != c {
                let ph = phase_f(orbs[a].j - orbs[c].j) * if parity == 0 { -1.0 } else { 1.0 };
                table[c * n + a] = Some(values.iter().map(|x| ph * x).collect());
            }
            table[a * n + c] = Some(values);
        }
    }
    (table, r_pos, r_neg)
}

#[inline]
fn j_multipoles(a: &ActiveOrb, c: &ActiveOrb) -> std::ops::RangeInclusive<usize> {
    (a.j - c.j).abs() as usize..=(a.j + c.j) as usize
}

pub(super) use crate::angular::{phase_f, phase_i32 as phase_int};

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
    /// Maximum bare interaction multipole. Full angular coverage needs `2 * l_max + 1` with Breit.
    pub k_max: usize,
    /// Static two-body interaction included in correlation.
    pub breit_mode: BreitMode,
    /// Two-body specific mass shift included in correlation.
    pub recoil_mode: RecoilMode,
    /// Nuclear mass in electron masses.
    pub recoil_mass_me: f64,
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
            k_max: 11,
            breit_mode: BreitMode::None,
            recoil_mode: RecoilMode::None,
            recoil_mass_me: 0.0,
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
    pub dp_plus: Vec<f64>,
    pub dq_minus: Vec<f64>,
}

impl<'a> From<&'a ActiveOrb> for RecoilSpinor<'a> {
    fn from(orb: &'a ActiveOrb) -> Self {
        Self {
            l: orb.l,
            j: orb.j,
            kappa: orb.kappa,
            p: &orb.p,
            q: &orb.q,
            dp_plus: &orb.dp_plus,
            dq_minus: &orb.dq_minus,
        }
    }
}

/// Signed low-rank Coulomb, static Breit and recoil factors in the reduced multipole convention.
pub struct CoulombSpace {
    pub orbs: Vec<ActiveOrb>,
    pub core_indices: Vec<usize>,
    pub virt_indices: Vec<usize>,
    pub k_max: usize,
    /// Map `kappa` to virtual orbital indices in `orbs`.
    pub virt_by_kap: BTreeMap<i32, Vec<usize>>,
    /// Map `kappa` to `(virt_pos, orb_idx)` pairs for channel-blocked loops.
    pub virt_pos_by_kap: BTreeMap<i32, Vec<(usize, usize)>>,
    /// Map `kappa` to core orbital indices in `orbs`.
    pub core_by_kap: BTreeMap<i32, Vec<usize>>,
    breit_mode: BreitMode,
    recoil_mode: RecoilMode,
    recoil_mass_me: f64,
    recoil_pos_ch2: usize,
    recoil_neg_ch2: usize,
    kernel_rank_tol: f64,
    ranks_coul: Vec<usize>,
    pub(super) ranks_pos: Vec<usize>,
    ranks_neg: Vec<usize>,
    /// Per channel `2 * k + parity`, flattened ordered pairs with positive modes first.
    pub(super) b_tensors: Vec<BFactorTable>,
    /// Lazily-packed virtual factors for bare LCCSD/Bloch PP GEMMs, with metric applied to rows.
    vv_packed: std::sync::OnceLock<VvPacked>,
    /// Bare reduced E1 dipole matrix `z_e1[p * n_orb + q] = <p || r C^(1) || q>`.
    pub z_e1: Vec<f64>,
    /// Per-orbital electronic NO projection score indexed by `orb_idx` (`f64::INFINITY` for
    /// frozen valence orbitals, `0.0` for core/canonical spaces, and `sum_{k < n_el_base}
    /// eval_el[k] * (U_el[:, k]^T c_col)^2` for FNO secondary virtuals).
    pub(crate) virt_no_score: Vec<f64>,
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
        self.breit_mode.hash(&mut h);
        self.recoil_mode.hash(&mut h);
        self.recoil_mass_me.to_bits().hash(&mut h);
        self.ranks_pos.hash(&mut h);
        self.ranks_neg.hash(&mut h);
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
                dp_plus: oc.dp_plus.clone(),
                dq_minus: oc.dq_minus.clone(),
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
                    dp_plus: ov.dp_plus.clone(),
                    dq_minus: ov.dq_minus.clone(),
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
            cfg.breit_mode,
            cfg.recoil_mode,
            cfg.recoil_mass_me,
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
        breit_mode: BreitMode,
        recoil_mode: RecoilMode,
        recoil_mass_me: f64,
    ) -> Self {
        let n_orb = orbs.len();
        let nq = df.grid.n_quad();
        let max_l_present = orbs.iter().map(|o| o.l).max().unwrap_or(0);
        let max_j2_present = orbs.iter().map(|o| (2.0 * o.j).round() as usize).max().unwrap_or(1);
        // Direct Coulomb multipoles stop at 2 * l_max (parity forbids k = 2*l_max + 1),
        // whereas antisymmetrized/exchange tensors (`t2_tilde`, `s2_tilde`, `x_tilde_k`)
        // populate odd ranks up to `2 * j_max = 2 * l_max + 1`.
        let k_max_coul = k_max_cfg.min(2 * max_l_present);
        let k_max_int =
            if breit_mode == BreitMode::None { k_max_coul } else { k_max_cfg.min(max_j2_present) };
        let k_max = max_j2_present.max(k_max_int);

        // Low-rank eigendecomposition of symmetric weighted Coulomb kernels G_w[k] = L_k L_k^T
        // via colmat's divide-and-conquer EVD (filters any tiny negative quadrature modes cleanly).
        let l_kernel_max = if breit_mode == BreitMode::None { k_max_coul } else { k_max_int + 1 };
        let l_factors = df.coulomb_low_rank_factors(l_kernel_max, kernel_rank_tol);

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
        let (coulomb, coulomb_ranks): (Vec<BFactorTable>, Vec<usize>) = (0..=k_max_coul)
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

                // Exact Gram matrix `G = L_k^T S_R L_k` -> optimal pair-density subspace `Q_kept`.
                // Drop each dense intermediate immediately so peak memory stays bounded by one EVD.
                let sr_l = crate::linalg::matmul(&s_r, l_mat);
                drop(s_r);
                let mut g_raw = crate::linalg::matmul_tr_a(l_mat, &sr_l);
                drop(sr_l);
                symmetrize_in_place(&mut g_raw);
                let (eig_vals, eig_vecs) = symmetric_eigen_presym(&g_raw);
                drop(g_raw);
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
                drop(eig_vecs);
                let p_eff = crate::linalg::matmul(l_mat, &q_kept); // nq x r_eff
                drop(q_kept);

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
                    let recoil_extra = if k == 1 && recoil_mode != RecoilMode::None {
                        usize::from(recoil_mode == RecoilMode::RelativisticShabaev) + 1
                    } else {
                        0
                    };
                    for (col, &(p, q)) in pairs_blk.iter().enumerate() {
                        let mut v = Vec::with_capacity(r_eff + recoil_extra);
                        for a in 0..r_eff {
                            v.push(v_comp[(a, col)]);
                        }
                        if p != q {
                            let ph = phase_f(orbs[p].j - orbs[q].j);
                            let mut v_qp = Vec::with_capacity(r_eff + recoil_extra);
                            v_qp.extend(v.iter().map(|&x| ph * x));
                            table[q * n_orb + p] = Some(v_qp);
                        }
                        table[p * n_orb + q] = Some(v);
                    }
                }
                (table, r_eff)
            })
            .unzip();

        let group_ids: Vec<_> = kap_grams.into_iter().map(|g| g.orb_ids).collect();
        let retardation = if breit_mode == BreitMode::FullStaticBreit {
            df.breit_retardation_low_rank_factors(k_max_int, 1.0e-15)
        } else {
            Vec::new()
        };
        let groups: Vec<_> = group_ids.iter().map(Vec::as_slice).collect();
        let mut channels: Vec<_> = if breit_mode == BreitMode::None {
            coulomb
                .into_iter()
                .zip(coulomb_ranks)
                .flat_map(|(table, r)| [(table, r, r, 0), (Vec::new(), 0, 0, 0)])
                .collect()
        } else {
            let coulomb: Vec<_> = coulomb
                .into_iter()
                .zip(coulomb_ranks)
                .map(Some)
                .chain(std::iter::repeat_with(|| None))
                .take(k_max_int + 1)
                .collect();
            let breit_tol = (kernel_rank_tol * 1.0e4).min(1.0e-8);
            coulomb
                .into_par_iter()
                .enumerate()
                .map(|(k, coulomb)| {
                    let (mut el, ep, en) = breit_pair_factors(
                        &orbs,
                        &groups,
                        k,
                        0,
                        &l_factors,
                        retardation.get(k),
                        breit_tol,
                    );
                    let (mag, mp, mn) =
                        breit_pair_factors(&orbs, &groups, k, 1, &l_factors, None, breit_tol);
                    let mut rc = 0;
                    if let Some((table, rank)) = coulomb {
                        rc = rank;
                        for (el, c) in el.iter_mut().zip(table) {
                            if let Some(mut c) = c {
                                if let Some(b) = el.take() {
                                    c.extend(b);
                                } else {
                                    c.resize(rc + ep + en, 0.0);
                                }
                                *el = Some(c);
                            } else if let Some(b) = el.take() {
                                let mut values = vec![0.0; rc];
                                values.extend(b);
                                *el = Some(values);
                            }
                        }
                    }
                    [(el, rc, rc + ep, en), (mag, 0, mp, mn)]
                })
                .collect::<Vec<_>>()
                .into_iter()
                .flatten()
                .collect()
        };
        drop(l_factors);
        drop(retardation);
        // Electric dipole channel. Since X_1 has a minus phase, the negative row
        // gives +(p-D/2)(p-D/2)/M and the positive row cancels +DD/(4M).
        let (mut recoil_pos_ch2, mut recoil_neg_ch2) = (0, 0);
        let recoil_mass_me = if recoil_mode == RecoilMode::None {
            0.0
        } else {
            assert!(
                recoil_mass_me.is_finite() && recoil_mass_me > 0.0,
                "recoil_mode {recoil_mode:?} requires finite positive recoil_mass_me, got {recoil_mass_me}"
            );
            recoil_mass_me
        };
        if recoil_mode != RecoilMode::None {
            if let Some((table, _, r_pos, r_neg)) = channels.get_mut(2) {
                let rel = recoil_mode == RecoilMode::RelativisticShabaev;
                let inv_sqrt_m = recoil_mass_me.sqrt().recip();
                let old_rank = *r_pos + *r_neg;
                let mut recoil = vec![(0.0, 0.0); n_orb * n_orb];
                for (a, oa) in orbs.iter().enumerate() {
                    for (c, oc) in orbs.iter().enumerate().skip(a + 1) {
                        if (oa.l + oc.l).is_multiple_of(2) || !j_multipoles(oa, oc).contains(&1) {
                            continue;
                        }
                        let ph = phase_f(oa.j - oc.j);
                        let (oa, oc) = (oa.into(), oc.into());
                        let p = 0.5
                            * (reduced_nabla_slices(&df.grid, oa, oc)
                                - ph * reduced_nabla_slices(&df.grid, oc, oa));
                        let half_d = if rel {
                            0.25 * (reduced_shabaev_d_slices(&df.grid, df.cfg.z, oa, oc)
                                - ph * reduced_shabaev_d_slices(&df.grid, df.cfg.z, oc, oa))
                        } else {
                            0.0
                        };
                        let pos = inv_sqrt_m * half_d;
                        let neg = inv_sqrt_m * (p - half_d);
                        recoil[a * n_orb + c] = (pos, neg);
                        recoil[c * n_orb + a] = (-ph * pos, -ph * neg);
                    }
                }
                let recoil_extra = usize::from(rel) + 1;
                for (slot, (pos, neg)) in table.iter_mut().zip(recoil) {
                    if slot.is_none() && pos == 0.0 && neg == 0.0 {
                        continue;
                    }
                    let factors = slot.get_or_insert_with(|| {
                        let mut v = Vec::with_capacity(old_rank + recoil_extra);
                        v.resize(old_rank, 0.0);
                        v
                    });
                    factors.reserve_exact(recoil_extra);
                    if rel {
                        factors.insert(*r_pos, pos);
                    }
                    factors.push(neg);
                }
                recoil_pos_ch2 = usize::from(rel);
                recoil_neg_ch2 = 1;
                *r_pos += recoil_pos_ch2;
                *r_neg += recoil_neg_ch2;
            }
        }
        let mut b_tensors = Vec::with_capacity(channels.len());
        let mut ranks_coul = Vec::with_capacity(channels.len());
        let mut ranks_pos = Vec::with_capacity(channels.len());
        let mut ranks_neg = Vec::with_capacity(channels.len());
        for (table, coul, pos, neg) in channels {
            b_tensors.push(table);
            ranks_coul.push(coul);
            ranks_pos.push(pos);
            ranks_neg.push(neg);
        }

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

        Self {
            orbs,
            core_indices,
            virt_indices,
            k_max,
            virt_by_kap,
            virt_pos_by_kap,
            core_by_kap,
            breit_mode,
            recoil_mode,
            recoil_mass_me,
            recoil_pos_ch2,
            recoil_neg_ch2,
            kernel_rank_tol,
            ranks_coul,
            ranks_pos,
            ranks_neg,
            b_tensors,
            vv_packed: std::sync::OnceLock::new(),
            z_e1,
            virt_no_score: vec![0.0; n_orb],
            signed_k1: None,
        }
    }

    /// Whether channel `ch` has any nonzero virtual-virtual factor between `(km, kr)`.
    #[inline]
    pub(super) fn has_vv_channel_block(&self, ch: usize, km: i32, kr: i32) -> bool {
        if self.rank_ch(ch) == 0 {
            return false;
        }
        let n_orb = self.orbs.len();
        let (Some(vm), Some(vr)) = (self.virt_pos_by_kap.get(&km), self.virt_pos_by_kap.get(&kr))
        else {
            return false;
        };
        vm.iter()
            .any(|&(_, m)| vr.iter().any(|&(_, r)| self.b_tensors[ch][m * n_orb + r].is_some()))
    }

    /// Lazily pack and cache compressed virtual-virtual B matrices for bare PP-ladder GEMMs.
    pub(super) fn vv_packed(&self) -> &VvPacked {
        self.vv_packed.get_or_init(|| {
            let n_orb = self.orbs.len();
            let kappas: Vec<i32> = self.virt_pos_by_kap.keys().copied().collect();
            let packed: Vec<(usize, KappaBlockMap, KappaBlockMap)> = (0..self.b_tensors.len())
                .into_par_iter()
                .map(|ch| {
                    let r_pos = self.ranks_pos[ch];
                    let r_neg = self.ranks_neg[ch];
                    let rk = r_pos + r_neg;
                    let mut col_map = BTreeMap::new();
                    let mut row_map = BTreeMap::new();
                    if rk == 0 {
                        return (0usize, col_map, row_map);
                    }

                    let mut pair_blocks: Vec<(i32, i32)> = Vec::new();
                    let mut n_vv_pairs = 0usize;
                    for &km in &kappas {
                        let nm = self.virt_pos_by_kap[&km].len();
                        for &kr in &kappas {
                            if !self.has_vv_channel_block(ch, km, kr) {
                                continue;
                            }
                            pair_blocks.push((km, kr));
                            n_vv_pairs += nm * self.virt_pos_by_kap[&kr].len();
                        }
                    }
                    if n_vv_pairs == 0 {
                        return (0usize, col_map, row_map);
                    }

                    let mut b_vv_all = Mat::<f64>::zeros(rk, n_vv_pairs);
                    let mut col_idx = 0usize;
                    for &(km, kr) in &pair_blocks {
                        let vm = &self.virt_pos_by_kap[&km];
                        let vr = &self.virt_pos_by_kap[&kr];
                        for &(_, om) in vm {
                            for &(_, or_) in vr {
                                if let Some(bf) = &self.b_tensors[ch][om * n_orb + or_] {
                                    mat_col_as_slice_mut(&mut b_vv_all, col_idx)
                                        .copy_from_slice(bf);
                                }
                                col_idx += 1;
                            }
                        }
                    }

                    // Preserve the indefinite metric and prevent O(1) Coulomb from drowning out
                    // O(alpha^2) Breit_pos by compressing each block independently.
                    let r_coul = self.ranks_coul[ch];
                    let r_rec_pos = if ch == 2 { self.recoil_pos_ch2 } else { 0 };
                    let r_rec_neg = if ch == 2 { self.recoil_neg_ch2 } else { 0 };
                    let r_bpos = r_pos - r_coul - r_rec_pos;
                    let r_bneg = r_neg - r_rec_neg;
                    let vv_tol = self.kernel_rank_tol * 1.0e-2;
                    let breit_vv_tol = (self.kernel_rank_tol * 1.0e4).min(1.0e-8);
                    let project = |start, rows, tol| {
                        if rows == 0 {
                            return Mat::zeros(0, n_vv_pairs);
                        }
                        let part = Mat::from_fn(rows, n_vv_pairs, |r, c| b_vv_all[(start + r, c)]);
                        project_pair_rows(&part, tol, true)
                    };
                    let (coul_vv, bpos_vv, neg) = if r_pos == r_coul && r_neg == 0 {
                        (
                            project_pair_rows(&b_vv_all, vv_tol, true),
                            Mat::zeros(0, n_vv_pairs),
                            Mat::zeros(0, n_vv_pairs),
                        )
                    } else {
                        (
                            project(0, r_coul, vv_tol),
                            project(r_coul, r_bpos, breit_vv_tol),
                            project(r_pos, r_bneg, breit_vv_tol),
                        )
                    };
                    // Preserve the recoil rows exactly, independent of the Breit cutoff.
                    let r_vv =
                        coul_vv.nrows() + bpos_vv.nrows() + neg.nrows() + r_rec_pos + r_rec_neg;
                    if r_vv == 0 {
                        return (0, col_map, row_map);
                    }

                    let mut p_off = 0usize;
                    for &(km, kr) in &pair_blocks {
                        let vm = &self.virt_pos_by_kap[&km];
                        let vr = &self.virt_pos_by_kap[&kr];
                        let nm = vm.len();
                        let nr = vr.len();
                        let mut mc = Mat::<f64>::zeros(nr, r_vv * nm);
                        let mut mr = Mat::<f64>::zeros(nm, nr * r_vv);
                        for im in 0..nm {
                            for ir in 0..nr {
                                let factors = (0..coul_vv.nrows())
                                    .map(|r| (coul_vv[(r, p_off)], 1.0))
                                    .chain((0..bpos_vv.nrows()).map(|r| (bpos_vv[(r, p_off)], 1.0)))
                                    .chain(
                                        (r_pos - r_rec_pos..r_pos)
                                            .map(|r| (b_vv_all[(r, p_off)], 1.0)),
                                    )
                                    .chain((0..neg.nrows()).map(|r| (neg[(r, p_off)], -1.0)))
                                    .chain(
                                        (rk - r_rec_neg..rk).map(|r| (b_vv_all[(r, p_off)], -1.0)),
                                    );
                                for (alpha, (val, sign)) in factors.enumerate() {
                                    mc[(ir, im * r_vv + alpha)] = val;
                                    mr[(im, ir + nr * alpha)] = sign * val;
                                }
                                p_off += 1;
                            }
                        }
                        col_map.insert((km, kr), mc);
                        row_map.insert((km, kr), mr);
                    }
                    (r_vv, col_map, row_map)
                })
                .collect();
            let mut ranks_vv = Vec::with_capacity(packed.len());
            let mut b_vv_col = Vec::with_capacity(packed.len());
            let mut b_vv_row = Vec::with_capacity(packed.len());
            for (rv, cm, rm) in packed {
                ranks_vv.push(rv);
                b_vv_col.push(cm);
                b_vv_row.push(rm);
            }
            VvPacked { ranks_vv, b_vv_col, b_vv_row }
        })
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

    /// Return this canonical `CoulombSpace` augmented with the signed two-body recoil operator
    /// (`Nonrelativistic` or `RelativisticShabaev`) at coupling `lambda = 1 / M_nuc_me`.
    pub fn with_recoil(
        mut self,
        df: &DiracFockAtom,
        mode: RecoilMode,
        lambda: f64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(lambda.is_finite(), "nonfinite recoil coupling");
        if mode == RecoilMode::None || lambda == 0.0 {
            self.signed_k1 = None;
            return Ok(self);
        }
        anyhow::ensure!(
            self.recoil_mode == RecoilMode::None,
            "cannot combine CoulombSpace::with_recoil with an existing positive-mass recoil channel"
        );
        let ch = crate::dcb::sms::build_signed_recoil_channel(df, &self, mode, lambda).ok_or_else(
            || anyhow::anyhow!("recoil requires canonical orbitals matching DiracFockAtom"),
        )?;
        self.with_signed_k1(Some(ch))?;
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
        let ch =
            if self.breit_mode == BreitMode::None { 2 * k } else { self.pair_channel(k, a, c) };
        let mut val = if self.breit_mode == BreitMode::None || ch == self.pair_channel(k, b, d) {
            match (self.b_factor_ch(ch, a, c), self.b_factor_ch(ch, b, d)) {
                (Some(u), Some(v)) => phase_int(k as i32) * signed_dot(self.rank_pos(ch), u, v),
                _ => 0.0,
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
        let k_lim = self.max_coulomb_multipole().max(usize::from(self.signed_k1.is_some()));
        let two_k_p1 = (2 * k + 1) as f64;
        for kp in self.two_leg_multipoles(a, b, d, c, k_lim) {
            if self.pair_channel(kp, a, d) != self.pair_channel(kp, b, c) {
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

    pub fn recoil_mode(&self) -> RecoilMode {
        self.recoil_mode
    }

    pub fn recoil_mass_me(&self) -> f64 {
        self.recoil_mass_me
    }

    pub fn breit_mode(&self) -> BreitMode {
        self.breit_mode
    }

    #[inline]
    pub(crate) fn pair_channel(&self, k: usize, p: usize, q: usize) -> usize {
        2 * k + (self.orbs[p].l + self.orbs[q].l + k) % 2
    }

    #[inline]
    pub(crate) fn pair_multipoles(&self, p: usize, q: usize) -> std::ops::RangeInclusive<usize> {
        let (p, q) = (&self.orbs[p], &self.orbs[q]);
        if self.breit_mode == BreitMode::None {
            p.l.abs_diff(q.l)..=p.l + q.l
        } else {
            j_multipoles(p, q)
        }
    }

    #[inline]
    pub(crate) fn two_leg_multipoles(
        &self,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        k_max: usize,
    ) -> std::ops::RangeInclusive<usize> {
        let ac = self.pair_multipoles(a, c);
        let bd = self.pair_multipoles(b, d);
        *ac.start().max(bd.start())..=(*ac.end().min(bd.end())).min(k_max)
    }

    #[inline]
    pub fn k_allowed(&self, k: usize, p: usize, q: usize) -> bool {
        self.b_factor_ch(self.pair_channel(k, p, q), p, q).is_some()
    }

    /// Positive-definite Coulomb-only low-rank factors at multipole `k`.
    ///
    /// Always excludes any signed Breit modes even on a Breit-enabled `CoulombSpace`, preserving
    /// the positive-dot-product contract for Coulomb-only screening and CI consumers (`sigma_inf`,
    /// `ci_mbpt`, perturbative `sigma_gaunt_2b_matrix`). Correlated signed-metric consumers use
    /// [`Self::b_factor_ch`].
    #[inline]
    pub fn b_factor(&self, k: usize, p: usize, q: usize) -> Option<&[f64]> {
        let rc = self.rank(k);
        if rc == 0 {
            return None;
        }
        let (op, oq) = (&self.orbs[p], &self.orbs[q]);
        if !(op.l + oq.l + k).is_multiple_of(2) || k < op.l.abs_diff(oq.l) || k > op.l + oq.l {
            return None;
        }
        self.b_factor_ch(2 * k, p, q).map(|v| &v[..rc])
    }

    #[inline]
    pub(crate) fn b_factor_ch(&self, ch: usize, p: usize, q: usize) -> Option<&[f64]> {
        self.b_tensors.get(ch)?.get(p * self.orbs.len() + q)?.as_deref()
    }

    /// Coulomb-only positive-definite rank at multipole `k`.
    #[inline]
    pub fn rank(&self, k: usize) -> usize {
        self.ranks_coul.get(2 * k).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn rank_pos(&self, ch: usize) -> usize {
        self.ranks_pos.get(ch).copied().unwrap_or(0)
    }

    #[inline]
    pub(crate) fn rank_ch(&self, ch: usize) -> usize {
        self.rank_pos(ch) + self.ranks_neg.get(ch).copied().unwrap_or(0)
    }

    pub(crate) fn channels(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.b_tensors.len()).filter(|&ch| self.rank_ch(ch) > 0)
    }

    /// Highest bare interaction multipole. Exchange recoupling can reach `k_max`.
    pub(crate) fn max_coulomb_multipole(&self) -> usize {
        self.b_tensors.len().saturating_sub(1) / 2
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
    pub(super) ranks_pos: Vec<usize>,
    pub(super) orbital_parity: Vec<usize>,
    pub(super) b_t1: Vec<Vec<Option<Vec<f64>>>>,
    pub(super) b_vv_col: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    pub(super) b_vv_row: Vec<BTreeMap<(i32, i32), Mat<f64>>>,
    pub(super) signed_k1: Option<crate::dcb::sms::SignedRankOneChannel>,
}

impl T1CoulombFactors {
    pub(crate) fn signed_k1(&self) -> Option<&crate::dcb::sms::SignedRankOneChannel> {
        self.signed_k1.as_ref()
    }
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
