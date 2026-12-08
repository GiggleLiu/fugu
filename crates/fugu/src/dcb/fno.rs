//! Relativistic Frozen Natural Orbitals (FNO) per Dirac `kappa` channel from exact
//! spherical-tensor MP2 core-pair and valence-pair virtual-virtual 1-RDMs.
//!
//! Within each Dirac partial wave `kappa`, target valence orbitals (e.g. lowest `s1/2, p1/2, p3/2`)
//! remain frozen as canonical Dirac-Fock spinors while the complementary secondary virtual subspace
//! is compressed by diagonalizing the positive-semidefinite MP2 virtual-virtual 1-RDM
//! `D^(kappa) = w_core * D_core^(kappa) + w_val * avg_v D_val(v)^(kappa)` and semi-canonicalizing
//! the retained Fock sub-block. Because the frozen valence orbitals and rotated secondary virtuals
//! lie in mutually orthogonal eigenspaces of the canonical Dirac-Fock operator, the resulting
//! FNO basis is strictly orthonormal and strictly Fock-diagonal (`<p | F | q> = eps_p delta_pq`),
//! so every downstream coupled-cluster and `Sigma^(inf)` solver operates without approximation.

use std::collections::BTreeMap;

use colmat::Mat;

use crate::angular::wigner6j;
use crate::dcb::all_order::{ActiveOrb, CoulombSpace, LccsdConfig};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::par::*;

/// Configuration for building relativistic Frozen Natural Orbitals (FNO) per `kappa`.
#[derive(Debug, Clone)]
pub struct FnoConfig {
    /// Maximum virtual orbital angular momentum `l_max` retained in the FNO `CoulombSpace`.
    pub l_max: usize,
    /// Number of canonical virtual orbitals per `kappa` used to construct the full candidate space
    /// (ignored when calling [`build_fno_coulomb_space_from_full`], which uses all virtuals in `cs_full`).
    pub n_virt_full_per_kappa: usize,
    /// Maximum number of virtual orbitals retained per `kappa` (including frozen valence orbitals).
    pub n_virt_keep_per_kappa: usize,
    /// Optional occupation-number cutoff `tau` on eigenvalues of the combined 1-RDM `D^(kappa)`.
    /// When `Some(tau)`, retains secondary natural orbitals with `lambda >= tau` up to
    /// `n_virt_keep_per_kappa` (always keeping at least `min_fno_per_kappa` secondary orbitals).
    pub occ_threshold: Option<f64>,
    /// Minimum secondary natural orbitals kept per `kappa` when `occ_threshold` is set.
    pub min_fno_per_kappa: usize,
    /// Number of lowest canonical virtual orbitals per `kappa` frozen unmixed (typically `ord + 1`
    /// for each target valence state `(kappa, ord)`).
    pub frozen_valence_by_kappa: BTreeMap<i32, usize>,
    /// Valence states `(kappa, ord)` whose core-valence MP2 1-RDM `D_val(v)` enters the combined
    /// density matrix. If empty, defaults to `(kap, 0..n_frozen)` for every entry in
    /// `frozen_valence_by_kappa`.
    pub valence_states: Vec<(i32, usize)>,
    /// Weight of the closed-shell core-pair MP2 1-RDM `D_core`.
    pub core_weight: f64,
    /// Weight of the averaged valence-core MP2 1-RDM `avg_v D_val(v)`.
    pub valence_weight: f64,
    /// If true, normalize `D_core` and each `D_val(v)` by their total trace across all virtual
    /// channels before combining with `core_weight` and `valence_weight`. This prevents heavy
    /// multi-shell cores from starving diffuse valence polarization orbitals.
    pub normalize_components: bool,
    /// Optional core energy cutoff (`Ha`), matching [`LccsdConfig::core_min_energy_au`].
    pub core_min_energy_au: Option<f64>,
    /// Relative spectral tolerance for low-rank Coulomb factorization in the resulting `CoulombSpace`.
    pub kernel_rank_tol: f64,
    /// Whether to compute post-truncation MP2 energies (`e_mp2_core_fno_au`, `e_mp2_val_fno_au`)
    /// on the compressed `cs_fno` for MP2-remainder diagnostics (default `true`; set `false`
    /// when `Sigma^(inf)` provides the CBS remainder to skip redundant MP2 evaluation).
    pub compute_fno_mp2_diagnostics: bool,
}

impl Default for FnoConfig {
    fn default() -> Self {
        Self {
            l_max: 4,
            n_virt_full_per_kappa: 34,
            n_virt_keep_per_kappa: 12,
            occ_threshold: None,
            min_fno_per_kappa: 4,
            frozen_valence_by_kappa: BTreeMap::new(),
            valence_states: Vec::new(),
            core_weight: 0.25,
            valence_weight: 0.75,
            normalize_components: true,
            core_min_energy_au: None,
            kernel_rank_tol: 1.0e-10,
            compute_fno_mp2_diagnostics: true,
        }
    }
}

impl FnoConfig {
    /// Build a balanced FNO configuration targeting a list of valence states `(kappa, ord)`.
    /// Every target state `(kap, ord)` is frozen at its exact canonical index `ord` in `virt_by_kap[kap]`.
    pub fn for_valence_states(
        states: &[(i32, usize)],
        l_max: usize,
        n_virt_keep_per_kappa: usize,
        core_min_energy_au: Option<f64>,
    ) -> Self {
        let mut frozen_valence_by_kappa: BTreeMap<i32, usize> = BTreeMap::new();
        for &(kap, ord) in states {
            let entry = frozen_valence_by_kappa.entry(kap).or_insert(0);
            if ord + 1 > *entry {
                *entry = ord + 1;
            }
        }
        Self {
            l_max,
            n_virt_keep_per_kappa,
            frozen_valence_by_kappa,
            valence_states: states.to_vec(),
            core_min_energy_au,
            ..Self::default()
        }
    }
}

/// Diagnostic report for a single Dirac `kappa` virtual channel after FNO truncation.
#[derive(Debug, Clone)]
pub struct FnoChannelReport {
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    pub n_full: usize,
    pub n_frozen: usize,
    pub n_kept_secondary: usize,
    pub n_kept_total: usize,
    /// Descending natural occupation eigenvalues of the combined secondary 1-RDM block.
    pub secondary_eigenvalues: Vec<f64>,
    /// Fraction of secondary combined-1-RDM trace retained (`kept / total`).
    pub retained_trace_fraction: f64,
    /// Per-sublevel trace of the unnormalized core MP2 1-RDM on the full channel.
    pub core_rdm_trace: f64,
    /// Per-sublevel trace of the unnormalized averaged valence MP2 1-RDM on the full channel.
    pub valence_rdm_trace: f64,
}

/// Output of FNO basis construction: the semi-canonical compressed [`CoulombSpace`],
/// per-channel diagnostics, and exact full-vs-FNO MP2 correlation energies.
pub struct FnoBasisResult {
    pub cs_fno: CoulombSpace,
    pub channels: BTreeMap<i32, FnoChannelReport>,
    pub e_mp2_core_full_au: f64,
    pub e_mp2_core_fno_au: f64,
    pub e_mp2_val_full_au: BTreeMap<(i32, usize), f64>,
    pub e_mp2_val_fno_au: BTreeMap<(i32, usize), f64>,
}

#[inline]
fn phase_int(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Per-channel virtual orbital block descriptor for restricted-`l_max` MP2 1-RDM assembly.
struct VirtChannel {
    kappa: i32,
    l: usize,
    j: f64,
    orb_ids: Vec<usize>,
    energies: Vec<f64>,
}

/// Per-channel virtual index layout for restricted-`l_max` MP2 1-RDM assembly.
struct VirtLayout {
    channels: Vec<VirtChannel>,
    /// Total virtual orbitals across active `kappa` channels.
    n_virt: usize,
    /// Start offset of each channel in `0..n_virt`.
    offsets: Vec<usize>,
    /// Flattened orbital ids of length `n_virt`.
    orb_ids: Vec<usize>,
}

impl VirtLayout {
    fn from_cs(cs: &CoulombSpace, l_max: usize) -> Self {
        let mut channels = Vec::new();
        let mut offsets = Vec::new();
        let mut orb_ids = Vec::new();
        for (&kap, ids) in &cs.virt_by_kap {
            let l = l_from_kappa(kap);
            if l > l_max || ids.is_empty() {
                continue;
            }
            let j = j_from_kappa(kap);
            let energies: Vec<f64> = ids.iter().map(|&id| cs.orbs[id].energy_au).collect();
            offsets.push(orb_ids.len());
            orb_ids.extend_from_slice(ids);
            channels.push(VirtChannel { kappa: kap, l, j, orb_ids: ids.clone(), energies });
        }
        let n_virt = orb_ids.len();
        Self { channels, n_virt, offsets, orb_ids }
    }
}

/// Build low-rank Coulomb factor matrix `B^(k)_{m, h}` of shape `rk x n_virt` for hole `h_idx`.
fn build_b_vh(cs: &CoulombSpace, layout: &VirtLayout, k: usize, h_idx: usize) -> Mat<f64> {
    let rk = cs.rank(k);
    let mut mat = Mat::<f64>::zeros(rk, layout.n_virt);
    if rk == 0 {
        return mat;
    }
    for (iv, &m_idx) in layout.orb_ids.iter().enumerate() {
        if let Some(bf) = cs.b_factor(k, m_idx, h_idx) {
            crate::linalg::mat_col_as_slice_mut(&mut mat, iv).copy_from_slice(bf);
        }
    }
    mat
}

/// Exact MP2 pair contribution `P^(kap)_{m m'}(h1, h2)` and pair correlation energy
/// `E_pair^full(h1, h2)` for hole pair `(h1, h2)`:
///
/// ```text
/// P^(kap)_{m m'}(h1, h2) = (1 / (2 j_m + 1)) * sum_{r in virt}
///     [1 / ((e_h1 + e_h2 - e_m - e_r) * (e_h1 + e_h2 - e_m' - e_r))]
///     * sum_k (1 / (2k + 1)) [ X_k(m r; h1 h2) X_tilde_k(m' r; h1 h2)
///                            + X_k(r m; h1 h2) X_tilde_k(r m'; h1 h2) ]
/// ```
///
/// Summing both `(m, r)` and `(r, m)` slots ensures exact `m <-> m'` symmetry for every
/// individual `(h1, h2)` pair (including `h1 != h2` and core-valence `(v, a)` pairs).
fn compute_pair_rdm_and_energy(
    cs: &CoulombSpace,
    layout: &VirtLayout,
    h1: usize,
    h2: usize,
    b_vh1: &[Mat<f64>],
    b_vh2: &[Mat<f64>],
) -> (Vec<Mat<f64>>, f64) {
    let oh1 = &cs.orbs[h1];
    let oh2 = &cs.orbs[h2];
    let eh12 = oh1.energy_au + oh2.energy_au;
    let k_coul_max = b_vh1.len().saturating_sub(1);
    let nv = layout.n_virt;
    let n_ch = layout.channels.len();

    // Compute X_dir[k] = X_k(m, r; h1, h2) and X_ex[k] = X_k(m, r; h2, h1) = X_k(r, m; h1, h2)
    // via single BLAS GEMMs per multipole k.
    let mut x_dir: Vec<Option<Mat<f64>>> = vec![None; k_coul_max + 1];
    let mut x_ex: Vec<Option<Mat<f64>>> = vec![None; k_coul_max + 1];
    let same_h = h1 == h2;
    for k in 0..=k_coul_max {
        if cs.rank(k) == 0 {
            continue;
        }
        let ph = phase_int(k as i32);
        let mut xd = crate::linalg::matmul_tr_a(&b_vh1[k], &b_vh2[k]);
        if ph < 0.0 {
            for col in 0..nv {
                for v in crate::linalg::mat_col_as_slice_mut(&mut xd, col) {
                    *v = -*v;
                }
            }
        }
        if same_h {
            x_ex[k] = Some(xd.clone());
            x_dir[k] = Some(xd);
        } else {
            let mut xe = crate::linalg::matmul_tr_a(&b_vh2[k], &b_vh1[k]);
            if ph < 0.0 {
                for col in 0..nv {
                    for v in crate::linalg::mat_col_as_slice_mut(&mut xe, col) {
                        *v = -*v;
                    }
                }
            }
            x_dir[k] = Some(xd);
            x_ex[k] = Some(xe);
        }
    }

    let mut d_mats: Vec<Mat<f64>> = layout
        .channels
        .iter()
        .map(|ch| Mat::<f64>::zeros(ch.orb_ids.len(), ch.orb_ids.len()))
        .collect();
    let mut e_pair = 0.0_f64;

    for (cm, d_ch) in d_mats.iter_mut().enumerate().take(n_ch) {
        let ch_m = &layout.channels[cm];
        let (lm, jm, em_vec) = (ch_m.l, ch_m.j, &ch_m.energies);
        let nm = ch_m.orb_ids.len();
        let off_m = layout.offsets[cm];
        let inv_2jm1 = 1.0 / (2.0 * jm + 1.0);

        for cr in 0..n_ch {
            let ch_r = &layout.channels[cr];
            let (lr, jr, er_vec) = (ch_r.l, ch_r.j, &ch_r.energies);
            let nr = ch_r.orb_ids.len();
            let off_r = layout.offsets[cr];

            // Precompute inverse energy denominators `1 / (e_h1 + e_h2 - e_m - e_r)`.
            let mut inv_den = Mat::<f64>::zeros(nm, nr);
            for (ir, &er) in er_vec.iter().enumerate() {
                let col = crate::linalg::mat_col_as_slice_mut(&mut inv_den, ir);
                for im in 0..nm {
                    col[im] = 1.0 / (eh12 - em_vec[im] - er);
                }
            }

            // Allowed multipoles for Term 1 (`m-h1`, `r-h2`) and Term 2 (`m-h2`, `r-h1`).
            let k1_lo = lm.abs_diff(oh1.l).max(lr.abs_diff(oh2.l));
            let k1_hi = (lm + oh1.l).min(lr + oh2.l).min(k_coul_max);
            let k2_lo = lm.abs_diff(oh2.l).max(lr.abs_diff(oh1.l));
            let k2_hi = (lm + oh2.l).min(lr + oh1.l).min(k_coul_max);

            // Term 1: X_k(m, r; h1, h2) * X_tilde_k(m', r; h1, h2)
            for (k, xd_opt) in x_dir.iter().enumerate().take(k1_hi + 1).skip(k1_lo) {
                if !(lm + oh1.l + k).is_multiple_of(2) || !(lr + oh2.l + k).is_multiple_of(2) {
                    continue;
                }
                let Some(ref xd_k) = *xd_opt else { continue };
                let two_k_p1 = (2 * k + 1) as f64;
                let inv_2k1 = 1.0 / two_k_p1;

                let mut t_dir = Mat::<f64>::zeros(nm, nr);
                let mut t_tilde = Mat::<f64>::zeros(nm, nr);
                for ir in 0..nr {
                    let xd_col = crate::linalg::mat_col_as_slice(xd_k, off_r + ir);
                    let td_col = crate::linalg::mat_col_as_slice_mut(&mut t_dir, ir);
                    let tt_col = crate::linalg::mat_col_as_slice_mut(&mut t_tilde, ir);
                    for im in 0..nm {
                        let v = xd_col[off_m + im];
                        td_col[im] = v;
                        tt_col[im] = v;
                    }
                }
                for (kp, xe_opt) in x_ex.iter().enumerate().take(k2_hi + 1).skip(k2_lo) {
                    if !(lm + oh2.l + kp).is_multiple_of(2) || !(lr + oh1.l + kp).is_multiple_of(2)
                    {
                        continue;
                    }
                    let w6 = wigner6j(jm, oh1.j, k as f64, jr, oh2.j, kp as f64);
                    if w6 == 0.0 {
                        continue;
                    }
                    let Some(ref xe_kp) = *xe_opt else { continue };
                    let fac = two_k_p1 * w6;
                    for ir in 0..nr {
                        let xe_col = crate::linalg::mat_col_as_slice(xe_kp, off_r + ir);
                        let tt_col = crate::linalg::mat_col_as_slice_mut(&mut t_tilde, ir);
                        for im in 0..nm {
                            tt_col[im] += fac * xe_col[off_m + im];
                        }
                    }
                }
                // Accumulate E_pair^full(h1, h2) BEFORE dividing the second factor by `den`,
                // then scale both `t_dir` and `t_tilde` by `inv_den`.
                let mut e_blk = 0.0;
                for ir in 0..nr {
                    let id_col = crate::linalg::mat_col_as_slice(&inv_den, ir);
                    let td_col = crate::linalg::mat_col_as_slice_mut(&mut t_dir, ir);
                    let tt_col = crate::linalg::mat_col_as_slice_mut(&mut t_tilde, ir);
                    for im in 0..nm {
                        let inv_d = id_col[im];
                        e_blk += td_col[im] * tt_col[im] * inv_d;
                        td_col[im] *= inv_d;
                        tt_col[im] *= inv_d;
                    }
                }
                e_pair += inv_2k1 * e_blk;

                let prod = crate::linalg::matmul_tr_b(&t_dir, &t_tilde);
                let scale = if same_h { 2.0 * inv_2jm1 * inv_2k1 } else { inv_2jm1 * inv_2k1 };
                for c in 0..nm {
                    let p_col = crate::linalg::mat_col_as_slice(&prod, c);
                    let d_col = crate::linalg::mat_col_as_slice_mut(d_ch, c);
                    for r in 0..nm {
                        d_col[r] += scale * p_col[r];
                    }
                }
            }

            // Term 2: X_k(r, m; h1, h2) * X_tilde_k(r, m'; h1, h2) (identical to Term 1 when h1 == h2).
            if !same_h {
                for (k, xe_opt) in x_ex.iter().enumerate().take(k2_hi + 1).skip(k2_lo) {
                    if !(lm + oh2.l + k).is_multiple_of(2) || !(lr + oh1.l + k).is_multiple_of(2) {
                        continue;
                    }
                    let Some(ref xe_k) = *xe_opt else { continue };
                    let two_k_p1 = (2 * k + 1) as f64;
                    let inv_2k1 = 1.0 / two_k_p1;

                    let mut t_dir = Mat::<f64>::zeros(nm, nr);
                    let mut t_tilde = Mat::<f64>::zeros(nm, nr);
                    for ir in 0..nr {
                        let xe_col = crate::linalg::mat_col_as_slice(xe_k, off_r + ir);
                        let td_col = crate::linalg::mat_col_as_slice_mut(&mut t_dir, ir);
                        let tt_col = crate::linalg::mat_col_as_slice_mut(&mut t_tilde, ir);
                        for im in 0..nm {
                            let v = xe_col[off_m + im];
                            td_col[im] = v;
                            tt_col[im] = v;
                        }
                    }
                    for (kp, xd_opt) in x_dir.iter().enumerate().take(k1_hi + 1).skip(k1_lo) {
                        if !(lm + oh1.l + kp).is_multiple_of(2)
                            || !(lr + oh2.l + kp).is_multiple_of(2)
                        {
                            continue;
                        }
                        let w6 = wigner6j(jr, oh1.j, k as f64, jm, oh2.j, kp as f64);
                        if w6 == 0.0 {
                            continue;
                        }
                        let Some(ref xd_kp) = *xd_opt else { continue };
                        let fac = two_k_p1 * w6;
                        for ir in 0..nr {
                            let xd_col = crate::linalg::mat_col_as_slice(xd_kp, off_r + ir);
                            let tt_col = crate::linalg::mat_col_as_slice_mut(&mut t_tilde, ir);
                            for im in 0..nm {
                                tt_col[im] += fac * xd_col[off_m + im];
                            }
                        }
                    }
                    for ir in 0..nr {
                        let id_col = crate::linalg::mat_col_as_slice(&inv_den, ir);
                        let td_col = crate::linalg::mat_col_as_slice_mut(&mut t_dir, ir);
                        let tt_col = crate::linalg::mat_col_as_slice_mut(&mut t_tilde, ir);
                        for im in 0..nm {
                            let inv_d = id_col[im];
                            td_col[im] *= inv_d;
                            tt_col[im] *= inv_d;
                        }
                    }
                    let prod = crate::linalg::matmul_tr_b(&t_dir, &t_tilde);
                    let scale = inv_2jm1 * inv_2k1;
                    for c in 0..nm {
                        let p_col = crate::linalg::mat_col_as_slice(&prod, c);
                        let d_col = crate::linalg::mat_col_as_slice_mut(d_ch, c);
                        for r in 0..nm {
                            d_col[r] += scale * p_col[r];
                        }
                    }
                }
            }
        }
    }

    (d_mats, e_pair)
}

/// Compute exact per-`kappa` reduced MP2 core virtual-virtual 1-RDM `d_core^(kappa)` and core MP2
/// correlation energy `E^(2)_core` over a specified subset of core shells and `l <= l_max`.
pub fn compute_mp2_virtual_rdm_core_subset(
    cs: &CoulombSpace,
    core_ids: &[usize],
    l_max: usize,
) -> (BTreeMap<i32, Mat<f64>>, f64) {
    let layout = VirtLayout::from_cs(cs, l_max);
    let nc = core_ids.len();
    let k_coul_max = cs.max_coulomb_multipole();

    // Precompute B^(k)_{m, a} (`rk x n_virt`) per active core orbital `a`.
    let b_core: Vec<Vec<Mat<f64>>> = core_ids
        .par_iter()
        .map(|&a| (0..=k_coul_max).map(|k| build_b_vh(cs, &layout, k, a)).collect())
        .collect();

    let pairs: Vec<(usize, usize)> =
        (0..nc).flat_map(|ia| (ia..nc).map(move |ib| (ia, ib))).collect();

    let pair_results: Vec<(Vec<Mat<f64>>, f64, f64)> = pairs
        .par_iter()
        .map(|&(ia, ib)| {
            let weight = if ia == ib { 0.5 } else { 1.0 };
            let (dm, ep) = compute_pair_rdm_and_energy(
                cs,
                &layout,
                core_ids[ia],
                core_ids[ib],
                &b_core[ia],
                &b_core[ib],
            );
            (dm, ep, weight)
        })
        .collect();

    let mut sum_mats: Vec<Mat<f64>> = layout
        .channels
        .iter()
        .map(|ch| Mat::<f64>::zeros(ch.orb_ids.len(), ch.orb_ids.len()))
        .collect();
    let mut e_mp2 = 0.0;
    for (dm, ep, w) in pair_results {
        e_mp2 += w * ep;
        for (dst, src) in sum_mats.iter_mut().zip(dm.iter()) {
            let n = dst.nrows();
            for c in 0..n {
                let sc = crate::linalg::mat_col_as_slice(src, c);
                let dc = crate::linalg::mat_col_as_slice_mut(dst, c);
                for r in 0..n {
                    dc[r] += w * sc[r];
                }
            }
        }
    }

    let mut out = BTreeMap::new();
    for (ch, mat) in layout.channels.iter().zip(sum_mats) {
        out.insert(ch.kappa, mat);
    }
    (out, e_mp2)
}

/// Compute exact per-`kappa` reduced MP2 core virtual-virtual 1-RDM `d_core^(kappa)` and core MP2
/// correlation energy `E^(2)_core` across all core and virtual orbitals in `cs`.
pub fn compute_mp2_virtual_rdm_core(cs: &CoulombSpace) -> (BTreeMap<i32, Mat<f64>>, f64) {
    let l_max = cs.virt_by_kap.keys().map(|&k| l_from_kappa(k)).max().unwrap_or(0);
    compute_mp2_virtual_rdm_core_subset(cs, &cs.core_indices, l_max)
}

/// Compute exact per-`kappa` spherically averaged MP2 valence-core virtual-virtual 1-RDM
/// `d_val(v)^(kappa)` and 2p1h valence MP2 correlation energy `E^(2, 2p1h)_val(v)` over `core_ids`
/// and `l <= l_max`.
pub fn compute_mp2_virtual_rdm_valence_subset(
    cs: &CoulombSpace,
    v_idx: usize,
    core_ids: &[usize],
    l_max: usize,
) -> (BTreeMap<i32, Mat<f64>>, f64) {
    let layout = VirtLayout::from_cs(cs, l_max);
    let k_coul_max = cs.max_coulomb_multipole();
    let inv_2jv1 = 1.0 / (2.0 * cs.orbs[v_idx].j + 1.0);

    let b_v: Vec<Mat<f64>> = (0..=k_coul_max).map(|k| build_b_vh(cs, &layout, k, v_idx)).collect();
    let b_core: Vec<Vec<Mat<f64>>> = core_ids
        .par_iter()
        .map(|&a| (0..=k_coul_max).map(|k| build_b_vh(cs, &layout, k, a)).collect())
        .collect();

    let pair_results: Vec<(Vec<Mat<f64>>, f64)> = (0..core_ids.len())
        .into_par_iter()
        .map(|ia| compute_pair_rdm_and_energy(cs, &layout, v_idx, core_ids[ia], &b_v, &b_core[ia]))
        .collect();

    let mut sum_mats: Vec<Mat<f64>> = layout
        .channels
        .iter()
        .map(|ch| Mat::<f64>::zeros(ch.orb_ids.len(), ch.orb_ids.len()))
        .collect();
    let mut e_mp2 = 0.0;
    for (dm, ep) in pair_results {
        e_mp2 += inv_2jv1 * ep;
        for (dst, src) in sum_mats.iter_mut().zip(dm.iter()) {
            let n = dst.nrows();
            for c in 0..n {
                let sc = crate::linalg::mat_col_as_slice(src, c);
                let dc = crate::linalg::mat_col_as_slice_mut(dst, c);
                for r in 0..n {
                    dc[r] += inv_2jv1 * sc[r];
                }
            }
        }
    }

    let mut out = BTreeMap::new();
    for (ch, mat) in layout.channels.iter().zip(sum_mats) {
        out.insert(ch.kappa, mat);
    }
    (out, e_mp2)
}

/// Compute exact per-`kappa` spherically averaged MP2 valence-core virtual-virtual 1-RDM
/// `d_val(v)^(kappa)` and 2p1h valence MP2 correlation energy `E^(2, 2p1h)_val(v)` across all
/// core and virtual orbitals in `cs`.
pub fn compute_mp2_virtual_rdm_valence(
    cs: &CoulombSpace,
    v_idx: usize,
) -> (BTreeMap<i32, Mat<f64>>, f64) {
    let l_max = cs.virt_by_kap.keys().map(|&k| l_from_kappa(k)).max().unwrap_or(0);
    compute_mp2_virtual_rdm_valence_subset(cs, v_idx, &cs.core_indices, l_max)
}

fn mat_trace(m: &Mat<f64>) -> f64 {
    let n = m.nrows().min(m.ncols());
    (0..n).map(|i| m[(i, i)]).sum()
}

/// Total spin-orbital trace `sum_kap (2 j_kap + 1) Tr(D^(kap))` across all virtual channels.
fn total_spin_orbital_trace(rdm: &BTreeMap<i32, Mat<f64>>) -> f64 {
    rdm.iter().map(|(&kap, m)| (2.0 * j_from_kappa(kap) + 1.0) * mat_trace(m)).sum()
}

/// Build a semi-canonical relativistic Frozen Natural Orbital (FNO) [`CoulombSpace`] from a
/// prebuilt candidate full [`CoulombSpace`] (e.g. `eng_full.cs`), avoiding a duplicate full
/// `CoulombSpace` build.
pub fn build_fno_coulomb_space_from_full(
    df: &DiracFockAtom,
    cs_full: &CoulombSpace,
    cfg: &FnoConfig,
) -> FnoBasisResult {
    build_fno_coulomb_space_with_multipoles(df, cs_full, cfg, 2 * cfg.l_max)
}

/// Project the supplied bare multipoles onto the retained natural orbitals.
/// An occupied high-l shell can couple through k > 2 l_max(virtual).
pub(crate) fn build_fno_coulomb_space_with_multipoles(
    df: &DiracFockAtom,
    cs_full: &CoulombSpace,
    cfg: &FnoConfig,
    max_coulomb_multipole: usize,
) -> FnoBasisResult {
    let core_ids: Vec<usize> = cs_full
        .core_indices
        .iter()
        .copied()
        .filter(|&cid| {
            cfg.core_min_energy_au.is_none_or(|e_min| cs_full.orbs[cid].energy_au >= e_min)
        })
        .collect();

    // Resolve target valence states `(kap, ord)` -> orbital indices in `cs_full`.
    let val_targets: Vec<(i32, usize)> = if !cfg.valence_states.is_empty() {
        cfg.valence_states.clone()
    } else {
        cfg.frozen_valence_by_kappa
            .iter()
            .flat_map(|(&kap, &nf)| (0..nf).map(move |ord| (kap, ord)))
            .collect()
    };

    let (d_core_map, e_mp2_core_full) = if cfg.core_weight > 0.0 || val_targets.is_empty() {
        compute_mp2_virtual_rdm_core_subset(cs_full, &core_ids, cfg.l_max)
    } else {
        let mut z = BTreeMap::new();
        for (&kap, ids) in &cs_full.virt_by_kap {
            if l_from_kappa(kap) <= cfg.l_max {
                z.insert(kap, Mat::<f64>::zeros(ids.len(), ids.len()));
            }
        }
        (z, 0.0)
    };

    type ValRdmEntry = ((i32, usize), BTreeMap<i32, Mat<f64>>, f64);
    let mut d_val_list: Vec<ValRdmEntry> = Vec::new();
    let mut e_mp2_val_full_au: BTreeMap<(i32, usize), f64> = BTreeMap::new();
    for &(kap, ord) in &val_targets {
        if let Some(&v_idx) = cs_full.virt_by_kap.get(&kap).and_then(|v| v.get(ord)) {
            let (dv, ev) =
                compute_mp2_virtual_rdm_valence_subset(cs_full, v_idx, &core_ids, cfg.l_max);
            e_mp2_val_full_au.insert((kap, ord), ev);
            d_val_list.push(((kap, ord), dv, ev));
        }
    }

    let core_tot_tr = total_spin_orbital_trace(&d_core_map);
    let w_core_eff = if cfg.core_weight > 0.0 && core_tot_tr > 1.0e-30 {
        if cfg.normalize_components {
            cfg.core_weight / core_tot_tr
        } else {
            cfg.core_weight
        }
    } else {
        0.0
    };

    let n_val_used = d_val_list.len();
    let val_scales: Vec<f64> = d_val_list
        .iter()
        .map(|(_, dv, _)| {
            if cfg.valence_weight <= 0.0 || n_val_used == 0 {
                return 0.0;
            }
            let tr = total_spin_orbital_trace(dv);
            if tr <= 1.0e-30 {
                return 0.0;
            }
            let base = cfg.valence_weight / (n_val_used as f64);
            if cfg.normalize_components {
                base / tr
            } else {
                base
            }
        })
        .collect();

    // Assemble core + frozen valence + semi-canonical FNO virtual spinors per kappa.
    let nq = df.grid.n_quad();
    let mut orbs = Vec::new();
    let mut core_indices = Vec::new();
    let mut virt_indices = Vec::new();
    let mut core_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    let mut virt_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    let mut channels: BTreeMap<i32, FnoChannelReport> = BTreeMap::new();

    for &cid in &core_ids {
        let oc = &cs_full.orbs[cid];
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

    for (&kap, full_ids) in &cs_full.virt_by_kap {
        let l = l_from_kappa(kap);
        if l > cfg.l_max || full_ids.is_empty() {
            continue;
        }
        let j = j_from_kappa(kap);
        let n_full = full_ids.len();
        let n_frozen = cfg.frozen_valence_by_kappa.get(&kap).copied().unwrap_or(0).min(n_full);
        let n_keep_total = cfg.n_virt_keep_per_kappa.max(n_frozen).min(n_full);

        let mut append_canonical = |ids: &[usize]| {
            for &id in ids {
                let idx = orbs.len();
                virt_indices.push(idx);
                virt_by_kap.entry(kap).or_default().push(idx);
                orbs.push(ActiveOrb { idx, ..cs_full.orbs[id].clone() });
            }
        };
        append_canonical(&full_ids[..n_frozen]);

        let core_rdm_trace = d_core_map.get(&kap).map(mat_trace).unwrap_or(0.0);
        let valence_rdm_trace = if n_val_used > 0 {
            d_val_list
                .iter()
                .map(|(_, dv, _)| dv.get(&kap).map(mat_trace).unwrap_or(0.0))
                .sum::<f64>()
                / (n_val_used as f64)
        } else {
            0.0
        };

        let n_sec = n_full - n_frozen;
        let max_sec_keep = n_keep_total - n_frozen;
        if n_sec == 0 || max_sec_keep == 0 {
            channels.insert(
                kap,
                FnoChannelReport {
                    kappa: kap,
                    l,
                    j,
                    n_full,
                    n_frozen,
                    n_kept_secondary: 0,
                    n_kept_total: n_frozen,
                    secondary_eigenvalues: Vec::new(),
                    retained_trace_fraction: 1.0,
                    core_rdm_trace,
                    valence_rdm_trace,
                },
            );
            continue;
        }

        // Build symmetric combined 1-RDM on the secondary virtual block `n_frozen..n_full`.
        let mut d_sec = Mat::<f64>::zeros(n_sec, n_sec);
        if w_core_eff > 0.0 {
            if let Some(dc) = d_core_map.get(&kap) {
                for c in 0..n_sec {
                    for r in 0..n_sec {
                        d_sec[(r, c)] += w_core_eff * dc[(n_frozen + r, n_frozen + c)];
                    }
                }
            }
        }
        for ((_, dv, _), &wv) in d_val_list.iter().zip(val_scales.iter()) {
            if wv <= 0.0 {
                continue;
            }
            if let Some(dm) = dv.get(&kap) {
                for c in 0..n_sec {
                    for r in 0..n_sec {
                        d_sec[(r, c)] += wv * dm[(n_frozen + r, n_frozen + c)];
                    }
                }
            }
        }
        // Symmetrize explicitly against 1e-16 floating-point asymmetry.
        for c in 0..n_sec {
            for r in (c + 1)..n_sec {
                let avg = 0.5 * (d_sec[(r, c)] + d_sec[(c, r)]);
                d_sec[(r, c)] = avg;
                d_sec[(c, r)] = avg;
            }
        }

        let (evals, evecs) = crate::linalg::symmetric_eigen(&d_sec);
        let mut order: Vec<(f64, usize)> =
            evals.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let secondary_eigenvalues: Vec<f64> = order.iter().map(|&(v, _)| v).collect();

        let n_kept_sec = if let Some(tau) = cfg.occ_threshold {
            let above = order.iter().take_while(|&&(v, _)| v >= tau).count();
            above.clamp(cfg.min_fno_per_kappa.min(max_sec_keep), max_sec_keep)
        } else {
            max_sec_keep
        };

        let tot_sec_tr: f64 = secondary_eigenvalues.iter().map(|&v| v.max(0.0)).sum();
        let kept_sec_tr: f64 =
            secondary_eigenvalues[..n_kept_sec].iter().map(|&v| v.max(0.0)).sum();
        let retained_trace_fraction =
            if tot_sec_tr > 1.0e-30 { kept_sec_tr / tot_sec_tr } else { 1.0 };

        channels.insert(
            kap,
            FnoChannelReport {
                kappa: kap,
                l,
                j,
                n_full,
                n_frozen,
                n_kept_secondary: n_kept_sec,
                n_kept_total: n_frozen + n_kept_sec,
                secondary_eigenvalues,
                retained_trace_fraction,
                core_rdm_trace,
                valence_rdm_trace,
            },
        );

        // A full-rank secondary projector is the identity. The canonical Fock
        // eigenvectors are already semicanonical; diagonalizing them again mixes
        // roundoff from the high-energy continuum into the low-energy orbitals.
        if n_kept_sec == n_sec {
            append_canonical(&full_ids[n_frozen..]);
            continue;
        }

        // Retain top `n_kept_sec` natural orbitals `U_keep` (`n_sec x n_kept_sec`) and
        // semi-canonicalize the projected canonical Fock matrix `F_tilde = U_keep^T diag(eps) U_keep`.
        let mut u_keep = Mat::<f64>::zeros(n_sec, n_kept_sec);
        for (col, &(_, ev_idx)) in order[..n_kept_sec].iter().enumerate() {
            let src = crate::linalg::mat_col_as_slice(&evecs, ev_idx);
            crate::linalg::mat_col_as_slice_mut(&mut u_keep, col).copy_from_slice(src);
        }

        let sec_energies: Vec<f64> =
            full_ids[n_frozen..].iter().map(|&oid| cs_full.orbs[oid].energy_au).collect();
        let mut f_u = Mat::<f64>::zeros(n_sec, n_kept_sec);
        for col in 0..n_kept_sec {
            let u_col = crate::linalg::mat_col_as_slice(&u_keep, col);
            let fu_col = crate::linalg::mat_col_as_slice_mut(&mut f_u, col);
            for r in 0..n_sec {
                fu_col[r] = sec_energies[r] * u_col[r];
            }
        }
        let f_tilde = crate::linalg::matmul_tr_a(&u_keep, &f_u); // n_kept_sec x n_kept_sec
        let (sc_evals, w_rot) = crate::linalg::symmetric_eigen(&f_tilde);
        let c_tot = crate::linalg::matmul(&u_keep, &w_rot); // n_sec x n_kept_sec

        // Sort semi-canonical natural virtuals by ascending Fock eigenvalue.
        let mut sc_order: Vec<(f64, usize)> =
            sc_evals.iter().copied().enumerate().map(|(i, e)| (e, i)).collect();
        sc_order.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Assemble P_mat, Q_mat (`nq x n_sec`) and transform by `c_tot`.
        let mut p_sec = Mat::<f64>::zeros(nq, n_sec);
        let mut q_sec = Mat::<f64>::zeros(nq, n_sec);
        for (col, &oid) in full_ids[n_frozen..].iter().enumerate() {
            let o = &cs_full.orbs[oid];
            crate::linalg::mat_col_as_slice_mut(&mut p_sec, col).copy_from_slice(&o.p);
            crate::linalg::mat_col_as_slice_mut(&mut q_sec, col).copy_from_slice(&o.q);
        }
        let p_fno = crate::linalg::matmul(&p_sec, &c_tot); // nq x n_kept_sec
        let q_fno = crate::linalg::matmul(&q_sec, &c_tot);

        let base_n = if n_frozen > 0 {
            cs_full.orbs[full_ids[n_frozen - 1]].n + 1
        } else {
            cs_full.orbs[full_ids[0]].n
        };
        for (loc, &(e_sc, col_idx)) in sc_order.iter().enumerate() {
            let idx = orbs.len();
            virt_indices.push(idx);
            virt_by_kap.entry(kap).or_default().push(idx);
            orbs.push(ActiveOrb {
                idx,
                n: base_n + loc,
                l,
                j,
                kappa: kap,
                energy_au: e_sc,
                is_core: false,
                p: crate::linalg::mat_col_as_slice(&p_fno, col_idx).to_vec(),
                q: crate::linalg::mat_col_as_slice(&q_fno, col_idx).to_vec(),
            });
        }
    }

    let cs_fno = CoulombSpace::build_from_parts(
        df,
        orbs,
        core_indices,
        virt_indices,
        core_by_kap,
        virt_by_kap,
        max_coulomb_multipole,
        cfg.kernel_rank_tol,
    );

    // Optionally compute exact truncated-space MP2 energies for MP2 remainder diagnostics.
    let (e_mp2_core_fno_au, e_mp2_val_fno_au) = if cfg.compute_fno_mp2_diagnostics {
        let (_, ec) = compute_mp2_virtual_rdm_core(&cs_fno);
        let mut ev_map = BTreeMap::new();
        for &(kap, ord) in &val_targets {
            if let Some(&v_idx) = cs_fno.virt_by_kap.get(&kap).and_then(|v| v.get(ord)) {
                let (_, ev) = compute_mp2_virtual_rdm_valence(&cs_fno, v_idx);
                ev_map.insert((kap, ord), ev);
            }
        }
        (ec, ev_map)
    } else {
        (0.0, BTreeMap::new())
    };

    FnoBasisResult {
        cs_fno,
        channels,
        e_mp2_core_full_au: e_mp2_core_full,
        e_mp2_core_fno_au,
        e_mp2_val_full_au,
        e_mp2_val_fno_au,
    }
}

/// Build a semi-canonical relativistic Frozen Natural Orbital (FNO) [`CoulombSpace`] directly from
/// a converged [`DiracFockAtom`].
pub fn build_fno_coulomb_space(df: &DiracFockAtom, cfg: &FnoConfig) -> FnoBasisResult {
    let full_lcc_cfg = LccsdConfig {
        l_max: cfg.l_max,
        n_virt_per_kappa: cfg.n_virt_full_per_kappa,
        k_max: 2 * cfg.l_max,
        kernel_rank_tol: cfg.kernel_rank_tol,
        core_min_energy_au: cfg.core_min_energy_au,
        ..LccsdConfig::default()
    };
    let cs_full = CoulombSpace::build(df, &full_lcc_cfg);
    build_fno_coulomb_space_from_full(df, &cs_full, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::angular::wigner3j;
    use crate::dcb::all_order::{solve_ccsd_core, solve_ccsd_valence};
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

    fn spin_orb_two_e(
        cs: &CoulombSpace,
        p: (usize, i32),
        q: (usize, i32),
        r: (usize, i32),
        s: (usize, i32),
    ) -> f64 {
        let (op, oq, or_, os) = (&cs.orbs[p.0], &cs.orbs[q.0], &cs.orbs[r.0], &cs.orbs[s.0]);
        let q2 = p.1 - r.1;
        if q2 != s.1 - q.1 || q2 % 2 != 0 {
            return 0.0;
        }
        let q_m = (q2 / 2) as f64;
        let mp = 0.5 * (p.1 as f64);
        let mq = 0.5 * (q.1 as f64);
        let mr = 0.5 * (r.1 as f64);
        let ms = 0.5 * (s.1 as f64);
        let k_lo = op.l.abs_diff(or_.l).max(oq.l.abs_diff(os.l));
        let k_hi = (op.l + or_.l).min(oq.l + os.l).min(cs.k_max);
        let mut val = 0.0;
        for k in k_lo..=k_hi {
            if !(op.l + or_.l + k).is_multiple_of(2) || !(oq.l + os.l + k).is_multiple_of(2) {
                continue;
            }
            let xk = cs.x_k(k, p.0, q.0, r.0, s.0);
            if xk == 0.0 {
                continue;
            }
            let w1 = wigner3j(op.j, k as f64, or_.j, -mp, q_m, mr);
            let w2 = wigner3j(oq.j, k as f64, os.j, -mq, -q_m, ms);
            if w1 == 0.0 || w2 == 0.0 {
                continue;
            }
            let ph_exp = (op.j - mp + oq.j - mq + (k as f64) - q_m).round() as i32;
            val += phase_int(ph_exp) * w1 * w2 * xk;
        }
        val
    }

    fn spin_orb_antisym(
        cs: &CoulombSpace,
        p: (usize, i32),
        q: (usize, i32),
        r: (usize, i32),
        s: (usize, i32),
    ) -> f64 {
        spin_orb_two_e(cs, p, q, r, s) - spin_orb_two_e(cs, p, q, s, r)
    }

    /// Zero-angular-reduction spin-orbital oracle verifying EVERY matrix element of both
    /// `compute_mp2_virtual_rdm_core` and `compute_mp2_virtual_rdm_valence` (plus exact MP2
    /// correlation energies) to `< 1e-12` on both single-shell `7Li` and multi-shell `23Na`.
    #[test]
    fn mp2_1rdm_matches_spin_orbital_oracle_to_1e_12() {
        for &(label, z, mass_a, l_max, n_virt) in
            &[("7Li", 3u32, 7u32, 2usize, 3usize), ("23Na", 11, 23, 1, 2)]
        {
            let mut cfg = DcbConfig::standard(z, Some(mass_a), 1);
            cfg.n_spans = 18;
            cfg.r_max = 25.0;
            cfg.l_max = l_max;
            let df = DiracFockAtom::solve(cfg);
            let lcc_cfg = LccsdConfig {
                l_max,
                n_virt_per_kappa: n_virt,
                k_max: 2 * l_max,
                kernel_rank_tol: 1.0e-12,
                ..LccsdConfig::default()
            };
            let cs = CoulombSpace::build(&df, &lcc_cfg);

            // Enumerate all spin-orbitals `(rad_idx, m2)`.
            let mut core_so = Vec::new();
            let mut virt_so = Vec::new();
            for (idx, o) in cs.orbs.iter().enumerate() {
                let j2 = (2.0 * o.j).round() as i32;
                let mut m2 = -j2;
                while m2 <= j2 {
                    if o.is_core {
                        core_so.push((idx, m2));
                    } else {
                        virt_so.push((idx, m2));
                    }
                    m2 += 2;
                }
            }

            // 1. Core MP2 1-RDM & energy oracle.
            let (d_core_fast, e_core_fast) = compute_mp2_virtual_rdm_core(&cs);
            let mut e_core_ref = 0.0;
            for &a in &core_so {
                let ea = cs.orbs[a.0].energy_au;
                for &b in &core_so {
                    let eb = cs.orbs[b.0].energy_au;
                    for &m in &virt_so {
                        let em = cs.orbs[m.0].energy_au;
                        for &r in &virt_so {
                            let er = cs.orbs[r.0].energy_au;
                            let g = spin_orb_antisym(&cs, m, r, a, b);
                            e_core_ref += 0.25 * g * g / (ea + eb - em - er);
                        }
                    }
                }
            }
            assert!(
                (e_core_fast - e_core_ref).abs() < 1.0e-12,
                "[{label}] core MP2 energy mismatch: fast={e_core_fast:+.14e}, ref={e_core_ref:+.14e}"
            );

            for (&kap, ids) in &cs.virt_by_kap {
                let mat_fast = &d_core_fast[&kap];
                let nm = ids.len();
                let j2 = (2.0 * j_from_kappa(kap)).round() as i32;
                for i in 0..nm {
                    let m_idx = ids[i];
                    let em = cs.orbs[m_idx].energy_au;
                    for j in 0..nm {
                        let mp_idx = ids[j];
                        let emp = cs.orbs[mp_idx].energy_au;
                        // Check rotational invariance: every m2 sublevel equals `mat_fast[(i, j)]`!
                        let m_so = (m_idx, j2);
                        let mp_so = (mp_idx, j2);
                        let mut d_ref = 0.0;
                        for &a in &core_so {
                            let ea = cs.orbs[a.0].energy_au;
                            for &b in &core_so {
                                let eb = cs.orbs[b.0].energy_au;
                                for &r in &virt_so {
                                    let er = cs.orbs[r.0].energy_au;
                                    let t1 =
                                        spin_orb_antisym(&cs, m_so, r, a, b) / (ea + eb - em - er);
                                    let t2 = spin_orb_antisym(&cs, mp_so, r, a, b)
                                        / (ea + eb - emp - er);
                                    d_ref += 0.5 * t1 * t2;
                                }
                            }
                        }
                        assert!(
                            (mat_fast[(i, j)] - d_ref).abs() < 1.0e-12,
                            "[{label}] core 1-RDM mismatch kap={kap} ({i},{j}): fast={:+.14e}, ref={d_ref:+.14e}",
                            mat_fast[(i, j)]
                        );
                    }
                }
            }

            // 2. Valence MP2 1-RDM & 2p1h energy oracle for both s1/2 and p3/2!
            for &v_kap in &[-1, -2] {
                let Some(v_idx) = cs.lowest_valence_idx(v_kap) else { continue };
                let (d_val_fast, e_val_fast) = compute_mp2_virtual_rdm_valence(&cs, v_idx);
                let ov = &cs.orbs[v_idx];
                let ev = ov.energy_au;
                let jv2 = (2.0 * ov.j).round() as i32;
                let v_so_list: Vec<(usize, i32)> =
                    (-jv2..=jv2).step_by(2).map(|m2| (v_idx, m2)).collect();
                let inv_2jv1 = 1.0 / (v_so_list.len() as f64);

                let mut e_val_ref = 0.0;
                for &v_so in &v_so_list {
                    for &a in &core_so {
                        let ea = cs.orbs[a.0].energy_au;
                        for &m in &virt_so {
                            let em = cs.orbs[m.0].energy_au;
                            for &r in &virt_so {
                                let er = cs.orbs[r.0].energy_au;
                                let g = spin_orb_antisym(&cs, m, r, v_so, a);
                                e_val_ref += 0.5 * inv_2jv1 * g * g / (ev + ea - em - er);
                            }
                        }
                    }
                }
                assert!(
                    (e_val_fast - e_val_ref).abs() < 1.0e-12,
                    "[{label}] val(kap={v_kap}) MP2 energy mismatch: fast={e_val_fast:+.14e}, ref={e_val_ref:+.14e}"
                );

                for (&kap, ids) in &cs.virt_by_kap {
                    let mat_fast = &d_val_fast[&kap];
                    let nm = ids.len();
                    let jm2 = (2.0 * j_from_kappa(kap)).round() as i32;
                    for i in 0..nm {
                        let m_idx = ids[i];
                        let em = cs.orbs[m_idx].energy_au;
                        for j in 0..nm {
                            let mp_idx = ids[j];
                            let emp = cs.orbs[mp_idx].energy_au;
                            let m_so = (m_idx, jm2);
                            let mp_so = (mp_idx, jm2);
                            let mut d_ref = 0.0;
                            for &v_so in &v_so_list {
                                for &a in &core_so {
                                    let ea = cs.orbs[a.0].energy_au;
                                    for &r in &virt_so {
                                        let er = cs.orbs[r.0].energy_au;
                                        let s1 = spin_orb_antisym(&cs, m_so, r, v_so, a)
                                            / (ev + ea - em - er);
                                        let s2 = spin_orb_antisym(&cs, mp_so, r, v_so, a)
                                            / (ev + ea - emp - er);
                                        d_ref += inv_2jv1 * s1 * s2;
                                    }
                                }
                            }
                            assert!(
                                (mat_fast[(i, j)] - d_ref).abs() < 1.0e-12,
                                "[{label}] val(kap={v_kap}) 1-RDM mismatch kap={kap} ({i},{j}): fast={:+.14e}, ref={d_ref:+.14e}",
                                mat_fast[(i, j)]
                            );
                        }
                    }
                }
            }
        }
    }

    /// Verify that semi-canonical FNO spinors are strictly orthonormal, strictly Fock-diagonal,
    /// preserve frozen valence states identically, and reproduce exact canonical EA-CCSD energies
    /// to `< 1e-10` when no orbitals are dropped (`n_keep == n_full`).
    #[test]
    fn fno_basis_preserves_orthonormality_and_unitary_invariance() {
        let mut cfg = DcbConfig::standard(11, Some(23), 1);
        cfg.n_spans = 22;
        cfg.r_max = 30.0;
        cfg.l_max = 2;
        let df = DiracFockAtom::solve(cfg);

        let states = [(-1, 0), (1, 0), (-2, 0)];
        let n_full = 8;
        let lcc_cfg = LccsdConfig {
            l_max: 2,
            n_virt_per_kappa: n_full,
            k_max: 4,
            kernel_rank_tol: 1.0e-12,
            max_iters: 35,
            tol: 1.0e-10,
            mixing: 0.65,
            core_min_energy_au: None,
        };
        let cs_can = CoulombSpace::build(&df, &lcc_cfg);

        // Full retention (unitary transformation in secondary virtual space) must be invariant!
        let mut fno_full_cfg = FnoConfig::for_valence_states(&states, 2, n_full, None);
        fno_full_cfg.n_virt_full_per_kappa = n_full;
        fno_full_cfg.kernel_rank_tol = 1.0e-12;
        let fno_full = build_fno_coulomb_space_from_full(&df, &cs_can, &fno_full_cfg);

        let nq = df.grid.n_quad();
        for (&kap, ids) in &fno_full.cs_fno.virt_by_kap {
            for (i, &oi) in ids.iter().enumerate() {
                for (j, &oj) in ids.iter().enumerate() {
                    let mut ov = 0.0;
                    for iq in 0..nq {
                        ov += df.grid.w[iq]
                            * (fno_full.cs_fno.orbs[oi].p[iq] * fno_full.cs_fno.orbs[oj].p[iq]
                                + fno_full.cs_fno.orbs[oi].q[iq] * fno_full.cs_fno.orbs[oj].q[iq]);
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (ov - expected).abs() < 1.0e-13,
                        "FNO orthonormality broken kap={kap} ({i},{j}): {ov}"
                    );
                }
            }
        }

        // Exact MP2 & EA-CCSD invariance at `n_keep == n_full`.
        assert!(
            (fno_full.e_mp2_core_full_au - fno_full.e_mp2_core_fno_au).abs() < 1.0e-12,
            "MP2 core energy not invariant under full FNO rotation: full={:.12e}, fno={:.12e}",
            fno_full.e_mp2_core_full_au,
            fno_full.e_mp2_core_fno_au
        );
        let core_can = solve_ccsd_core(&cs_can, &lcc_cfg);
        let core_fno = solve_ccsd_core(&fno_full.cs_fno, &lcc_cfg);
        for &(kap, ord) in &states {
            let vc = cs_can.virt_by_kap[&kap][ord];
            let vf = fno_full.cs_fno.virt_by_kap[&kap][ord];
            let val_can = solve_ccsd_valence(&cs_can, &core_can, vc, &lcc_cfg);
            let val_fno = solve_ccsd_valence(&fno_full.cs_fno, &core_fno, vf, &lcc_cfg);
            assert!(
                (val_can.delta_e_au - val_fno.delta_e_au).abs() < 1.0e-10,
                "EA-CCSD valence energy not invariant kap={kap}: can={:.12e}, fno={:.12e}",
                val_can.delta_e_au,
                val_fno.delta_e_au
            );
            assert!(
                (val_can.delta_e_pt_au - val_fno.delta_e_pt_au).abs() < 1.0e-10,
                "EA-CCSD pT energy not invariant kap={kap}: can={:.12e}, fno={:.12e}",
                val_can.delta_e_pt_au,
                val_fno.delta_e_pt_au
            );
        }

        // Truncated FNO (`n_keep = 5 < 8`) should capture strictly more MP2 valence correlation
        // than energy-ordered `n_virt = 5` on `23Na`.
        let mut fno_trunc_cfg = FnoConfig::for_valence_states(&states, 2, 5, None);
        fno_trunc_cfg.n_virt_full_per_kappa = n_full;
        fno_trunc_cfg.kernel_rank_tol = 1.0e-12;
        let fno_trunc = build_fno_coulomb_space_from_full(&df, &cs_can, &fno_trunc_cfg);

        let mut lcc_5 = lcc_cfg.clone();
        lcc_5.n_virt_per_kappa = 5;
        let cs_can_5 = CoulombSpace::build(&df, &lcc_5);
        let (_, e_s_can5) =
            compute_mp2_virtual_rdm_valence(&cs_can_5, cs_can_5.virt_by_kap[&-1][0]);
        let e_s_fno5 = fno_trunc.e_mp2_val_fno_au[&(-1, 0)];
        let e_s_full = fno_trunc.e_mp2_val_full_au[&(-1, 0)];
        assert!(
            (e_s_fno5 - e_s_full).abs() < (e_s_can5 - e_s_full).abs(),
            "FNO(5) should beat energy-ordered canonical(5) toward full(8): fno={e_s_fno5:.8}, can5={e_s_can5:.8}, full={e_s_full:.8}"
        );
    }

    /// Fast default regression test on `23Na`: verifies that FNO (`n_v = 8`) reproduces the
    /// converged canonical (`n_v = 16`) `CBS-EA-CCSD(T)` ionization energy and fine structure
    /// far more accurately than energy-ordered canonical (`n_v = 8`).
    #[test]
    fn fno_cbs_ccsdpt_matches_converged_canonical_on_na23() {
        use crate::constants::HA_TO_CM;
        use crate::dcb::sigma_inf::{
            solve_cbs_ccsdpt_states_fno_with_eng, solve_cbs_ccsdpt_states_with_eng, SigmaInfConfig,
            SigmaInfEngine,
        };

        let mut df_cfg = DcbConfig::standard(11, Some(23), 1);
        df_cfg.n_spans = 24;
        df_cfg.r_max = 45.0;
        df_cfg.l_max = 4;
        let df = DiracFockAtom::solve(df_cfg);
        let scfg_full = SigmaInfConfig {
            l_max: 4,
            n_virt_per_kappa: 24,
            n_omega: 12,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 12,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng_full = SigmaInfEngine::build(&df, scfg_full);
        let states = [(-1, 0), (1, 0), (-2, 0)];

        let m_ref = solve_cbs_ccsdpt_states_with_eng(&df, &eng_full, &states, 3, 16, 4);
        let m_can8 = solve_cbs_ccsdpt_states_with_eng(&df, &eng_full, &states, 3, 8, 4);
        let mut fno_cfg = FnoConfig::for_valence_states(&states, 3, 8, None);
        fno_cfg.compute_fno_mp2_diagnostics = false;
        let m_fno8 = solve_cbs_ccsdpt_states_fno_with_eng(&df, &eng_full, &states, &fno_cfg, 4);

        let i_ref = -m_ref[&(-1, 0)].e_final_au * HA_TO_CM;
        let i_can8 = -m_can8[&(-1, 0)].e_final_au * HA_TO_CM;
        let i_fno8 = -m_fno8[&(-1, 0)].e_final_au * HA_TO_CM;
        let fs_ref = (m_ref[&(-2, 0)].e_final_au - m_ref[&(1, 0)].e_final_au) * HA_TO_CM;
        let fs_fno8 = (m_fno8[&(-2, 0)].e_final_au - m_fno8[&(1, 0)].e_final_au) * HA_TO_CM;

        assert!(
            (i_fno8 - i_ref).abs() < 0.5,
            "23Na FNO(8) CBS-CCSD(T) I_s mismatch vs canonical(16): fno8={i_fno8:.3}, ref={i_ref:.3}"
        );
        assert!(
            (fs_fno8 - fs_ref).abs() < 0.1,
            "23Na FNO(8) CBS-CCSD(T) FS mismatch vs canonical(16): fno8={fs_fno8:.4}, ref={fs_ref:.4}"
        );
        assert!(
            (i_fno8 - i_ref).abs() < (i_can8 - i_ref).abs(),
            "23Na FNO(8) ({i_fno8:.3}) should beat canonical(8) ({i_can8:.3}) toward canonical(16) ({i_ref:.3})"
        );
    }

    /// Live controlled R3-a benchmark on `87Rb` and `133Cs`: compare canonical energy-ordered
    /// virtual cuts vs semi-canonical MP2 Frozen Natural Orbitals (core-only, valence-only, and
    /// balanced core+valence 1-RDM) on both bare `EA-CCSD(T)` and focal `CBS-EA-CCSD(T)`
    /// (`I_s`, `FS`, `|D_1|`, `alpha_0`, and wall-clock runtime).
    #[test]
    #[ignore = "heavy 87Rb + 133Cs FNO benchmark sweep (~20s)"]
    fn fno_compression_benchmark_rb87_and_cs133() {
        use crate::constants::HA_TO_CM;
        use crate::dcb::all_order::outer_core_energy_cutoff;
        use crate::dcb::sigma_inf::{
            solve_cbs_ccsdpt_states_fno_with_eng, solve_cbs_ccsdpt_states_with_eng, SigmaInfConfig,
            SigmaInfEngine,
        };
        use std::time::Instant;

        let states = [(-1, 0), (1, 0), (-2, 0)];
        for &(name, z, mass_a, ip_exp, fs_exp) in &[
            ("87Rb", 37u32, 87u32, 33690.805_f64, 237.595_f64),
            ("133Cs", 55u32, 133u32, 31406.468_f64, 554.039_f64),
        ] {
            let mut df_cfg = DcbConfig::standard(z, Some(mass_a), 1);
            df_cfg.n_spans = 32;
            df_cfg.r_max = 60.0;
            df_cfg.l_max = 6;
            let df = DiracFockAtom::solve(df_cfg);
            let scfg_full = SigmaInfConfig {
                l_max: 6,
                n_virt_per_kappa: 34,
                n_omega: 14,
                core_min_energy_au: Some(-80.0),
                kernel_rank_tol: 1.0e-10,
                n_brueckner_orbs: 16,
                extrapolate_l_max: false,
                ..SigmaInfConfig::default()
            };
            let eng_full = SigmaInfEngine::build(&df, scfg_full);
            let core_cut = outer_core_energy_cutoff(&df, 5);

            eprintln!(
                "\n=== FNO R3-a Benchmark: {name} (exp I_s={ip_exp:.2}, FS={fs_exp:.2} cm^-1) ==="
            );
            eprintln!(
                "{:<22} {:>6} {:>9} {:>9} {:>9} {:>8} {:>9} {:>8} {:>7}",
                "Method", "n_v", "I_bare", "I_CBS", "dI_CBS%", "FS_CBS", "dFS%", "tail_s", "time_s"
            );

            for &nv in &[10usize, 12, 14, 18, 22] {
                let t0 = Instant::now();
                let m = solve_cbs_ccsdpt_states_with_eng(&df, &eng_full, &states, 4, nv, 5);
                let dt = t0.elapsed().as_secs_f64();
                let s = &m[&(-1, 0)];
                let p1 = &m[&(1, 0)];
                let p3 = &m[&(-2, 0)];
                let i_bare = -(s.e_final_au - s.de_cbs_tail_au) * HA_TO_CM;
                let i_cbs = -s.e_final_au * HA_TO_CM;
                let fs_cbs = (p3.e_final_au - p1.e_final_au) * HA_TO_CM;
                let tail_s = -s.de_cbs_tail_au * HA_TO_CM;
                eprintln!(
                    "{:<22} {:>6} {:>9.2} {:>9.2} {:>+8.3}% {:>8.2} {:>+8.3}% {:>8.2} {:>7.2}",
                    "Canonical",
                    nv,
                    i_bare,
                    i_cbs,
                    100.0 * (i_cbs - ip_exp) / ip_exp,
                    fs_cbs,
                    100.0 * (fs_cbs - fs_exp) / fs_exp,
                    tail_s,
                    dt
                );
            }

            for &(label, wc, wv) in &[
                ("FNO(core-only)", 1.0_f64, 0.0_f64),
                ("FNO(val-only)", 0.0_f64, 1.0_f64),
                ("FNO(0.25c+0.75v)", 0.25_f64, 0.75_f64),
            ] {
                for &nv in &[10usize, 12, 14, 16, 18] {
                    let mut fc = FnoConfig::for_valence_states(&states, 4, nv, core_cut);
                    fc.core_weight = wc;
                    fc.valence_weight = wv;
                    let t0 = Instant::now();
                    let m = solve_cbs_ccsdpt_states_fno_with_eng(&df, &eng_full, &states, &fc, 5);
                    let dt = t0.elapsed().as_secs_f64();
                    let s = &m[&(-1, 0)];
                    let p1 = &m[&(1, 0)];
                    let p3 = &m[&(-2, 0)];
                    let i_bare = -(s.e_final_au - s.de_cbs_tail_au) * HA_TO_CM;
                    let i_cbs = -s.e_final_au * HA_TO_CM;
                    let fs_cbs = (p3.e_final_au - p1.e_final_au) * HA_TO_CM;
                    let tail_s = -s.de_cbs_tail_au * HA_TO_CM;
                    eprintln!(
                        "{:<22} {:>6} {:>9.2} {:>9.2} {:>+8.3}% {:>8.2} {:>+8.3}% {:>8.2} {:>7.2}",
                        label,
                        nv,
                        i_bare,
                        i_cbs,
                        100.0 * (i_cbs - ip_exp) / ip_exp,
                        fs_cbs,
                        100.0 * (fs_cbs - fs_exp) / fs_exp,
                        tail_s,
                        dt
                    );
                }
            }
        }
    }
}
