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
    /// Optional per-angular-momentum cap overriding `n_virt_keep_per_kappa` for specific `l` values
    /// (e.g. a hierarchical partial-wave pyramid `l <= 2: 6, l = 3: 4, l = 4: 2`).
    pub max_virt_keep_by_l: BTreeMap<usize, usize>,
    /// Optional occupation-number cutoff `tau` on eigenvalues of the combined 1-RDM `D^(kappa)`.
    /// When `Some(tau)`, retains secondary natural orbitals with `lambda >= tau` up to
    /// `n_virt_keep_per_kappa` (always keeping at least `min_fno_per_kappa` secondary orbitals).
    pub occ_threshold: Option<f64>,
    /// Minimum secondary natural orbitals kept per `kappa` when `occ_threshold` is set.
    pub min_fno_per_kappa: usize,
    /// Minimum secondary natural orbitals kept per `kappa` beyond `n_frozen` even when
    /// `n_frozen` approaches or exceeds `n_virt_keep_per_kappa` (default `0`).
    pub min_secondary_per_kappa: usize,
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
    /// Optional per-`kappa` property-response virtual 1-RDMs (e.g. first-order M1/E2 hyperfine
    /// response) added to the FNO density matrix so short-range property virtuals are retained.
    pub extra_virtual_rdms: Vec<(f64, BTreeMap<i32, Mat<f64>>)>,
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
            max_virt_keep_by_l: BTreeMap::new(),
            occ_threshold: None,
            min_fno_per_kappa: 4,
            min_secondary_per_kappa: 0,
            frozen_valence_by_kappa: BTreeMap::new(),
            valence_states: Vec::new(),
            core_weight: 0.25,
            valence_weight: 0.75,
            extra_virtual_rdms: Vec::new(),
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

/// Build per-`kappa` first-order response virtual 1-RDMs `(D_core, D_val)` for a Hermitian
/// one-body operator `reduced[p*n + q] = ⟨p‖O‖q⟩` on the secondary virtual block `n_frozen..nv`.
///
/// Each channel's secondary block is normalized to unit spin-orbital trace so strong contact
/// channels (e.g. `S1/2`) and frozen orbitals cannot starve `P`/`D` channels during FNO selection.
pub fn operator_response_virtual_rdms(
    cs: &CoulombSpace,
    reduced: &[f64],
    val_targets: &[(i32, usize)],
    frozen_by_kap: &BTreeMap<i32, usize>,
) -> (BTreeMap<i32, Mat<f64>>, BTreeMap<i32, Mat<f64>>) {
    let n_orbs = cs.orbs.len();
    let mut d_core: BTreeMap<i32, Mat<f64>> = BTreeMap::new();
    let mut d_val: BTreeMap<i32, Mat<f64>> = BTreeMap::new();

    for (&kap, v_ids) in &cs.virt_by_kap {
        let nv = v_ids.len();
        if nv == 0 {
            continue;
        }
        let nf = frozen_by_kap.get(&kap).copied().unwrap_or(0).min(nv);
        let deg = 2.0 * j_from_kappa(kap) + 1.0;
        let mut mc = Mat::<f64>::zeros(nv, nv);
        let mut mv = Mat::<f64>::zeros(nv, nv);

        for &c in &cs.core_indices {
            let ec = cs.orbs[c].energy_au;
            let inv_2jc1 = 1.0 / (2.0 * cs.orbs[c].j + 1.0);
            let mut u = vec![0.0; nv];
            let mut norm2 = 0.0;
            for ia in nf..nv {
                let a = v_ids[ia];
                let mat_el = reduced[a * n_orbs + c];
                if mat_el != 0.0 {
                    let val = mat_el / (ec - cs.orbs[a].energy_au);
                    u[ia] = val;
                    norm2 += val * val;
                }
            }
            if norm2 > 0.0 {
                for b in nf..nv {
                    for a in nf..nv {
                        mc[(a, b)] += inv_2jc1 * u[a] * u[b];
                    }
                }
            }
        }
        let tr_c: f64 = (nf..nv).map(|i| mc[(i, i)]).sum();
        if tr_c > 1.0e-30 {
            let s = 1.0 / (tr_c * deg);
            for b in nf..nv {
                for a in nf..nv {
                    mc[(a, b)] *= s;
                }
            }
        }

        for &(tkap, tord) in val_targets {
            let Some(&v) = cs.virt_by_kap.get(&tkap).and_then(|ids| ids.get(tord)) else {
                continue;
            };
            let ev = cs.orbs[v].energy_au;
            let inv_2jv1 = 1.0 / (2.0 * cs.orbs[v].j + 1.0);
            let mut u = vec![0.0; nv];
            let mut norm2 = 0.0;
            for ia in nf..nv {
                let a = v_ids[ia];
                let mat_el = reduced[a * n_orbs + v];
                if mat_el != 0.0 {
                    let de = ev - cs.orbs[a].energy_au;
                    if de.abs() > 1.0e-8 {
                        let val = mat_el / de;
                        u[ia] = val;
                        norm2 += val * val;
                    }
                }
            }
            if norm2 > 0.0 {
                for b in nf..nv {
                    for a in nf..nv {
                        mv[(a, b)] += inv_2jv1 * u[a] * u[b];
                    }
                }
            }
        }
        let tr_v: f64 = (nf..nv).map(|i| mv[(i, i)]).sum();
        if tr_v > 1.0e-30 {
            let s = 1.0 / (tr_v * deg);
            for b in nf..nv {
                for a in nf..nv {
                    mv[(a, b)] *= s;
                }
            }
        }

        d_core.insert(kap, mc);
        d_val.insert(kap, mv);
    }
    (d_core, d_val)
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
#[doc(hidden)]
pub fn build_fno_coulomb_space_with_multipoles(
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

    let extra_scales: Vec<f64> = cfg
        .extra_virtual_rdms
        .iter()
        .map(|(w, dm)| {
            if *w <= 0.0 {
                return 0.0;
            }
            let tr = total_spin_orbital_trace(dm);
            if tr <= 1.0e-30 {
                return 0.0;
            }
            if cfg.normalize_components {
                *w / tr
            } else {
                *w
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

    // When occupation-number truncation (`occ_threshold`) is active, precompute per-kappa
    // secondary eigenvalue counts and synchronize spin-orbit doublets `(l - 1/2, l + 1/2)` to
    // the same retained total count so `3P` fine-structure splittings and intercombination E1
    // amplitudes never suffer artificial `j = l - 1/2` vs `j = l + 1/2` truncation asymmetry.
    struct PrecomputedFnoChannel {
        evecs: Mat<f64>,
        order: Vec<(f64, usize)>,
    }
    let mut synced_sec_keep: BTreeMap<i32, usize> = BTreeMap::new();
    let mut precomputed_eig: BTreeMap<i32, PrecomputedFnoChannel> = BTreeMap::new();
    for (&kap, full_ids) in &cs_full.virt_by_kap {
        let l = l_from_kappa(kap);
        if l > cfg.l_max || full_ids.is_empty() {
            continue;
        }
        let n_full = full_ids.len();
        let n_frozen = cfg.frozen_valence_by_kappa.get(&kap).copied().unwrap_or(0).min(n_full);
        let cap_l = cfg.max_virt_keep_by_l.get(&l).copied().unwrap_or(cfg.n_virt_keep_per_kappa);
        let n_keep_total =
            cap_l.max(n_frozen.saturating_add(cfg.min_secondary_per_kappa)).min(n_full);
        let n_sec = n_full - n_frozen;
        let max_sec_keep = n_keep_total - n_frozen;
        if n_sec == 0 || max_sec_keep == 0 {
            synced_sec_keep.insert(kap, 0);
            continue;
        }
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
        for ((_, de), &we) in cfg.extra_virtual_rdms.iter().zip(extra_scales.iter()) {
            if we <= 0.0 {
                continue;
            }
            if let Some(dm) = de.get(&kap) {
                for c in 0..n_sec {
                    for r in 0..n_sec {
                        d_sec[(r, c)] += we * dm[(n_frozen + r, n_frozen + c)];
                    }
                }
            }
        }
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
        let n_kept_sec = if let Some(tau) = cfg.occ_threshold {
            let above = order.iter().take_while(|&&(v, _)| v >= tau).count();
            let min_sec = cfg.min_fno_per_kappa.max(cfg.min_secondary_per_kappa).min(max_sec_keep);
            above.clamp(min_sec, max_sec_keep)
        } else {
            max_sec_keep
        };
        synced_sec_keep.insert(kap, n_kept_sec);
        precomputed_eig.insert(kap, PrecomputedFnoChannel { evecs, order });
    }
    if cfg.occ_threshold.is_some() {
        let mut max_total_by_l: BTreeMap<usize, usize> = BTreeMap::new();
        for (&kap, &n_sec_keep) in &synced_sec_keep {
            let l = l_from_kappa(kap);
            let n_full = cs_full.virt_by_kap[&kap].len();
            let n_frozen = cfg.frozen_valence_by_kappa.get(&kap).copied().unwrap_or(0).min(n_full);
            let entry = max_total_by_l.entry(l).or_insert(0);
            *entry = (*entry).max(n_frozen + n_sec_keep);
        }
        for (&kap, n_sec_keep) in &mut synced_sec_keep {
            let l = l_from_kappa(kap);
            let n_full = cs_full.virt_by_kap[&kap].len();
            let n_frozen = cfg.frozen_valence_by_kappa.get(&kap).copied().unwrap_or(0).min(n_full);
            let cap_l =
                cfg.max_virt_keep_by_l.get(&l).copied().unwrap_or(cfg.n_virt_keep_per_kappa);
            let max_sec_keep =
                cap_l.max(n_frozen.saturating_add(cfg.min_secondary_per_kappa)).min(n_full)
                    - n_frozen;
            let want = max_total_by_l[&l].saturating_sub(n_frozen);
            *n_sec_keep = want.min(max_sec_keep);
        }
    }

    for (&kap, full_ids) in &cs_full.virt_by_kap {
        let l = l_from_kappa(kap);
        if l > cfg.l_max || full_ids.is_empty() {
            continue;
        }
        let j = j_from_kappa(kap);
        let n_full = full_ids.len();
        let n_frozen = cfg.frozen_valence_by_kappa.get(&kap).copied().unwrap_or(0).min(n_full);
        let cap_l = cfg.max_virt_keep_by_l.get(&l).copied().unwrap_or(cfg.n_virt_keep_per_kappa);
        let n_keep_total =
            cap_l.max(n_frozen.saturating_add(cfg.min_secondary_per_kappa)).min(n_full);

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

        let PrecomputedFnoChannel { evecs, order } =
            precomputed_eig.remove(&kap).expect("precomputed FNO eigen");
        let secondary_eigenvalues: Vec<f64> = order.iter().map(|&(v, _)| v).collect();
        let n_kept_sec = synced_sec_keep[&kap];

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

/// Compute the state-averaged bare two-valence (`2p` CI) virtual-virtual 1-RDM per Dirac `kappa`
/// across the lowest divalent sectors (`J=0e, 0o, 1o [x2], 2o, 2e [x2]`) in `cs`.
///
/// Returned blocks are per-`m_j`-sublevel (`1 / (2j + 1)`), symmetric, and positive-semidefinite,
/// matching the convention of [`FnoConfig::extra_virtual_rdms`]. Passing this RDM alongside core
/// and core-valence MP2 1-RDMs yields a unified semi-canonical natural-orbital basis capturing
/// both diffuse neutral valence relaxation (`ns^2, nsnp, nsnd`) and compact core correlation.
pub fn compute_valence_2p_ci_virtual_rdm(cs: &CoulombSpace) -> BTreeMap<i32, Mat<f64>> {
    let mut local = vec![0usize; cs.orbs.len()];
    let mut rdm: BTreeMap<i32, Mat<f64>> = BTreeMap::new();
    let mut ci_virts = Vec::new();
    // Bound + low-lying diffuse virtuals (first 8 per kappa, up to l <= 3) fully span
    // valence-valence 2p relaxation while keeping every 2p CI matrix tiny (< 400 x 400, < 0.1 s).
    const MAX_CI_VIRT_PER_KAP: usize = 8;
    for (&kap, ids) in &cs.virt_by_kap {
        for (pos, &id) in ids.iter().enumerate() {
            local[id] = pos;
        }
        if l_from_kappa(kap) <= 3 {
            ci_virts.extend(ids.iter().take(MAX_CI_VIRT_PER_KAP).copied());
        }
        rdm.insert(kap, Mat::zeros(ids.len(), ids.len()));
    }
    let racah = crate::dcb::ip_ccsd::Recoupling::new(cs);
    let sectors = [
        (0usize, 0usize, 1usize),
        (0, 1, 1),
        (1, 1, 2),
        (2, 1, 1),
        (2, 0, 2),
        (1, 0, 2),
        (3, 0, 1),
    ];

    let mut total_deg = 0.0_f64;
    for (j_tot, par, nroots) in sectors {
        let jf = j_tot as f64;
        let mut pairs = Vec::new();
        for (ia, &a) in ci_virts.iter().enumerate() {
            for &b in &ci_virts[ia..] {
                let (oa, ob) = (&cs.orbs[a], &cs.orbs[b]);
                if (oa.l + ob.l) % 2 != par
                    || jf < (oa.j - ob.j).abs() - 1e-9
                    || jf > oa.j + ob.j + 1e-9
                {
                    continue;
                }
                if a == b && !j_tot.is_multiple_of(2) {
                    continue;
                }
                pairs.push(crate::dcb::cc::dea::DeaPair { a, b });
            }
        }
        let np = pairs.len();
        if np == 0 {
            continue;
        }
        let (_, evecs) =
            crate::dcb::cc::dea::bare_2p_ci_eigenstates_with(cs, &racah, &pairs, j_tot);
        let k_roots = nroots.min(np);
        // Weight each state by its exact magnetic degeneracy `(2 J + 1)` so complete fine-structure
        // multiplets (`3P_{0,1,2} + 1P_1`, `3D_{1,2,3} + 1D_2`) receive identical per-`m_j` weight
        // across `j = l - 1/2` and `j = l + 1/2` with zero artificial spin-orbit basis breaking.
        let w_state = (2 * j_tot + 1) as f64;
        total_deg += (k_roots as f64) * w_state;
        for root in 0..k_roots {
            let mut by_spec: BTreeMap<(usize, i32), Vec<(usize, f64)>> = BTreeMap::new();
            for (p_idx, &pair) in pairs.iter().enumerate() {
                let (a, b) = (pair.a, pair.b);
                let amp = evecs[(p_idx, root)];
                if amp.abs() < 1e-14 {
                    continue;
                }
                if a == b {
                    let kap = cs.orbs[a].kappa;
                    by_spec
                        .entry((a, kap))
                        .or_default()
                        .push((local[a], amp * std::f64::consts::SQRT_2));
                } else {
                    let ka = cs.orbs[a].kappa;
                    let kb = cs.orbs[b].kappa;
                    let swap = if (((cs.orbs[a].j + cs.orbs[b].j).round() as usize) - j_tot)
                        .is_multiple_of(2)
                    {
                        -1.0
                    } else {
                        1.0
                    };
                    by_spec.entry((b, ka)).or_default().push((local[a], amp));
                    by_spec.entry((a, kb)).or_default().push((local[b], amp * swap));
                }
            }
            for ((_, kap), list) in by_spec {
                let scale = w_state / (2.0 * j_from_kappa(kap) + 1.0);
                let m = rdm.get_mut(&kap).unwrap();
                for &(i, ci) in &list {
                    for &(j, cj) in &list {
                        m[(i, j)] += scale * ci * cj;
                    }
                }
            }
        }
    }
    if total_deg > 0.0 {
        let inv = 1.0 / total_deg;
        for m in rdm.values_mut() {
            let n = m.nrows();
            for c in 0..n {
                for r in 0..n {
                    m[(r, c)] *= inv;
                }
            }
        }
    }
    rdm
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

/// Exact bare Goldstone MP2 core-hole basis-set remainder (`CBS - FNO`) for every active core
/// orbital in a truncated FNO `CoulombSpace`:
/// - `delta_2p1h_removal_au[c]`: `eps`-independent `2p1h` pair-correlation shift (`> 0`, raises IP)
///   including the asymptotic `1 / (l + 1/2)^4` partial-wave increment tail above `l_cbs`
///   (whose omitted sum decays as `L^{-3}`).
/// - `poles_2h1p_cbs[c]` / `poles_2h1p_fno[c]`: exact (or Möbius-Lanczos-Stieltjes compressed to
///   `<= 24` nodes, certified to `< 1e-13` for both `Sigma` and `-Sigma'`) positive-weight poles
///   `(e_pole, weight)` for the `eps_T`-dependent `2h1p` relaxation remainder (`< 0`, lowers IP),
///   vanishing identically as `FNO -> CBS`.
#[derive(Debug, Clone)]
pub(crate) struct CoreHoleMp2CbsRemainder {
    /// Keyed by `(n, kappa)` of each active core orbital.
    pub(crate) delta_2p1h_removal_au: BTreeMap<(usize, i32), f64>,
    poles_2h1p_cbs: BTreeMap<(usize, i32), Vec<(f64, f64)>>,
    poles_2h1p_fno: BTreeMap<(usize, i32), Vec<(f64, f64)>>,
}

/// Compress a positive-weight Stieltjes pole list `sum_p w_p / (eps - e_p)` (`w_p >= 0`, `e_p`
/// bounded below by `e_min`) to at most `24` exact Gauss-Christoffel poles via Möbius-shifted
/// symmetric Lanczos (`u_p = 1 / (e_p - sigma)` in `(0, 2]`), certified to `< 1e-13` relative
/// error for both `f(eps)` and `-f'(eps)` across `[e_min - 500, e_min - 0.1]`.
fn compress_stieltjes_poles(raw: Vec<(f64, f64)>) -> Vec<(f64, f64)> {
    const MAX_NODES: usize = 24;
    if raw.len() <= MAX_NODES
        || raw.iter().any(|&(e, w)| !e.is_finite() || !w.is_finite() || w < 0.0)
    {
        return raw;
    }
    let active: Vec<(f64, f64)> = raw.iter().copied().filter(|&(_, w)| w > 0.0).collect();
    if active.len() <= MAX_NODES {
        return active;
    }
    let e_min = active.iter().map(|&(e, _)| e).fold(f64::INFINITY, f64::min);
    let sigma = e_min - 0.5;
    let n = active.len();
    let mut u = Vec::with_capacity(n);
    let mut wt = Vec::with_capacity(n);
    let mut w_tot = 0.0_f64;
    for &(e, w) in &active {
        let ui = 1.0 / (e - sigma);
        let wi = w * ui;
        u.push(ui);
        wt.push(wi);
        w_tot += wi;
    }
    if !(w_tot > 0.0 && w_tot.is_finite()) {
        return raw;
    }

    let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(MAX_NODES);
    let mut q0 = Vec::with_capacity(n);
    for &wi in &wt {
        q0.push((wi / w_tot).sqrt());
    }
    q_basis.push(q0);
    let mut alphas = Vec::with_capacity(MAX_NODES);
    let mut betas = Vec::with_capacity(MAX_NODES);
    let mut r = vec![0.0_f64; n];
    for step in 0..MAX_NODES {
        let qk = &q_basis[step];
        let mut alpha = 0.0_f64;
        for i in 0..n {
            let v = u[i] * qk[i];
            r[i] = v;
            alpha += qk[i] * v;
        }
        alphas.push(alpha);
        if step + 1 == MAX_NODES {
            break;
        }
        // Two passes of modified Gram-Schmidt against all previous Lanczos vectors.
        for _ in 0..2 {
            for qj in &q_basis {
                let mut dot = 0.0_f64;
                for i in 0..n {
                    dot += qj[i] * r[i];
                }
                for i in 0..n {
                    r[i] -= dot * qj[i];
                }
            }
        }
        let beta = r.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if !beta.is_finite() || beta <= 1e-14 {
            break;
        }
        betas.push(beta);
        q_basis.push(r.iter().map(|&x| x / beta).collect());
    }
    let m = alphas.len();
    let mut tri = Mat::<f64>::zeros(m, m);
    for i in 0..m {
        tri[(i, i)] = alphas[i];
        if i < betas.len() {
            tri[(i, i + 1)] = betas[i];
            tri[(i + 1, i)] = betas[i];
        }
    }
    let (evals, evecs) = crate::linalg::symmetric_eigen(&tri);
    let mut compressed = Vec::with_capacity(m);
    for (k, &uk) in evals.iter().enumerate() {
        if !(uk > 0.0 && uk.is_finite()) {
            return raw;
        }
        let c0 = evecs[(0, k)];
        let vk = w_tot * c0 * c0;
        if vk > 0.0 {
            compressed.push((sigma + 1.0 / uk, vk / uk));
        }
    }
    let eval_sum = |list: &[(f64, f64)], eps: f64| -> (f64, f64) {
        let (mut s, mut ds) = (0.0, 0.0);
        for &(ep, w) in list {
            let inv = 1.0 / (eps - ep);
            let t = w * inv;
            s += t;
            ds += t * inv;
        }
        (s, ds)
    };
    for &offset in &[0.1, 0.5, 5.0, 50.0, 500.0] {
        let eps = e_min - offset;
        let (sr, dsr) = eval_sum(&active, eps);
        let (sc, dsc) = eval_sum(&compressed, eps);
        if (sc - sr).abs() > 1e-13 * (1e-12 + sr.abs())
            || (dsc - dsr).abs() > 1e-13 * (1e-12 + dsr.abs())
        {
            return raw;
        }
    }
    compressed
}

impl CoreHoleMp2CbsRemainder {
    /// Compute the exact bare MP2 `2p1h + 2h1p` basis-set remainder between `cs_cbs` (`l_cbs`,
    /// extended with the `l > l_cbs` `1/(l+1/2)^4` `2p1h` partial-wave increment tail) and
    /// `cs_fno`.
    pub(crate) fn compute(cs_cbs: &CoulombSpace, cs_fno: &CoulombSpace) -> Self {
        let l_cbs = cs_cbs.virt_by_kap.keys().map(|&k| l_from_kappa(k)).max().unwrap_or(0);
        let l_fno = cs_fno.virt_by_kap.keys().map(|&k| l_from_kappa(k)).max().unwrap_or(0);
        let s2p1h_cbs = mp2_core_hole_2p1h_by_l(cs_cbs, l_cbs);
        let s2p1h_fno = mp2_core_hole_2p1h_by_l(cs_fno, l_fno);
        let poles_2h1p_cbs = mp2_core_hole_2h1p_poles(cs_cbs)
            .into_iter()
            .map(|(k, v)| (k, compress_stieltjes_poles(v)))
            .collect();
        let poles_2h1p_fno = mp2_core_hole_2h1p_poles(cs_fno)
            .into_iter()
            .map(|(k, v)| (k, compress_stieltjes_poles(v)))
            .collect();

        // Schwartz partial-wave scaling: individual MP2 2p1h shell increments decay as
        // (l + 0.5)^{-4} (so the omitted sum decays as L^{-3}), matching
        // `sigma_inf::high_l_extrapolation_shift_cs`.
        let tail_ratio = {
            let l0 = (l_cbs as f64) + 0.5;
            let mut s = 0.0;
            for l in (l_cbs + 1)..=(l_cbs + 200) {
                s += (l0 / ((l as f64) + 0.5)).powi(4);
            }
            // Analytic midpoint integral tail for l >= l_cbs + 201:
            // int_{cut}^infty (l0 / x)^4 dx = l0^4 / (3 cut^3).
            let cut = (l_cbs as f64) + 201.0;
            s += l0.powi(4) / (3.0 * cut.powi(3));
            s
        };

        let mut delta_2p1h_removal_au = BTreeMap::new();
        for &cid in &cs_fno.core_indices {
            let oc = &cs_fno.orbs[cid];
            let key = (oc.n, oc.kappa);
            let by_l_cbs = &s2p1h_cbs[&key];
            let by_l_fno = &s2p1h_fno[&key];
            let sum_cbs: f64 = by_l_cbs.iter().sum();
            let sum_fno: f64 = by_l_fno.iter().sum();
            // `sigma_2p1h` is negative in orbital energy, so `-sigma_2p1h > 0` in removal energy.
            let tail = if l_cbs >= 4 { by_l_cbs[l_cbs] * tail_ratio } else { 0.0 };
            delta_2p1h_removal_au.insert(key, -(sum_cbs + tail - sum_fno));
        }

        Self { delta_2p1h_removal_au, poles_2h1p_cbs, poles_2h1p_fno }
    }

    #[cfg(test)]
    pub(crate) fn shift_removal_au(&self, key: (usize, i32), eps_t: f64) -> f64 {
        self.shift_and_overlap_2h1p_au(key, eps_t).0
    }

    /// Evaluate BOTH the total CBS-minus-FNO MP2 removal-energy shift (`2p1h + 2h1p`) and its
    /// negative derivative (`-d S_2h1p / d eps = sum_p w_p / (eps - e_p)^2`) in one pass.
    pub(crate) fn shift_and_overlap_2h1p_au(&self, key: (usize, i32), eps_t: f64) -> (f64, f64) {
        let d_2p1h = self.delta_2p1h_removal_au.get(&key).copied().unwrap_or(0.0);
        let eval = |poles: &BTreeMap<(usize, i32), Vec<(f64, f64)>>| -> (f64, f64) {
            poles.get(&key).map_or((0.0, 0.0), |list| {
                let mut s = 0.0;
                let mut ds = 0.0;
                for &(e_pole, w) in list {
                    let inv = 1.0 / (eps_t - e_pole);
                    let t = w * inv;
                    s += t;
                    ds += t * inv;
                }
                (s, ds)
            })
        };
        let (sc, dsc) = eval(&self.poles_2h1p_cbs);
        let (sf, dsf) = eval(&self.poles_2h1p_fno);
        (d_2p1h + (sc - sf), dsc - dsf)
    }
}

/// Exact bare Goldstone MP2 `2p1h` core-hole self-energy (orbital-energy sign, `< 0`), split by
/// `l_pair = max(l_m, l_r)` using BLAS-3 GEMMs.
fn mp2_core_hole_2p1h_by_l(cs: &CoulombSpace, l_max: usize) -> BTreeMap<(usize, i32), Vec<f64>> {
    let layout = VirtLayout::from_cs(cs, l_max);
    let k_coul_max = cs.max_coulomb_multipole();
    let n_core = cs.core_indices.len();
    let b_vh_all: Vec<Vec<Mat<f64>>> = cs
        .core_indices
        .par_iter()
        .map(|&h| (0..=k_coul_max).map(|k| build_b_vh(cs, &layout, k, h)).collect())
        .collect();

    let mut pairs = Vec::new();
    for a in 0..n_core {
        for b in a..n_core {
            pairs.push((a, b));
        }
    }

    let pair_l: Vec<(usize, usize, Vec<f64>)> = pairs
        .par_iter()
        .map(|&(ia, ib)| {
            let (h1, h2) = (cs.core_indices[ia], cs.core_indices[ib]);
            let by_l =
                pair_mp2_energy_by_l(cs, &layout, l_max, h1, h2, &b_vh_all[ia], &b_vh_all[ib]);
            (ia, ib, by_l)
        })
        .collect();

    let mut acc = vec![vec![0.0_f64; l_max + 1]; n_core];
    for (ia, ib, by_l) in pair_l {
        for l in 0..=l_max {
            acc[ia][l] += by_l[l];
            if ia != ib {
                acc[ib][l] += by_l[l];
            }
        }
    }
    let mut out = BTreeMap::new();
    for (ia, &cid) in cs.core_indices.iter().enumerate() {
        let oc = &cs.orbs[cid];
        let inv_2j1 = 1.0 / (2.0 * oc.j + 1.0);
        let vals: Vec<f64> = acc[ia].iter().map(|&v| v * inv_2j1).collect();
        out.insert((oc.n, oc.kappa), vals);
    }
    out
}

fn pair_mp2_energy_by_l(
    cs: &CoulombSpace,
    layout: &VirtLayout,
    l_max: usize,
    h1: usize,
    h2: usize,
    b_vh1: &[Mat<f64>],
    b_vh2: &[Mat<f64>],
) -> Vec<f64> {
    let oh1 = &cs.orbs[h1];
    let oh2 = &cs.orbs[h2];
    let eh12 = oh1.energy_au + oh2.energy_au;
    let k_coul_max = b_vh1.len().saturating_sub(1);
    let nv = layout.n_virt;
    let n_ch = layout.channels.len();
    let same_h = h1 == h2;

    let mut x_dir: Vec<Option<Mat<f64>>> = vec![None; k_coul_max + 1];
    let mut x_ex: Vec<Option<Mat<f64>>> = vec![None; k_coul_max + 1];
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

    let mut by_l = vec![0.0_f64; l_max + 1];
    for cm in 0..n_ch {
        let ch_m = &layout.channels[cm];
        let (lm, jm, em_vec) = (ch_m.l, ch_m.j, &ch_m.energies);
        let nm = ch_m.orb_ids.len();
        let off_m = layout.offsets[cm];
        for cr in 0..n_ch {
            let ch_r = &layout.channels[cr];
            let (lr, jr, er_vec) = (ch_r.l, ch_r.j, &ch_r.energies);
            let nr = ch_r.orb_ids.len();
            let off_r = layout.offsets[cr];
            let lp = lm.max(lr);

            let k1_lo = lm.abs_diff(oh1.l).max(lr.abs_diff(oh2.l));
            let k1_hi = (lm + oh1.l).min(lr + oh2.l).min(k_coul_max);
            let k2_lo = lm.abs_diff(oh2.l).max(lr.abs_diff(oh1.l));
            let k2_hi = (lm + oh2.l).min(lr + oh1.l).min(k_coul_max);

            for (k, xd_opt) in x_dir.iter().enumerate().take(k1_hi + 1).skip(k1_lo) {
                if !(lm + oh1.l + k).is_multiple_of(2) || !(lr + oh2.l + k).is_multiple_of(2) {
                    continue;
                }
                let Some(ref xd_k) = *xd_opt else { continue };
                let two_k_p1 = (2 * k + 1) as f64;
                let inv_2k1 = 1.0 / two_k_p1;
                let mut t_tilde = Mat::<f64>::zeros(nm, nr);
                for ir in 0..nr {
                    let xd_col = crate::linalg::mat_col_as_slice(xd_k, off_r + ir);
                    let tt_col = crate::linalg::mat_col_as_slice_mut(&mut t_tilde, ir);
                    tt_col.copy_from_slice(&xd_col[off_m..off_m + nm]);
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
                let mut e_blk = 0.0;
                for (ir, &er) in er_vec.iter().enumerate() {
                    let xd_col = crate::linalg::mat_col_as_slice(xd_k, off_r + ir);
                    let tt_col = crate::linalg::mat_col_as_slice(&t_tilde, ir);
                    for im in 0..nm {
                        e_blk += xd_col[off_m + im] * tt_col[im] / (eh12 - em_vec[im] - er);
                    }
                }
                by_l[lp] += inv_2k1 * e_blk;
            }
        }
    }
    by_l
}

/// Exact bare Goldstone MP2 `2h1p` poles `(e_pole = eps_m - eps_a - eps_b, weight >= 0)` per active
/// core orbital `(n, kappa)`, such that the removal-energy shift is `sum weight / (eps_t - e_pole)`.
fn mp2_core_hole_2h1p_poles(cs: &CoulombSpace) -> BTreeMap<(usize, i32), Vec<(f64, f64)>> {
    let k_max = (2 * cs.orbs.iter().map(|o| o.l).max().unwrap_or(0)).min(cs.k_max);
    let mut out = BTreeMap::new();
    for &c in &cs.core_indices {
        let oc = &cs.orbs[c];
        let inv_2jc1 = 1.0 / (2.0 * oc.j + 1.0);
        let mut poles = Vec::new();
        for &a in &cs.core_indices {
            let ea = cs.orbs[a].energy_au;
            for &b in &cs.core_indices {
                let eb = cs.orbs[b].energy_au;
                for &m in &cs.virt_indices {
                    let em = cs.orbs[m].energy_au;
                    let mut w = 0.0;
                    for k in 0..=k_max {
                        let xk = cs.x_k(k, c, m, b, a);
                        if xk == 0.0 {
                            continue;
                        }
                        let xt = cs.x_tilde_k(k, c, m, b, a);
                        w += inv_2jc1 * xk * xt / ((2 * k + 1) as f64);
                    }
                    if w.abs() > 1e-16 {
                        poles.push((em - ea - eb, w));
                    }
                }
            }
        }
        out.insert((oc.n, oc.kappa), poles);
    }
    out
}

#[cfg(test)]
#[path = "../unit_tests/dcb/fno.rs"]
mod tests;
