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

use crate::angular::{phase_i32, wigner6j};
use crate::dcb::all_order::{signed_matmul_tr_a_add, ActiveOrb, CoulombSpace, LccsdConfig};
use crate::dcb::breit::BreitMode;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::par::*;

/// Standard partial-wave FNO correlation pyramid: full `n_virt` on valence waves (`l <= 2`),
/// capped at `min(n_virt, 4)` for `f`-waves (`l = 3`) and `min(n_virt, 2)` for `g`-waves and higher
/// (`l >= 4`).
pub(in crate::dcb) fn partial_wave_pyramid_caps(
    l_max: usize,
    n_virt: usize,
) -> BTreeMap<usize, usize> {
    let mut caps = BTreeMap::new();
    if l_max >= 3 {
        caps.insert(3, n_virt.min(4));
    }
    for l in 4..=l_max {
        caps.insert(l, n_virt.min(2));
    }
    caps
}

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
    /// Optional per-angular-momentum override for `min_secondary_per_kappa` (e.g. keep `2`
    /// secondary orbitals on `l <= 2` while keeping `0` on `f/g` so pyramid caps stay strict).
    pub min_secondary_by_l: BTreeMap<usize, usize>,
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
    /// Named operator-response virtual 1-RDMs used to augment the orthogonal complement
    /// `Q_el = I - P_el` without displacing the protected leading electronic NOs.
    pub response_aug_rdms: Vec<(String, BTreeMap<i32, Mat<f64>>)>,
    /// Maximum number of orthogonal-complement operator-response NOs appended per `kappa`
    /// (clamped to `n_kept_sec / 2` so at least half of secondary NOs stay pure electronic).
    pub response_aug_max_per_kappa: usize,
    /// Optional per-angular-momentum override for `response_aug_max_per_kappa`.
    pub response_aug_max_by_l: BTreeMap<usize, usize>,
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
            min_secondary_by_l: BTreeMap::new(),
            frozen_valence_by_kappa: BTreeMap::new(),
            valence_states: Vec::new(),
            core_weight: 0.25,
            valence_weight: 0.75,
            extra_virtual_rdms: Vec::new(),
            response_aug_rdms: Vec::new(),
            response_aug_max_per_kappa: 0,
            response_aug_max_by_l: BTreeMap::new(),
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
    /// Omitted secondary trace fraction `1 - Tr(P_sec D_{O,sec}) / Tr(D_{O,sec})` per named
    /// operator in `FnoConfig::response_aug_rdms`.
    pub operator_omitted_trace: BTreeMap<String, f64>,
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
fn build_b_vh(cs: &CoulombSpace, layout: &VirtLayout, ch: usize, h_idx: usize) -> Mat<f64> {
    let rk = cs.rank_ch(ch);
    let mut mat = Mat::<f64>::zeros(rk, layout.n_virt);
    if rk == 0 {
        return mat;
    }
    for (iv, &m_idx) in layout.orb_ids.iter().enumerate() {
        if let Some(bf) = cs.b_factor_ch(ch, m_idx, h_idx) {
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
type MultipoleMats = Vec<Option<Mat<f64>>>;

/// Build direct `X_dir[k] = X_k(m, r; h1, h2)` and exchange `X_ex[k] = X_k(m, r; h2, h1)`
/// matrices for a hole pair `(h1, h2)` via one BLAS GEMM per active interaction channel.
fn build_pair_x_dir_ex(
    cs: &CoulombSpace,
    b_vh1: &[Mat<f64>],
    b_vh2: &[Mat<f64>],
    same_h: bool,
    nv: usize,
) -> (MultipoleMats, MultipoleMats) {
    let k_max = cs.max_coulomb_multipole();
    let mut x_dir: MultipoleMats = vec![None; k_max + 1];
    for ch in cs.channels() {
        let k = ch / 2;
        let dst = x_dir[k].get_or_insert_with(|| Mat::zeros(nv, nv));
        signed_matmul_tr_a_add(dst, phase_i32(k as i32), cs.rank_pos(ch), &b_vh1[ch], &b_vh2[ch]);
    }
    let x_ex = if same_h {
        x_dir.clone()
    } else {
        x_dir.iter().map(|x| x.as_ref().map(|m| m.transpose().to_owned())).collect()
    };
    (x_dir, x_ex)
}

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
    let k_coul_max = cs.max_coulomb_multipole();
    let nv = layout.n_virt;
    let n_ch = layout.channels.len();

    // Compute X_dir[k] = X_k(m, r; h1, h2) and X_ex[k] = X_k(m, r; h2, h1) = X_k(r, m; h1, h2)
    // via signed BLAS GEMMs.
    let same_h = h1 == h2;
    let (x_dir, x_ex) = build_pair_x_dir_ex(cs, b_vh1, b_vh2, same_h, nv);

    let mut d_mats: Vec<Mat<f64>> = layout
        .channels
        .iter()
        .map(|ch| Mat::<f64>::zeros(ch.orb_ids.len(), ch.orb_ids.len()))
        .collect();
    let mut e_pair = 0.0_f64;

    for (cm, d_ch) in d_mats.iter_mut().enumerate().take(n_ch) {
        let ch_m = &layout.channels[cm];
        let (jm, em_vec) = (ch_m.j, &ch_m.energies);
        let nm = ch_m.orb_ids.len();
        let off_m = layout.offsets[cm];
        let inv_2jm1 = 1.0 / (2.0 * jm + 1.0);

        for cr in 0..n_ch {
            let ch_r = &layout.channels[cr];
            let (jr, er_vec) = (ch_r.j, &ch_r.energies);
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
            let m = ch_m.orb_ids[0];
            let r = ch_r.orb_ids[0];
            let k1 = cs.two_leg_multipoles(m, r, h1, h2, k_coul_max);
            let (k1_lo, k1_hi) = k1.into_inner();
            let k2 = cs.two_leg_multipoles(m, r, h2, h1, k_coul_max);
            let (k2_lo, k2_hi) = k2.into_inner();

            // Term 1: X_k(m, r; h1, h2) * X_tilde_k(m', r; h1, h2)
            for (k, xd_opt) in x_dir.iter().enumerate().take(k1_hi + 1).skip(k1_lo) {
                let ch = cs.pair_channel(k, m, h1);
                if ch != cs.pair_channel(k, r, h2) || cs.rank_ch(ch) == 0 {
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
                    let ch = cs.pair_channel(kp, m, h2);
                    if ch != cs.pair_channel(kp, r, h1) || cs.rank_ch(ch) == 0 {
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
                    let ch = cs.pair_channel(k, m, h2);
                    if ch != cs.pair_channel(k, r, h1) || cs.rank_ch(ch) == 0 {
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
                        let ch = cs.pair_channel(kp, m, h1);
                        if ch != cs.pair_channel(kp, r, h2) || cs.rank_ch(ch) == 0 {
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
        .map(|&a| (0..2 * (k_coul_max + 1)).map(|k| build_b_vh(cs, &layout, k, a)).collect())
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

    let b_v: Vec<Mat<f64>> =
        (0..2 * (k_coul_max + 1)).map(|k| build_b_vh(cs, &layout, k, v_idx)).collect();
    let b_core: Vec<Vec<Mat<f64>>> = core_ids
        .par_iter()
        .map(|&a| (0..2 * (k_coul_max + 1)).map(|k| build_b_vh(cs, &layout, k, a)).collect())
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

fn total_spin_orbital_trace_up_to(rdm: &BTreeMap<i32, Mat<f64>>, l_max: usize) -> f64 {
    rdm.iter()
        .filter(|(&kap, _)| l_from_kappa(kap) <= l_max)
        .map(|(&kap, m)| (2.0 * j_from_kappa(kap) + 1.0) * mat_trace(m))
        .sum()
}

/// Build per-`kappa` first-order response virtual 1-RDMs `(D_core, D_val)` for a Hermitian
/// one-body operator `reduced[p*n + q] = ⟨p‖O‖q⟩` on the secondary virtual block `n_frozen..nv`.
///
/// Each active channel's secondary per-sublevel block is normalized by the shell-averaged
/// degeneracy (`2` for `s`, `2l + 1` for `l >= 1`) so every active `kappa` channel averages unit
/// spin-orbital trace while spin-orbit doublets `(l - 1/2, l + 1/2)` receive identical per-`m_j`
/// density matrices in the nonrelativistic limit.
pub fn operator_response_virtual_rdms(
    cs: &CoulombSpace,
    reduced: &[f64],
    val_targets: &[(i32, usize)],
    frozen_by_kap: &BTreeMap<i32, usize>,
) -> (BTreeMap<i32, Mat<f64>>, BTreeMap<i32, Mat<f64>>) {
    operator_response_virtual_rdms_impl(cs, reduced, val_targets, frozen_by_kap, false)
}

/// Variant of [`operator_response_virtual_rdms`] applying two-pass `(n, l)` multiplet
/// normalization and the non-ultra-relativistic virtual energy ceiling `0.5 * c^2`.
pub fn operator_response_virtual_rdms_by_shell(
    cs: &CoulombSpace,
    reduced: &[f64],
    val_targets: &[(i32, usize)],
    frozen_by_kap: &BTreeMap<i32, usize>,
) -> (BTreeMap<i32, Mat<f64>>, BTreeMap<i32, Mat<f64>>) {
    operator_response_virtual_rdms_impl(cs, reduced, val_targets, frozen_by_kap, true)
}

fn operator_response_virtual_rdms_impl(
    cs: &CoulombSpace,
    reduced: &[f64],
    val_targets: &[(i32, usize)],
    frozen_by_kap: &BTreeMap<i32, usize>,
    normalize_nl_shells: bool,
) -> (BTreeMap<i32, Mat<f64>>, BTreeMap<i32, Mat<f64>>) {
    // Non-ultra-relativistic no-pair ceiling (p <= m_e c, r >= lambda_C): retains all atomic
    // core shells through Fr 1s while excluding nuclear-interior B-spline grid modes whose
    // r^-3 quadrupole tail pollutes low-energy augmented FNO orbitals.
    const MAX_RESPONSE_VIRT_ENERGY_AU: f64 = 0.5 * crate::constants::C_AU * crate::constants::C_AU;
    let n_orbs = cs.orbs.len();
    let mut d_core: BTreeMap<i32, Mat<f64>> = BTreeMap::new();
    let mut d_val: BTreeMap<i32, Mat<f64>> = BTreeMap::new();

    // Group valence targets by `(l_v, ord)` multiplet so spin-orbit doublets contribute in
    // their exact `(2j_v + 1)` magnetic-degeneracy ratio (`|⟨a‖O‖v⟩|^2` already scales as `2j_v + 1`)
    // while preserving each multiplet's channel-count weight across `S, P, D`.
    let mut val_group_deg: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut val_group_count: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    for &(tkap, tord) in val_targets {
        if let Some(&v) = cs.virt_by_kap.get(&tkap).and_then(|ids| ids.get(tord)) {
            let key = (cs.orbs[v].l, tord);
            *val_group_deg.entry(key).or_insert(0.0) += 2.0 * cs.orbs[v].j + 1.0;
            *val_group_count.entry(key).or_insert(0) += 1;
        }
    }

    for (&kap, v_ids) in &cs.virt_by_kap {
        let nv = v_ids.len();
        if nv == 0 {
            continue;
        }
        let nf = frozen_by_kap.get(&kap).copied().unwrap_or(0).min(nv);
        let l = l_from_kappa(kap);
        let avg_deg_l = if l == 0 { 2.0 } else { (2 * l + 1) as f64 };
        let mut mc = Mat::<f64>::zeros(nv, nv);
        let mut mv = Mat::<f64>::zeros(nv, nv);

        if normalize_nl_shells {
            // Two-pass (n, l) multiplet normalization so inner shells (e.g. 1s ~ Z^2) do not swamp
            // outer shells while preserving exact NR spin-orbit doublet symmetry.
            let mut core_vecs: Vec<(usize, usize, Vec<f64>)> = Vec::new();
            let mut core_group_norm2: BTreeMap<(usize, usize), f64> = BTreeMap::new();
            for &c in &cs.core_indices {
                let oc = &cs.orbs[c];
                let ec = oc.energy_au;
                let mut u = vec![0.0; nv];
                let mut norm2 = 0.0;
                for ia in nf..nv {
                    let a = v_ids[ia];
                    let ea = cs.orbs[a].energy_au;
                    if ea > MAX_RESPONSE_VIRT_ENERGY_AU {
                        continue;
                    }
                    let mat_el = reduced[a * n_orbs + c];
                    if mat_el != 0.0 {
                        let val = mat_el / (ec - ea);
                        u[ia] = val;
                        norm2 += val * val;
                    }
                }
                if norm2 > 1.0e-30 {
                    *core_group_norm2.entry((oc.n, oc.l)).or_insert(0.0) += norm2;
                    core_vecs.push((oc.n, oc.l, u));
                }
            }
            for (n_c, l_c, u) in core_vecs {
                let g_norm2 = core_group_norm2[&(n_c, l_c)];
                if g_norm2 > 1.0e-30 {
                    let inv = 1.0 / g_norm2;
                    for b in nf..nv {
                        for a in nf..nv {
                            mc[(a, b)] += inv * u[a] * u[b];
                        }
                    }
                }
            }
        } else {
            for &c in &cs.core_indices {
                let ec = cs.orbs[c].energy_au;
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
                            mc[(a, b)] += u[a] * u[b];
                        }
                    }
                }
            }
        }
        let tr_c: f64 = (nf..nv).map(|i| mc[(i, i)]).sum();
        if tr_c > 1.0e-30 {
            let s = 1.0 / (tr_c * avg_deg_l);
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
            let key = (cs.orbs[v].l, tord);
            let w_val = (val_group_count[&key] as f64) / val_group_deg[&key];
            let mut u = vec![0.0; nv];
            let mut norm2 = 0.0;
            for ia in nf..nv {
                let a = v_ids[ia];
                let ea = cs.orbs[a].energy_au;
                if normalize_nl_shells && ea > MAX_RESPONSE_VIRT_ENERGY_AU {
                    continue;
                }
                let mat_el = reduced[a * n_orbs + v];
                if mat_el != 0.0 {
                    let de = ev - ea;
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
                        mv[(a, b)] += w_val * u[a] * u[b];
                    }
                }
            }
        }
        let tr_v: f64 = (nf..nv).map(|i| mv[(i, i)]).sum();
        if tr_v > 1.0e-30 {
            let s = 1.0 / (tr_v * avg_deg_l);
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
    let active_l = cs_full.core_indices.iter().map(|&i| cs_full.orbs[i].l).max().unwrap_or(0);
    let k_max = if cs_full.breit_mode() == BreitMode::None {
        2 * cfg.l_max.max(active_l)
    } else {
        cs_full.max_coulomb_multipole()
    };
    build_fno_coulomb_space_with_multipoles(df, cs_full, cfg, k_max)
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

    // Group valence targets by `(l, ord)` multiplet and weight each fine-structure component by
    // its magnetic degeneracy `(2j + 1)` before optional trace normalization, while keeping each
    // multiplet's total share proportional to its channel count (`group_count / n_val_used`).
    // Complete spin-orbit doublets (`P1/2 + P3/2`, `D3/2 + D5/2`) therefore yield identical
    // per-`m_j` virtual 1-RDMs across `j = l - 1/2` and `j = l + 1/2` in the nonrelativistic limit
    // without reweighting `S` relative to `P` and `D`.
    let n_val_used = d_val_list.len();
    let mut group_count: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut group_deg: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    let mut group_tr: BTreeMap<(usize, usize), f64> = BTreeMap::new();
    for ((kap, ord), dv, _) in &d_val_list {
        let key = (l_from_kappa(*kap), *ord);
        let deg = 2.0 * j_from_kappa(*kap) + 1.0;
        *group_count.entry(key).or_insert(0) += 1;
        *group_deg.entry(key).or_insert(0.0) += deg;
        *group_tr.entry(key).or_insert(0.0) += deg * total_spin_orbital_trace(dv);
    }
    let val_scales: Vec<f64> = d_val_list
        .iter()
        .map(|((kap, ord), _, _)| {
            if cfg.valence_weight <= 0.0 || n_val_used == 0 {
                return 0.0;
            }
            let key = (l_from_kappa(*kap), *ord);
            let deg = 2.0 * j_from_kappa(*kap) + 1.0;
            let base = cfg.valence_weight * (group_count[&key] as f64) / (n_val_used as f64);
            if cfg.normalize_components {
                let g_tr = group_tr[&key];
                if g_tr <= 1.0e-30 {
                    0.0
                } else {
                    base * deg / g_tr
                }
            } else {
                base * deg / group_deg[&key]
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
            let tr = total_spin_orbital_trace_up_to(dm, cfg.l_max);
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
    let mut virt_no_score = Vec::new();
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
        orbs.push(ActiveOrb { idx, ..oc.clone() });
        virt_no_score.push(0.0);
    }

    // Precompute trace normalization weights for named orthogonal-complement response RDMs.
    let aug_scales: Vec<f64> = cfg
        .response_aug_rdms
        .iter()
        .map(|(_, dm)| {
            let tr = total_spin_orbital_trace_up_to(dm, cfg.l_max);
            if tr > 1.0e-30 {
                1.0 / tr
            } else {
                0.0
            }
        })
        .collect();
    let n_aug_nz = aug_scales.iter().filter(|&&s| s > 0.0).count();

    let min_sec_for_l = |l: usize| -> usize {
        cfg.min_secondary_by_l.get(&l).copied().unwrap_or(cfg.min_secondary_per_kappa)
    };
    let aug_cap_for_l = |l: usize| -> usize {
        cfg.response_aug_max_by_l.get(&l).copied().unwrap_or(cfg.response_aug_max_per_kappa)
    };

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
        let min_sec_l = min_sec_for_l(l);
        let n_keep_total = cap_l.max(n_frozen.saturating_add(min_sec_l)).min(n_full);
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
            let min_sec = cfg.min_fno_per_kappa.max(min_sec_l).min(max_sec_keep);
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
                cap_l.max(n_frozen.saturating_add(min_sec_for_l(l))).min(n_full) - n_frozen;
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
        let n_keep_total = cap_l.max(n_frozen.saturating_add(min_sec_for_l(l))).min(n_full);

        for &id in &full_ids[..n_frozen] {
            let idx = orbs.len();
            virt_indices.push(idx);
            virt_by_kap.entry(kap).or_default().push(idx);
            orbs.push(ActiveOrb { idx, ..cs_full.orbs[id].clone() });
            virt_no_score.push(f64::INFINITY);
        }

        let core_rdm_trace = d_core_map.get(&kap).map(mat_trace).unwrap_or(0.0);
        let valence_rdm_trace = if n_val_used > 0 {
            d_val_list
                .iter()
                .map(|((tkap, tord), dv, _)| {
                    let key = (l_from_kappa(*tkap), *tord);
                    let deg = 2.0 * j_from_kappa(*tkap) + 1.0;
                    ((group_count[&key] as f64) * deg / group_deg[&key])
                        * dv.get(&kap).map(mat_trace).unwrap_or(0.0)
                })
                .sum::<f64>()
                / (n_val_used as f64)
        } else {
            0.0
        };

        let n_sec = n_full - n_frozen;
        let max_sec_keep = n_keep_total - n_frozen;
        if n_sec == 0 || max_sec_keep == 0 {
            let mut operator_omitted_trace = BTreeMap::new();
            for (name, dm) in &cfg.response_aug_rdms {
                let tr = dm
                    .get(&kap)
                    .map(|m| (n_frozen..n_full).map(|i| m[(i, i)]).sum::<f64>())
                    .unwrap_or(0.0);
                operator_omitted_trace.insert(name.clone(), if tr > 1.0e-30 { 1.0 } else { 0.0 });
            }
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
                    operator_omitted_trace,
                },
            );
            continue;
        }

        let PrecomputedFnoChannel { evecs, order } =
            precomputed_eig.remove(&kap).expect("precomputed FNO eigen");
        let secondary_eigenvalues: Vec<f64> = order.iter().map(|&(v, _)| v).collect();
        let n_kept_sec = synced_sec_keep[&kap];

        let tot_sec_tr: f64 = secondary_eigenvalues.iter().map(|&v| v.max(0.0)).sum();

        // A full-rank secondary projector is the identity. The canonical Fock
        // eigenvectors are already semicanonical; diagonalizing them again mixes
        // roundoff from the high-energy continuum into the low-energy orbitals.
        if n_kept_sec == n_sec {
            let kept_sec_tr = tot_sec_tr;
            let retained_trace_fraction =
                if tot_sec_tr > 1.0e-30 { (kept_sec_tr / tot_sec_tr).clamp(0.0, 1.0) } else { 1.0 };
            let mut operator_omitted_trace = BTreeMap::new();
            for (name, _) in &cfg.response_aug_rdms {
                operator_omitted_trace.insert(name.clone(), 0.0);
            }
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
                    operator_omitted_trace,
                },
            );
            for (sec_idx, &id) in full_ids[n_frozen..].iter().enumerate() {
                let idx = orbs.len();
                virt_indices.push(idx);
                virt_by_kap.entry(kap).or_default().push(idx);
                orbs.push(ActiveOrb { idx, ..cs_full.orbs[id].clone() });
                let mut score = 0.0;
                for &(ev, ev_idx) in &order {
                    if ev > 0.0 {
                        let c = evecs[(sec_idx, ev_idx)];
                        score += ev * c * c;
                    }
                }
                virt_no_score.push(score);
            }
            continue;
        }

        // Retain top electronic natural orbitals `U_el` and optionally augment the orthogonal
        // complement `Q_el = I - U_el U_el^T` with equal-weight operator-response directions
        // without displacing the protected electronic subspace.
        let aug_cap = aug_cap_for_l(l);
        // Protect the leading electronic correlation subspace (at least 2 secondary electronic NOs
        // and at least 3 total electronic virtuals `n_frozen + n_el_base >= 3`) before spending
        // slots on orthogonal-complement `Q_el` operator-response augmentation.
        let min_el_sec = 3usize.saturating_sub(n_frozen).max(2);
        let aug_budget = if n_aug_nz > 0 && aug_cap > 0 {
            aug_cap.min(n_kept_sec.saturating_sub(min_el_sec)).min(n_kept_sec / 2)
        } else {
            0
        };
        let (u_keep, n_el_base) = if aug_budget == 0 {
            let mut u = Mat::<f64>::zeros(n_sec, n_kept_sec);
            for (col, &(_, ev_idx)) in order[..n_kept_sec].iter().enumerate() {
                let src = crate::linalg::mat_col_as_slice(&evecs, ev_idx);
                crate::linalg::mat_col_as_slice_mut(&mut u, col).copy_from_slice(src);
            }
            (u, n_kept_sec)
        } else {
            let n_el_base = n_kept_sec - aug_budget;
            let mut u_el = Mat::<f64>::zeros(n_sec, n_el_base);
            for (col, &(_, ev_idx)) in order[..n_el_base].iter().enumerate() {
                let src = crate::linalg::mat_col_as_slice(&evecs, ev_idx);
                crate::linalg::mat_col_as_slice_mut(&mut u_el, col).copy_from_slice(src);
            }
            // Form equal-weight `D_aug` on the secondary block.
            let inv_n_aug = 1.0 / (n_aug_nz as f64);
            let mut d_aug = Mat::<f64>::zeros(n_sec, n_sec);
            for ((_, dm), &scale) in cfg.response_aug_rdms.iter().zip(&aug_scales) {
                if scale <= 0.0 {
                    continue;
                }
                if let Some(m) = dm.get(&kap) {
                    let w = scale * inv_n_aug;
                    for c in 0..n_sec {
                        for r in 0..n_sec {
                            d_aug[(r, c)] += w * m[(n_frozen + r, n_frozen + c)];
                        }
                    }
                }
            }
            for c in 0..n_sec {
                for r in (c + 1)..n_sec {
                    let avg = 0.5 * (d_aug[(r, c)] + d_aug[(c, r)]);
                    d_aug[(r, c)] = avg;
                    d_aug[(c, r)] = avg;
                }
            }
            // Project `Q_el D_aug Q_el` where `Q_el = I - U_el U_el^T`.
            let project_q = |mat: &Mat<f64>| -> Mat<f64> {
                let u_t_m = crate::linalg::matmul_tr_a(&u_el, mat);
                let mut out = mat.clone();
                crate::linalg::matmul_add(&mut out, -1.0, &u_el, &u_t_m);
                out
            };
            let qd = project_q(&d_aug);
            let mut d_aug_q = project_q(&qd.transpose().to_owned()).transpose().to_owned();
            for c in 0..n_sec {
                for r in (c + 1)..n_sec {
                    let avg = 0.5 * (d_aug_q[(r, c)] + d_aug_q[(c, r)]);
                    d_aug_q[(r, c)] = avg;
                    d_aug_q[(c, r)] = avg;
                }
            }
            let (aug_evals, aug_evecs) = crate::linalg::symmetric_eigen(&d_aug_q);
            let mut aug_order: Vec<(f64, usize)> =
                aug_evals.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
            aug_order.sort_by(|a, b| b.0.total_cmp(&a.0));
            let max_aug_ev = aug_order.first().map_or(0.0, |&(v, _)| v.max(0.0));
            let ev_cutoff = (1.0e-12 * max_aug_ev).max(1.0e-30);
            let mut cols: Vec<Vec<f64>> = (0..n_el_base)
                .map(|c| crate::linalg::mat_col_as_slice(&u_el, c).to_vec())
                .collect();
            let mut n_aug_actual = 0usize;
            for &(ev, idx) in &aug_order {
                if n_aug_actual == aug_budget || ev <= ev_cutoff {
                    break;
                }
                let mut v = crate::linalg::mat_col_as_slice(&aug_evecs, idx).to_vec();
                // Two-pass Modified Gram-Schmidt against `U_el` and accepted `U_aug` vectors.
                for _ in 0..2 {
                    for basis_col in &cols {
                        let ov: f64 = v.iter().zip(basis_col).map(|(a, b)| a * b).sum();
                        for (vi, &bi) in v.iter_mut().zip(basis_col) {
                            *vi -= ov * bi;
                        }
                    }
                }
                let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm > 1.0e-10 {
                    for vi in &mut v {
                        *vi /= norm;
                    }
                    cols.push(v);
                    n_aug_actual += 1;
                }
            }
            // Backfill any unused augmentation slots with the next electronic NOs.
            for &(_, ev_idx) in &order[n_el_base..n_kept_sec] {
                if cols.len() == n_kept_sec {
                    break;
                }
                let mut v = crate::linalg::mat_col_as_slice(&evecs, ev_idx).to_vec();
                for _ in 0..2 {
                    for basis_col in &cols {
                        let ov: f64 = v.iter().zip(basis_col).map(|(a, b)| a * b).sum();
                        for (vi, &bi) in v.iter_mut().zip(basis_col) {
                            *vi -= ov * bi;
                        }
                    }
                }
                let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
                if norm > 1.0e-10 {
                    for vi in &mut v {
                        *vi /= norm;
                    }
                    cols.push(v);
                }
            }
            let mut u = Mat::<f64>::zeros(n_sec, cols.len());
            for (c, col) in cols.iter().enumerate() {
                crate::linalg::mat_col_as_slice_mut(&mut u, c).copy_from_slice(col);
            }
            (u, n_el_base)
        };

        let mut operator_omitted_trace = BTreeMap::new();
        let n_cols = u_keep.ncols();
        let kept_sec_tr = if aug_budget == 0 {
            secondary_eigenvalues[..n_cols].iter().map(|&v| v.max(0.0)).sum()
        } else {
            let mut tr = 0.0;
            for c in 0..n_cols {
                let uc = crate::linalg::mat_col_as_slice(&u_keep, c);
                for &(ev, ev_idx) in &order {
                    if ev > 0.0 {
                        let vc = crate::linalg::mat_col_as_slice(&evecs, ev_idx);
                        let ov: f64 = uc.iter().zip(vc).map(|(a, b)| a * b).sum();
                        tr += ev * ov * ov;
                    }
                }
            }
            tr
        };
        let retained_trace_fraction =
            if tot_sec_tr > 1.0e-30 { (kept_sec_tr / tot_sec_tr).clamp(0.0, 1.0) } else { 1.0 };
        for (name, dm) in &cfg.response_aug_rdms {
            let omitted = if let Some(m) = dm.get(&kap) {
                let tr_tot: f64 = (0..n_sec).map(|i| m[(n_frozen + i, n_frozen + i)]).sum();
                if tr_tot <= 1.0e-30 {
                    0.0
                } else {
                    let mut tr_kept = 0.0;
                    for c in 0..n_cols {
                        let uc = crate::linalg::mat_col_as_slice(&u_keep, c);
                        for r in 0..n_sec {
                            let ur = uc[r];
                            if ur == 0.0 {
                                continue;
                            }
                            let mut s = 0.0;
                            for k in 0..n_sec {
                                s += m[(n_frozen + r, n_frozen + k)] * uc[k];
                            }
                            tr_kept += ur * s;
                        }
                    }
                    (1.0 - tr_kept / tr_tot).clamp(0.0, 1.0)
                }
            } else {
                0.0
            };
            operator_omitted_trace.insert(name.clone(), omitted);
        }

        channels.insert(
            kap,
            FnoChannelReport {
                kappa: kap,
                l,
                j,
                n_full,
                n_frozen,
                n_kept_secondary: n_cols,
                n_kept_total: n_frozen + n_cols,
                secondary_eigenvalues,
                retained_trace_fraction,
                core_rdm_trace,
                valence_rdm_trace,
                operator_omitted_trace,
            },
        );

        let n_kept_sec = n_cols;

        // Semi-canonicalize the projected canonical Fock matrix `F_tilde = U_keep^T diag(eps) U_keep`.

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

        // The radial derivatives are linear within a kappa channel and use the same rotation.
        let rotate = |radial: fn(&ActiveOrb) -> &[f64]| {
            let canonical =
                Mat::from_fn(nq, n_sec, |r, c| radial(&cs_full.orbs[full_ids[n_frozen + c]])[r]);
            crate::linalg::matmul(&canonical, &c_tot)
        };
        let p_fno = rotate(|o| &o.p);
        let q_fno = rotate(|o| &o.q);
        let dp_fno = rotate(|o| &o.dp_plus);
        let dq_fno = rotate(|o| &o.dq_minus);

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
                dp_plus: crate::linalg::mat_col_as_slice(&dp_fno, col_idx).to_vec(),
                dq_minus: crate::linalg::mat_col_as_slice(&dq_fno, col_idx).to_vec(),
            });
            let c_col = crate::linalg::mat_col_as_slice(&c_tot, col_idx);
            let mut score = 0.0;
            for &(ev, ev_idx) in &order[..n_el_base] {
                if ev > 0.0 {
                    let u_col = crate::linalg::mat_col_as_slice(&evecs, ev_idx);
                    let ov: f64 = u_col.iter().zip(c_col).map(|(a, b)| a * b).sum();
                    score += ev * ov * ov;
                }
            }
            virt_no_score.push(score);
        }
    }

    let mut cs_fno = CoulombSpace::build_from_parts(
        df,
        orbs,
        core_indices,
        virt_indices,
        core_by_kap,
        virt_by_kap,
        max_coulomb_multipole,
        cfg.kernel_rank_tol,
        cs_full.breit_mode(),
        cs_full.recoil_mode(),
        cs_full.recoil_mass_me(),
    );
    debug_assert_eq!(virt_no_score.len(), cs_fno.orbs.len());
    cs_fno.virt_no_score = virt_no_score;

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

/// Compute the spin-orbit-balanced low-lying bare two-valence (`2p` CI) virtual-virtual 1-RDM
/// per Dirac `kappa` in `cs`.
///
/// Diagonalizes all `(J, parity)` two-particle sectors spanned by the low-lying virtual orbitals
/// (`l <= 3`, up to 8 per `kappa`) and assigns each eigenstate a smooth Fermi-Dirac occupation
/// `f(E) = 1 / (1 + exp((E - mu) / T))` with `sum f(E) = 10` (covering the low-lying valence
/// manifold such as `ns^2, nsnp, ns(n-1)d, ns(n+1)s`, or `(n-1)d^2`) and thermal width
/// `T = 0.02 * (E_ion - E_0)`, weighted by magnetic degeneracy `(2J + 1)`.
/// Because the weight depends only on `(J, E)` and spans every `J` sector without fixed per-sector
/// root counts, complete fine-structure multiplets receive identical per-`m_j` weights in the
/// nonrelativistic limit while high Rydberg and continuum box states are exponentially suppressed.
///
/// Returned blocks are per-`m_j`-sublevel (`1 / (2j + 1)`), symmetric, and positive-semidefinite,
/// with total spin-orbital trace `2.0`, matching the convention of
/// [`FnoConfig::extra_virtual_rdms`].
pub fn compute_valence_2p_ci_virtual_rdm(cs: &CoulombSpace) -> BTreeMap<i32, Mat<f64>> {
    let mut local = vec![0usize; cs.orbs.len()];
    let mut rdm: BTreeMap<i32, Mat<f64>> = BTreeMap::new();
    let mut ci_virts = Vec::new();
    // Bound + low-lying diffuse virtuals (first 8 per kappa, up to l <= 3) fully span
    // valence-valence 2p relaxation while keeping every 2p CI matrix compact.
    const MAX_CI_VIRT_PER_KAP: usize = 8;
    let mut l_ci_max = 0usize;
    let mut e_ion = f64::INFINITY;
    for (&kap, ids) in &cs.virt_by_kap {
        for (pos, &id) in ids.iter().enumerate() {
            local[id] = pos;
            e_ion = e_ion.min(cs.orbs[id].energy_au);
        }
        let l = l_from_kappa(kap);
        if l <= 3 && !ids.is_empty() {
            l_ci_max = l_ci_max.max(l);
            ci_virts.extend(ids.iter().take(MAX_CI_VIRT_PER_KAP).copied());
        }
        rdm.insert(kap, Mat::zeros(ids.len(), ids.len()));
    }
    let racah = crate::dcb::ip_ccsd::Recoupling::new(cs);
    let j_max = 2 * l_ci_max + 1;

    struct SectorSol {
        j_tot: usize,
        pairs: Vec<crate::dcb::cc::dea::DeaPair>,
        evals: Vec<f64>,
        evecs: Mat<f64>,
    }
    let mut sols = Vec::new();
    let mut e0 = f64::INFINITY;
    for j_tot in 0..=j_max {
        let jf = j_tot as f64;
        for par in 0usize..=1 {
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
            if pairs.is_empty() {
                continue;
            }
            let (evals, evecs) =
                crate::dcb::cc::dea::bare_2p_ci_eigenstates_with(cs, &racah, &pairs, j_tot);
            if let Some(&first_e) = evals.first() {
                e0 = e0.min(first_e);
            }
            sols.push(SectorSol { j_tot, pairs, evals, evecs });
        }
    }
    if !e0.is_finite() {
        return rdm;
    }

    let bind = if e_ion.is_finite() && e_ion > e0 + 1.0e-6 { e_ion - e0 } else { 0.25 };
    let temp = (0.02 * bind).max(1.0e-4);
    const TARGET_VALENCE_LEVELS: f64 = 10.0;

    let mut all_evals: Vec<f64> = sols.iter().flat_map(|s| s.evals.iter().copied()).collect();
    all_evals.sort_by(f64::total_cmp);
    let mu = if (all_evals.len() as f64) <= TARGET_VALENCE_LEVELS + 1.0e-9 {
        f64::INFINITY
    } else {
        let mut lo = all_evals[0] - 40.0 * temp;
        let mut hi = *all_evals.last().unwrap() + 40.0 * temp;
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let count: f64 = all_evals
                .iter()
                .map(|&e| {
                    let z = (e - mid) / temp;
                    if z > 40.0 {
                        0.0
                    } else if z < -40.0 {
                        1.0
                    } else {
                        1.0 / (1.0 + z.exp())
                    }
                })
                .sum();
            if count < TARGET_VALENCE_LEVELS {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    let mut total_weight = 0.0_f64;
    for sol in &sols {
        let deg_j = (2 * sol.j_tot + 1) as f64;
        for (root, &energy) in sol.evals.iter().enumerate() {
            let w_e = if mu.is_infinite() {
                1.0
            } else {
                let z = (energy - mu) / temp;
                if z > 35.0 {
                    break;
                } else if z < -35.0 {
                    1.0
                } else {
                    1.0 / (1.0 + z.exp())
                }
            };
            let w_state = deg_j * w_e;
            if w_state <= 1.0e-15 {
                continue;
            }
            total_weight += w_state;
            let mut by_spec: BTreeMap<(usize, i32), Vec<(usize, f64)>> = BTreeMap::new();
            for (p_idx, &pair) in sol.pairs.iter().enumerate() {
                let (a, b) = (pair.a, pair.b);
                let amp = sol.evecs[(p_idx, root)];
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
                    let swap = if (((cs.orbs[a].j + cs.orbs[b].j).round() as usize) - sol.j_tot)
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
    if total_weight > 0.0 {
        let inv = 1.0 / total_weight;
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
    let breit_mode = df.correlated_breit_mode();
    let (recoil_mode, recoil_mass_me) = df.correlated_recoil();
    let active_l = df
        .core_orbitals
        .iter()
        .filter(|o| cfg.core_min_energy_au.is_none_or(|min| o.energy_au >= min))
        .map(|o| o.l)
        .max()
        .unwrap_or(0);
    let full_lcc_cfg = LccsdConfig {
        l_max: cfg.l_max,
        n_virt_per_kappa: cfg.n_virt_full_per_kappa,
        k_max: 2 * cfg.l_max.max(active_l) + usize::from(breit_mode != BreitMode::None),
        breit_mode,
        recoil_mode,
        recoil_mass_me,
        kernel_rank_tol: cfg.kernel_rank_tol,
        core_min_energy_au: cfg.core_min_energy_au,
        ..LccsdConfig::default()
    };
    let cs_full = CoulombSpace::build(df, &full_lcc_cfg);
    build_fno_coulomb_space_with_multipoles(df, &cs_full, cfg, full_lcc_cfg.k_max)
}

/// Exact bare Goldstone MP2 core-hole basis-set remainder (`CBS - FNO`) for every active core
/// orbital in a truncated FNO `CoulombSpace`:
/// - `delta_2p1h_removal_au[c]`: `eps`-independent `2p1h` pair-correlation shift (`> 0`, raises IP)
///   including the asymptotic `1 / (l + 1/2)^4` partial-wave increment tail above `l_cbs`
///   (whose omitted sum decays as `L^{-3}`).
/// - `cbs_2h1p` / `fno_2h1p`: exact bare MP2 `1h <-> 2h1p` parent spaces `(singles, pairs, e_q, v_pq)`
///   providing both the `eps_T`-dependent `2h1p` relaxation remainder (`< 0`, lowers IP) and its
///   exact one-body operator response (`O_PQ + O_QP + O_QQ`), vanishing identically as `FNO -> CBS`.
#[derive(Clone)]
pub(crate) struct CoreHoleMp2CbsRemainder {
    /// Keyed by `(n, kappa)` of each active core orbital.
    pub(crate) delta_2p1h_removal_au: BTreeMap<(usize, i32), f64>,
    pub(in crate::dcb) cbs_2h1p: crate::dcb::ip_ccsd::BareMp2IpSpace,
    pub(in crate::dcb) fno_2h1p: crate::dcb::ip_ccsd::BareMp2IpSpace,
}

impl CoreHoleMp2CbsRemainder {
    /// Compute the exact bare MP2 `2p1h + 2h1p` basis-set remainder between `cs_cbs` (`l_cbs`,
    /// extended with the `l > l_cbs` `1/(l+1/2)^4` `2p1h` partial-wave increment tail) and
    /// `cs_fno`.
    pub(crate) fn compute(cs_cbs: &CoulombSpace, cs_fno: &CoulombSpace) -> Self {
        let l_cbs = cs_cbs.virt_by_kap.keys().map(|&k| l_from_kappa(k)).max().unwrap_or(0);
        let s2p1h_cbs = mp2_core_hole_2p1h_by_l(cs_cbs, l_cbs);
        let cbs_2h1p = crate::dcb::ip_ccsd::BareMp2IpSpace::build(cs_cbs);
        Self::from_cbs_parts(l_cbs, &s2p1h_cbs, cbs_2h1p, cs_fno)
    }

    fn from_cbs_parts(
        l_cbs: usize,
        s2p1h_cbs: &BTreeMap<(usize, i32), Vec<f64>>,
        cbs_2h1p: crate::dcb::ip_ccsd::BareMp2IpSpace,
        cs_fno: &CoulombSpace,
    ) -> Self {
        let l_fno = cs_fno.virt_by_kap.keys().map(|&k| l_from_kappa(k)).max().unwrap_or(0);
        let s2p1h_fno = mp2_core_hole_2p1h_by_l(cs_fno, l_fno);
        let fno_2h1p = crate::dcb::ip_ccsd::BareMp2IpSpace::build(cs_fno);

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

        Self { delta_2p1h_removal_au, cbs_2h1p, fno_2h1p }
    }

    /// Build a shared CBS-minus-FNO pair `(rem_lo, rem_hi)` for `TwoValenceDea` partial-wave CBS,
    /// constructing `cs_cbs`, `s2p1h_cbs`, and `cbs_2h1p` only once.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compute_for_dea_pair(
        df: &DiracFockAtom,
        full_hi: CoulombSpace,
        cs_lo: &CoulombSpace,
        cs_hi: &CoulombSpace,
        cc_l_max_hi: usize,
        n_virt_cbs: usize,
        core_min_energy_au: Option<f64>,
    ) -> (Self, Self) {
        let cs_cbs_owned;
        let cs_cbs = if df.cfg.l_max > cc_l_max_hi {
            drop(full_hi);
            let cbs_cfg = LccsdConfig {
                l_max: df.cfg.l_max,
                k_max: 2 * df.cfg.l_max + usize::from(cs_hi.breit_mode() != BreitMode::None),
                breit_mode: cs_hi.breit_mode(),
                recoil_mode: cs_hi.recoil_mode(),
                recoil_mass_me: cs_hi.recoil_mass_me(),
                n_virt_per_kappa: n_virt_cbs,
                core_min_energy_au,
                kernel_rank_tol: 1e-10,
                ..Default::default()
            };
            cs_cbs_owned = CoulombSpace::build(df, &cbs_cfg);
            &cs_cbs_owned
        } else {
            cs_cbs_owned = full_hi;
            &cs_cbs_owned
        };
        let l_cbs = cs_cbs.virt_by_kap.keys().map(|&k| l_from_kappa(k)).max().unwrap_or(0);
        let s2p1h_cbs = mp2_core_hole_2p1h_by_l(cs_cbs, l_cbs);
        let cbs_2h1p = crate::dcb::ip_ccsd::BareMp2IpSpace::build(cs_cbs);
        drop(cs_cbs_owned);
        let rem_lo = Self::from_cbs_parts(l_cbs, &s2p1h_cbs, cbs_2h1p.clone(), cs_lo);
        let rem_hi = Self::from_cbs_parts(l_cbs, &s2p1h_cbs, cbs_2h1p, cs_hi);
        (rem_lo, rem_hi)
    }

    /// Build the CBS-minus-FNO remainder for a DEA calculation, upgrading `full` to `df.cfg.l_max`
    /// when `df.cfg.l_max > cc_l_max` and dropping `full` immediately to minimize peak RAM.
    pub(crate) fn compute_for_dea(
        df: &DiracFockAtom,
        full: CoulombSpace,
        cs_fno: &CoulombSpace,
        cc_l_max: usize,
        n_virt_cbs: usize,
        core_min_energy_au: Option<f64>,
    ) -> Self {
        if df.cfg.l_max > cc_l_max {
            drop(full);
            let cbs_cfg = LccsdConfig {
                l_max: df.cfg.l_max,
                k_max: 2 * df.cfg.l_max + usize::from(cs_fno.breit_mode() != BreitMode::None),
                breit_mode: cs_fno.breit_mode(),
                recoil_mode: cs_fno.recoil_mode(),
                recoil_mass_me: cs_fno.recoil_mass_me(),
                n_virt_per_kappa: n_virt_cbs,
                core_min_energy_au,
                kernel_rank_tol: 1e-10,
                ..Default::default()
            };
            let cs_cbs = CoulombSpace::build(df, &cbs_cfg);
            Self::compute(&cs_cbs, cs_fno)
        } else {
            let rem = Self::compute(&full, cs_fno);
            drop(full);
            rem
        }
    }

    #[cfg(test)]
    pub(crate) fn shift_removal_au(&self, key: (usize, i32), eps_t: f64) -> f64 {
        let kap = key.1;
        let Some(ch_f) = self.fno_2h1p.channels.get(&kap) else {
            return 0.0;
        };
        let hole_keys: Vec<(usize, i32)> =
            ch_f.singles.iter().map(|&id| (self.fno_2h1p.orbs[id].n, kap)).collect();
        let nh = hole_keys.len();
        let mut s = vec![0.0; nh * nh];
        let mut ds = vec![0.0; nh * nh];
        self.add_channel_shift_and_overlap(kap, &hole_keys, eps_t, &mut s, &mut ds)
            .expect("matching channel keys in CoreHoleMp2CbsRemainder");
        let idx = hole_keys.iter().position(|&k| k == key).unwrap_or(0);
        s[idx * nh + idx]
    }

    /// Add the exact CBS-minus-FNO `2p1h` diagonal shift and full `n1 x n1` `2h1p` self-energy
    /// and overlap (`-d Sigma_2h1p / d eps`) into `(sig, dsig)` for channel `kap`.
    pub(crate) fn add_channel_shift_and_overlap(
        &self,
        kap: i32,
        hole_keys: &[(usize, i32)],
        eps_t: f64,
        sig: &mut [f64],
        dsig: &mut [f64],
    ) -> Result<(), String> {
        let nh = hole_keys.len();
        if sig.len() != nh * nh || dsig.len() != nh * nh {
            return Err(format!(
                "CBS remainder matrix size mismatch for kappa={kap}: got {} vs {}x{}",
                sig.len(),
                nh,
                nh
            ));
        }
        for (ih, &hk) in hole_keys.iter().enumerate() {
            sig[ih * nh + ih] += self.delta_2p1h_removal_au.get(&hk).copied().unwrap_or(0.0);
        }
        let add_space = |space: &crate::dcb::ip_ccsd::BareMp2IpSpace,
                         sign: f64,
                         sig: &mut [f64],
                         dsig: &mut [f64]|
         -> Result<(), String> {
            let Some(ch) = space.channels.get(&kap) else {
                return Ok(());
            };
            let n1 = ch.singles.len();
            if n1 != nh {
                return Err(format!(
                    "CBS remainder core shell count mismatch for kappa={kap}: {n1} vs {nh}"
                ));
            }
            for (ih, (&cid, &hk)) in ch.singles.iter().zip(hole_keys).enumerate() {
                let oc = &space.orbs[cid];
                if (oc.n, oc.kappa) != hk {
                    return Err(format!(
                        "CBS remainder core shell order mismatch at slot {ih} for kappa={kap}: ({}, {}) vs ({}, {})",
                        oc.n, oc.kappa, hk.0, hk.1
                    ));
                }
            }
            space.add_sigma_and_overlap_2h1p(kap, eps_t, sign, sig, dsig);
            Ok(())
        };
        add_space(&self.cbs_2h1p, 1.0, sig, dsig)?;
        add_space(&self.fno_2h1p, -1.0, sig, dsig)?;
        Ok(())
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
        .map(|&h| (0..2 * (k_coul_max + 1)).map(|k| build_b_vh(cs, &layout, k, h)).collect())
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
    let k_coul_max = cs.max_coulomb_multipole();
    let nv = layout.n_virt;
    let n_ch = layout.channels.len();
    let same_h = h1 == h2;
    let (x_dir, x_ex) = build_pair_x_dir_ex(cs, b_vh1, b_vh2, same_h, nv);

    let mut by_l = vec![0.0_f64; l_max + 1];
    for cm in 0..n_ch {
        let ch_m = &layout.channels[cm];
        let (lm, jm, em_vec) = (ch_m.l, ch_m.j, &ch_m.energies);
        let nm = ch_m.orb_ids.len();
        let off_m = layout.offsets[cm];
        for cr in 0..n_ch {
            let ch_r = &layout.channels[cr];
            let (jr, er_vec) = (ch_r.j, &ch_r.energies);
            let nr = ch_r.orb_ids.len();
            let off_r = layout.offsets[cr];
            let lp = lm.max(ch_r.l);

            let m = ch_m.orb_ids[0];
            let r = ch_r.orb_ids[0];
            let k1 = cs.two_leg_multipoles(m, r, h1, h2, k_coul_max);
            let (k1_lo, k1_hi) = k1.into_inner();
            let k2 = cs.two_leg_multipoles(m, r, h2, h1, k_coul_max);
            let (k2_lo, k2_hi) = k2.into_inner();

            for (k, xd_opt) in x_dir.iter().enumerate().take(k1_hi + 1).skip(k1_lo) {
                let ch = cs.pair_channel(k, m, h1);
                if ch != cs.pair_channel(k, r, h2) || cs.rank_ch(ch) == 0 {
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
                    let ch = cs.pair_channel(kp, m, h2);
                    if ch != cs.pair_channel(kp, r, h1) || cs.rank_ch(ch) == 0 {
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

#[cfg(test)]
#[path = "../unit_tests/dcb/fno.rs"]
mod tests;
