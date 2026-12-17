//! Pure ab initio four-component relativistic two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)`
//! solver built directly on the closed-shell `V^{N-2}` DKB `DiracFockAtom` and `SigmaInfEngine`.
//!
//! Physics architecture (Dzuba-Flambaum-Kozlov 1996 / Safronova et al. 2009):
//! 1. **One-body core-valence correlation `Sigma_1^(inf)`:**
//!    Each `kappa` channel (`l <= l_ci`) is transformed to the self-consistent Brueckner eigenbasis
//!    of `h_eff = h_DHF + lambda_kappa * Sigma_1^(inf)(E_kap)` (+ high-`l` cusp tail on `ord = 0`).
//!    In this basis `h_1` is strictly diagonal, and orbital `0` of each channel is the exact
//!    correlated `V^{N-2}` ionic target state (`Sr+ 5s, 4d, 5p`; `Yb+ 6s, 5d, 6p`; `He+ 1s`).
//! 2. **All-order 4c RPA screened two-body core polarization `Sigma_2^(RPA)`:**
//!    Reuses the precomputed static screened core response `W_k(0) = M_k(0) (I + M_k(0))^{-1}`
//!    from `SigmaInfEngine` across every multipole `k = 0..=k_max`:
//!    `V_eff^(k) = V_Coul^(k) + Sigma_2^(k) = b^(k)T (I - W_k(0)) b^(k)`.
//!    Cholesky-factorizing the SPD matrix `I - W_k(0) = (I + M_k(0))^{-1} = L_k L_k^T` preserves
//!    exact low-rank inner-product structure with zero runtime overhead over bare Coulomb CI,
//!    recovering `-alpha_d / (r1^2 r2^2) C^(1).C^(1) - alpha_q / (r1^3 r2^3) C^(2).C^(2) - ...`
//!    at long range with zero empirical cutoff radius.
//! 3. **Exact `jj`-coupled antisymmetrized two-electron CI (`J^pi` sectors):**
//!    Exact Wigner 6j coupling for arbitrary `(J, parity)` sectors (`0^+`, `1^+`, `0^-`, `1^-`,
//!    `2^-`, `2^+`, `3^+`, ...), plus Bloch surface amplitude projection ready for multi-channel
//!    Dirac-Bloch R-matrix MQDT (`dcb::mqdt_bloch`).

use std::collections::BTreeMap;

use crate::par::*;
use colmat::{Col, Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{ck_j, clebsch_gordan, wigner6j};
use crate::constants::HA_TO_CM;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, DiracSpinor};
use crate::dcb::dirac_fock::{all_kappas_up_to_l, DiracFockAtom};
use crate::dcb::ip_ccsd::{solve_cbs_ip_ccsd_core_holes, CbsIpHoleConfig, CbsIpHoleState};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::dcb::sigma_inf::SigmaInfEngine;

mod clock_rpa;
mod open_core;
mod sigma2_extra;

#[cfg(test)]
use clock_rpa::*;
pub(crate) use clock_rpa::{build_brueckner_z_norm, Rpa4cValenceDipoleCache};
pub use clock_rpa::{solve_divalent_clock_4c, try_solve_divalent_clock_4c};
use open_core::*;
pub use open_core::{
    solve_sector_1o_with_open_core, DivalentClock4cConfig, DivalentClock4cResult, OpenCore3p1hCsf,
};
use sigma2_extra::*;

/// Configuration for the relativistic 4c two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` solver.
#[derive(Debug, Clone)]
pub struct DivalentCiConfig {
    /// Maximum single-particle valence angular momentum `l_ci` included in two-electron CI (`4` default).
    pub l_ci: usize,
    /// Number of lowest Brueckner valence/virtual orbitals retained per `kappa` channel for `l <= 2` (`12` default).
    pub n_orb_per_kappa: usize,
    /// Number of correlating orbitals per `kappa` channel for high `l >= 3` (`8` default; cuts `J=2` CSF count by ~4x).
    pub n_orb_high_l: usize,
    /// Include one-body all-order core-valence self-energy `Sigma_1^(inf)` (`true` default).
    pub include_sigma1: bool,
    /// Include all-order static 4c RPA screened two-body core-polarization `Sigma_2 = -W_k(0)` (`true` default).
    pub include_sigma2: bool,
    /// Include exact 2nd-order exchange core-polarization `Sigma_2^{(cp, ex)}` (left-exchange,
    /// right-exchange, and double-exchange including unnatural-parity multipoles; `false` default
    /// for backward compatibility, enabled in `DivalentClock4cConfig`).
    pub include_sigma2_exchange: bool,
    /// Include exact Pauli-blocked core-core hole-hole box diagram `Sigma_2^{(hh)}` (`false` default
    /// for backward compatibility, enabled in `DivalentClock4cConfig`).
    pub include_sigma2_hh: bool,
    /// Use bare-denominator static polarization `M_k^{(no-hp)}(0)` (without valence `V_hp` ladder
    /// inflation) in direct `Sigma_2^{(RPA)}` (`false` default).
    pub sigma2_no_hp: bool,
    /// Core orbital energy floor (Ha) for `Sigma_2^{(cp, ex)}` and `Sigma_2^{(hh)}` (`-25.0` default).
    pub sigma2_core_min_au: f64,
    /// Include `l > l_max` asymptotic cusp extrapolation on the lowest orbital of each `l <= 3` channel (`true` default).
    pub include_l_extrap_sigma1: bool,
    /// Optional pure ab initio per-`kappa` scaling factors `lambda_kappa` for `Sigma_1^(inf)`
    /// (e.g. calibrated to `V^{N-2}` ion `CBS-EA-CCSD(T)` Rydberg orbitals; defaults to `1.0`).
    pub sigma1_scale_by_kappa: BTreeMap<i32, f64>,
    /// Evaluate `Sigma_1^(inf)` at Rydberg threshold `E = 0.0` for the Brueckner orbital basis
    /// (`false` default for low-`n` CI; `true` recommended for high-`n` Bloch-MQDT scattering so
    /// outer Rydberg `ord >= 1` orbitals experience exact threshold `Sigma_1(E = 0)` while `ord = 0`
    /// keeps its own self-consistent energy).
    pub sigma1_eval_at_threshold: bool,
    /// Optional pure ab initio `ord = 0` ionic target threshold energies (Ha relative to `V^{N-2}`
    /// core, e.g. from `CBS-EA-CCSD(T)`), overriding `e_br[0]` without rescaling `ord >= 1`.
    pub target_energies_override: BTreeMap<i32, f64>,
}

impl Default for DivalentCiConfig {
    fn default() -> Self {
        Self {
            l_ci: 4,
            n_orb_per_kappa: 12,
            n_orb_high_l: 8,
            include_sigma1: true,
            include_sigma2: true,
            include_sigma2_exchange: false,
            include_sigma2_hh: false,
            sigma2_no_hp: false,
            sigma2_core_min_au: -25.0,
            include_l_extrap_sigma1: true,
            sigma1_scale_by_kappa: BTreeMap::new(),
            sigma1_eval_at_threshold: false,
            target_energies_override: BTreeMap::new(),
        }
    }
}

/// One single-particle Brueckner valence orbital inside [`DivalentCiSpace`].
#[derive(Debug, Clone)]
pub struct CiValenceOrbital {
    /// Index in `DivalentCiSpace::orbs`.
    pub id: usize,
    /// Principal quantum number `n` of the corresponding ionic level (`n_min + ord`).
    pub n: usize,
    /// Zero-based radial order within channel `kappa` (`0` = lowest ionic target state).
    pub ord: usize,
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    /// Brueckner one-electron eigenvalue `e_br` in Hartrees (relative to the `V^{N-2}` core).
    pub energy_au: f64,
    /// Bare DHF eigenvalue of the corresponding `ord` state (diagnostic).
    pub e_dhf_au: f64,
    /// Optional Bloch surface amplitude `u_p(r_0)` at the reaction-sphere boundary `r_0`
    /// (populated when built from a Bloch-basis `DiracFockAtom`).
    pub u_r0: f64,
    /// Expansion coefficients in the underlying `n_k` DHF virtuals of channel `kappa`.
    pub dhf_coeffs: Vec<f64>,
}

/// Precomputed Brueckner one-body basis and RPA-screened low-rank two-body Coulomb factors
/// for fast multi-sector two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` diagonalization.
pub struct DivalentCiSpace {
    pub z: u32,
    pub z_net_core: u32,
    pub cfg: DivalentCiConfig,
    /// All active single-particle valence orbitals in the Brueckner eigenbasis.
    pub orbs: Vec<CiValenceOrbital>,
    /// Orbital indices grouped by Dirac `kappa`.
    pub orbs_by_kap: BTreeMap<i32, Vec<usize>>,
    /// Maximum Coulomb multipole rank `k_coul_max` retained in `b_scr`.
    pub k_coul_max: usize,
    /// Low-rank screened factors `b_scr[k][p * n_orb + q]` such that
    /// `b_scr[k][a, c] . b_scr[k][b, d] == b_bare[k][a, c]^T (I - W_k(0)) b_bare[k][b, d]`.
    b_scr: Vec<Vec<Option<Vec<f64>>>>,
    /// Optional GEMM-precomputed exchange core-polarization `Sigma_2^{(cp, ex)}` & hole-hole `Sigma_2^{(hh)}`.
    sigma2_extra: Option<Sigma2ExtraTables>,
}

/// Resolved `J^pi` two-electron CI sector eigenspectrum.
#[derive(Debug, Clone)]
pub struct CiSectorSolution {
    pub j_tot: usize,
    /// Spatial parity: `0` for even (`+`), `1` for odd (`-`).
    pub parity: usize,
    /// Ordered `jj`-coupled antisymmetrized pair CSFs `(a, b)` with `a <= b`.
    pub csfs: Vec<(usize, usize)>,
    /// Total two-electron energies `E_k` in Hartrees (relative to the `V^{N-2}` closed-shell core).
    pub energies_au: Vec<f64>,
    /// Eigenvector columns `eigvecs[(i_csf, k)]` normalized to `sum_i |C_{i,k}|^2 = 1`.
    pub eigvecs: Mat<f64>,
}

impl CiSectorSolution {
    /// Dominant configuration `(a, b, weight)` of eigenstate `root`, or `None` if the sector is
    /// empty or `root` is out of range.
    pub fn dominant_config(&self, root: usize) -> Option<(usize, usize, f64)> {
        if self.csfs.is_empty() || root >= self.eigvecs.ncols() {
            return None;
        }
        let mut best_i = 0usize;
        let mut best_w = -1.0_f64;
        for i in 0..self.csfs.len() {
            let w = self.eigvecs[(i, root)].powi(2);
            if w > best_w {
                best_w = w;
                best_i = i;
            }
        }
        let (a, b) = self.csfs[best_i];
        Some((a, b, best_w))
    }

    /// Exact antisymmetrized projection `<(t, m) J |_A Psi_root>` for target orbital `t`
    /// and outer orbital `m` (returns `0.0` if `(t, m)` is not in this `(J, parity)` sector).
    pub fn pair_amplitude(&self, t: usize, m: usize, jt: f64, jm: f64, root: usize) -> f64 {
        let (a, b, sign) = if t <= m {
            (t, m, if t == m { std::f64::consts::SQRT_2 } else { 1.0 })
        } else {
            (m, t, -phase_f(jm + jt - (self.j_tot as f64)))
        };
        if let Ok(idx) = self.csfs.binary_search(&(a, b)) {
            sign * self.eigvecs[(idx, root)]
        } else {
            0.0
        }
    }
}

pub(crate) use crate::angular::phase_f;

/// Compute a real square-root factor `L` (`n x n`) such that `L^T L = (I + M_k(0))^{-1} = I - W_k(0)`
/// directly from the PSD bare static polarization matrix `M_k(0)`.
///
/// Computing from `I + M_k(0)` directly guarantees strict positive-definiteness even if the caller's
/// `SigmaInfEngine` was built with `include_screening: false`, and avoids double-subtraction loss.
fn screened_metric_sqrt_from_m0(m0: &Mat<f64>) -> Mat<f64> {
    let n = m0.nrows();
    let mut a = crate::linalg::symmetrize(m0);
    for i in 0..n {
        a[(i, i)] += 1.0;
    }
    if let Some(l_mat) = crate::linalg::cholesky_lower(&a) {
        let eye = Mat::<f64>::identity(n, n);
        if let Some(l_inv) = crate::linalg::solve_lower_triangular_mat(&l_mat, &eye) {
            // `A = L L^T  =>  A^{-1} = (L^{-1})^T (L^{-1})`
            return l_inv;
        }
    }
    let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&a);
    let mut out = Mat::<f64>::zeros(n, n);
    for col in 0..n {
        let s = eig_vals[col].max(1.0e-12).recip().sqrt();
        for row in 0..n {
            out[(col, row)] = s * eig_vecs[(row, col)];
        }
    }
    out
}

impl DivalentCiSpace {
    /// Build the two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` space from a converged
    /// `V^{N-2}` `DiracFockAtom` and its `SigmaInfEngine`.
    ///
    /// Pass `u_r0_map = Some(&map)` when `df` is a Bloch-basis atom (`df_r0.to_bloch_basis()`)
    /// to populate exact reaction-sphere surface amplitudes `u_r0` on every Brueckner orbital.
    pub fn build(
        df: &DiracFockAtom,
        eng: &SigmaInfEngine,
        u_r0_map: Option<&BTreeMap<i32, Vec<f64>>>,
        mut cfg: DivalentCiConfig,
    ) -> Self {
        cfg.l_ci = cfg.l_ci.min(eng.cfg.l_max);
        let kappas = all_kappas_up_to_l(cfg.l_ci);
        let has_core = !df.core_orbitals.is_empty();

        // 1. Build per-kappa Brueckner eigenbasis `h_eff = h_DHF + lam * Sigma_1^(inf)(e_ref)`
        struct KapBrueckner {
            kappa: i32,
            cs_orb_ids: Vec<usize>,
            u_mat: Mat<f64>,
            orbs: Vec<CiValenceOrbital>,
        }

        let kap_blocks: Vec<KapBrueckner> = kappas
            .par_iter()
            .filter_map(|&kap| {
                let virt_ids = eng.cs.virt_by_kap.get(&kap)?;
                let l = l_from_kappa(kap);
                let lim = if l <= 2 { cfg.n_orb_per_kappa } else { cfg.n_orb_high_l };
                let n_k = lim.min(virt_ids.len());
                if n_k == 0 {
                    return None;
                }
                let orb_ids = &virt_ids[..n_k];
                let j = j_from_kappa(kap);
                let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
                let spec = df.spectrum.get(&kap)?;
                let n_min = spec.get(n_occ).map(|s| s.n).unwrap_or(l + 1);

                // Bare DHF surface amplitudes `u_dhf[i]` at `r_0` if Bloch basis was supplied
                let u_dhf: Vec<f64> = if let Some(umap) = u_r0_map {
                    if let Some(u_raw) = umap.get(&kap) {
                        let u_vec = crate::linalg::col_from_slice(u_raw);
                        (0..n_k)
                            .map(|i| {
                                spec.get(n_occ + i)
                                    .map(|sp| {
                                        let c = crate::linalg::col_from_slice(&sp.coeffs);
                                        crate::linalg::dot(u_vec.as_ref(), c.as_ref())
                                    })
                                    .unwrap_or(0.0)
                            })
                            .collect()
                    } else {
                        vec![0.0; n_k]
                    }
                } else {
                    vec![0.0; n_k]
                };

                let e_dhf_vec: Vec<f64> =
                    orb_ids.iter().map(|&oid| eng.cs.orbs[oid].energy_au).collect();

                let (e_br, u_mat) = if cfg.include_sigma1 && has_core {
                    let v0 = orb_ids[0];
                    let e_dhf0 = e_dhf_vec[0];
                    let fks0 = eng.compute_state_screening_factors(v0, e_dhf0);
                    let lam = cfg.sigma1_scale_by_kappa.get(&kap).copied().unwrap_or(1.0);

                    let diag_sigma = |e_ev: f64, fks: &[f64], scale: f64| -> (Vec<f64>, Mat<f64>) {
                        let sig = eng.sigma_total_matrix_with_fk(orb_ids, e_ev, fks);
                        let mut h = Scale(scale) * crate::linalg::symmetrize(&sig);
                        for i in 0..n_k {
                            h[(i, i)] += e_dhf_vec[i];
                        }
                        let (evs, mut u) = crate::linalg::symmetric_eigen(&h);
                        for new_c in 0..n_k {
                            // Fix sign so diagonal overlap with the corresponding DHF orbital is positive
                            if u[(new_c, new_c)] < 0.0 {
                                for r in 0..n_k {
                                    u[(r, new_c)] = -u[(r, new_c)];
                                }
                            }
                        }
                        (evs, u)
                    };

                    // Self-consistent `ord = 0` ionic target energy (only needed if not overridden)
                    let mut e_eval = e_dhf0;
                    let mut evals = Vec::new();
                    let mut evecs = Mat::<f64>::identity(n_k, n_k);
                    if !cfg.sigma1_eval_at_threshold
                        || !cfg.target_energies_override.contains_key(&kap)
                    {
                        let lam0 = if cfg.sigma1_eval_at_threshold { 1.0 } else { lam };
                        for _iter in 0..3 {
                            let (evs, u) = diag_sigma(e_eval, &fks0, lam0);
                            evals = evs;
                            evecs = u;
                            if (evals[0] - e_eval).abs() < 1.0e-5 {
                                break;
                            }
                            e_eval = evals[0];
                        }
                        if cfg.include_l_extrap_sigma1
                            && l <= 3
                            && !cfg.target_energies_override.contains_key(&kap)
                        {
                            let de_lex = eng.high_l_extrapolation_shift(v0, evals[0]);
                            evals[0] += de_lex;
                        }
                    }

                    // In Rydberg Bloch-MQDT mode, build the orthonormal Brueckner scattering basis
                    // at threshold `E = 0.0` (so `ord >= 1` Rydberg/continuum orbitals experience
                    // exact threshold `Sigma_1(E = 0)`), while preserving the exact `ord = 0`
                    // ionic target threshold energy!
                    if cfg.sigma1_eval_at_threshold {
                        let e0_target = cfg
                            .target_energies_override
                            .get(&kap)
                            .copied()
                            .unwrap_or_else(|| evals[0]);
                        let v_ryd = orb_ids[1.min(n_k - 1)];
                        let e_ryd = e_dhf_vec[1.min(n_k - 1)];
                        let fks_ryd = eng.compute_state_screening_factors(v_ryd, e_ryd);
                        let (mut evs_thr, u_thr) = diag_sigma(0.0, &fks_ryd, lam);
                        evs_thr[0] = e0_target;
                        (evs_thr, u_thr)
                    } else {
                        if let Some(&e0_ov) = cfg.target_energies_override.get(&kap) {
                            evals[0] = e0_ov;
                        }
                        (evals, evecs)
                    }
                } else {
                    let mut evs = e_dhf_vec.clone();
                    if let Some(&e0_ov) = cfg.target_energies_override.get(&kap) {
                        evs[0] = e0_ov;
                    }
                    (evs, Mat::<f64>::identity(n_k, n_k))
                };

                let mut orbs = Vec::with_capacity(n_k);
                for ord in 0..n_k {
                    let mut u_r0 = 0.0;
                    let mut coeffs = Vec::with_capacity(n_k);
                    for r in 0..n_k {
                        let c = u_mat[(r, ord)];
                        coeffs.push(c);
                        u_r0 += c * u_dhf[r];
                    }
                    orbs.push(CiValenceOrbital {
                        id: 0,
                        n: n_min + ord,
                        ord,
                        kappa: kap,
                        l,
                        j,
                        energy_au: e_br[ord],
                        e_dhf_au: e_dhf_vec[ord],
                        u_r0,
                        dhf_coeffs: coeffs,
                    });
                }

                Some(KapBrueckner { kappa: kap, cs_orb_ids: orb_ids.to_vec(), u_mat, orbs })
            })
            .collect();

        // Flatten orbitals and assign contiguous IDs
        let mut orbs = Vec::new();
        let mut orbs_by_kap: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
        let mut kap_offset: BTreeMap<i32, usize> = BTreeMap::new();
        for kb in &kap_blocks {
            let base = orbs.len();
            kap_offset.insert(kb.kappa, base);
            let mut ids = Vec::with_capacity(kb.orbs.len());
            for (loc, o) in kb.orbs.iter().enumerate() {
                let mut o_new = o.clone();
                o_new.id = base + loc;
                ids.push(o_new.id);
                orbs.push(o_new);
            }
            orbs_by_kap.insert(kb.kappa, ids);
        }
        let n_orb = orbs.len();
        let k_coul_max = (2 * cfg.l_ci).min(eng.k_coul_max);

        // 2. Transform low-rank Coulomb factors into the Brueckner eigenbasis and apply exact
        //    all-order static 4c RPA core-polarization screening `L_k^T L_k = I - W_k(0)`!
        let b_scr: Vec<Vec<Option<Vec<f64>>>> = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = eng.cs.rank(k);
                let mut table: Vec<Option<Vec<f64>>> = vec![None; n_orb * n_orb];
                if rk == 0 {
                    return table;
                }
                let l_scr: Option<Mat<f64>> = if cfg.include_sigma2 && has_core {
                    if cfg.sigma2_no_hp {
                        eng.static_bare_m0_no_hp(k, &[], &BTreeMap::new())
                            .map(|m0| screened_metric_sqrt_from_m0(&m0))
                    } else {
                        eng.static_bare_m0(k).map(screened_metric_sqrt_from_m0)
                    }
                } else {
                    None
                };

                for (ik1, kb1) in kap_blocks.iter().enumerate() {
                    let n1 = kb1.cs_orb_ids.len();
                    let off1 = kap_offset[&kb1.kappa];
                    let j1 = j_from_kappa(kb1.kappa);
                    for kb2 in kap_blocks.iter().skip(ik1) {
                        let n2 = kb2.cs_orb_ids.len();
                        let off2 = kap_offset[&kb2.kappa];
                        let j2 = j_from_kappa(kb2.kappa);

                        // Check if multipole `k` is angular-allowed between `kb1` and `kb2`
                        if eng.cs.b_factor(k, kb1.cs_orb_ids[0], kb2.cs_orb_ids[0]).is_none() {
                            continue;
                        }

                        // Transform `(mu, nu) -> (p, q)` for every low-rank component `alpha in 0..rk`:
                        // `B_br(p, q; alpha) = sum_{mu, nu} U1(mu, p) * B_bare(mu, nu; alpha) * U2(nu, q)`
                        // Stored as `mat_br` of shape `rk x (n1 * n2)` so screening is a single GEMM `L_scr * mat_br`!
                        let mut mat_br = Mat::<f64>::zeros(rk, n1 * n2);
                        let mut slice_buf = Mat::<f64>::zeros(n1, n2);
                        for alpha in 0..rk {
                            for mu in 0..n1 {
                                let id1 = kb1.cs_orb_ids[mu];
                                for nu in 0..n2 {
                                    let id2 = kb2.cs_orb_ids[nu];
                                    slice_buf[(mu, nu)] =
                                        eng.cs.b_factor(k, id1, id2).unwrap()[alpha];
                                }
                            }
                            let tmp = crate::linalg::matmul(
                                &crate::linalg::matmul_tr_a(&kb1.u_mat, &slice_buf),
                                &kb2.u_mat,
                            );
                            for p in 0..n1 {
                                for q in 0..n2 {
                                    mat_br[(alpha, p * n2 + q)] = tmp[(p, q)];
                                }
                            }
                        }

                        let mat_fin = if let Some(ls) = &l_scr {
                            crate::linalg::matmul(ls, &mat_br)
                        } else {
                            mat_br
                        };

                        let ph = phase_f(j1 - j2);
                        for p in 0..n1 {
                            for q in 0..n2 {
                                let gp = off1 + p;
                                let gq = off2 + q;
                                let mut v = Vec::with_capacity(rk);
                                for alpha in 0..rk {
                                    v.push(mat_fin[(alpha, p * n2 + q)]);
                                }
                                if gp != gq {
                                    let v_tr: Vec<f64> = v.iter().map(|&x| ph * x).collect();
                                    table[gq * n_orb + gp] = Some(v_tr);
                                }
                                table[gp * n_orb + gq] = Some(v);
                            }
                        }
                    }
                }
                table
            })
            .collect();

        let sigma2_extra = if cfg.include_sigma2
            && has_core
            && (cfg.include_sigma2_exchange || cfg.include_sigma2_hh)
        {
            Some(Sigma2ExtraTables::build(
                eng,
                &orbs,
                &orbs_by_kap,
                k_coul_max,
                cfg.sigma2_core_min_au,
                cfg.include_sigma2_exchange,
                cfg.include_sigma2_hh,
                &[],
                &BTreeMap::new(),
            ))
        } else {
            None
        };

        Self {
            z: df.cfg.z,
            z_net_core: df.cfg.z_net,
            cfg,
            orbs,
            orbs_by_kap,
            k_coul_max,
            b_scr,
            sigma2_extra,
        }
    }

    /// Evaluate the exact un-antisymmetrized `jj`-coupled two-body matrix element
    /// `<(a b) J | V_eff | (c d) J> = sum_k (-1)^{jb + jc + J} {ja jb J; jd jc k} (b_scr(k,a,c) . b_scr(k,b,d))`.
    #[inline]
    pub fn v_dir_j(&self, a: usize, b: usize, c: usize, d: usize, j_tot: usize) -> f64 {
        let oa = &self.orbs[a];
        let ob = &self.orbs[b];
        let oc = &self.orbs[c];
        let od = &self.orbs[d];
        let k_lo = oa.l.abs_diff(oc.l).max(ob.l.abs_diff(od.l));
        let k_hi = (oa.l + oc.l).min(ob.l + od.l).min(self.k_coul_max);
        if k_lo > k_hi {
            return 0.0;
        }
        let n_orb = self.orbs.len();
        let jf = j_tot as f64;
        let ph = phase_f(ob.j + oc.j + jf);
        let mut sum = 0.0;
        for (k, b_k) in self.b_scr.iter().enumerate().take(k_hi + 1).skip(k_lo) {
            if !(oa.l + oc.l + k).is_multiple_of(2) || !(ob.l + od.l + k).is_multiple_of(2) {
                continue;
            }
            let (Some(bac), Some(bbd)) = (&b_k[a * n_orb + c], &b_k[b * n_orb + d]) else {
                continue;
            };
            let w6 = wigner6j(oa.j, ob.j, jf, od.j, oc.j, k as f64);
            if w6 == 0.0 {
                continue;
            }
            let mut dot = 0.0;
            for (x, y) in bac.iter().zip(bbd.iter()) {
                dot += x * y;
            }
            sum += w6 * dot;
        }
        ph * sum
    }

    #[inline]
    fn v_dir_j_with_w6(
        &self,
        w6_tbl: &Wigner6jSectorTable,
        a: usize,
        b: usize,
        c: usize,
        d: usize,
        j_tot: usize,
    ) -> f64 {
        let oa = &self.orbs[a];
        let ob = &self.orbs[b];
        let oc = &self.orbs[c];
        let od = &self.orbs[d];
        let k_lo = oa.l.abs_diff(oc.l).max(ob.l.abs_diff(od.l));
        let k_hi = (oa.l + oc.l).min(ob.l + od.l).min(self.k_coul_max);
        if k_lo > k_hi {
            return 0.0;
        }
        let n_orb = self.orbs.len();
        let jf = j_tot as f64;
        let ph = phase_f(ob.j + oc.j + jf);
        let idx_ac = a * n_orb + c;
        let idx_bd = b * n_orb + d;
        let mut sum = 0.0;
        for (k, b_k) in self.b_scr.iter().enumerate().take(k_hi + 1).skip(k_lo) {
            if !(oa.l + oc.l + k).is_multiple_of(2) || !(ob.l + od.l + k).is_multiple_of(2) {
                continue;
            }
            let w6 = w6_tbl.get(a, b, c, d, k);
            if w6 == 0.0 {
                continue;
            }
            let (Some(bac), Some(bbd)) = (&b_k[idx_ac], &b_k[idx_bd]) else {
                continue;
            };
            let mut dot = 0.0;
            for (x, y) in bac.iter().zip(bbd.iter()) {
                dot += x * y;
            }
            sum += w6 * dot;
        }
        ph * sum
    }

    #[inline]
    fn v_anti_j_sector(
        &self,
        w6_tbl: &Wigner6jSectorTable,
        hh_cache: Option<&Sigma2HhSectorCache>,
        bra: (usize, (usize, usize)),
        ket: (usize, (usize, usize)),
        j_tot: usize,
    ) -> f64 {
        let (i, (a, b)) = bra;
        let (j, (c, d)) = ket;
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.v_dir_j_with_w6(w6_tbl, a, b, c, d, j_tot);
        let ex_sign = -phase_f(self.orbs[c].j + self.orbs[d].j - (j_tot as f64));
        let v2 = self.v_dir_j_with_w6(w6_tbl, a, b, d, c, j_tot);
        let mut total = norm_ab * norm_cd * (v1 + ex_sign * v2);
        if let Some(extra) = &self.sigma2_extra {
            total += extra.s2_cp_ex_anti_j_with_w6(&self.orbs, w6_tbl, (a, b), (c, d), j_tot);
        }
        if let Some(hh) = hh_cache {
            total += hh.element(i, j);
        }
        total
    }

    /// Exact antisymmetrized normalized `jj`-coupled two-body matrix element `<(ab)J|_A V_eff |(cd)J>_A`.
    #[inline]
    pub fn v_anti_j(&self, a: usize, b: usize, c: usize, d: usize, j_tot: usize) -> f64 {
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.v_dir_j(a, b, c, d, j_tot);
        let ex_sign = -phase_f(self.orbs[c].j + self.orbs[d].j - (j_tot as f64));
        let v2 = self.v_dir_j(a, b, d, c, j_tot);
        let mut total = norm_ab * norm_cd * (v1 + ex_sign * v2);
        if let Some(extra) = &self.sigma2_extra {
            total += extra.s2_cp_ex_anti_j(&self.orbs, a, b, c, d, j_tot);
            total += extra.s2_hh_anti_j(&self.orbs, a, b, c, d, j_tot);
        }
        total
    }

    /// Enumerate all normalized antisymmetrized `jj`-coupled pair CSFs `(a <= b)` for `(j_tot, parity)`.
    pub fn enumerate_csfs(&self, j_tot: usize, parity: usize) -> Vec<(usize, usize)> {
        let jf = j_tot as f64;
        let mut csfs = Vec::new();
        for (a, oa) in self.orbs.iter().enumerate() {
            for (b, ob) in self.orbs.iter().enumerate().skip(a) {
                if (oa.l + ob.l) % 2 != parity % 2 {
                    continue;
                }
                if jf < (oa.j - ob.j).abs() - 1.0e-9 || jf > oa.j + ob.j + 1.0e-9 {
                    continue;
                }
                if a == b && j_tot % 2 == 1 {
                    continue;
                }
                csfs.push((a, b));
            }
        }
        csfs
    }

    /// Assemble and diagonalize the full two-electron `CI + Sigma_1^(inf) + Sigma_2^(RPA)`
    /// Hamiltonian in symmetry sector `(j_tot, parity)`.
    ///
    /// Pass `include_v12 = false` for the non-interacting two-electron oracle (`V_12 = 0`).
    /// Assemble the interacting two-electron `CI + Sigma_1^(inf) + Sigma_2^(RPA)` Hamiltonian in
    /// symmetry sector `(j_tot, parity)` and compute either all eigenpairs (`n_roots = None`) or
    /// the lowest `n_roots` eigenpairs (`Some(k)`) via Block-Davidson.
    fn solve_sector_impl(
        &self,
        j_tot: usize,
        parity: usize,
        include_v12: bool,
        n_roots: Option<usize>,
    ) -> CiSectorSolution {
        let parity = parity % 2;
        let csfs = self.enumerate_csfs(j_tot, parity);
        let n = csfs.len();
        if n == 0 {
            return CiSectorSolution {
                j_tot,
                parity,
                csfs,
                energies_au: Vec::new(),
                eigvecs: Mat::zeros(0, 0),
            };
        }

        let w6_tbl =
            include_v12.then(|| Wigner6jSectorTable::build(&self.orbs, j_tot, self.k_coul_max));
        let hh_cache = include_v12
            .then(|| {
                self.sigma2_extra
                    .as_ref()
                    .and_then(|ex| ex.build_hh_sector_cache(&self.orbs, &csfs, j_tot, parity))
            })
            .flatten();

        // Parallel upper-triangle Hamiltonian assembly
        let rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (a, b) = csfs[i];
                let mut row = vec![0.0; n - i];
                let e_diag = self.orbs[a].energy_au + self.orbs[b].energy_au;
                if let Some(w6) = w6_tbl.as_ref() {
                    row[0] = e_diag
                        + self.v_anti_j_sector(
                            w6,
                            hh_cache.as_ref(),
                            (i, (a, b)),
                            (i, (a, b)),
                            j_tot,
                        );
                    for (off, &(c, d)) in csfs.iter().enumerate().skip(i + 1) {
                        row[off - i] = self.v_anti_j_sector(
                            w6,
                            hh_cache.as_ref(),
                            (i, (a, b)),
                            (off, (c, d)),
                            j_tot,
                        );
                    }
                } else {
                    row[0] = e_diag;
                }
                row
            })
            .collect();

        let mut h_mat = Mat::<f64>::zeros(n, n);
        for (i, row) in rows.into_iter().enumerate() {
            h_mat[(i, i)] = row[0];
            for (k, val) in row.into_iter().enumerate().skip(1) {
                let j = i + k;
                h_mat[(i, j)] = val;
                h_mat[(j, i)] = val;
            }
        }

        let (energies_au, eigvecs) = match n_roots {
            Some(k) => crate::linalg::symmetric_eigen_lowest(&h_mat, k),
            None => crate::linalg::symmetric_eigen_presym(&h_mat),
        };

        CiSectorSolution { j_tot, parity, csfs, energies_au, eigvecs }
    }

    pub fn solve_sector_with_v12(
        &self,
        j_tot: usize,
        parity: usize,
        include_v12: bool,
    ) -> CiSectorSolution {
        self.solve_sector_impl(j_tot, parity, include_v12, None)
    }

    /// Assemble and diagonalize the interacting two-electron `CI + Sigma_1^(inf) + Sigma_2^(RPA)`
    /// Hamiltonian in symmetry sector `(j_tot, parity)`.
    pub fn solve_sector(&self, j_tot: usize, parity: usize) -> CiSectorSolution {
        self.solve_sector_impl(j_tot, parity, true, None)
    }

    /// Assemble the interacting two-electron Hamiltonian in symmetry sector `(j_tot, parity)` and
    /// extract only the lowest `n_roots` eigenpairs (exact to `1e-11` via Block-Davidson).
    pub fn solve_sector_lowest(
        &self,
        j_tot: usize,
        parity: usize,
        n_roots: usize,
    ) -> CiSectorSolution {
        self.solve_sector_impl(j_tot, parity, true, Some(n_roots))
    }

    /// Look up the lowest Brueckner orbital (`ord = 0`) in channel `kappa`.
    pub fn target_orbital(&self, kappa: i32) -> Option<&CiValenceOrbital> {
        let id = *self.orbs_by_kap.get(&kappa)?.first()?;
        self.orbs.get(id)
    }

    /// Reconstruct the exact 4-component Brueckner Dirac spinor `(P, Q)` on `df.grid`
    /// for every active orbital in `self.orbs`.
    pub fn brueckner_spinors(&self, df: &DiracFockAtom) -> Vec<DiracSpinor> {
        let nq = df.grid.n_quad();
        self.orbs
            .iter()
            .map(|o| {
                let n_occ = *df.n_core_by_kappa.get(&o.kappa).unwrap_or(&0);
                let spec = &df.spectrum[&o.kappa];
                let mut p = vec![0.0; nq];
                let mut q = vec![0.0; nq];
                for (mu, &c) in o.dhf_coeffs.iter().enumerate() {
                    if c == 0.0 {
                        continue;
                    }
                    let sp = &spec[n_occ + mu];
                    for iq in 0..nq {
                        p[iq] += c * sp.p[iq];
                        q[iq] += c * sp.q[iq];
                    }
                }
                DiracSpinor {
                    n: o.n,
                    l: o.l,
                    j: o.j,
                    kappa: o.kappa,
                    energy_au: o.energy_au,
                    p,
                    q,
                    dp_plus: Vec::new(),
                    dq_minus: Vec::new(),
                    coeffs: Vec::new(),
                }
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "../unit_tests/dcb/ci_mbpt/spectator_benchmark.rs"]
mod spectator_benchmark;
#[cfg(test)]
#[path = "../unit_tests/dcb/ci_mbpt/spectator_dc_test.rs"]
mod spectator_dc_test;

#[cfg(test)]
#[path = "../unit_tests/dcb/ci_mbpt.rs"]
mod tests;
