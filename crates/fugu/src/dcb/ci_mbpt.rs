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
use nalgebra::{DMatrix, DVector};

use crate::angular::wigner6j;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::{all_kappas_up_to_l, DiracFockAtom};
use crate::dcb::sigma_inf::SigmaInfEngine;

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
    pub eigvecs: DMatrix<f64>,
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

#[inline]
pub(crate) fn phase_f(x: f64) -> f64 {
    let n = x.round() as i32;
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Compute a real square-root factor `L` (`n x n`) such that `L^T L = (I + M_k(0))^{-1} = I - W_k(0)`
/// directly from the PSD bare static polarization matrix `M_k(0)`.
///
/// Computing from `I + M_k(0)` directly guarantees strict positive-definiteness even if the caller's
/// `SigmaInfEngine` was built with `include_screening: false`, and avoids double-subtraction loss.
fn screened_metric_sqrt_from_m0(m0: &DMatrix<f64>) -> DMatrix<f64> {
    let n = m0.nrows();
    let mut a = 0.5 * (m0 + m0.transpose());
    for i in 0..n {
        a[(i, i)] += 1.0;
    }
    if let Some(chol) = a.clone().cholesky() {
        if let Some(l_inv) = chol.l().try_inverse() {
            // `A = L L^T  =>  A^{-1} = (L^{-1})^T (L^{-1})`
            return l_inv;
        }
    }
    let eig = a.symmetric_eigen();
    let mut out = DMatrix::<f64>::zeros(n, n);
    for col in 0..n {
        let s = eig.eigenvalues[col].max(1.0e-12).recip().sqrt();
        for row in 0..n {
            out[(col, row)] = s * eig.eigenvectors[(row, col)];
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
            u_mat: DMatrix<f64>,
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
                        let u_vec = DVector::from_column_slice(u_raw);
                        (0..n_k)
                            .map(|i| {
                                spec.get(n_occ + i)
                                    .map(|sp| u_vec.dot(&DVector::from_column_slice(&sp.coeffs)))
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

                    let diag_sigma = |e_ev: f64,
                                      fks: &[f64],
                                      scale: f64|
                     -> (Vec<f64>, DMatrix<f64>) {
                        let sig = eng.sigma_total_matrix_with_fk(orb_ids, e_ev, fks);
                        let mut h = (&sig + sig.transpose()) * (0.5 * scale);
                        for i in 0..n_k {
                            h[(i, i)] += e_dhf_vec[i];
                        }
                        let eig = h.symmetric_eigen();
                        let mut order: Vec<usize> = (0..n_k).collect();
                        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));
                        let evs: Vec<f64> = order.iter().map(|&idx| eig.eigenvalues[idx]).collect();
                        let mut u = DMatrix::<f64>::zeros(n_k, n_k);
                        for (new_c, &old_c) in order.iter().enumerate() {
                            // Fix sign so diagonal overlap with the corresponding DHF orbital is positive
                            let sign =
                                if eig.eigenvectors[(new_c, old_c)] < 0.0 { -1.0 } else { 1.0 };
                            for r in 0..n_k {
                                u[(r, new_c)] = sign * eig.eigenvectors[(r, old_c)];
                            }
                        }
                        (evs, u)
                    };

                    // Self-consistent `ord = 0` ionic target energy (only needed if not overridden)
                    let mut e_eval = e_dhf0;
                    let mut evals = Vec::new();
                    let mut evecs = DMatrix::<f64>::identity(n_k, n_k);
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
                    (evs, DMatrix::<f64>::identity(n_k, n_k))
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
                let l_scr: Option<DMatrix<f64>> = if cfg.include_sigma2 && has_core {
                    eng.static_bare_m0(k).map(screened_metric_sqrt_from_m0)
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
                        let mut mat_br = DMatrix::<f64>::zeros(rk, n1 * n2);
                        let mut slice_buf = DMatrix::<f64>::zeros(n1, n2);
                        for alpha in 0..rk {
                            for mu in 0..n1 {
                                let id1 = kb1.cs_orb_ids[mu];
                                for nu in 0..n2 {
                                    let id2 = kb2.cs_orb_ids[nu];
                                    slice_buf[(mu, nu)] =
                                        eng.cs.b_factor(k, id1, id2).unwrap()[alpha];
                                }
                            }
                            let tmp = kb1.u_mat.transpose() * &slice_buf * &kb2.u_mat;
                            for p in 0..n1 {
                                for q in 0..n2 {
                                    mat_br[(alpha, p * n2 + q)] = tmp[(p, q)];
                                }
                            }
                        }

                        let mat_fin = if let Some(ls) = &l_scr { ls * mat_br } else { mat_br };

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

        Self { z: df.cfg.z, z_net_core: df.cfg.z_net, cfg, orbs, orbs_by_kap, k_coul_max, b_scr }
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
        for k in k_lo..=k_hi {
            if !(oa.l + oc.l + k).is_multiple_of(2) || !(ob.l + od.l + k).is_multiple_of(2) {
                continue;
            }
            let (Some(bac), Some(bbd)) =
                (&self.b_scr[k][a * n_orb + c], &self.b_scr[k][b * n_orb + d])
            else {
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

    /// Exact antisymmetrized normalized `jj`-coupled two-body matrix element `<(ab)J|_A V_eff |(cd)J>_A`.
    #[inline]
    pub fn v_anti_j(&self, a: usize, b: usize, c: usize, d: usize, j_tot: usize) -> f64 {
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let v1 = self.v_dir_j(a, b, c, d, j_tot);
        let ex_sign = -phase_f(self.orbs[c].j + self.orbs[d].j - (j_tot as f64));
        let v2 = self.v_dir_j(a, b, d, c, j_tot);
        norm_ab * norm_cd * (v1 + ex_sign * v2)
    }

    /// Enumerate all normalized antisymmetrized `jj`-coupled pair CSFs `(a <= b)` for `(j_tot, parity)`.
    pub fn enumerate_csfs(&self, j_tot: usize, parity: usize) -> Vec<(usize, usize)> {
        let jf = j_tot as f64;
        let n_orb = self.orbs.len();
        let mut csfs = Vec::new();
        for a in 0..n_orb {
            let oa = &self.orbs[a];
            for b in a..n_orb {
                let ob = &self.orbs[b];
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
    pub fn solve_sector_with_v12(
        &self,
        j_tot: usize,
        parity: usize,
        include_v12: bool,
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
                eigvecs: DMatrix::zeros(0, 0),
            };
        }

        // Parallel upper-triangle Hamiltonian assembly
        let rows: Vec<Vec<f64>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let (a, b) = csfs[i];
                let mut row = vec![0.0; n - i];
                let e_diag = self.orbs[a].energy_au + self.orbs[b].energy_au;
                if include_v12 {
                    row[0] = e_diag + self.v_anti_j(a, b, a, b, j_tot);
                    for (off, &(c, d)) in csfs.iter().enumerate().skip(i + 1) {
                        row[off - i] = self.v_anti_j(a, b, c, d, j_tot);
                    }
                } else {
                    row[0] = e_diag;
                }
                row
            })
            .collect();

        let mut h_mat = DMatrix::<f64>::zeros(n, n);
        for (i, row) in rows.into_iter().enumerate() {
            h_mat[(i, i)] = row[0];
            for (k, val) in row.into_iter().enumerate().skip(1) {
                let j = i + k;
                h_mat[(i, j)] = val;
                h_mat[(j, i)] = val;
            }
        }

        let eig = h_mat.symmetric_eigen();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| eig.eigenvalues[a].total_cmp(&eig.eigenvalues[b]));

        let energies_au: Vec<f64> = order.iter().map(|&idx| eig.eigenvalues[idx]).collect();
        let mut eigvecs = DMatrix::<f64>::zeros(n, n);
        for (new_c, &old_c) in order.iter().enumerate() {
            for r in 0..n {
                eigvecs[(r, new_c)] = eig.eigenvectors[(r, old_c)];
            }
        }

        CiSectorSolution { j_tot, parity, csfs, energies_au, eigvecs }
    }

    /// Assemble and diagonalize the interacting two-electron `CI + Sigma_1^(inf) + Sigma_2^(RPA)`
    /// Hamiltonian in symmetry sector `(j_tot, parity)`.
    pub fn solve_sector(&self, j_tot: usize, parity: usize) -> CiSectorSolution {
        self.solve_sector_with_v12(j_tot, parity, true)
    }

    /// Look up the lowest Brueckner orbital (`ord = 0`) in channel `kappa`.
    pub fn target_orbital(&self, kappa: i32) -> Option<&CiValenceOrbital> {
        let id = *self.orbs_by_kap.get(&kappa)?.first()?;
        self.orbs.get(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HA_TO_CM;
    use crate::dcb::dirac_fock::DcbConfig;
    use crate::dcb::sigma_inf::SigmaInfConfig;

    #[test]
    fn exact_4c_helium_two_electron_ci_oracle() {
        // Exact zero-core (`n_core = 0`) 4c relativistic FCI oracle on He (`Z = 2, Z_net = 2`):
        // verifies all Wigner 6j phases, antisymmetrization factors, and `J^pi` sector construction
        // across `1S0 (0+)`, `3S1 (1+)`, `3P0,1,2 (0-,1-,2-)`, and `1P1 (1-)`!
        let mut dcfg = DcbConfig::standard(2, Some(4), 2);
        dcfg.r_max = 26.0;
        dcfg.n_spans = 32;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 4;
        let df = DiracFockAtom::solve(dcfg);
        let scfg = SigmaInfConfig {
            l_max: 4,
            n_virt_per_kappa: 16,
            n_omega: 8,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng = SigmaInfEngine::build(&df, scfg);
        let ci_cfg = DivalentCiConfig {
            l_ci: 4,
            n_orb_per_kappa: 12,
            include_sigma1: false,
            include_sigma2: false,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);

        // Verify exact Hermiticity of `v_anti_j`
        let csfs0 = ci.enumerate_csfs(0, 0);
        for &(a, b) in csfs0.iter().take(12) {
            for &(c, d) in csfs0.iter().take(12) {
                let v1 = ci.v_anti_j(a, b, c, d, 0);
                let v2 = ci.v_anti_j(c, d, a, b, 0);
                assert!((v1 - v2).abs() < 1.0e-13, "v_anti_j asymmetry: {v1} vs {v2}");
            }
        }

        let s0 = ci.solve_sector(0, 0); // 1S0
        let s1 = ci.solve_sector(1, 0); // 3S1
        let p0 = ci.solve_sector(0, 1); // 3P0
        let p1 = ci.solve_sector(1, 1); // 3P1, 1P1
        let p2 = ci.solve_sector(2, 1); // 3P2

        let e_he_plus = ci.target_orbital(-1).unwrap().energy_au; // -2.000013 Ha
        let e_1s2 = s0.energies_au[0];
        let e_1s2s_3s1 = s1.energies_au[0];
        let e_1s2s_1s0 = s0.energies_au[1];
        let e_1s2p_3p0 = p0.energies_au[0];
        let e_1s2p_3p1 = p1.energies_au[0];
        let e_1s2p_3p2 = p2.energies_au[0];
        let e_1s2p_1p1 = p1.energies_au[1];

        let ip_cm = (e_he_plus - e_1s2) * HA_TO_CM;
        let d_3s1 = (e_1s2s_3s1 - e_1s2) * HA_TO_CM;
        let d_1s0 = (e_1s2s_1s0 - e_1s2) * HA_TO_CM;
        let d_3p1 = (e_1s2p_3p1 - e_1s2) * HA_TO_CM;
        let d_1p1 = (e_1s2p_1p1 - e_1s2) * HA_TO_CM;
        eprintln!(
            "He 4c FCI (l=4): E(1S0)={e_1s2:.6} Ha (exact -2.90372) | IP={ip_cm:.1} (NIST 198310.7) | 2^3S1={d_3s1:.1} (159856) 2^1S0={d_1s0:.1} (166277) 2^3P0/1/2={:.1}/{d_3p1:.1}/{:.1} (169087) 2^1P1={d_1p1:.1} (171135)",
            (e_1s2p_3p0 - e_1s2) * HA_TO_CM,
            (e_1s2p_3p2 - e_1s2) * HA_TO_CM,
        );
        // At `l_ci = 4` (standard cusp tail ~0.0006 Ha on 1s^2), He total energy matches exact to < 1.5e-3 Ha
        assert!((e_1s2 - (-2.903724)).abs() < 1.5e-3, "He 1S0 E={e_1s2:.6}");
        assert!((e_1s2s_3s1 - (-2.175229)).abs() < 5.0e-4, "He 2^3S1 E={e_1s2s_3s1:.6}");
        assert!((e_1s2s_1s0 - (-2.145974)).abs() < 5.0e-4, "He 2^1S0 E={e_1s2s_1s0:.6}");
        assert!((e_1s2p_3p1 - (-2.133164)).abs() < 5.0e-4, "He 2^3P1 E={e_1s2p_3p1:.6}");
        assert!((e_1s2p_1p1 - (-2.123843)).abs() < 5.0e-4, "He 2^1P1 E={e_1s2p_1p1:.6}");
        // Exact triplet ordering and fine-structure proximity (< 2 cm^-1)
        assert!(((e_1s2p_3p0 - e_1s2p_3p2) * HA_TO_CM).abs() < 2.5);
    }

    #[test]
    #[ignore = "heavy divalent CI+Sigma1+Sigma2 low-n benchmark across Mg, Ca, Sr, Yb"]
    fn divalent_ci_sigma_inf_low_n_benchmark_mg_ca_sr_yb() {
        // Pure ab initio 4c `CI + Sigma_1^(inf) + Sigma_2^(RPA)` low-`n` benchmark across
        // `24Mg`, `40Ca`, `88Sr`, and `174Yb` against NIST ASD!
        // Tuple: `(name, Z, A, exp_ip, exp_3p0, exp_3p1, exp_3p2, exp_1p1, exp_3d2_opt, exp_1d2_opt)`
        type DivCase<'a> = (&'a str, u32, u32, f64, f64, f64, f64, f64, Option<f64>, Option<f64>);
        let cases: &[DivCase<'_>] = &[
            ("24Mg", 12, 24, 61671.05, 21850.41, 21870.46, 21911.18, 35051.26, None, None),
            (
                "40Ca",
                20,
                40,
                49305.92,
                15157.90,
                15210.06,
                15315.94,
                23652.30,
                Some(20349.26),
                Some(21849.63),
            ),
            (
                "88Sr",
                38,
                88,
                45932.20,
                14317.51,
                14504.33,
                14898.55,
                21698.45,
                Some(18218.78),
                Some(20149.69),
            ),
            (
                "174Yb",
                70,
                174,
                50443.07,
                17288.44,
                17992.01,
                19710.39,
                25068.22,
                Some(24751.95),
                Some(27677.67),
            ),
        ];

        for &(name, z, a, exp_ip, exp_3p0, exp_3p1, exp_3p2, exp_1p1, exp_3d2, exp_1d2) in cases {
            let t0 = std::time::Instant::now();
            let mut dcfg = DcbConfig::standard(z, Some(a), 2);
            dcfg.r_max = 26.0;
            dcfg.n_spans = 36;
            dcfg.order_k = 8;
            dcfg.n_gauss = 9;
            dcfg.l_max = 6;
            let df = DiracFockAtom::solve(dcfg);
            let scfg = SigmaInfConfig {
                l_max: 6,
                n_virt_per_kappa: 30,
                n_omega: 14,
                core_min_energy_au: Some(-80.0),
                kernel_rank_tol: 1.0e-10,
                n_brueckner_orbs: 16,
                extrapolate_l_max: true,
                ..SigmaInfConfig::default()
            };
            let eng = SigmaInfEngine::build(&df, scfg);
            let ci = DivalentCiSpace::build(&df, &eng, None, DivalentCiConfig::default());

            let s0 = ci.solve_sector(0, 0);
            let p0 = ci.solve_sector(0, 1);
            let p1 = ci.solve_sector(1, 1);
            let p2 = ci.solve_sector(2, 1);
            let d2 = ci.solve_sector(2, 0);
            let dt = t0.elapsed().as_secs_f64();

            let e_ion_s = ci.target_orbital(-1).unwrap().energy_au;
            let e_gs = s0.energies_au[0];
            let ip_ab = (e_ion_s - e_gs) * HA_TO_CM;
            let e3p0 = (p0.energies_au[0] - e_gs) * HA_TO_CM;
            let e3p1 = (p1.energies_au[0] - e_gs) * HA_TO_CM;
            let e3p2 = (p2.energies_au[0] - e_gs) * HA_TO_CM;
            let e1p1 = (p1.energies_au[1] - e_gs) * HA_TO_CM;
            let e3d2 = (d2.energies_au[0] - e_gs) * HA_TO_CM;
            let e1d2 = (d2.energies_au[1] - e_gs) * HA_TO_CM;

            eprintln!(
                "\n=== {name} (Z={z}) 4c CI + Sigma_1^(inf) + Sigma_2^(RPA) ({dt:.1}s, n_orb={}) ===",
                ci.orbs.len()
            );
            eprintln!(
                "  IP   : ab={ip_ab:9.1} vs NIST={exp_ip:9.1} cm^-1 ({:+.2}%)",
                100.0 * (ip_ab - exp_ip) / exp_ip
            );
            eprintln!(
                "  3P0  : ab={e3p0:9.1} vs NIST={exp_3p0:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e3p0 - exp_3p0) / exp_3p0
            );
            eprintln!(
                "  3P1  : ab={e3p1:9.1} vs NIST={exp_3p1:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e3p1 - exp_3p1) / exp_3p1
            );
            eprintln!(
                "  3P2  : ab={e3p2:9.1} vs NIST={exp_3p2:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e3p2 - exp_3p2) / exp_3p2
            );
            eprintln!(
                "  1P1  : ab={e1p1:9.1} vs NIST={exp_1p1:9.1} cm^-1 ({:+.2}%)",
                100.0 * (e1p1 - exp_1p1) / exp_1p1
            );
            if let (Some(r3d2), Some(r1d2)) = (exp_3d2, exp_1d2) {
                eprintln!(
                    "  3D2  : ab={e3d2:9.1} vs NIST={r3d2:9.1} cm^-1 ({:+.2}%)",
                    100.0 * (e3d2 - r3d2) / r3d2
                );
                eprintln!(
                    "  1D2  : ab={e1d2:9.1} vs NIST={r1d2:9.1} cm^-1 ({:+.2}%)",
                    100.0 * (e1d2 - r1d2) / r1d2
                );
            }
            let ip_lim = if z >= 70 { 0.035 } else { 0.015 };
            let p3_lim = if z >= 70 { 0.065 } else { 0.03 };
            let p1_lim = 0.03;
            let d2_lim = 0.04;
            assert!(((ip_ab - exp_ip) / exp_ip).abs() < ip_lim, "{name} IP error > {ip_lim}");
            assert!(((e3p0 - exp_3p0) / exp_3p0).abs() < p3_lim, "{name} 3P0 error > {p3_lim}");
            assert!(((e3p1 - exp_3p1) / exp_3p1).abs() < p3_lim, "{name} 3P1 error > {p3_lim}");
            assert!(((e3p2 - exp_3p2) / exp_3p2).abs() < p3_lim, "{name} 3P2 error > {p3_lim}");
            assert!(((e1p1 - exp_1p1) / exp_1p1).abs() < p1_lim, "{name} 1P1 error > {p1_lim}");
            if let (Some(r3d2), Some(r1d2)) = (exp_3d2, exp_1d2) {
                assert!(((e3d2 - r3d2) / r3d2).abs() < d2_lim, "{name} 3D2 error > {d2_lim}");
                assert!(((e1d2 - r1d2) / r1d2).abs() < d2_lim, "{name} 1D2 error > {d2_lim}");
            }
        }
    }

    #[test]
    fn be9_core_correlated_ci_sigma1_sigma2_and_screening_contract() {
        // Fast (~1.5s) non-ignored CI test covering closed-core `[He]` 9Be with `Sigma_1^(inf)`,
        // `Sigma_2^(RPA)` Cholesky screening, `static_screened_w0`/`static_bare_m0` contract,
        // `target_energies_override`, `sigma1_eval_at_threshold`, and `dominant_config` edge cases!
        let mut dcfg = DcbConfig::standard(4, Some(9), 2);
        dcfg.r_max = 22.0;
        dcfg.n_spans = 28;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        dcfg.l_max = 4;
        let df = DiracFockAtom::solve(dcfg);

        let scfg_scr = SigmaInfConfig {
            l_max: 4,
            n_virt_per_kappa: 16,
            n_omega: 10,
            include_screening: true,
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        };
        let eng_scr = SigmaInfEngine::build(&df, scfg_scr.clone());
        let mut scfg_noscr = scfg_scr;
        scfg_noscr.include_screening = false;
        let eng_noscr = SigmaInfEngine::build(&df, scfg_noscr);

        // Contract: `static_screened_w0` returns `Some` iff `include_screening == true`, while
        // `static_bare_m0` is always available and satisfies `L^T L = (I + M_0)^{-1} = I - W_0`.
        assert!(eng_scr.static_screened_w0(1).is_some());
        assert!(eng_noscr.static_screened_w0(1).is_none());
        let m0 = eng_scr.static_bare_m0(1).expect("bare M_1(0) must exist");
        let w0 = eng_scr.static_screened_w0(1).expect("screened W_1(0) must exist");
        let l_scr = screened_metric_sqrt_from_m0(m0);
        let lhs = l_scr.transpose() * &l_scr;
        let n = w0.nrows();
        for i in 0..n {
            for j in 0..n {
                let rhs = (if i == j { 1.0 } else { 0.0 }) - w0[(i, j)];
                assert!(
                    (lhs[(i, j)] - rhs).abs() < 1.0e-11,
                    "Cholesky metric mismatch at ({i},{j}): {} vs {rhs}",
                    lhs[(i, j)]
                );
            }
        }

        // Verify `Sigma_2` is identical whether built from `eng_scr` or `eng_noscr` (with `Sigma_1` off)
        let cfg_s2_only = DivalentCiConfig {
            l_ci: 2,
            n_orb_per_kappa: 6,
            n_orb_high_l: 4,
            include_sigma1: false,
            include_sigma2: true,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ci_a = DivalentCiSpace::build(&df, &eng_scr, None, cfg_s2_only.clone());
        let ci_b = DivalentCiSpace::build(&df, &eng_noscr, None, cfg_s2_only);
        assert!(
            (ci_a.v_anti_j(0, 0, 0, 0, 0) - ci_b.v_anti_j(0, 0, 0, 0, 0)).abs() < 1.0e-12,
            "Sigma_2 must not depend on SigmaInfConfig::include_screening"
        );

        // Full `9Be` `CI + Sigma_1^(inf) + Sigma_2^(RPA)` accuracy vs NIST ASD:
        // IP = 75192.6 cm^-1, 2s2p 3P0 = 21978.3 cm^-1, 2s2p 1P1 = 42565.4 cm^-1
        let cfg_full = DivalentCiConfig {
            l_ci: 3,
            n_orb_per_kappa: 10,
            n_orb_high_l: 6,
            ..DivalentCiConfig::default()
        };
        let ci = DivalentCiSpace::build(&df, &eng_scr, None, cfg_full);
        let s0 = ci.solve_sector(0, 0);
        let p0 = ci.solve_sector(0, 1);
        let p1 = ci.solve_sector(1, 1);
        let e_ion = ci.target_orbital(-1).unwrap().energy_au;
        let e_gs = s0.energies_au[0];
        let ip_cm = (e_ion - e_gs) * HA_TO_CM;
        let e3p0_cm = (p0.energies_au[0] - e_gs) * HA_TO_CM;
        let e1p1_cm = (p1.energies_au[1] - e_gs) * HA_TO_CM;
        assert!(((ip_cm - 75192.6) / 75192.6).abs() < 0.015, "9Be IP={ip_cm:.1}");
        assert!(((e3p0_cm - 21978.3) / 21978.3).abs() < 0.025, "9Be 3P0={e3p0_cm:.1}");
        assert!(((e1p1_cm - 42565.4) / 42565.4).abs() < 0.025, "9Be 1P1={e1p1_cm:.1}");

        // Edge cases: `dominant_config` on valid root, out-of-range root, and empty sector
        let (da, db, dw) = s0.dominant_config(0).expect("9Be 0+ ground state must exist");
        assert_eq!(da, db, "9Be ground state must be dominated by 2s^2");
        assert!(dw > 0.85, "9Be 2s^2 weight={dw:.3}");
        assert!(s0.dominant_config(99999).is_none());
        let empty = ci.solve_sector(20, 0);
        assert!(empty.csfs.is_empty() && empty.dominant_config(0).is_none());
    }
}
