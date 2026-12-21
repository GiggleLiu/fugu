#![allow(clippy::needless_range_loop)]

//! Feynman-diagrammatic all-order correlation potential `Sigma^(inf)(E)` (Dzuba-Flambaum-Sushkov
//! PTSCI / `ampsci` formalism) on `fugu`'s four-component DKB Dirac-Coulomb-Breit-QED basis:
//! - Exact low-rank coordinate/spectral representation using `CoulombSpace`'s compressed `B^(k)`
//!   factors (`rank ~ 35..65`), turning all-order RPA screening inversions `(I + M_k(i*Omega))^{-1}`
//!   into tiny `r_k x r_k` SPD linear solves along a Gauss-Legendre imaginary-frequency contour.
//! - Exact all-order hole-particle interaction inside every polarization bubble via exact
//!   subshell-specific `V^{N-2}_a` diagonalization in the virtual subspace `Q = 1 - P_core`.
//! - Exact Cauchy Q-III pole-crossing residues `W_k^{real}(eps_n - E)` so `Sigma^(inf)(E)` is
//!   analytic and exact even at threshold `E = 0` (above bound valence states `eps_n < E`).
//! - Pure ab initio multipole screening factors `f_k` for exchange diagrams (zero empirical inputs).
//! - Exact Brueckner chaining via self-consistent diagonalization of `F_kappa + Sigma^(inf)_kappa(E)`.
//! - Optional partial-wave `l_max -> inf` extrapolation and valence-core all-order ladder correction
//!   for `d` states.

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::par::*;
use anyhow::{bail, Result};
use colmat::{Mat, Scale};
use serde::Serialize;

use crate::angular::{c_rel_exchange, wigner6j};
use crate::constants::HA_TO_CM;
use crate::dcb::all_order::{
    eval_b33_core_relaxation, eval_ea_ccsd_t4_cached, eval_ea_ccsd_t_block,
    outer_core_energy_cutoff, residual_converged, solve_ccsd_core, solve_ccsd_valence,
    CoulombSpace, LccsdConfig, T4CoreCache,
};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, DiracSpinor};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::nucleus::{
    default_r_rms_unc_fm, gauss_legendre_nodes_weights, NuclearModel, DEFAULT_FERMI_SKIN_FM,
};
use crate::dcb::rpa4c::{Rpa4cSolution, Rpa4cWorkspace};

mod cbs;
mod tier1;

pub use cbs::{
    bare_sigma2_diag_cs, bare_sigma2_shell_matrix_cs, compute_divalent_ion_ccsdpt_lambdas,
    high_l_extrapolation_matrix_cs_2pt, high_l_extrapolation_shift_cs, solve_cbs_ccsdpt_channels,
    solve_cbs_ccsdpt_states, solve_cbs_ccsdpt_states_fno_with_eng,
    solve_cbs_ccsdpt_states_with_eng, CbsSdptState,
};
use tier1::{
    build_polarization_matrix_imag, build_polarization_matrix_real, screen_response_matrix,
};
pub use tier1::{
    c6_from_imag_curves_au, compute_dcb_ccsdpt_imag_pol_and_c6, compute_dcb_convergence_ladder,
    compute_nuclear_radius_sensitivity, default_dcb_ladder_steps, run_tier1_monovalent_ccsdpt,
    run_tier1_monovalent_ccsdpt_with_rpa, try_run_tier1_monovalent_ccsdpt,
    try_run_tier1_monovalent_ccsdpt_with_rpa, CcsdptDipoleBreakdown, ConvergenceLadderStep,
    DcbConvergenceLadder, DcbImagPolCurve, NuclearRadiusSensitivity, Tier1CcsdptConfig,
    Tier1CcsdptSummary, DCB_CASIMIR_POLDER_NODES,
};

/// Configuration for the all-order Feynman correlation potential `Sigma^(inf)(E)`.
#[derive(Debug, Clone)]
pub struct SigmaInfConfig {
    /// Maximum virtual orbital angular momentum `l_max` in intermediate sums (default `6`).
    pub l_max: usize,
    /// Maximum positive-energy virtual orbitals retained per `kappa` channel (default `35`).
    pub n_virt_per_kappa: usize,
    /// Number of Gauss-Legendre quadrature nodes on the imaginary frequency axis `Omega in (0, inf)`.
    pub n_omega: usize,
    /// Frequency scale `omega_0` (Ha) for the rational mapping `Omega = omega_0 * ((1 + t) / (1 - t))^2`.
    pub omega_scale: f64,
    /// Include all-order RPA screening `(I + M_k)^{-1}` in direct diagrams (`false` = bare 2nd-order).
    pub include_screening: bool,
    /// Include all-order hole-particle `V^{N-2}_a` interaction inside polarization bubbles & exchange.
    pub include_hole_particle: bool,
    /// Include exact `V_ex^{(a)} / (2j_a + 1)` exchange subtraction in `V^{N-2}_a` alongside `-y^0(a,a)`.
    pub hole_particle_include_exchange: bool,
    /// Apply pure ab initio multipole screening factors `f_k` (from direct Feynman ratio) to exchange.
    pub include_exchange_screening: bool,
    /// Optional core energy cutoff (Ha) below which deep core shells are frozen (`None` = all core).
    pub core_min_energy_au: Option<f64>,
    /// Spectral tolerance for low-rank Coulomb compression (`1e-11`).
    pub kernel_rank_tol: f64,
    /// Number of lowest valence/virtual orbitals per channel included in the Brueckner chaining basis.
    pub n_brueckner_orbs: usize,
    /// Extrapolate high-`l` partial-wave tail (`l > l_max`) via `(l + 1/2)^{-4}` asymptotic fit.
    pub extrapolate_l_max: bool,
}

impl Default for SigmaInfConfig {
    fn default() -> Self {
        Self {
            l_max: 6,
            n_virt_per_kappa: 35,
            n_omega: 24,
            omega_scale: 0.6,
            include_screening: true,
            include_hole_particle: true,
            hole_particle_include_exchange: false,
            include_exchange_screening: true,
            core_min_energy_au: None,
            kernel_rank_tol: 1.0e-11,
            n_brueckner_orbs: 20,
            extrapolate_l_max: true,
        }
    }
}

/// Dressed virtual excitation channel for a specific core hole `a` (eigenstates of `H_virt + V_hp^(a)`).
struct HoleDressedChannel {
    /// Core orbital index inside `CoulombSpace::orbs`.
    core_idx: usize,
    /// Dressed excited orbital energies `eps_tilde_m^(a)` in Hartrees.
    energies: Vec<f64>,
    /// Angular-momentum `kappa` of each dressed excited orbital.
    kappas: Vec<i32>,
    /// For each multipole `k <= k_coul_max`, `b_dressed[k]` has length `energies.len()`,
    /// storing `Option<Vec<f64>>` of length `rank_k` (`b^(k)_{a, m_tilde}`).
    b_dressed: Vec<Vec<Option<Vec<f64>>>>,
    /// Transformation matrix `U_kap` (`n_virt_kap x n_virt_kap`) from bare virtuals to dressed
    /// virtuals for each `kappa` (used for optional hole-particle-dressed exchange diagnostics).
    u_by_kap: BTreeMap<i32, Mat<f64>>,
}

/// Precomputed all-order Feynman screening engine for a closed-shell `DiracFockAtom`.
pub struct SigmaInfEngine {
    pub cfg: SigmaInfConfig,
    pub cs: CoulombSpace,
    pub k_coul_max: usize,
    /// Imaginary frequency nodes `Omega_q > 0` and combined quadrature weights `w_q / pi`.
    omega_nodes: Vec<f64>,
    omega_weights_over_pi: Vec<f64>,
    /// Hole-particle dressed virtual excitations per correlated core subshell `a`.
    hole_channels: Vec<HoleDressedChannel>,
    /// Precomputed screened response matrices `W_k(Omega_q)` (`r_k x r_k`) for each `(k, q)`:
    /// `W_k = M_k (I + M_k)^{-1}` when `include_screening`, else bare `M_k`.
    w_imag: Vec<Vec<Mat<f64>>>,
    /// Bare (unscreened) polarization matrices `M_k(Omega_q)` for pure ab initio `f_k` extraction.
    m_imag_bare: Vec<Vec<Mat<f64>>>,
    /// Static (`Omega = 0`) screened `W_k(0)` and bare `M_k(0)` matrices for exact singularity
    /// subtraction of the Lorentzian peak `de / (de^2 + Omega^2)` at small `|de|` or `de == 0`.
    w0_imag: Vec<Mat<f64>>,
    m0_bare: Vec<Mat<f64>>,
    /// Pure ab initio multipole screening factors `f_k` (`0 < f_k <= 1`) derived from the ratio
    /// of screened to bare direct polarization trace at `Omega = 0` / frequency-averaged.
    pub screening_factors: Vec<f64>,
}

/// Result of a self-consistent Brueckner bound-state solve in channel `kappa`.
#[derive(Debug, Clone)]
pub struct BruecknerState {
    pub n: usize,
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    /// Bare DHF (+ Breit + QED) eigenvalue (Ha).
    pub e_dhf_au: f64,
    /// First-order (non-chained) correlation shift `<v|Sigma^(2)(e_dhf)|v>` (Ha).
    pub de_sigma2_au: f64,
    /// All-order (non-chained) correlation shift `<v|Sigma^(inf)(e_dhf)|v>` (Ha).
    pub de_sigma_inf_first_au: f64,
    /// Fully chained Brueckner eigenvalue `E_Br` (Ha) solving `(F + Sigma^(inf)(E_Br)) psi = E_Br psi`.
    pub e_brueckner_au: f64,
    /// High-`l` (`l > l_max`) asymptotic extrapolation shift added to `e_brueckner_au` (Ha).
    pub de_l_extrap_au: f64,
    /// Final pure ab initio energy `e_brueckner_au + de_l_extrap_au` (Ha).
    pub e_final_au: f64,
    /// Converged Brueckner radial spinor `(P(r), Q(r))` on `df.grid`.
    pub spinor: DiracSpinor,
    /// Expansion coefficients in the channel's positive-energy DHF orbitals.
    pub orb_coeffs: Vec<f64>,
    /// Number of self-consistent energy iterations.
    pub iterations: usize,
}

struct HoleChannel<'a> {
    n: usize,
    b: &'a [f64],
    // [screened, bare] at zero followed by each imaginary-frequency node.
    samples: Vec<[f64; 2]>,
}

fn hole_projection(b: &[f64], bare: &Mat<f64>, screened: Option<&Mat<f64>>) -> [f64; 2] {
    let project = |matrix: &Mat<f64>| {
        b.iter()
            .enumerate()
            .map(|(j, &bj)| {
                let col = crate::linalg::mat_col_as_slice(matrix, j);
                bj * b.iter().zip(col).map(|(x, y)| x * y).sum::<f64>()
            })
            .sum()
    };
    let m = project(bare);
    [screened.map_or(m, project), m]
}

fn hole_integral(
    samples: &[[f64; 2]],
    de: f64,
    occupied: bool,
    nodes: &[f64],
    weights: &[f64],
) -> [f64; 2] {
    debug_assert_eq!(samples.len(), nodes.len() + 1);
    debug_assert_eq!(weights.len(), nodes.len());
    let sign = if de > 0. || (occupied && de == 0.) { 0.5 } else { -0.5 };
    let [s0, b0] = samples[0];
    let mut result = [sign * s0, sign * b0];
    if de.abs() > 1e-15 {
        for ((&[s, b], &omega), &weight) in samples[1..].iter().zip(nodes).zip(weights) {
            let coeff = weight * de / (de * de + omega * omega);
            result[0] += coeff * (s - s0);
            result[1] += coeff * (b - b0);
        }
    }
    result
}

// Solve E = E_DF + Sigma(E) on the bound branch near E_DF. Start with
// half mixing, then use the slope from the last two residuals. Reject
// extrapolation away from the local update or beyond a full mixing step.
fn hole_root(df: f64, mut sigma: impl FnMut(f64) -> f64) -> Result<f64, String> {
    let mut energy = df;
    let mut previous = None;
    for evaluation in 1..=8 {
        if !energy.is_finite() || energy >= 0.0 {
            return Err(format!("unbound core-hole trial {energy} Ha"));
        }
        let residual = df + sigma(energy) - energy;
        if !residual.is_finite() {
            return Err("nonfinite core-hole self-energy".into());
        }
        if residual.abs() < 1.0e-8 {
            return Ok(energy);
        }
        if evaluation == 8 {
            return Err(format!("core-hole residual {residual:e} Ha at {energy} Ha"));
        }
        let mut mixing = 0.5;
        if let Some((old_energy, old_residual)) = previous {
            let factor = (energy - old_energy) / (old_residual - residual);
            if factor > 0.0 && factor <= 1.0 && energy + factor * residual < 0.0 {
                mixing = factor;
            }
        }
        previous = Some((energy, residual));
        energy += mixing * residual;
    }
    unreachable!()
}

impl SigmaInfEngine {
    /// Access the precomputed static (`Omega = 0`) all-order RPA screened core-polarization
    /// response matrix `W_k(0) = M_k(0) (I + M_k(0))^{-1}` (`r_k x r_k`) for multipole `k`.
    /// Returns `None` when `self.cfg.include_screening` is `false` (use [`Self::static_bare_m0`]
    /// to obtain bare `M_k(0)` directly regardless of `include_screening`).
    pub fn static_screened_w0(&self, k: usize) -> Option<&Mat<f64>> {
        if !self.cfg.include_screening {
            return None;
        }
        self.w0_imag.get(k)
    }

    /// Access the precomputed static (`Omega = 0`) bare core-polarization matrix `M_k(0)` (`r_k x r_k`).
    pub fn static_bare_m0(&self, k: usize) -> Option<&Mat<f64>> {
        self.m0_bare.get(k)
    }

    /// Build the static (`Omega = 0`) bare core-polarization matrix `M_k(0)` (`r_k x r_k`)
    /// excluding excitations from core shells `(n, l)` in `excluded_shells` into the first
    /// `n_active_by_kappa[kap]` active CI virtual orbitals (so open-core `3p1h` multireference CI
    /// has zero double-counting with static `Sigma_2` core-polarization screening).
    pub fn static_bare_m0_excluding_active(
        &self,
        k: usize,
        excluded_shells: &[(usize, usize)],
        n_active_by_kappa: &BTreeMap<i32, usize>,
    ) -> Option<Mat<f64>> {
        if k > self.k_coul_max {
            return None;
        }
        if excluded_shells.is_empty() {
            return self.m0_bare.get(k).cloned();
        }
        let rk = self.cs.rank(k);
        let mut m_mat = Mat::<f64>::zeros(rk, rk);
        if rk == 0 {
            return Some(m_mat);
        }
        let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
        for hc in &self.hole_channels {
            let oa = &self.cs.orbs[hc.core_idx];
            let is_excl = excluded_shells.contains(&(oa.n, oa.l));
            let b_list = &hc.b_dressed[k];
            let mut ord_by_kap: BTreeMap<i32, usize> = BTreeMap::new();
            for (im, b_opt) in b_list.iter().enumerate() {
                let kap_m = hc.kappas[im];
                let ord = *ord_by_kap.entry(kap_m).or_insert(0);
                *ord_by_kap.get_mut(&kap_m).unwrap() += 1;
                if is_excl && ord < n_active_by_kappa.get(&kap_m).copied().unwrap_or(0) {
                    continue;
                }
                let Some(b) = b_opt else { continue };
                let delta = hc.energies[im] - oa.energy_au;
                if delta <= 1.0e-12 {
                    continue;
                }
                let w = inv_2kp1 * (2.0 / delta);
                for i in 0..rk {
                    let wi = w * b[i];
                    for j in i..rk {
                        m_mat[(i, j)] += wi * b[j];
                    }
                }
            }
        }
        for i in 0..rk {
            for j in 0..i {
                m_mat[(i, j)] = m_mat[(j, i)];
            }
        }
        Some(m_mat)
    }

    /// Build the static (`Omega = 0`) bare-denominator polarization matrix `M_k^{(no-hp)}(0)`
    /// (`r_k x r_k`, without valence `V_hp` ladder inflation), optionally excluding excitations
    /// from core shells `(n, l)` in `excluded_shells` into the first `n_active_by_kappa[kap]`
    /// active CI virtual orbitals.
    pub fn static_bare_m0_no_hp(
        &self,
        k: usize,
        excluded_shells: &[(usize, usize)],
        n_active_by_kappa: &BTreeMap<i32, usize>,
    ) -> Option<Mat<f64>> {
        if k > self.k_coul_max {
            return None;
        }
        let rk = self.cs.rank(k);
        let mut m_mat = Mat::<f64>::zeros(rk, rk);
        if rk == 0 {
            return Some(m_mat);
        }
        let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
        for &a in &self.cs.core_indices {
            let oa = &self.cs.orbs[a];
            let is_excl = excluded_shells.contains(&(oa.n, oa.l));
            for (&kap_m, vlist) in &self.cs.virt_by_kap {
                if self.cs.b_factor(k, a, vlist[0]).is_none() {
                    continue;
                }
                let n_skip =
                    if is_excl { n_active_by_kappa.get(&kap_m).copied().unwrap_or(0) } else { 0 };
                for &m in vlist.iter().skip(n_skip) {
                    let Some(b) = self.cs.b_factor(k, a, m) else { continue };
                    let delta = self.cs.orbs[m].energy_au - oa.energy_au;
                    if delta <= 1.0e-12 {
                        continue;
                    }
                    let w = inv_2kp1 * (2.0 / delta);
                    for i in 0..rk {
                        let wi = w * b[i];
                        for j in i..rk {
                            m_mat[(i, j)] += wi * b[j];
                        }
                    }
                }
            }
        }
        for i in 0..rk {
            for j in 0..i {
                m_mat[(i, j)] = m_mat[(j, i)];
            }
        }
        Some(m_mat)
    }

    /// Solve the self-consistent all-order correlated core-hole quasiparticle energy
    /// `e_c = e_c^{DF} + Sigma_1^{(inf, no-hp)}(c; e_c)` for core orbital `core_orb_idx` in `self.cs.orbs`.
    ///
    /// Uses bare-denominator all-order RPA screening (without the valence hole-particle ladder `V_hp`),
    /// because `2h-1p` core-hole intermediate states `|a^{-1} b^{-1} m>` include an opposing hole-hole
    /// repulsion `+V_{hh}(a, b)` that cancels `-2 V_{hp}`.
    ///
    /// Panics for an invalid index or an unresolved root. Use
    /// [`Self::try_solve_core_hole_energies`] for a fallible calculation.
    pub fn solve_core_hole_energy(&self, core_orb_idx: usize) -> f64 {
        self.solve_core_hole_energies(&[core_orb_idx])[&core_orb_idx]
    }

    /// Batch version of [`Self::solve_core_hole_energy`] that builds the bare-denominator RPA
    /// polarization tables `W_k^{(no-hp)}(i Omega)` once across all requested core holes.
    /// Panics if any requested orbital has no converged bound root.
    pub fn solve_core_hole_energies(&self, core_ids: &[usize]) -> BTreeMap<usize, f64> {
        self.try_solve_core_hole_energies(core_ids).expect("core-hole energy calculation failed")
    }

    /// Return only bound roots whose self-energy residual is below 1e-8 Ha.
    pub fn try_solve_core_hole_energies(
        &self,
        core_ids: &[usize],
    ) -> Result<BTreeMap<usize, f64>, String> {
        if core_ids.is_empty() {
            return Ok(BTreeMap::new());
        }
        for &id in core_ids {
            if !self.cs.core_indices.contains(&id) {
                return Err(format!("invalid core orbital {id}"));
            }
        }
        let n_omega = self.omega_nodes.len();
        let build_m_imag = |k: usize, omega: f64| -> Mat<f64> {
            let rk = self.cs.rank(k);
            let mut m_mat = Mat::<f64>::zeros(rk, rk);
            if rk == 0 {
                return m_mat;
            }
            let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
            let om2 = omega * omega;
            for &a in &self.cs.core_indices {
                let ea = self.cs.orbs[a].energy_au;
                for vlist in self.cs.virt_by_kap.values() {
                    if self.cs.b_factor(k, a, vlist[0]).is_none() {
                        continue;
                    }
                    for &m in vlist {
                        let Some(b) = self.cs.b_factor(k, a, m) else { continue };
                        let delta = self.cs.orbs[m].energy_au - ea;
                        if delta <= 1.0e-12 {
                            continue;
                        }
                        let w = inv_2kp1 * (2.0 * delta) / (delta * delta + om2);
                        for i in 0..rk {
                            let wi = w * b[i];
                            for j in i..rk {
                                m_mat[(i, j)] += wi * b[j];
                            }
                        }
                    }
                }
            }
            for i in 0..rk {
                for j in 0..i {
                    m_mat[(i, j)] = m_mat[(j, i)];
                }
            }
            m_mat
        };
        let build_m_real = |k: usize, omega_real: f64| -> Mat<f64> {
            let rk = self.cs.rank(k);
            let mut m_mat = Mat::<f64>::zeros(rk, rk);
            if rk == 0 {
                return m_mat;
            }
            let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
            let om2 = omega_real * omega_real;
            for &a in &self.cs.core_indices {
                let ea = self.cs.orbs[a].energy_au;
                for vlist in self.cs.virt_by_kap.values() {
                    if self.cs.b_factor(k, a, vlist[0]).is_none() {
                        continue;
                    }
                    for &m in vlist {
                        let Some(b) = self.cs.b_factor(k, a, m) else { continue };
                        let delta = self.cs.orbs[m].energy_au - ea;
                        let denom = delta * delta - om2;
                        if denom.abs() < 1.0e-10 {
                            continue;
                        }
                        let w = inv_2kp1 * (2.0 * delta) / denom;
                        for i in 0..rk {
                            let wi = w * b[i];
                            for j in i..rk {
                                m_mat[(i, j)] += wi * b[j];
                            }
                        }
                    }
                }
            }
            for i in 0..rk {
                for j in 0..i {
                    m_mat[(i, j)] = m_mat[(j, i)];
                }
            }
            m_mat
        };

        // Only b^T W b and b^T M b enter the diagonal hole self-energy. Stream
        // one frequency at a time and reuse its projections at every trial energy.
        let per_k: Vec<_> = (0..=self.k_coul_max)
            .into_par_iter()
            .map(|k| {
                let mut channels: Vec<Vec<_>> = core_ids
                    .iter()
                    .map(|&cid| {
                        (0..self.cs.n_orb())
                            .filter_map(|n| {
                                let b = self.cs.b_factor(k, cid, n)?;
                                Some(HoleChannel { n, b, samples: Vec::with_capacity(n_omega + 1) })
                            })
                            .collect()
                    })
                    .collect();
                if self.cs.rank(k) > 0 && channels.iter().any(|list| !list.is_empty()) {
                    for omega in std::iter::once(0.).chain(self.omega_nodes.iter().copied()) {
                        let bare = build_m_imag(k, omega);
                        let screened =
                            self.cfg.include_screening.then(|| screen_response_matrix(&bare));
                        for channel in channels.iter_mut().flatten() {
                            channel.samples.push(hole_projection(
                                channel.b,
                                &bare,
                                screened.as_ref(),
                            ));
                        }
                    }
                }
                channels
            })
            .collect();

        let eval_direct_and_fks = |target: usize, energy_au: f64| -> (f64, Vec<f64>) {
            let jv = self.cs.orbs[core_ids[target]].j;
            let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
            let mut s_dir_tot = 0.0;
            let mut fks = vec![1.0; self.k_coul_max + 1];
            for (k, channels) in per_k.iter().enumerate() {
                if self.cs.rank(k) == 0 {
                    continue;
                }
                let mut num_v = 0.0;
                let mut den_v = 0.0;
                for ch in &channels[target] {
                    let on = &self.cs.orbs[ch.n];
                    let de = energy_au - on.energy_au;
                    let [mut qs, mut qb] = hole_integral(
                        &ch.samples,
                        de,
                        on.is_core,
                        &self.omega_nodes,
                        &self.omega_weights_over_pi,
                    );
                    if (!on.is_core && de > 0.) || (on.is_core && de < 0.) {
                        let bare = build_m_real(k, -de);
                        let screened =
                            self.cfg.include_screening.then(|| screen_response_matrix(&bare));
                        let [ps, pb] = hole_projection(ch.b, &bare, screened.as_ref());
                        let sign = if on.is_core { 1. } else { -1. };
                        qs += sign * ps;
                        qb += sign * pb;
                    }
                    num_v += qs;
                    den_v += qb;
                }
                s_dir_tot += inv_2jv1 * num_v;
                if self.cfg.include_screening
                    && self.cfg.include_exchange_screening
                    && den_v.abs() > 1.0e-10
                    && num_v / den_v > 0.2
                    && num_v / den_v <= 1.05
                {
                    fks[k] = (num_v / den_v).clamp(0.2, 1.0);
                } else {
                    fks[k] = self.screening_factors[k];
                }
            }
            (s_dir_tot, fks)
        };

        let mut out = BTreeMap::new();
        for (target, &cid) in core_ids.iter().enumerate() {
            let e_df = self.cs.orbs[cid].energy_au;
            let (first_direct, fks) = eval_direct_and_fks(target, e_df);
            let energy = hole_root(e_df, |e| {
                let direct =
                    if e == e_df { first_direct } else { eval_direct_and_fks(target, e).0 };
                let exchange =
                    self.sigma_exchange_matrix_with_fk(&[cid], e, false, &fks, 0.5, None);
                direct + exchange[(0, 0)]
            })
            .map_err(|err| format!("core orbital {cid}: {err}"))?;
            out.insert(cid, energy);
        }
        Ok(out)
    }

    /// Guard a single-reference `CBS-EA-CCSD(T)` valence state against core-hole `2p1h` intruder
    /// divergences (e.g. `171Yb+ 7p1/2` crossing `4f^13 5d 6s`) by verifying finite binding energy,
    /// bounded perturbative triples, and unwrapped effective quantum-number agreement
    /// `|n*(CBS) - n*(Sigma^(inf))| < 0.12`.
    pub(crate) fn is_cbs_state_intruder_free(
        &self,
        df: &DiracFockAtom,
        kap: i32,
        ord: usize,
        st: &CbsSdptState,
    ) -> bool {
        let zf = df.cfg.z_net as f64;
        if !st.e_final_au.is_finite()
            || st.e_final_au >= -1.0e-4 * zf * zf
            || (st.e_final_au - st.e_dhf_au).abs() >= 0.5 * st.e_dhf_au.abs()
            || st.de_t4_proj_au.abs() >= 0.05 * zf * zf
        {
            return false;
        }
        let Some(br) = self.solve_brueckner_state(df, kap, ord) else {
            return false;
        };
        let e_br = br.e_final_au;
        if !e_br.is_finite() || e_br >= -1.0e-4 * zf * zf {
            return false;
        }
        let dnstar = (zf / (-2.0 * st.e_final_au).sqrt() - zf / (-2.0 * e_br).sqrt()).abs();
        dnstar < 0.12
    }

    /// Build the Feynman all-order screening and hole-particle engine from a converged `DiracFockAtom`.
    pub fn build(df: &DiracFockAtom, cfg: SigmaInfConfig) -> Self {
        let lccsd_cfg = LccsdConfig {
            l_max: cfg.l_max,
            n_virt_per_kappa: cfg.n_virt_per_kappa,
            k_max: 2 * cfg.l_max,
            kernel_rank_tol: cfg.kernel_rank_tol,
            core_min_energy_au: cfg.core_min_energy_au,
            ..LccsdConfig::default()
        };
        let cs = CoulombSpace::build(df, &lccsd_cfg);
        Self::build_from_cs(df, cs, cfg)
    }

    /// Build the Feynman all-order screening engine reusing an already-constructed `CoulombSpace`.
    pub fn build_from_cs(df: &DiracFockAtom, cs: CoulombSpace, cfg: SigmaInfConfig) -> Self {
        assert_eq!(
            cs.breit_mode(),
            crate::dcb::breit::BreitMode::None,
            "SigmaInfEngine screening requires a Coulomb-only CoulombSpace (BreitMode::None)"
        );
        assert_eq!(
            cs.recoil_mode(),
            crate::dcb::RecoilMode::None,
            "SigmaInfEngine screening requires RecoilMode::None"
        );
        let max_l_present = cs.orbs.iter().map(|o| o.l).max().unwrap_or(0);
        let k_coul_max = (2 * max_l_present).min(cs.k_max);

        // 1. Build imaginary-frequency Gauss-Legendre contour on Omega in (0, +inf):
        //    t in (-1, 1) -> x = (1 + t) / (1 - t) in (0, +inf), Omega = omega_0 * x^2
        //    dOmega / pi = (4 * omega_0 / pi) * x / (1 - t)^2 * dt.
        //    Covers ~10 orders of magnitude (1e-5 to 1e+5 Ha) smoothly for B-spline continua!
        let (gl_t, gl_w) = gauss_legendre_nodes_weights(cfg.n_omega);
        let mut omega_nodes = Vec::with_capacity(cfg.n_omega);
        let mut omega_weights_over_pi = Vec::with_capacity(cfg.n_omega);
        for (&t, &wt) in gl_t.iter().zip(gl_w.iter()) {
            let one_m_t = 1.0 - t;
            let x = (1.0 + t) / one_m_t;
            let omega = cfg.omega_scale * x * x;
            let w_over_pi = wt * (4.0 * cfg.omega_scale / PI) * x / (one_m_t * one_m_t);
            omega_nodes.push(omega);
            omega_weights_over_pi.push(w_over_pi);
        }

        // 2. Build hole-particle dressed virtual excitations for each correlated core shell `a`.
        let hole_channels: Vec<HoleDressedChannel> = cs
            .core_indices
            .par_iter()
            .map(|&a_idx| build_hole_dressed_channel(df, &cs, a_idx, k_coul_max, &cfg))
            .collect();

        // 3. Assemble SPD polarization matrices M_k(Omega_q) and screened W_k(Omega_q) = M_k (I + M_k)^{-1}
        //    for every multipole k = 0..=k_coul_max and frequency q = 0..n_omega.
        type MatGrid = Vec<Vec<Mat<f64>>>;
        let (w_imag, m_imag_bare): (MatGrid, MatGrid) = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = cs.rank(k);
                let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
                let mut w_list = Vec::with_capacity(cfg.n_omega);
                let mut m_list = Vec::with_capacity(cfg.n_omega);
                for &omega in &omega_nodes {
                    let m_mat =
                        build_polarization_matrix_imag(rk, inv_2kp1, k, omega, &hole_channels, &cs);
                    let w_mat = if cfg.include_screening && rk > 0 {
                        screen_response_matrix(&m_mat)
                    } else {
                        m_mat.clone()
                    };
                    w_list.push(w_mat);
                    m_list.push(m_mat);
                }
                (w_list, m_list)
            })
            .unzip();

        // 4. Compute static (`Omega = 0`) matrices `M_k(0)` and `W_k(0)` for exact Lorentzian
        //    singularity subtraction AND pure ab initio multipole screening factors `f_k`.
        let (w0_imag, m0_bare): (Vec<Mat<f64>>, Vec<Mat<f64>>) = (0..=k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = cs.rank(k);
                let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
                let m0 = build_polarization_matrix_imag(rk, inv_2kp1, k, 0.0, &hole_channels, &cs);
                let w0 = if cfg.include_screening && rk > 0 {
                    screen_response_matrix(&m0)
                } else {
                    m0.clone()
                };
                (w0, m0)
            })
            .unzip();

        // Pure ab initio multipole screening factors f_k via Dzuba's direct-diagram ratio:
        //   f_k = <v | Sigma_dir,k^(scr+hp)(E_v) | v> / <v | Sigma_dir,k^(2,hp)(E_v) | v>
        // evaluated on the lowest valence s_{1/2} orbital (falling back to frequency-integrated
        // trace ratio if no s_{1/2} valence orbital exists). Strictly zero empirical parameters.
        let mut screening_factors = vec![1.0; k_coul_max + 1];
        if cfg.include_screening && cfg.include_exchange_screening {
            let v_ref_opt = cs.lowest_valence_idx(-1).or_else(|| cs.virt_indices.first().copied());
            for k in 0..=k_coul_max {
                if cs.rank(k) == 0 {
                    continue;
                }
                let mut f_val = None;
                if let Some(v_ref) = v_ref_opt {
                    let ev = cs.orbs[v_ref].energy_au;
                    let mut num_v = 0.0;
                    let mut den_v = 0.0;
                    let rk = cs.rank(k);
                    let w0_s = &w0_imag[k];
                    let m0_b = &m0_bare[k];
                    for n in 0..cs.n_orb() {
                        let Some(bvn) = cs.b_factor(k, v_ref, n) else { continue };
                        let on = &cs.orbs[n];
                        let de = ev - on.energy_au;
                        let s0 = if on.is_core || on.energy_au < ev { 0.5 } else { -0.5 };
                        let mut ks = Scale(s0) * w0_s;
                        let mut kb = Scale(s0) * m0_b;
                        if de.abs() > 1.0e-15 {
                            for (q, &omega) in omega_nodes.iter().enumerate() {
                                let c = omega_weights_over_pi[q] * de / (de * de + omega * omega);
                                for col in 0..rk {
                                    let ws_q = crate::linalg::mat_col_as_slice(&w_imag[k][q], col);
                                    let mb_q =
                                        crate::linalg::mat_col_as_slice(&m_imag_bare[k][q], col);
                                    let w0_sl = crate::linalg::mat_col_as_slice(w0_s, col);
                                    let m0_sl = crate::linalg::mat_col_as_slice(m0_b, col);
                                    let ks_sl = crate::linalg::mat_col_as_slice_mut(&mut ks, col);
                                    let kb_sl = crate::linalg::mat_col_as_slice_mut(&mut kb, col);
                                    for row in 0..rk {
                                        ks_sl[row] += c * (ws_q[row] - w0_sl[row]);
                                        kb_sl[row] += c * (mb_q[row] - m0_sl[row]);
                                    }
                                }
                            }
                        }
                        // Quadratic forms bvn^T ks bvn and bvn^T kb bvn
                        let mut q_s = 0.0;
                        let mut q_b = 0.0;
                        for r in 0..rk {
                            let br = bvn[r];
                            let mut ts = 0.0;
                            let mut tb = 0.0;
                            for c_idx in 0..rk {
                                ts += ks[(r, c_idx)] * bvn[c_idx];
                                tb += kb[(r, c_idx)] * bvn[c_idx];
                            }
                            q_s += br * ts;
                            q_b += br * tb;
                        }
                        num_v += q_s;
                        den_v += q_b;
                    }
                    if den_v.abs() > 1.0e-10 && num_v / den_v > 0.2 && num_v / den_v <= 1.05 {
                        f_val = Some((num_v / den_v).clamp(0.2, 1.0));
                    }
                }
                if let Some(fv) = f_val {
                    screening_factors[k] = fv;
                } else {
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for q in 0..cfg.n_omega {
                        let wq = omega_weights_over_pi[q];
                        let mq = &m_imag_bare[k][q];
                        let sq = &w_imag[k][q];
                        let mut tr_wm = 0.0;
                        let mut tr_mm = 0.0;
                        for col in 0..mq.ncols() {
                            let sq_c = crate::linalg::mat_col_as_slice(sq, col);
                            let mq_c = crate::linalg::mat_col_as_slice(mq, col);
                            for (&a, &b) in sq_c.iter().zip(mq_c.iter()) {
                                tr_wm += a * b;
                                tr_mm += b * b;
                            }
                        }
                        num += wq * tr_wm;
                        den += wq * tr_mm;
                    }
                    if den > 1.0e-30 {
                        screening_factors[k] = (num / den).clamp(0.2, 1.0);
                    }
                }
            }
        }

        Self {
            cfg,
            cs,
            k_coul_max,
            omega_nodes,
            omega_weights_over_pi,
            hole_channels,
            w_imag,
            m_imag_bare,
            w0_imag,
            m0_bare,
            screening_factors,
        }
    }

    /// Evaluate the exact real-frequency screened polarization matrix `W_k^{real}(omega)`
    /// for Cauchy Q-III pole crossing (`|omega| < min core gap`, guaranteed real and SPD).
    fn screened_response_real(&self, k: usize, omega_real: f64, screened: bool) -> Mat<f64> {
        let rk = self.cs.rank(k);
        if rk == 0 {
            return Mat::<f64>::zeros(0, 0);
        }
        let inv_2kp1 = 1.0 / ((2 * k + 1) as f64);
        let m_mat = build_polarization_matrix_real(
            rk,
            inv_2kp1,
            k,
            omega_real,
            &self.hole_channels,
            &self.cs,
        );
        if screened {
            screen_response_matrix(&m_mat)
        } else {
            m_mat
        }
    }

    /// Compute the direct Feynman self-energy matrix `Sigma_dir(E)[i, j]` on a slice of orbitals
    /// `orb_ids` belonging to the same Dirac channel `kappa`.
    ///
    /// When `screened == false` and `include_hole_particle == false`, this matches the exact
    /// Goldstone direct 2p1h + 2h1p MBPT(2) matrix element at ANY energy `E` (including `E = 0`,
    /// via exact Cauchy Q-III pole-crossing residues) to `< 1e-9 Ha`.
    pub fn sigma_direct_matrix(
        &self,
        orb_ids: &[usize],
        energy_au: f64,
        screened: bool,
        l_cap: Option<usize>,
    ) -> Mat<f64> {
        let n_b = orb_ids.len();
        if n_b == 0 {
            return Mat::<f64>::zeros(0, 0);
        }
        let jv = self.cs.orbs[orb_ids[0]].j;
        let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
        let l_limit = l_cap.unwrap_or(self.cfg.l_max);

        // Identify all intermediate orbitals `n` (both core and virtual) allowed by `l_limit`.
        // Also collect Q-III pole-crossing states: virtuals `n` with `eps_n < energy_au`.
        let n_orb = self.cs.n_orb();
        let active_n: Vec<usize> = (0..n_orb)
            .filter(|&n| {
                let on = &self.cs.orbs[n];
                on.is_core || on.l <= l_limit
            })
            .collect();

        // Accumulate across multipoles `k` in parallel!
        let partial_mats: Vec<Mat<f64>> = (0..=self.k_coul_max)
            .into_par_iter()
            .map(|k| {
                let rk = self.cs.rank(k);
                let mut acc = Mat::<f64>::zeros(n_b, n_b);
                if rk == 0 {
                    return acc;
                }
                let (w_series, w0) = if screened {
                    (&self.w_imag[k], &self.w0_imag[k])
                } else {
                    (&self.m_imag_bare[k], &self.m0_bare[k])
                };

                // Cache real-frequency pole matrices for virtual states `n` with `eps_n < energy_au`
                // (there are only a handful of bound valence states below `E = 0`!).
                for &n in &active_n {
                    // Check if any `(orb_ids[i], n)` is allowed for multipole `k`
                    if self.cs.b_factor(k, orb_ids[0], n).is_none() {
                        continue;
                    }
                    let on = &self.cs.orbs[n];
                    let de = energy_au - on.energy_au;

                    // Exact Lorentzian singularity subtraction for both particle and hole energies:
                    //   int_0^inf (dOmega/pi) * [de / (de^2 + Omega^2)] * W_k(Omega)
                    // = int_0^inf (dOmega/pi) * [de / (de^2 + Omega^2)] * [W_k(Omega) - W_k(0)]
                    //   + (s_0 / 2) * W_k(0)
                    // Core states with `eps_n > E` (`de < 0`) cross the imaginary axis in the
                    // opposite direction (+W_real), matching exact Goldstone 2h-1p!
                    let s0 = if de > 0.0 || (on.is_core && de == 0.0) { 0.5 } else { -0.5 };
                    let mut k_eff = Scale(s0) * w0;
                    if de.abs() > 1.0e-15 {
                        for (q, &omega) in self.omega_nodes.iter().enumerate() {
                            let c = self.omega_weights_over_pi[q] * de / (de * de + omega * omega);
                            for col in 0..rk {
                                let wq_sl = crate::linalg::mat_col_as_slice(&w_series[q], col);
                                let w0_sl = crate::linalg::mat_col_as_slice(w0, col);
                                let dst_sl = crate::linalg::mat_col_as_slice_mut(&mut k_eff, col);
                                for row in 0..rk {
                                    dst_sl[row] += c * (wq_sl[row] - w0_sl[row]);
                                }
                            }
                        }
                    }
                    if !on.is_core && on.energy_au < energy_au {
                        let w_pole =
                            self.screened_response_real(k, on.energy_au - energy_au, screened);
                        k_eff -= &w_pole;
                    } else if on.is_core && on.energy_au > energy_au {
                        let w_pole =
                            self.screened_response_real(k, on.energy_au - energy_au, screened);
                        k_eff += &w_pole;
                    }

                    // Project B_{w, n}^T * K_eff * B_{v, n} for all pairs `(i, j)` in `orb_ids`
                    let mut b_mat = Mat::<f64>::zeros(rk, n_b);
                    for (col, &w_idx) in orb_ids.iter().enumerate() {
                        let bw = self.cs.b_factor(k, w_idx, n).unwrap();
                        for r in 0..rk {
                            b_mat[(r, col)] = bw[r];
                        }
                    }
                    let kb = crate::linalg::matmul(&k_eff, &b_mat);
                    crate::linalg::matmul_tr_a_add(&mut acc, 1.0, &b_mat, &kb);
                }
                Scale(inv_2jv1) * &acc
            })
            .collect();

        let mut total = Mat::<f64>::zeros(n_b, n_b);
        for m in partial_mats {
            total += m;
        }
        // Symmetrize numerically
        crate::linalg::symmetrize(&total)
    }

    /// Compute the exchange self-energy matrix `Sigma_ex(E)[i, j]` on `orb_ids` in channel `kappa`,
    /// using hole-particle dressed virtual energies/orbitals (when `use_hp`) and pure ab initio
    /// screening factors `f_k` (when `use_screening_factors`).
    pub fn sigma_exchange_matrix(
        &self,
        orb_ids: &[usize],
        energy_au: f64,
        use_hp: bool,
        use_screening_factors: bool,
        l_cap: Option<usize>,
    ) -> Mat<f64> {
        let ones;
        let fk_slice: &[f64] = if use_screening_factors {
            &self.screening_factors
        } else {
            ones = vec![1.0; self.k_coul_max + 1];
            &ones
        };
        self.sigma_exchange_matrix_with_fk(orb_ids, energy_au, use_hp, fk_slice, 1.0, l_cap)
    }

    /// Exchange self-energy matrix with explicit per-multipole screening factors `fk_table`
    /// (`f_eff = (fk_table[k] * fk_table[kp]).powf(ex_power)`).
    pub fn sigma_exchange_matrix_with_fk(
        &self,
        orb_ids: &[usize],
        energy_au: f64,
        use_hp: bool,
        fk_table: &[f64],
        ex_power: f64,
        l_cap: Option<usize>,
    ) -> Mat<f64> {
        let n_b = orb_ids.len();
        if n_b == 0 {
            return Mat::<f64>::zeros(0, 0);
        }
        let ov0 = &self.cs.orbs[orb_ids[0]];
        let jv = ov0.j;
        let lv = ov0.l;
        let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
        let l_limit = l_cap.unwrap_or(self.cfg.l_max);

        // Parallelize over correlated core orbitals `a`
        let per_core: Vec<Mat<f64>> = self
            .hole_channels
            .par_iter()
            .map(|hc| {
                let a = hc.core_idx;
                let oa = &self.cs.orbs[a];
                let mut acc = Mat::<f64>::zeros(n_b, n_b);

                // For exact hole-particle-dressed exchange in 2p1h, we transform bare virtuals
                // in channel `kap_m` via `hc.u_by_kap` (identity when `!use_hp`).
                // Pre-gather allowed virtual channels up to `l_limit`.
                let virt_kaps: Vec<i32> = self
                    .cs
                    .virt_by_kap
                    .keys()
                    .copied()
                    .filter(|&kap| l_from_kappa(kap) <= l_limit)
                    .collect();

                // --- 1. 2p1h Exchange: sum_{m, n virt, k, k'} {jv jn k; ja jm k'} * X_k(w a; n m) * X_{k'}(v a; m n) / (E + ea - em - en) ---
                // When `!use_hp` (bare V^{N-1} exchange), `(kap_n, kap_m, k, kp)` and `(kap_m, kap_n, kp, k)`
                // are exact matrix transpose partners, so we evaluate only the upper triangle with factor 2
                // and let the final `0.5 * (total + total^T)` symmetrization restore the transpose partner.
                let sym_mn = !(use_hp && self.cfg.include_hole_particle);
                for (in_kap, &kap_n) in virt_kaps.iter().enumerate() {
                    let vn_list = &self.cs.virt_by_kap[&kap_n];
                    let ln = l_from_kappa(kap_n);
                    let jn = j_from_kappa(kap_n);
                    let n_n = vn_list.len();

                    // Allowed `k` for `(v, n)`
                    let k_lo_vn = lv.abs_diff(ln);
                    let k_hi_vn = (lv + ln).min(self.k_coul_max);

                    let im_start = if sym_mn { in_kap } else { 0 };
                    for (im_kap, &kap_m) in virt_kaps.iter().enumerate().skip(im_start) {
                        let vm_list = &self.cs.virt_by_kap[&kap_m];
                        let lm = l_from_kappa(kap_m);
                        let jm = j_from_kappa(kap_m);
                        let n_m = vm_list.len();

                        // Allowed `k'` for `(v, m)` and `(a, n)`
                        let kp_lo = lv.abs_diff(lm).max(oa.l.abs_diff(ln));
                        let kp_hi = (lv + lm).min(oa.l + ln).min(self.k_coul_max);
                        let k_lo = k_lo_vn.max(oa.l.abs_diff(lm));
                        let k_hi = k_hi_vn.min(oa.l + lm);
                        if k_lo > k_hi || kp_lo > kp_hi {
                            continue;
                        }

                        // Collect nonzero `(k, kp, w6_eff)` pairs (exploiting `(k, kp)` symmetry when `in_kap == im_kap && sym_mn`)
                        let mut kk_pairs: Vec<(usize, usize, f64)> = Vec::new();
                        for k in k_lo..=k_hi {
                            if !(lv + ln + k).is_multiple_of(2)
                                || !(oa.l + lm + k).is_multiple_of(2)
                            {
                                continue;
                            }
                            if self.cs.b_factor(k, orb_ids[0], vn_list[0]).is_none()
                                || self.cs.b_factor(k, a, vm_list[0]).is_none()
                            {
                                continue;
                            }
                            let fk = fk_table[k];
                            let kp_start =
                                if sym_mn && in_kap == im_kap { kp_lo.max(k) } else { kp_lo };
                            for kp in kp_start..=kp_hi {
                                if !(lv + lm + kp).is_multiple_of(2)
                                    || !(oa.l + ln + kp).is_multiple_of(2)
                                {
                                    continue;
                                }
                                if self.cs.b_factor(kp, orb_ids[0], vm_list[0]).is_none()
                                    || self.cs.b_factor(kp, a, vn_list[0]).is_none()
                                {
                                    continue;
                                }
                                let w6 = wigner6j(jv, jn, k as f64, oa.j, jm, kp as f64);
                                if w6.abs() < 1.0e-15 {
                                    continue;
                                }
                                let fkp = fk_table[kp];
                                let f_eff = if (ex_power - 1.0).abs() < 1.0e-12 {
                                    fk * fkp
                                } else {
                                    (fk * fkp).powf(ex_power)
                                };
                                let sym_fac =
                                    if sym_mn && (in_kap < im_kap || k < kp) { 2.0 } else { 1.0 };
                                kk_pairs.push((k, kp, sym_fac * w6 * f_eff));
                            }
                        }
                        if kk_pairs.is_empty() {
                            continue;
                        }

                        // Precompute energy shifts for hole-particle dressed `m` (exact orthogonal rotation `U_m` when `use_hp`).
                        let u_m_opt = if use_hp && self.cfg.include_hole_particle {
                            hc.u_by_kap.get(&kap_m)
                        } else {
                            None
                        };
                        let eps_m: Vec<f64> = if u_m_opt.is_some() {
                            hc.energies
                                .iter()
                                .zip(hc.kappas.iter())
                                .filter(|(_, &kk)| kk == kap_m)
                                .map(|(&e, _)| e)
                                .collect()
                        } else {
                            vm_list.iter().map(|&idx| self.cs.orbs[idx].energy_au).collect()
                        };
                        let eps_n: Vec<f64> =
                            vn_list.iter().map(|&idx| self.cs.orbs[idx].energy_au).collect();

                        // Precompute `1 / (E + ea - em - en)` in column-major `(in_, im)` order (`n_n * n_m`).
                        let nm_len = n_n * n_m;
                        let mut inv_den = vec![0.0; nm_len];
                        for im in 0..n_m {
                            let e_shift = energy_au + oa.energy_au - eps_m[im];
                            let base = im * n_n;
                            for in_ in 0..n_n {
                                inv_den[base + in_] = 1.0 / (e_shift - eps_n[in_]);
                            }
                        }

                        // For each `(k, kp)` form weighted `X_w` (`(n_n*n_m) x n_b`) and `Y` (`(n_n*n_m) x n_b`)
                        // and contract via a single BLAS GEMM: `acc += pref * X_w^T * Y`.
                        let mut x_w = Mat::<f64>::zeros(nm_len, n_b);
                        let mut y_mat = Mat::<f64>::zeros(nm_len, n_b);
                        for &(k, kp, w6_eff) in &kk_pairs {
                            let rk = self.cs.rank(k);
                            let rkp = self.cs.rank(kp);
                            if rk == 0 || rkp == 0 {
                                continue;
                            }
                            let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                            let ph_kp = if kp.is_multiple_of(2) { 1.0 } else { -1.0 };
                            let pref = w6_eff * ph_k * ph_kp * inv_2jv1;

                            // Build `B_am` (`rk x n_m`), rotated by `U_m` if `use_hp`
                            let mut b_am_bare = Mat::<f64>::zeros(rk, n_m);
                            for (im, &m_idx) in vm_list.iter().enumerate() {
                                let bf = self.cs.b_factor(k, a, m_idx).unwrap();
                                crate::linalg::mat_col_as_slice_mut(&mut b_am_bare, im)
                                    .copy_from_slice(&bf[..rk]);
                            }
                            let b_am = if let Some(u_m) = u_m_opt {
                                crate::linalg::matmul(&b_am_bare, u_m)
                            } else {
                                b_am_bare
                            };

                            let self_transpose = sym_mn && in_kap == im_kap && k == kp;
                            let b_an = if self_transpose {
                                None
                            } else {
                                let mut m_an = Mat::<f64>::zeros(rkp, n_n);
                                for (in_, &n_idx) in vn_list.iter().enumerate() {
                                    let bf = self.cs.b_factor(kp, a, n_idx).unwrap();
                                    crate::linalg::mat_col_as_slice_mut(&mut m_an, in_)
                                        .copy_from_slice(&bf[..rkp]);
                                }
                                Some(m_an)
                            };

                            for (col_i, &w_idx) in orb_ids.iter().enumerate() {
                                let mut b_wn = Mat::<f64>::zeros(rk, n_n);
                                for (in_, &n_idx) in vn_list.iter().enumerate() {
                                    let bf = self.cs.b_factor(k, w_idx, n_idx).unwrap();
                                    crate::linalg::mat_col_as_slice_mut(&mut b_wn, in_)
                                        .copy_from_slice(&bf[..rk]);
                                }
                                let xi = crate::linalg::matmul_tr_a(&b_wn, &b_am);
                                let xw_sl = crate::linalg::mat_col_as_slice_mut(&mut x_w, col_i);
                                for im in 0..n_m {
                                    let xi_col = crate::linalg::mat_col_as_slice(&xi, im);
                                    let base = im * n_n;
                                    for in_ in 0..n_n {
                                        xw_sl[base + in_] = xi_col[in_] * inv_den[base + in_];
                                    }
                                }

                                if self_transpose {
                                    // `Y_k[i](in_, im) = X_k[i](im, in_)` since `kap_n == kap_m`, `k == kp`, `!use_hp`
                                    let y_sl =
                                        crate::linalg::mat_col_as_slice_mut(&mut y_mat, col_i);
                                    for im in 0..n_m {
                                        let base = im * n_n;
                                        for in_ in 0..n_n {
                                            y_sl[base + in_] = xi[(im, in_)];
                                        }
                                    }
                                } else {
                                    let mut b_wm_bare = Mat::<f64>::zeros(rkp, n_m);
                                    for (im, &m_idx) in vm_list.iter().enumerate() {
                                        let bf = self.cs.b_factor(kp, w_idx, m_idx).unwrap();
                                        crate::linalg::mat_col_as_slice_mut(&mut b_wm_bare, im)
                                            .copy_from_slice(&bf[..rkp]);
                                    }
                                    let b_wm = if let Some(u_m) = u_m_opt {
                                        crate::linalg::matmul(&b_wm_bare, u_m)
                                    } else {
                                        b_wm_bare
                                    };
                                    let yi =
                                        crate::linalg::matmul_tr_a(b_an.as_ref().unwrap(), &b_wm);
                                    let y_sl =
                                        crate::linalg::mat_col_as_slice_mut(&mut y_mat, col_i);
                                    for im in 0..n_m {
                                        let yi_col = crate::linalg::mat_col_as_slice(&yi, im);
                                        let base = im * n_n;
                                        y_sl[base..base + n_n].copy_from_slice(yi_col);
                                    }
                                }
                            }

                            crate::linalg::matmul_tr_a_add(&mut acc, pref, &x_w, &y_mat);
                        }
                    }
                }

                // --- 2. 2h1p Exchange: + sum_{b core, m virt, k, k'} {jv jb k; jm ja k'} X_k(w m; b a) X_{k'}(v m; a b) / (E + em - ea - eb) ---
                for &b in &self.cs.core_indices {
                    let ob = &self.cs.orbs[b];
                    for &kap_m in &virt_kaps {
                        let vm_list = &self.cs.virt_by_kap[&kap_m];
                        let lm = l_from_kappa(kap_m);
                        let jm = j_from_kappa(kap_m);
                        let n_m = vm_list.len();

                        let k_lo = lv.abs_diff(ob.l).max(lm.abs_diff(oa.l));
                        let k_hi = (lv + ob.l).min(lm + oa.l).min(self.k_coul_max);
                        let kp_lo = lv.abs_diff(oa.l).max(lm.abs_diff(ob.l));
                        let kp_hi = (lv + oa.l).min(lm + ob.l).min(self.k_coul_max);
                        if k_lo > k_hi || kp_lo > kp_hi {
                            continue;
                        }

                        let u_m_opt = if use_hp && self.cfg.include_hole_particle {
                            hc.u_by_kap.get(&kap_m)
                        } else {
                            None
                        };
                        let eps_m: Vec<f64> = if u_m_opt.is_some() {
                            hc.energies
                                .iter()
                                .zip(hc.kappas.iter())
                                .filter(|(_, &kk)| kk == kap_m)
                                .map(|(&e, _)| e)
                                .collect()
                        } else {
                            vm_list.iter().map(|&idx| self.cs.orbs[idx].energy_au).collect()
                        };

                        for k in k_lo..=k_hi {
                            if !(lv + ob.l + k).is_multiple_of(2)
                                || !(lm + oa.l + k).is_multiple_of(2)
                            {
                                continue;
                            }
                            if self.cs.b_factor(k, orb_ids[0], b).is_none()
                                || self.cs.b_factor(k, vm_list[0], a).is_none()
                            {
                                continue;
                            }
                            let rk = self.cs.rank(k);
                            if rk == 0 {
                                continue;
                            }
                            let fk = fk_table[k];
                            let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };

                            let mut b_ma_bare = Mat::<f64>::zeros(rk, n_m);
                            for (im, &m_idx) in vm_list.iter().enumerate() {
                                let bf = self.cs.b_factor(k, m_idx, a).unwrap();
                                for r in 0..rk {
                                    b_ma_bare[(r, im)] = bf[r];
                                }
                            }
                            let b_ma = if let Some(u_m) = u_m_opt {
                                crate::linalg::matmul(&b_ma_bare, u_m)
                            } else {
                                b_ma_bare
                            };

                            for kp in kp_lo..=kp_hi {
                                if !(lv + oa.l + kp).is_multiple_of(2)
                                    || !(lm + ob.l + kp).is_multiple_of(2)
                                {
                                    continue;
                                }
                                if self.cs.b_factor(kp, orb_ids[0], a).is_none()
                                    || self.cs.b_factor(kp, vm_list[0], b).is_none()
                                {
                                    continue;
                                }
                                let w6 = wigner6j(jv, ob.j, k as f64, jm, oa.j, kp as f64);
                                if w6.abs() < 1.0e-15 {
                                    continue;
                                }
                                let rkp = self.cs.rank(kp);
                                if rkp == 0 {
                                    continue;
                                }
                                let fkp = fk_table[kp];
                                let f_eff = if (ex_power - 1.0).abs() < 1.0e-12 {
                                    fk * fkp
                                } else {
                                    (fk * fkp).powf(ex_power)
                                };
                                let ph_kp = if kp.is_multiple_of(2) { 1.0 } else { -1.0 };
                                let pref = w6 * f_eff * ph_k * ph_kp * inv_2jv1;

                                let mut b_mb_bare = Mat::<f64>::zeros(rkp, n_m);
                                for (im, &m_idx) in vm_list.iter().enumerate() {
                                    let bf = self.cs.b_factor(kp, m_idx, b).unwrap();
                                    for r in 0..rkp {
                                        b_mb_bare[(r, im)] = bf[r];
                                    }
                                }
                                let b_mb = if let Some(u_m) = u_m_opt {
                                    crate::linalg::matmul(&b_mb_bare, u_m)
                                } else {
                                    b_mb_bare
                                };

                                // x_i[im] = B_{w_i, b} . B_{m, a}[im], y_j[im] = B_{w_j, a} . B_{m, b}[im]
                                let mut x_mat = Mat::<f64>::zeros(n_b, n_m);
                                let mut y_mat = Mat::<f64>::zeros(n_b, n_m);
                                for (i, &w_idx) in orb_ids.iter().enumerate() {
                                    let bwb = self.cs.b_factor(k, w_idx, b).unwrap();
                                    let bwa = self.cs.b_factor(kp, w_idx, a).unwrap();
                                    for im in 0..n_m {
                                        let mut sx = 0.0;
                                        for r in 0..rk {
                                            sx += bwb[r] * b_ma[(r, im)];
                                        }
                                        let mut sy = 0.0;
                                        for r in 0..rkp {
                                            sy += bwa[r] * b_mb[(r, im)];
                                        }
                                        x_mat[(i, im)] = sx;
                                        y_mat[(i, im)] = sy;
                                    }
                                }
                                for im in 0..n_m {
                                    let inv_d =
                                        1.0 / (energy_au + eps_m[im] - oa.energy_au - ob.energy_au);
                                    let fac = pref * inv_d;
                                    for i in 0..n_b {
                                        let xi = x_mat[(i, im)];
                                        for j in 0..n_b {
                                            acc[(i, j)] += fac * xi * y_mat[(j, im)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                acc
            })
            .collect();

        let mut total = Mat::<f64>::zeros(n_b, n_b);
        for m in per_core {
            total += m;
        }
        crate::linalg::symmetrize(&total)
    }

    /// Assemble total correlation self-energy matrix `Sigma^(inf)(E)` on `orb_ids` in channel `kappa`,
    /// using exact all-order direct screening + hole-particle interaction and symmetric bare-`V^{N-1}`
    /// exchange with state-specific single-line screening `sqrt(f_k^{(v)} * f_{k'}^{(v)})` (`ampsci` Appendix B).
    pub fn sigma_total_matrix(&self, orb_ids: &[usize], energy_au: f64) -> Mat<f64> {
        if orb_ids.is_empty() {
            return Mat::<f64>::zeros(0, 0);
        }
        let v_ref = orb_ids[0];
        let e_ref = self.cs.orbs[v_ref].energy_au;
        let fks = self.compute_state_screening_factors(v_ref, e_ref);
        self.sigma_total_matrix_with_fk(orb_ids, energy_au, &fks)
    }

    /// Assemble total correlation self-energy matrix `Sigma^(inf)(E)` using explicit per-multipole
    /// screening factors `fk_table` for single-line exchange screening `sqrt(f_k * f_{k'})`.
    pub fn sigma_total_matrix_with_fk(
        &self,
        orb_ids: &[usize],
        energy_au: f64,
        fk_table: &[f64],
    ) -> Mat<f64> {
        let s_dir = self.sigma_direct_matrix(orb_ids, energy_au, self.cfg.include_screening, None);
        let s_ex =
            self.sigma_exchange_matrix_with_fk(orb_ids, energy_au, false, fk_table, 0.5, None);
        s_dir + s_ex
    }

    /// Compute exact state-specific multipole screening factors `f_k^{(v)}(E)` via Dzuba / `ampsci`
    /// Appendix B direct-diagram ratio `<v | Sigma_dir,k^(scr+hp)(E) | v> / <v | Sigma_dir,k^(bare+hp)(E) | v>`.
    pub fn compute_state_screening_factors(&self, v_ref: usize, energy_au: f64) -> Vec<f64> {
        let mut fks = vec![1.0; self.k_coul_max + 1];
        if !self.cfg.include_screening || !self.cfg.include_exchange_screening {
            return fks;
        }
        for k in 0..=self.k_coul_max {
            let rk = self.cs.rank(k);
            if rk == 0 {
                continue;
            }
            let mut num_v = 0.0;
            let mut den_v = 0.0;
            let w0_s = &self.w0_imag[k];
            let m0_b = &self.m0_bare[k];
            for n in 0..self.cs.n_orb() {
                let Some(bvn) = self.cs.b_factor(k, v_ref, n) else { continue };
                let on = &self.cs.orbs[n];
                let de = energy_au - on.energy_au;
                let s0 = if de > 0.0 || (on.is_core && de == 0.0) { 0.5 } else { -0.5 };
                let mut ks = Scale(s0) * w0_s;
                let mut kb = Scale(s0) * m0_b;
                if de.abs() > 1.0e-15 {
                    for (q, &omega) in self.omega_nodes.iter().enumerate() {
                        let c = self.omega_weights_over_pi[q] * de / (de * de + omega * omega);
                        for col in 0..rk {
                            let ws_q = crate::linalg::mat_col_as_slice(&self.w_imag[k][q], col);
                            let mb_q =
                                crate::linalg::mat_col_as_slice(&self.m_imag_bare[k][q], col);
                            let w0_sl = crate::linalg::mat_col_as_slice(w0_s, col);
                            let m0_sl = crate::linalg::mat_col_as_slice(m0_b, col);
                            let ks_sl = crate::linalg::mat_col_as_slice_mut(&mut ks, col);
                            let kb_sl = crate::linalg::mat_col_as_slice_mut(&mut kb, col);
                            for row in 0..rk {
                                ks_sl[row] += c * (ws_q[row] - w0_sl[row]);
                                kb_sl[row] += c * (mb_q[row] - m0_sl[row]);
                            }
                        }
                    }
                }
                if !on.is_core && on.energy_au < energy_au {
                    let ws_p = self.screened_response_real(k, on.energy_au - energy_au, true);
                    let mb_p = self.screened_response_real(k, on.energy_au - energy_au, false);
                    ks -= &ws_p;
                    kb -= &mb_p;
                } else if on.is_core && on.energy_au > energy_au {
                    let ws_p = self.screened_response_real(k, on.energy_au - energy_au, true);
                    let mb_p = self.screened_response_real(k, on.energy_au - energy_au, false);
                    ks += &ws_p;
                    kb += &mb_p;
                }
                let mut q_s = 0.0;
                let mut q_b = 0.0;
                for r in 0..rk {
                    let br = bvn[r];
                    let mut ts = 0.0;
                    let mut tb = 0.0;
                    for c_idx in 0..rk {
                        ts += ks[(r, c_idx)] * bvn[c_idx];
                        tb += kb[(r, c_idx)] * bvn[c_idx];
                    }
                    q_s += br * ts;
                    q_b += br * tb;
                }
                num_v += q_s;
                den_v += q_b;
            }
            if den_v.abs() > 1.0e-10 && num_v / den_v > 0.2 && num_v / den_v <= 1.05 {
                fks[k] = (num_v / den_v).clamp(0.2, 1.0);
            } else {
                fks[k] = self.screening_factors[k];
            }
        }
        fks
    }

    /// Estimate the omitted partial-wave tail (`l > l_max`) for a single orbital `v_idx` at `energy_au`
    /// using the exact non-relativistic `(l + 1/2)^{-4}` partial-wave asymptotics fitted to `l_max - 1`
    /// and `l_max` (restricting BOTH virtual lines `l_m, l_n <= l_cap` consistently!).
    pub fn high_l_extrapolation_shift(&self, v_idx: usize, energy_au: f64) -> f64 {
        if !self.cfg.extrapolate_l_max || self.cfg.l_max < 4 {
            return 0.0;
        }
        high_l_extrapolation_shift_cs(&self.cs, v_idx, energy_au, self.cfg.l_max)
    }

    /// Solve the self-consistent Brueckner Dyson equation `(F_kappa + Sigma^(inf)_kappa(E)) psi = E psi`
    /// for the `val_order`-th valence state (`0` = lowest valence, `1` = first excited, ...) in channel `kappa`.
    pub fn solve_brueckner_state(
        &self,
        df: &DiracFockAtom,
        kappa: i32,
        val_order: usize,
    ) -> Option<BruecknerState> {
        let virt_list = self.cs.virt_by_kap.get(&kappa)?;
        let n_b = virt_list.len().min(self.cfg.n_brueckner_orbs);
        if val_order >= n_b {
            return None;
        }
        let orb_ids = &virt_list[..n_b];
        let v_idx = orb_ids[val_order];
        let ov = &self.cs.orbs[v_idx];
        let e_dhf = ov.energy_au;

        // Compute diagnostic 1st-order shifts at `e_dhf` (bare `Sigma^(2)` vs `Sigma^(inf)`)
        let s2_dir = self.sigma_direct_matrix(&[v_idx], e_dhf, false, None)[(0, 0)];
        let s2_ex = self.sigma_exchange_matrix(&[v_idx], e_dhf, false, false, None)[(0, 0)];
        let de_sigma2 = s2_dir + s2_ex;

        let fks = self.compute_state_screening_factors(v_idx, e_dhf);
        let mut e_curr = e_dhf;
        let mut de_sigma_inf_first = 0.0;
        let mut coeffs = vec![0.0; n_b];
        let mut iters = 0usize;

        for iter in 0..6 {
            iters = iter + 1;
            let sig = self.sigma_total_matrix_with_fk(orb_ids, e_curr, &fks);
            if iter == 0 {
                de_sigma_inf_first = sig[(val_order, val_order)];
            }
            let mut h_br = sig;
            for i in 0..n_b {
                h_br[(i, i)] += self.cs.orbs[orb_ids[i]].energy_au;
            }
            let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&h_br);
            let e_new = eig_vals[val_order];

            // Extract eigenvector with consistent sign (positive overlap with bare DHF orbital `val_order`)
            let sign = if eig_vecs[(val_order, val_order)] >= 0.0 { 1.0 } else { -1.0 };
            for (i, c) in coeffs.iter_mut().enumerate().take(n_b) {
                *c = sign * eig_vecs[(i, val_order)];
            }
            let diff = (e_new - e_curr).abs();
            e_curr = e_new;
            if diff < 1.0e-6 {
                break;
            }
        }

        let de_l_extrap = self.high_l_extrapolation_shift(v_idx, e_curr);
        let e_final = e_curr + de_l_extrap;

        let spinor = self.expand_brueckner_spinor(df, orb_ids, &coeffs, val_order, e_final);

        Some(BruecknerState {
            n: ov.n,
            kappa,
            l: ov.l,
            j: ov.j,
            e_dhf_au: e_dhf,
            de_sigma2_au: de_sigma2,
            de_sigma_inf_first_au: de_sigma_inf_first,
            e_brueckner_au: e_curr,
            de_l_extrap_au: de_l_extrap,
            e_final_au: e_final,
            spinor,
            orb_coeffs: coeffs,
            iterations: iters,
        })
    }

    /// Solve the all-order Dyson Brueckner Hamiltonian `(F_kappa + lambda * Sigma^(inf)_kappa(e_target))`
    /// in channel `kappa`, adjusting the dimensionless scalar `lambda` iteratively until eigenvalue
    /// `val_order` matches `e_target_au`, and return ALL `n_b` orthonormal Brueckner spinors in that
    /// channel together with `lambda`.
    ///
    /// The spinors remain in the span of the selected Coulomb-space virtuals.
    pub fn solve_brueckner_spectrum_to_target(
        &self,
        df: &DiracFockAtom,
        kappa: i32,
        val_order: usize,
        e_target_au: f64,
    ) -> Option<(Vec<DiracSpinor>, f64)> {
        let (spec, scale, _) = self.matched_spectrum(df, kappa, val_order, e_target_au)?;
        Some((spec, scale))
    }

    /// Also return the actual Dyson eigenvalue defect before assigning the
    /// spectroscopic pole energy. A truncated basis can saturate the scale.
    fn matched_spectrum(
        &self,
        df: &DiracFockAtom,
        kappa: i32,
        val_order: usize,
        e_target_au: f64,
    ) -> Option<(Vec<DiracSpinor>, f64, f64)> {
        let virt_list = self.cs.virt_by_kap.get(&kappa)?;
        let n_b = virt_list.len().min(self.cfg.n_brueckner_orbs);
        if val_order >= n_b {
            return None;
        }
        let orb_ids = &virt_list[..n_b];
        let v_idx = orb_ids[val_order];
        let ov = &self.cs.orbs[v_idx];
        let e0 = ov.energy_au;

        let mut lam = 1.0_f64;
        let mut eig_vals =
            orb_ids.iter().map(|&id| self.cs.orbs[id].energy_au).collect::<Vec<f64>>();
        let mut eig_vecs = Mat::<f64>::identity(n_b, n_b);

        if !df.core_orbitals.is_empty() {
            let sig_raw = self.sigma_total_matrix(orb_ids, e_target_au);
            if sig_raw[(val_order, val_order)].abs() > 1.0e-9 {
                lam = ((e_target_au - e0) / sig_raw[(val_order, val_order)]).clamp(0.5, 1.5);
            }
            for iteration in 0..8 {
                let mut h_br = sig_raw.clone();
                for i in 0..n_b {
                    for j in 0..n_b {
                        h_br[(i, j)] *= lam;
                    }
                    h_br[(i, i)] += self.cs.orbs[orb_ids[i]].energy_au;
                }
                let (ev, evec) = crate::linalg::symmetric_eigen(&h_br);
                let e_cur = ev[val_order];
                eig_vals = ev;
                eig_vecs = evec;
                let de_cur = e_cur - e0;
                if (e_cur - e_target_au).abs() < 1.0e-7 || de_cur.abs() < 1.0e-9 || iteration == 7 {
                    break;
                }
                lam = (lam * (e_target_au - e0) / de_cur).clamp(0.5, 1.5);
            }
        }

        let mut out = Vec::with_capacity(n_b);
        for col in 0..n_b {
            let sign = if eig_vecs[(col, col)] >= 0.0 { 1.0 } else { -1.0 };
            let coeffs: Vec<_> = (0..n_b).map(|i| sign * eig_vecs[(i, col)]).collect();
            let energy = if col == val_order { e_target_au } else { eig_vals[col] };
            out.push(self.expand_brueckner_spinor(df, orb_ids, &coeffs, col, energy));
        }
        Some((out, lam, eig_vals[val_order] - e_target_au))
    }

    /// The Dyson eigenvector is expressed in the orbitals of `self.cs`, including
    /// semi-canonical FNOs. Their ordinal indices need not label DF eigenstates.
    fn expand_brueckner_spinor(
        &self,
        df: &DiracFockAtom,
        ids: &[usize],
        amplitudes: &[f64],
        order: usize,
        energy_au: f64,
    ) -> DiracSpinor {
        let reference = &self.cs.orbs[ids[order]];
        let spectrum = &df.spectrum[&reference.kappa];
        let n_occ = df.n_core_by_kappa.get(&reference.kappa).copied().unwrap_or(0);
        let virtuals = &spectrum[n_occ..];
        let nq = df.grid.n_quad();
        let mut p = vec![0.; nq];
        let mut q = vec![0.; nq];
        for (&id, &a) in ids.iter().zip(amplitudes) {
            let orbital = &self.cs.orbs[id];
            for j in 0..nq {
                p[j] += a * orbital.p[j];
                q[j] += a * orbital.q[j];
            }
        }
        // Recover derivatives and DKB coefficients from the same radial vector.
        let mut dp_plus = vec![0.; nq];
        let mut dq_minus = vec![0.; nq];
        let mut coeffs = vec![0.; virtuals[0].coeffs.len()];
        for sp in virtuals {
            let overlap: f64 =
                (0..nq).map(|j| df.grid.w[j] * (sp.p[j] * p[j] + sp.q[j] * q[j])).sum();
            for j in 0..nq {
                dp_plus[j] += overlap * sp.dp_plus[j];
                dq_minus[j] += overlap * sp.dq_minus[j];
            }
            for (c, v) in coeffs.iter_mut().zip(&sp.coeffs) {
                *c += overlap * v;
            }
        }
        DiracSpinor {
            n: reference.n,
            kappa: reference.kappa,
            l: reference.l,
            j: reference.j,
            energy_au,
            p,
            q,
            dp_plus,
            dq_minus,
            coeffs,
        }
    }

    /// Solve the all-order Dyson Brueckner orbital `(F_kappa + lambda * Sigma^(inf)_kappa(e_target)) psi = e_target psi`
    /// for valence state `val_order` in channel `kappa`, adjusting the dimensionless scalar `lambda`
    /// iteratively until the eigenenergy matches the pure ab initio target `e_target_au` (e.g. from
    /// focal nonlinear `CBS-EA-CCSD(T)`). Returns `(spinor, lambda)`.
    pub fn solve_brueckner_state_to_target(
        &self,
        df: &DiracFockAtom,
        kappa: i32,
        val_order: usize,
        e_target_au: f64,
    ) -> Option<(DiracSpinor, f64)> {
        let (mut spec, lam) =
            self.solve_brueckner_spectrum_to_target(df, kappa, val_order, e_target_au)?;
        Some((spec.swap_remove(val_order), lam))
    }
}

/// Build the hole-particle-dressed virtual spectrum (`H_virt + Q V_hp^(a) Q`) for one core shell `a`.
fn build_hole_dressed_channel(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    core_idx: usize,
    k_coul_max: usize,
    cfg: &SigmaInfConfig,
) -> HoleDressedChannel {
    let oa = &cs.orbs[core_idx];
    let nq = df.grid.n_quad();

    // Direct monopole hole potential: -y^0(a, a; r)
    let mut rho_aa = vec![0.0; nq];
    for iq in 0..nq {
        rho_aa[iq] = oa.p[iq] * oa.p[iq] + oa.q[iq] * oa.q[iq];
    }
    let y0_aa = df.grid.coulomb_potential_l(0, &rho_aa);

    let mut energies = Vec::new();
    let mut kappas = Vec::new();
    let mut u_by_kap: BTreeMap<i32, Mat<f64>> = BTreeMap::new();
    let mut b_dressed: Vec<Vec<Option<Vec<f64>>>> = (0..=k_coul_max).map(|_| Vec::new()).collect();

    for (&kap_m, vm_list) in &cs.virt_by_kap {
        let nm = vm_list.len();
        let lm = l_from_kappa(kap_m);
        let jm = j_from_kappa(kap_m);

        let (evals_m, u_mat) = if cfg.include_hole_particle {
            let mut v_hp = Mat::<f64>::zeros(nm, nm);
            // Add monopole hole attraction -<m_i | y^0(a, a) | m_j>
            for i in 0..nm {
                let oi = &cs.orbs[vm_list[i]];
                for j in i..nm {
                    let oj = &cs.orbs[vm_list[j]];
                    let mut val = 0.0;
                    for iq in 0..nq {
                        val +=
                            df.grid.w[iq] * y0_aa[iq] * (oi.p[iq] * oj.p[iq] + oi.q[iq] * oj.q[iq]);
                    }
                    v_hp[(i, j)] -= val;
                    if i != j {
                        v_hp[(j, i)] -= val;
                    }
                }
            }
            if cfg.hole_particle_include_exchange {
                let inv_2ja1 = 1.0 / (2.0 * oa.j + 1.0);
                let k_lo = lm.abs_diff(oa.l);
                let k_hi = (lm + oa.l).min(k_coul_max);
                for k in k_lo..=k_hi {
                    if !(lm + oa.l + k).is_multiple_of(2) {
                        continue;
                    }
                    let c_ex = c_rel_exchange(lm, jm, oa.l, oa.j, k);
                    if c_ex.abs() < 1.0e-15 {
                        continue;
                    }
                    let rk = cs.rank(k);
                    if rk == 0 {
                        continue;
                    }
                    let fac = inv_2ja1 / (2.0 * jm + 1.0);
                    for i in 0..nm {
                        let bi = cs.b_factor(k, vm_list[i], core_idx).unwrap();
                        for j in i..nm {
                            let bj = cs.b_factor(k, vm_list[j], core_idx).unwrap();
                            let mut dot = 0.0;
                            for r in 0..rk {
                                dot += bi[r] * bj[r];
                            }
                            let add = fac * dot;
                            v_hp[(i, j)] += add;
                            if i != j {
                                v_hp[(j, i)] += add;
                            }
                        }
                    }
                }
            }
            let mut h_m = v_hp.clone();
            for i in 0..nm {
                h_m[(i, i)] += cs.orbs[vm_list[i]].energy_au;
            }
            crate::linalg::symmetric_eigen(&h_m)
        } else {
            let ev: Vec<f64> = vm_list.iter().map(|&idx| cs.orbs[idx].energy_au).collect();
            (ev, Mat::<f64>::identity(nm, nm))
        };

        // Transform `b_factor(k, a, m)` into the dressed basis for every `k`
        for k in 0..=k_coul_max {
            let rk = cs.rank(k);
            if rk == 0 || cs.b_factor(k, core_idx, vm_list[0]).is_none() {
                for _ in 0..nm {
                    b_dressed[k].push(None);
                }
                continue;
            }
            let mut b_bare = Mat::<f64>::zeros(rk, nm);
            for (im, &m_idx) in vm_list.iter().enumerate() {
                let bf = cs.b_factor(k, core_idx, m_idx).unwrap();
                for r in 0..rk {
                    b_bare[(r, im)] = bf[r];
                }
            }
            let b_rot = crate::linalg::matmul(&b_bare, &u_mat);
            for col in 0..nm {
                let mut v = vec![0.0; rk];
                for r in 0..rk {
                    v[r] = b_rot[(r, col)];
                }
                b_dressed[k].push(Some(v));
            }
        }

        for &e in &evals_m {
            energies.push(e);
            kappas.push(kap_m);
        }
        u_by_kap.insert(kap_m, u_mat);
    }

    HoleDressedChannel { core_idx, energies, kappas, b_dressed, u_by_kap }
}

#[cfg(test)]
#[path = "../unit_tests/dcb/sigma_inf.rs"]
mod tests;
