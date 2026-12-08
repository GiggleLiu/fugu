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
    pub fn solve_core_hole_energy(&self, core_orb_idx: usize) -> f64 {
        self.solve_core_hole_energies(&[core_orb_idx])[&core_orb_idx]
    }

    /// Batch version of [`Self::solve_core_hole_energy`] that builds the bare-denominator RPA
    /// polarization tables `W_k^{(no-hp)}(i Omega)` once across all requested core holes.
    pub fn solve_core_hole_energies(&self, core_ids: &[usize]) -> BTreeMap<usize, f64> {
        if core_ids.is_empty() {
            return BTreeMap::new();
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

        // Precompute bare-denominator `M_k(i Omega)` and RPA `W_k(i Omega)` for `k = 0..=k_coul_max`
        type BareRpaTable = (Vec<Mat<f64>>, Vec<Mat<f64>>, Mat<f64>, Mat<f64>);
        let per_k: Vec<BareRpaTable> = (0..=self.k_coul_max)
            .into_par_iter()
            .map(|k| {
                let m0 = build_m_imag(k, 0.0);
                let w0 = if self.cfg.include_screening {
                    screen_response_matrix(&m0)
                } else {
                    m0.clone()
                };
                let mut m_vec = Vec::with_capacity(n_omega);
                let mut w_vec = Vec::with_capacity(n_omega);
                for &om in &self.omega_nodes {
                    let mq = build_m_imag(k, om);
                    let wq = if self.cfg.include_screening {
                        screen_response_matrix(&mq)
                    } else {
                        mq.clone()
                    };
                    m_vec.push(mq);
                    w_vec.push(wq);
                }
                (m_vec, w_vec, m0, w0)
            })
            .collect();

        let eval_direct_and_fks = |cid: usize, energy_au: f64| -> (f64, Vec<f64>) {
            let jv = self.cs.orbs[cid].j;
            let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
            let mut s_dir_tot = 0.0;
            let mut fks = vec![1.0; self.k_coul_max + 1];
            for k in 0..=self.k_coul_max {
                let rk = self.cs.rank(k);
                if rk == 0 {
                    continue;
                }
                let (ref m_vec, ref w_vec, ref m0, ref w0) = per_k[k];
                let mut num_v = 0.0;
                let mut den_v = 0.0;
                for n in 0..self.cs.n_orb() {
                    let Some(bcn) = self.cs.b_factor(k, cid, n) else { continue };
                    let on = &self.cs.orbs[n];
                    let de = energy_au - on.energy_au;
                    let s0 = if de > 0.0 || (on.is_core && de == 0.0) { 0.5 } else { -0.5 };
                    let mut ks = Scale(s0) * w0;
                    let mut kb = Scale(s0) * m0;
                    if de.abs() > 1.0e-15 {
                        for (q, &omega) in self.omega_nodes.iter().enumerate() {
                            let c = self.omega_weights_over_pi[q] * de / (de * de + omega * omega);
                            for col in 0..rk {
                                let ws_q = crate::linalg::mat_col_as_slice(&w_vec[q], col);
                                let mb_q = crate::linalg::mat_col_as_slice(&m_vec[q], col);
                                let w0_sl = crate::linalg::mat_col_as_slice(w0, col);
                                let m0_sl = crate::linalg::mat_col_as_slice(m0, col);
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
                        let mb_p = build_m_real(k, on.energy_au - energy_au);
                        let ws_p = if self.cfg.include_screening {
                            screen_response_matrix(&mb_p)
                        } else {
                            mb_p.clone()
                        };
                        ks -= &ws_p;
                        kb -= &mb_p;
                    } else if on.is_core && on.energy_au > energy_au {
                        let mb_p = build_m_real(k, on.energy_au - energy_au);
                        let ws_p = if self.cfg.include_screening {
                            screen_response_matrix(&mb_p)
                        } else {
                            mb_p.clone()
                        };
                        ks += &ws_p;
                        kb += &mb_p;
                    }
                    let mut q_s = 0.0;
                    let mut q_b = 0.0;
                    for r in 0..rk {
                        let br = bcn[r];
                        let mut ts = 0.0;
                        let mut tb = 0.0;
                        for c_idx in 0..rk {
                            ts += ks[(r, c_idx)] * bcn[c_idx];
                            tb += kb[(r, c_idx)] * bcn[c_idx];
                        }
                        q_s += br * ts;
                        q_b += br * tb;
                    }
                    num_v += q_s;
                    den_v += q_b;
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
        for &cid in core_ids {
            let e_df = self.cs.orbs[cid].energy_au;
            let (_, fks) = eval_direct_and_fks(cid, e_df);
            let mut e_cur = e_df;
            for _ in 0..4 {
                let (s_dir, _) = eval_direct_and_fks(cid, e_cur);
                let s_ex =
                    self.sigma_exchange_matrix_with_fk(&[cid], e_cur, false, &fks, 0.5, None)
                        [(0, 0)];
                let e_next = e_df + s_dir + s_ex;
                if (e_next - e_cur).abs() < 1.0e-5 {
                    e_cur = e_next;
                    break;
                }
                e_cur = 0.5 * e_cur + 0.5 * e_next;
            }
            out.insert(cid, e_cur);
        }
        out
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

    pub(super) fn checked_principal_spectrum(
        &self,
        df: &DiracFockAtom,
        kappa: i32,
        target: f64,
    ) -> Result<(Vec<DiracSpinor>, f64)> {
        let (spec, scale, defect) = self
            .matched_spectrum(df, kappa, 0, target)
            .ok_or_else(|| anyhow::anyhow!("missing principal κ={kappa}"))?;
        anyhow::ensure!(
            defect.abs() < 1e-7,
            "Brueckner energy match failed for κ={kappa}: λ={scale}, E−target={defect:e} Ha"
        );
        Ok((spec, scale))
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

/// Exact fast bare Goldstone `Sigma^(2)(v, E)` on a `CoulombSpace` restricted consistently
/// to BOTH `l_m <= l_cap` and `l_n <= l_cap` (used for `(l + 1/2)^{-4}` tail extrapolation
/// and focal `CBS-SDpT`).
pub fn bare_sigma2_diag_cs(cs: &CoulombSpace, v_idx: usize, energy_au: f64, l_cap: usize) -> f64 {
    let ov = &cs.orbs[v_idx];
    let jv = ov.j;
    let lv = ov.l;
    let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
    let max_l = cs.orbs.iter().map(|o| o.l).max().unwrap_or(0);
    let k_lim = (2 * l_cap).min(2 * max_l).min(cs.k_max);
    let virt_kaps: Vec<i32> =
        cs.virt_by_kap.keys().copied().filter(|&kap| l_from_kappa(kap) <= l_cap).collect();

    let sum_2p1h: f64 = cs
        .core_indices
        .par_iter()
        .map(|&a| {
            let oa = &cs.orbs[a];
            let mut acc = 0.0;
            for &kn in &virt_kaps {
                let vn = &cs.virt_by_kap[&kn];
                let ln = l_from_kappa(kn);
                let jn = j_from_kappa(kn);
                let nn = vn.len();
                for &km in &virt_kaps {
                    let vm = &cs.virt_by_kap[&km];
                    let lm = l_from_kappa(km);
                    let jm = j_from_kappa(km);
                    let nm = vm.len();
                    if !(lv + oa.l + ln + lm).is_multiple_of(2) {
                        continue;
                    }
                    let k_lo = lv.abs_diff(ln).max(oa.l.abs_diff(lm));
                    let k_hi = (lv + ln).min(oa.l + lm).min(k_lim);
                    if k_lo > k_hi {
                        continue;
                    }
                    let mut inv_den = Mat::<f64>::zeros(nn, nm);
                    for (in_, &n_id) in vn.iter().enumerate() {
                        let en = cs.orbs[n_id].energy_au;
                        for (im, &m_id) in vm.iter().enumerate() {
                            inv_den[(in_, im)] =
                                1.0 / (energy_au + oa.energy_au - en - cs.orbs[m_id].energy_au);
                        }
                    }
                    let mut x_by_k: Vec<(usize, Mat<f64>)> = Vec::new();
                    for k in k_lo..=k_hi {
                        if !(lv + ln + k).is_multiple_of(2) || !(oa.l + lm + k).is_multiple_of(2) {
                            continue;
                        }
                        let rk = cs.rank(k);
                        if rk == 0
                            || cs.b_factor(k, v_idx, vn[0]).is_none()
                            || cs.b_factor(k, a, vm[0]).is_none()
                        {
                            continue;
                        }
                        let mut b_vn = Mat::<f64>::zeros(rk, nn);
                        for (in_, &n_id) in vn.iter().enumerate() {
                            let bf = cs.b_factor(k, v_idx, n_id).unwrap();
                            for r in 0..rk {
                                b_vn[(r, in_)] = bf[r];
                            }
                        }
                        let mut b_am = Mat::<f64>::zeros(rk, nm);
                        for (im, &m_id) in vm.iter().enumerate() {
                            let bf = cs.b_factor(k, a, m_id).unwrap();
                            for r in 0..rk {
                                b_am[(r, im)] = bf[r];
                            }
                        }
                        let xk = crate::linalg::matmul_tr_a(&b_vn, &b_am);
                        let pref_d = inv_2jv1 / ((2 * k + 1) as f64);
                        let mut sd = 0.0;
                        for im in 0..nm {
                            let xk_c = crate::linalg::mat_col_as_slice(&xk, im);
                            let id_c = crate::linalg::mat_col_as_slice(&inv_den, im);
                            for in_ in 0..nn {
                                let v = xk_c[in_];
                                sd += v * v * id_c[in_];
                            }
                        }
                        acc += pref_d * sd;
                        x_by_k.push((k, xk));
                    }
                    let kp_lo = lv.abs_diff(lm).max(oa.l.abs_diff(ln));
                    let kp_hi = (lv + lm).min(oa.l + ln).min(k_lim);
                    if !x_by_k.is_empty() && kp_lo <= kp_hi {
                        for kp in kp_lo..=kp_hi {
                            if !(lv + lm + kp).is_multiple_of(2)
                                || !(oa.l + ln + kp).is_multiple_of(2)
                            {
                                continue;
                            }
                            let rkp = cs.rank(kp);
                            if rkp == 0
                                || cs.b_factor(kp, v_idx, vm[0]).is_none()
                                || cs.b_factor(kp, a, vn[0]).is_none()
                            {
                                continue;
                            }
                            let mut b_an = Mat::<f64>::zeros(rkp, nn);
                            for (in_, &n_id) in vn.iter().enumerate() {
                                let bf = cs.b_factor(kp, a, n_id).unwrap();
                                for r in 0..rkp {
                                    b_an[(r, in_)] = bf[r];
                                }
                            }
                            let mut b_vm = Mat::<f64>::zeros(rkp, nm);
                            for (im, &m_id) in vm.iter().enumerate() {
                                let bf = cs.b_factor(kp, v_idx, m_id).unwrap();
                                for r in 0..rkp {
                                    b_vm[(r, im)] = bf[r];
                                }
                            }
                            let ykp = crate::linalg::matmul_tr_a(&b_an, &b_vm);
                            let ph_kp = if kp.is_multiple_of(2) { 1.0 } else { -1.0 };
                            for (k, xk) in &x_by_k {
                                let w6 = wigner6j(jv, jn, *k as f64, oa.j, jm, kp as f64);
                                if w6.abs() < 1.0e-15 {
                                    continue;
                                }
                                let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                                let mut se = 0.0;
                                for im in 0..nm {
                                    let xk_c = crate::linalg::mat_col_as_slice(xk, im);
                                    let ykp_c = crate::linalg::mat_col_as_slice(&ykp, im);
                                    let id_c = crate::linalg::mat_col_as_slice(&inv_den, im);
                                    for in_ in 0..nn {
                                        se += xk_c[in_] * ykp_c[in_] * id_c[in_];
                                    }
                                }
                                acc += inv_2jv1 * w6 * ph_k * ph_kp * se;
                            }
                        }
                    }
                }
            }
            acc
        })
        .sum();

    let sum_2h1p: f64 = cs
        .core_indices
        .iter()
        .map(|&a| {
            let oa = &cs.orbs[a];
            let mut acc = 0.0;
            for &b in &cs.core_indices {
                let ob = &cs.orbs[b];
                for &km in &virt_kaps {
                    let vm = &cs.virt_by_kap[&km];
                    let lm = l_from_kappa(km);
                    if !(lv + lm + oa.l + ob.l).is_multiple_of(2) {
                        continue;
                    }
                    for &m_id in vm {
                        let denom =
                            energy_au + cs.orbs[m_id].energy_au - oa.energy_au - ob.energy_au;
                        for k in 0..=k_lim {
                            let xk = cs.x_k(k, v_idx, m_id, b, a);
                            if xk == 0.0 {
                                continue;
                            }
                            let xt = cs.x_tilde_k(k, v_idx, m_id, b, a);
                            acc += inv_2jv1 * xk * xt / (((2 * k + 1) as f64) * denom);
                        }
                    }
                }
            }
            acc
        })
        .sum();

    sum_2p1h + sum_2h1p
}

/// Exact `(l + 1/2)^{-4}` high-`l` (`l > l_hi`) partial-wave cusp extrapolation on a `CoulombSpace`.
pub fn high_l_extrapolation_shift_cs(
    cs: &CoulombSpace,
    v_idx: usize,
    energy_au: f64,
    l_hi: usize,
) -> f64 {
    if l_hi < 4 {
        return 0.0;
    }
    let e_l = bare_sigma2_diag_cs(cs, v_idx, energy_au, l_hi);
    let e_lm1 = bare_sigma2_diag_cs(cs, v_idx, energy_au, l_hi - 1);
    let inc_l = e_l - e_lm1;
    let scale = (l_hi as f64 + 0.5).powi(4);
    let mut tail_ratio = 0.0;
    for l in (l_hi + 1)..=(l_hi + 50) {
        tail_ratio += scale / (l as f64 + 0.5).powi(4);
    }
    inc_l * tail_ratio
}

/// Exact `n_b x n_b` symmetric bare second-order MBPT(2) boundary-shell self-energy matrix
/// (`max(l_n, l_m) == l_shell`) on same-`kappa` orbitals `orb_ids` at energy `energy_au`.
pub fn bare_sigma2_shell_matrix_cs(
    cs: &CoulombSpace,
    orb_ids: &[usize],
    energy_au: f64,
    l_shell: usize,
) -> Mat<f64> {
    let n_b = orb_ids.len();
    if n_b == 0 {
        return Mat::<f64>::zeros(0, 0);
    }
    let ov0 = &cs.orbs[orb_ids[0]];
    let lv = ov0.l;
    let jv = ov0.j;
    let inv_2jv1 = 1.0 / (2.0 * jv + 1.0);
    let k_lim = cs.k_max;

    let virt_kaps: Vec<i32> =
        cs.virt_by_kap.keys().copied().filter(|&kap| l_from_kappa(kap) <= l_shell).collect();

    // 1. 2p1h shell `max(l_n, l_m) == l_shell` in parallel over core orbitals `a`
    let parts_2p1h: Vec<Mat<f64>> = cs
        .core_indices
        .par_iter()
        .map(|&a| {
            let oa = &cs.orbs[a];
            let mut acc = Mat::<f64>::zeros(n_b, n_b);
            for &kn in &virt_kaps {
                let vn = &cs.virt_by_kap[&kn];
                let ln = l_from_kappa(kn);
                let jn = j_from_kappa(kn);
                let nn = vn.len();
                for &km in &virt_kaps {
                    let lm = l_from_kappa(km);
                    if ln.max(lm) != l_shell {
                        continue;
                    }
                    if !(lv + oa.l + ln + lm).is_multiple_of(2) {
                        continue;
                    }
                    let vm = &cs.virt_by_kap[&km];
                    let jm = j_from_kappa(km);
                    let nm = vm.len();
                    let k_lo = lv.abs_diff(ln).max(oa.l.abs_diff(lm));
                    let k_hi = (lv + ln).min(oa.l + lm).min(k_lim);
                    if k_lo > k_hi {
                        continue;
                    }
                    let n_mn = nn * nm;
                    let mut inv_den = vec![0.0_f64; n_mn];
                    for (im, &m_id) in vm.iter().enumerate() {
                        let em = cs.orbs[m_id].energy_au;
                        let base = im * nn;
                        for (in_, &n_id) in vn.iter().enumerate() {
                            inv_den[base + in_] =
                                1.0 / (energy_au + oa.energy_au - cs.orbs[n_id].energy_au - em);
                        }
                    }

                    let mut xw_by_k: Vec<(usize, Mat<f64>)> = Vec::new();
                    for k in k_lo..=k_hi {
                        if !(lv + ln + k).is_multiple_of(2) || !(oa.l + lm + k).is_multiple_of(2) {
                            continue;
                        }
                        let rk = cs.rank(k);
                        if rk == 0
                            || cs.b_factor(k, orb_ids[0], vn[0]).is_none()
                            || cs.b_factor(k, a, vm[0]).is_none()
                        {
                            continue;
                        }
                        let mut b_am = Mat::<f64>::zeros(rk, nm);
                        for (im, &m_id) in vm.iter().enumerate() {
                            let bf = cs.b_factor(k, a, m_id).unwrap();
                            crate::linalg::mat_col_as_slice_mut(&mut b_am, im)
                                .copy_from_slice(&bf[..rk]);
                        }
                        let mut x_mat = Mat::<f64>::zeros(n_mn, n_b);
                        let mut x_w = Mat::<f64>::zeros(n_mn, n_b);
                        for (col_i, &v_id) in orb_ids.iter().enumerate() {
                            let mut b_vn = Mat::<f64>::zeros(rk, nn);
                            for (in_, &n_id) in vn.iter().enumerate() {
                                let bf = cs.b_factor(k, v_id, n_id).unwrap();
                                crate::linalg::mat_col_as_slice_mut(&mut b_vn, in_)
                                    .copy_from_slice(&bf[..rk]);
                            }
                            let xi = crate::linalg::matmul_tr_a(&b_vn, &b_am); // nn x nm
                            let x_sl = crate::linalg::mat_col_as_slice_mut(&mut x_mat, col_i);
                            let xw_sl = crate::linalg::mat_col_as_slice_mut(&mut x_w, col_i);
                            for im in 0..nm {
                                let xi_c = crate::linalg::mat_col_as_slice(&xi, im);
                                let base = im * nn;
                                for in_ in 0..nn {
                                    let val = xi_c[in_];
                                    x_sl[base + in_] = val;
                                    xw_sl[base + in_] = val * inv_den[base + in_];
                                }
                            }
                        }
                        let pref_d = inv_2jv1 / ((2 * k + 1) as f64);
                        crate::linalg::matmul_tr_a_add(&mut acc, pref_d, &x_w, &x_mat);
                        xw_by_k.push((k, x_w));
                    }

                    let kp_lo = lv.abs_diff(lm).max(oa.l.abs_diff(ln));
                    let kp_hi = (lv + lm).min(oa.l + ln).min(k_lim);
                    if !xw_by_k.is_empty() && kp_lo <= kp_hi {
                        for kp in kp_lo..=kp_hi {
                            if !(lv + lm + kp).is_multiple_of(2)
                                || !(oa.l + ln + kp).is_multiple_of(2)
                            {
                                continue;
                            }
                            let rkp = cs.rank(kp);
                            if rkp == 0
                                || cs.b_factor(kp, orb_ids[0], vm[0]).is_none()
                                || cs.b_factor(kp, a, vn[0]).is_none()
                            {
                                continue;
                            }
                            let mut b_an = Mat::<f64>::zeros(rkp, nn);
                            for (in_, &n_id) in vn.iter().enumerate() {
                                let bf = cs.b_factor(kp, a, n_id).unwrap();
                                crate::linalg::mat_col_as_slice_mut(&mut b_an, in_)
                                    .copy_from_slice(&bf[..rkp]);
                            }
                            let mut y_mat = Mat::<f64>::zeros(n_mn, n_b);
                            for (col_j, &w_id) in orb_ids.iter().enumerate() {
                                let mut b_wm = Mat::<f64>::zeros(rkp, nm);
                                for (im, &m_id) in vm.iter().enumerate() {
                                    let bf = cs.b_factor(kp, w_id, m_id).unwrap();
                                    crate::linalg::mat_col_as_slice_mut(&mut b_wm, im)
                                        .copy_from_slice(&bf[..rkp]);
                                }
                                let yj = crate::linalg::matmul_tr_a(&b_an, &b_wm); // nn x nm
                                let y_sl = crate::linalg::mat_col_as_slice_mut(&mut y_mat, col_j);
                                for im in 0..nm {
                                    let yj_c = crate::linalg::mat_col_as_slice(&yj, im);
                                    let base = im * nn;
                                    y_sl[base..base + nn].copy_from_slice(yj_c);
                                }
                            }
                            let ph_kp = if kp.is_multiple_of(2) { 1.0 } else { -1.0 };
                            for (k, x_w) in &xw_by_k {
                                let w6 = wigner6j(jv, jn, *k as f64, oa.j, jm, kp as f64);
                                if w6.abs() < 1.0e-15 {
                                    continue;
                                }
                                let ph_k = if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                                crate::linalg::matmul_tr_a_add(
                                    &mut acc,
                                    inv_2jv1 * w6 * ph_k * ph_kp,
                                    x_w,
                                    &y_mat,
                                );
                            }
                        }
                    }
                }
            }
            acc
        })
        .collect();

    let mut total = Mat::<f64>::zeros(n_b, n_b);
    for p in parts_2p1h {
        total += &p;
    }

    // 2. 2h1p shell `l_m == l_shell`
    let hi_kaps: Vec<i32> =
        virt_kaps.iter().copied().filter(|&kap| l_from_kappa(kap) == l_shell).collect();
    for &a in &cs.core_indices {
        let oa = &cs.orbs[a];
        for &b in &cs.core_indices {
            let ob = &cs.orbs[b];
            for &km in &hi_kaps {
                if !(lv + l_shell + oa.l + ob.l).is_multiple_of(2) {
                    continue;
                }
                let vm = &cs.virt_by_kap[&km];
                for &m_id in vm {
                    let denom = energy_au + cs.orbs[m_id].energy_au - oa.energy_au - ob.energy_au;
                    for k in 0..=k_lim {
                        let pref = inv_2jv1 / (((2 * k + 1) as f64) * denom);
                        let mut xk_v = vec![0.0; n_b];
                        let mut xt_v = vec![0.0; n_b];
                        let mut any_nz = false;
                        for i in 0..n_b {
                            let xk = cs.x_k(k, orb_ids[i], m_id, b, a);
                            if xk != 0.0 {
                                xk_v[i] = xk;
                                any_nz = true;
                            }
                            xt_v[i] = cs.x_tilde_k(k, orb_ids[i], m_id, b, a);
                        }
                        if !any_nz {
                            continue;
                        }
                        for i in 0..n_b {
                            let xi = pref * xk_v[i];
                            if xi == 0.0 {
                                continue;
                            }
                            for j in 0..n_b {
                                total[(i, j)] += xi * xt_v[j];
                            }
                        }
                    }
                }
            }
        }
    }

    crate::linalg::symmetrize(&total)
}

/// Two-point Richardson `(l + 1/2)^{-4} + (l + 1/2)^{-6}` high-`l` (`l > l_hi`) partial-wave
/// self-energy matrix extrapolation on same-`kappa` orbitals `orb_ids` at energy `energy_au`.
///
/// Fits the monotonic `l^{-6}` subleading weight `w_6 in [0, 1]` from the consecutive shells
/// `l_hi - 1` and `l_hi`, eliminating `+5..20 cm^-1` over-extrapolation of pure `l^{-4}` tails
/// on collapsed `d` states and non-penetrating `f` states while guaranteeing positive-definite
/// scaling.
pub fn high_l_extrapolation_matrix_cs_2pt(
    cs: &CoulombSpace,
    orb_ids: &[usize],
    energy_au: f64,
    l_hi: usize,
) -> Mat<f64> {
    let n_b = orb_ids.len();
    if n_b == 0 || l_hi < 4 {
        return Mat::<f64>::zeros(n_b, n_b);
    }
    let m_hi = bare_sigma2_shell_matrix_cs(cs, orb_ids, energy_au, l_hi);
    let d_hi = m_hi[(0, 0)];
    let d_prev = bare_sigma2_shell_matrix_cs(cs, &[orb_ids[0]], energy_au, l_hi - 1)[(0, 0)];
    let x_hi = l_hi as f64 + 0.5;
    let x_prev = (l_hi - 1) as f64 + 0.5;
    let r4 = (x_hi / x_prev).powi(4);
    let r6 = (x_hi / x_prev).powi(6);
    let w6 = if d_hi.abs() > 1.0e-14 && d_prev * d_hi > 0.0 {
        let ratio = d_prev / d_hi;
        if ratio > r4 {
            ((ratio - r4) / (r6 - r4)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let s4 = x_hi.powi(4);
    let s6 = x_hi.powi(6);
    let mut tail4 = 0.0;
    let mut tail6 = 0.0;
    for l in (l_hi + 1)..=(l_hi + 50) {
        let xl = l as f64 + 0.5;
        tail4 += s4 / xl.powi(4);
        tail6 += s6 / xl.powi(6);
    }
    let tail_ratio = (1.0 - w6) * tail4 + w6 * tail6;
    Scale(tail_ratio) * m_hi
}

/// Focal pure ab initio `CBS-SDpT` / `CBS-EA-CCSD(T)` valence state result.
#[derive(Debug, Clone, Serialize)]
pub struct CbsSdptState {
    pub n: usize,
    pub kappa: i32,
    pub l: usize,
    pub j: f64,
    pub e_dhf_au: f64,
    pub de_sd_au: f64,
    pub de_pt_au: f64,
    pub de_b33_au: f64,
    pub de_t4_proj_au: f64,
    pub de_t4_var_au: f64,
    pub de_t_blk_au: f64,
    pub de_cbs_tail_au: f64,
    pub e_final_au: f64,
    pub iterations: usize,
    pub final_residual: f64,
    pub converged: bool,
}

/// Solve pure ab initio focal nonlinear `CBS-EA-CCSD(T)` binding energies for arbitrary
/// `(kappa, val_order)` valence states in parallel, sharing one `CoulombSpace`, one full
/// nonlinear closed-core `CCSD` solve (`solve_ccsd_core`), and one `T4CoreCache`:
///   `E_CBS = E_DHF + (dE_CCSD + dE_pT + dE_B33 + dE_T4_proj + dE_T_blk)_{outer, l_cc}`
///          `+ [Sigma^(inf)(all-core, l_max) - Sigma^(inf)(outer, l_cc) + dE_extrap(l > l_max)]`
///
/// Includes all nonlinear $T_1^2, T_1 T_2, T_2^2, T_1 S_1, T_2 S_1, T_1 S_2, T_2 S_2$, and
/// 3-body $\bar{H}$ contractions via $e^{-T} H_N e^T$ (`solve_ccsd_valence`), perturbative 3rd-order
/// (`pT`) and spectator (`B33`) terms, and exact 4th-order valence (`T4_proj`) plus Pauli-blocked
/// (`T_blk`) triples. Zero empirical parameters.
pub fn solve_cbs_ccsdpt_states(
    df: &DiracFockAtom,
    states: &[(i32, usize)],
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
) -> BTreeMap<(i32, usize), CbsSdptState> {
    let l_full = df.cfg.l_max;
    let scfg_full = SigmaInfConfig {
        l_max: l_full,
        n_virt_per_kappa: 34.min(df.grid.n_spans * 2),
        n_omega: 16,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: n_virt_cc.min(18),
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng_full = SigmaInfEngine::build(df, scfg_full);
    solve_cbs_ccsdpt_states_with_eng(df, &eng_full, states, l_cc, n_virt_cc, max_outer_shells)
}

/// Same as `solve_cbs_ccsdpt_states`, reusing a prebuilt full-core `SigmaInfEngine` (`eng_full`)
/// so callers (such as compact-box QDT Ritz extraction) avoid building the full `CoulombSpace`
/// and `SigmaInfEngine` twice!
pub fn solve_cbs_ccsdpt_states_with_eng(
    df: &DiracFockAtom,
    eng_full: &SigmaInfEngine,
    states: &[(i32, usize)],
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
) -> BTreeMap<(i32, usize), CbsSdptState> {
    let (_, _, _, map) = solve_cbs_ccsdpt_states_detailed(
        df,
        eng_full,
        states,
        l_cc,
        n_virt_cc,
        max_outer_shells,
        24,
        1.0e-5,
        false,
        None,
    )
    .expect("solve_cbs_ccsdpt_states_with_eng non-strict mode should not error");
    map
}

/// Solve pure ab initio focal nonlinear `CBS-EA-CCSD(T)` binding energies using semi-canonical
/// MP2 Frozen Natural Orbitals (FNO) per `kappa` constructed directly from `eng_full.cs`.
pub fn solve_cbs_ccsdpt_states_fno_with_eng(
    df: &DiracFockAtom,
    eng_full: &SigmaInfEngine,
    states: &[(i32, usize)],
    fno_cfg: &crate::dcb::fno::FnoConfig,
    max_outer_shells: usize,
) -> BTreeMap<(i32, usize), CbsSdptState> {
    let (_, _, _, map) = solve_cbs_ccsdpt_states_detailed(
        df,
        eng_full,
        states,
        fno_cfg.l_max,
        fno_cfg.n_virt_keep_per_kappa,
        max_outer_shells,
        24,
        1.0e-5,
        false,
        Some(fno_cfg),
    )
    .expect("solve_cbs_ccsdpt_states_fno_with_eng non-strict mode should not error");
    map
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_cbs_ccsdpt_states_detailed(
    df: &DiracFockAtom,
    eng_full: &SigmaInfEngine,
    states: &[(i32, usize)],
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
    max_cc_iters: usize,
    cc_tol: f64,
    strict_missing: bool,
    fno_cfg: Option<&crate::dcb::fno::FnoConfig>,
) -> Result<(usize, f64, bool, BTreeMap<(i32, usize), CbsSdptState>)> {
    let l_full = eng_full.cfg.l_max;
    let cs_full = &eng_full.cs;

    let core_cut = outer_core_energy_cutoff(df, max_outer_shells);
    let l_eff = l_cc.min(l_full);
    let lcc_cc_cfg = LccsdConfig {
        l_max: l_eff,
        n_virt_per_kappa: n_virt_cc,
        k_max: 2 * l_eff,
        kernel_rank_tol: 1.0e-10,
        max_iters: max_cc_iters,
        tol: cc_tol,
        mixing: 0.60,
        core_min_energy_au: core_cut,
    };
    let cs_cc = if let Some(fc) = fno_cfg {
        let mut fc_eff = fc.clone();
        fc_eff.l_max = l_eff;
        fc_eff.compute_fno_mp2_diagnostics = false;
        if fc_eff.core_min_energy_au.is_none() {
            fc_eff.core_min_energy_au = core_cut;
        }
        crate::dcb::fno::build_fno_coulomb_space_from_full(df, cs_full, &fc_eff).cs_fno
    } else {
        CoulombSpace::build(df, &lcc_cc_cfg)
    };
    let core_cc = solve_ccsd_core(&cs_cc, &lcc_cc_cfg);
    let core_iters = core_cc.core.iterations;
    let core_res = core_cc.core.final_residual;
    let core_conv = residual_converged(core_res, cc_tol);
    // Keep 3rd-order `pT` and 4th-order `T4 + T_blk` strictly balanced on the exact same virtual space!
    let t4_cache = T4CoreCache::build(&cs_cc, &core_cc.core);

    struct ValPrep {
        kap: i32,
        ord: usize,
        v_full: usize,
        v_cc: usize,
        n: usize,
        l: usize,
        j: f64,
        e0: f64,
        de_sd: f64,
        de_pt: f64,
        de_b33: f64,
        de_t4_proj: f64,
        de_t4_var: f64,
        de_t_blk: f64,
        de_extrap: f64,
        iterations: usize,
        final_residual: f64,
        converged: bool,
    }
    let mut resolved_targets = Vec::with_capacity(states.len());
    for &(kap, ord) in states {
        let v_full = cs_full.virt_by_kap.get(&kap).and_then(|v| v.get(ord)).copied();
        let v_cc = cs_cc.virt_by_kap.get(&kap).and_then(|v| v.get(ord)).copied();
        match (v_full, v_cc) {
            (Some(vf), Some(vc)) => resolved_targets.push((kap, ord, vf, vc)),
            _ if strict_missing => {
                bail!("missing active valence orbital (kappa={kap}, ord={ord}) in CBS-EA-CCSD(T) space");
            }
            _ => {}
        }
    }
    let preps: Vec<ValPrep> = resolved_targets
        .par_iter()
        .map(|&(kap, ord, v_full, v_cc)| {
            let ov = &cs_full.orbs[v_full];
            let e0 = ov.energy_au;
            let val = solve_ccsd_valence(&cs_cc, &core_cc, v_cc, &lcc_cc_cfg);
            let (_b33_unb, b33_ex) = eval_b33_core_relaxation(&cs_cc, &core_cc.core, v_cc);
            let (t4_proj, t4_var) = eval_ea_ccsd_t4_cached(&cs_cc, &t4_cache, &val);
            let t_blk = eval_ea_ccsd_t_block(&cs_cc, &t4_cache, v_cc);
            let de_extrap = high_l_extrapolation_shift_cs(cs_full, v_full, e0, l_full);
            let val_conv =
                residual_converged(val.final_residual, cc_tol) && val.delta_e_au.is_finite();
            ValPrep {
                kap,
                ord,
                v_full,
                v_cc,
                n: ov.n,
                l: ov.l,
                j: ov.j,
                e0,
                de_sd: val.delta_e_au,
                de_pt: val.delta_e_pt_au,
                de_b33: b33_ex,
                de_t4_proj: t4_proj,
                de_t4_var: t4_var,
                de_t_blk: t_blk,
                de_extrap,
                iterations: val.iterations,
                final_residual: val.final_residual,
                converged: val_conv,
            }
        })
        .collect();

    let n_br = n_virt_cc.min(18);
    let scfg_cc = SigmaInfConfig {
        l_max: l_eff,
        n_virt_per_kappa: n_virt_cc,
        n_omega: eng_full.cfg.n_omega,
        core_min_energy_au: core_cut,
        kernel_rank_tol: lcc_cc_cfg.kernel_rank_tol,
        n_brueckner_orbs: n_br,
        extrapolate_l_max: false,
        ..SigmaInfConfig::default()
    };
    let eng_cc = SigmaInfEngine::build_from_cs(df, cs_cc, scfg_cc);

    let entries: Vec<((i32, usize), CbsSdptState)> = preps
        .into_par_iter()
        .map(|p| {
            let s_inf_full = eng_full.sigma_total_matrix(&[p.v_full], p.e0)[(0, 0)];
            let s_inf_cc = eng_cc.sigma_total_matrix(&[p.v_cc], p.e0)[(0, 0)];
            let de_tail = (s_inf_full - s_inf_cc) + p.de_extrap;

            let e_final = p.e0 + p.de_sd + p.de_pt + p.de_b33 + p.de_t4_proj + p.de_t_blk + de_tail;
            (
                (p.kap, p.ord),
                CbsSdptState {
                    n: p.n,
                    kappa: p.kap,
                    l: p.l,
                    j: p.j,
                    e_dhf_au: p.e0,
                    de_sd_au: p.de_sd,
                    de_pt_au: p.de_pt,
                    de_b33_au: p.de_b33,
                    de_t4_proj_au: p.de_t4_proj,
                    de_t4_var_au: p.de_t4_var,
                    de_t_blk_au: p.de_t_blk,
                    de_cbs_tail_au: de_tail,
                    e_final_au: e_final,
                    iterations: p.iterations,
                    final_residual: p.final_residual,
                    converged: p.converged && e_final.is_finite(),
                },
            )
        })
        .collect();

    Ok((core_iters, core_res, core_conv, entries.into_iter().collect()))
}

/// Solve pure ab initio focal nonlinear `CBS-CCSDvT` binding energies for the lowest valence state
/// (`ord = 0`) in each requested channel `kappas` in parallel.
pub fn solve_cbs_ccsdpt_channels(
    df: &DiracFockAtom,
    kappas: &[i32],
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
) -> BTreeMap<i32, CbsSdptState> {
    let states: Vec<(i32, usize)> = kappas.iter().map(|&k| (k, 0)).collect();
    solve_cbs_ccsdpt_states(df, &states, l_cc, n_virt_cc, max_outer_shells)
        .into_iter()
        .map(|((k, _), st)| (k, st))
        .collect()
}

/// Compute intruder-safe pure ab initio `CBS-EA-CCSD(T)` Brueckner scaling factors `lambda_kappa`
/// for the lowest `s1/2, p1/2, p3/2, d3/2, d5/2` states of a `V^{N-2}` divalent-ion core
/// (`Sr+, Yb+, Zn+, Cd+, Hg+, ...`), reusing a prebuilt `SigmaInfEngine`.
///
/// If an excited ion `d`-channel hits a `2p1h` core-excited intruder pole in single-reference
/// `EA-CCSD` (e.g., `5d^9 6s^2` near `6d3/2` in `Hg+`), the channel automatically inherits its
/// converged spin-orbit partner's `lambda_kappa` (or `1.0`).
pub fn compute_divalent_ion_ccsdpt_lambdas(
    df: &DiracFockAtom,
    eng: &SigmaInfEngine,
    l_cc: usize,
    n_virt_cc: usize,
    max_outer_shells: usize,
) -> BTreeMap<i32, f64> {
    if df.core_orbitals.is_empty() {
        return BTreeMap::new();
    }
    let kappas: Vec<i32> =
        [-1i32, 1, -2, 2, -3].into_iter().filter(|k| eng.cs.virt_by_kap.contains_key(k)).collect();
    let states: Vec<(i32, usize)> = kappas.iter().map(|&k| (k, 0)).collect();
    let cbs = solve_cbs_ccsdpt_states_with_eng(df, eng, &states, l_cc, n_virt_cc, max_outer_shells);

    let mut lam_map = BTreeMap::new();
    let mut bad_kaps = Vec::new();
    for &kap in &kappas {
        let Some(st) = cbs.get(&(kap, 0)) else { continue };
        let Some(br_raw) = eng.solve_brueckner_state(df, kap, 0) else { continue };
        let e_sig = br_raw.spinor.energy_au;
        let rel_jump = ((st.e_final_au - e_sig) / e_sig.abs().max(1.0e-4)).abs();
        if !st.e_final_au.is_finite() || st.iterations >= 24 || rel_jump > 0.12 {
            bad_kaps.push(kap);
            continue;
        }
        if let Some((_, lam)) = eng.solve_brueckner_state_to_target(df, kap, 0, st.e_final_au) {
            if lam.is_finite() && (0.6..=1.48).contains(&lam) {
                lam_map.insert(kap, lam);
            } else {
                bad_kaps.push(kap);
            }
        }
    }
    // Inherit converged spin-orbit partner `lambda` for any intruder-polluted channel (e.g. `Hg+ 6d3/2 <- 6d5/2`)
    for kap in bad_kaps {
        let partner = match kap {
            1 => Some(-2),
            -2 => Some(1),
            2 => Some(-3),
            -3 => Some(2),
            _ => None,
        };
        let fallback = partner.and_then(|pk| lam_map.get(&pk).copied()).unwrap_or(1.0);
        lam_map.insert(kap, fallback);
    }
    lam_map
}

/// Configuration for the pure ab initio 4-component focal nonlinear `CBS-EA-CCSD(T)` +
/// all-order Brueckner + full-core 4c TDHF-RPA monovalent solver (`run_tier1_monovalent_ccsdpt`).
#[derive(Debug, Clone)]
pub struct Tier1CcsdptConfig {
    /// Maximum orbital angular momentum in the nonlinear `EA-CCSD(T)` outer-core space (default `4`).
    pub l_cc: usize,
    /// Number of virtual orbitals per `kappa` channel in the `EA-CCSD(T)` space (default `18`).
    pub n_virt_cc: usize,
    /// Number of valence-adjacent outer core subshells correlated in `EA-CCSD(T)` (default `5`).
    pub max_outer_shells: usize,
    /// Maximum virtual orbitals per `kappa` in the full-core `Sigma^(inf)` CBS-tail space (default `30`).
    pub n_virt_full: usize,
    /// Imaginary-frequency Gauss-Legendre nodes for `Sigma^(inf)` (default `14`).
    pub n_omega: usize,
    /// Optional deep-core energy floor for the full-core `Sigma^(inf)` CBS tail (default `Some(-80.0)`).
    pub core_min_full_au: Option<f64>,
    /// Maximum core/valence `EA-CCSD` iterations (default `24`).
    pub max_cc_iters: usize,
    /// Convergence tolerance for core/valence `EA-CCSD` residuals (default `1e-5`).
    pub cc_tol: f64,
    /// Use semi-canonical MP2 Frozen Natural Orbitals (FNO) per `kappa` for the `EA-CCSD(T)`
    /// correlation space (built directly from the full `Sigma^(inf)` orbital space).
    pub use_fno: bool,
}

impl Default for Tier1CcsdptConfig {
    fn default() -> Self {
        Self {
            l_cc: 4,
            n_virt_cc: 18,
            max_outer_shells: 5,
            n_virt_full: 30,
            n_omega: 14,
            core_min_full_au: Some(-80.0),
            max_cc_iters: 24,
            cc_tol: 1.0e-5,
            use_fno: false,
        }
    }
}

/// Matched-grid 1-sigma nuclear rms charge-radius energy sensitivity from IAEA AM2013
/// (`default_r_rms_unc_fm`), evaluated by centered finite difference at `r_rms +- sigma_r`.
#[derive(Debug, Clone, Serialize)]
pub struct NuclearRadiusSensitivity {
    pub r_rms_fm: f64,
    pub r_rms_unc_fm: f64,
    /// Signed shift in `I(ns1/2)` (`cm^-1`) for `+1 sigma` increase in `r_rms` (negative for `s` states).
    pub di_s_cm: f64,
    /// Signed shift in `FS(np3/2 - np1/2)` (`cm^-1`) for `+1 sigma` increase in `r_rms`.
    pub dfs_p_cm: f64,
    /// Magnitude `|di_s_cm|` (`cm^-1`) for uncertainty propagation.
    pub sigma_i_s_cm: f64,
    /// Magnitude `|dfs_p_cm|` (`cm^-1`) for uncertainty propagation.
    pub sigma_fs_p_cm: f64,
}

/// Compute matched-grid centered-difference nuclear charge-radius energy sensitivity for the lowest
/// valence `ns1/2` ionization energy and `np` fine structure, using `default_r_rms_unc_fm`.
///
/// Returns `None` for point-nucleus calculations or isotopes absent from the AM2013 uncertainty table.
pub fn compute_nuclear_radius_sensitivity(
    df: &DiracFockAtom,
    mass_number_a: Option<u32>,
) -> Option<NuclearRadiusSensitivity> {
    let r_rms_fm = match df.cfg.nuclear {
        NuclearModel::Point => return None,
        NuclearModel::Fermi { r_rms_fm, .. } => r_rms_fm,
    };
    let r_unc = default_r_rms_unc_fm(df.cfg.z, mass_number_a)?;
    if !(r_unc > 0.0 && r_rms_fm > r_unc) {
        return None;
    }
    let a_fm = DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln());
    let eval = |r_fm: f64| -> Option<(f64, f64)> {
        let mut cfg = df.cfg.clone();
        cfg.nuclear = NuclearModel::fermi_with_diffuseness(df.cfg.z, r_fm, a_fm);
        let atom = DiracFockAtom::solve_on_grid(cfg, df.grid.clone());
        if !atom.scf_converged {
            return None;
        }
        let es = atom.lowest_valence(0, 0.5)?.energy_au;
        let ep1 = atom.lowest_valence(1, 0.5)?.energy_au;
        let ep3 = atom.lowest_valence(1, 1.5)?.energy_au;
        Some((-es * HA_TO_CM, (ep3 - ep1) * HA_TO_CM))
    };
    let (i_p, fs_p) = eval(r_rms_fm + r_unc)?;
    let (i_m, fs_m) = eval(r_rms_fm - r_unc)?;
    let di_s_cm = 0.5 * (i_p - i_m);
    let dfs_p_cm = 0.5 * (fs_p - fs_m);
    if !(di_s_cm.is_finite() && dfs_p_cm.is_finite()) {
        return None;
    }
    Some(NuclearRadiusSensitivity {
        r_rms_fm,
        r_rms_unc_fm: r_unc,
        di_s_cm,
        dfs_p_cm,
        sigma_i_s_cm: di_s_cm.abs(),
        sigma_fs_p_cm: dfs_p_cm.abs(),
    })
}

/// Decomposition of a principal reduced electric-dipole amplitude under pure ab initio
/// `CBS-EA-CCSD(T)` all-order Brueckner + full-core 4c TDHF-RPA.
#[derive(Debug, Clone, Serialize)]
pub struct CcsdptDipoleBreakdown {
    /// Bare 4-component Dirac-Fock reduced E1 matrix element `<w || D || v>_DF` (`e a0`).
    pub z_df: f64,
    /// 4-component TDHF-RPA reduced E1 matrix element on bare DF orbitals (`e a0`).
    pub z_rpa_df: f64,
    /// Bare reduced E1 matrix element on pure ab initio `CBS-EA-CCSD(T)` Brueckner orbitals (`e a0`).
    pub z_bo_bare: f64,
    /// Final pure ab initio 4c TDHF-RPA amplitude on `CBS-EA-CCSD(T)` Brueckner orbitals (`e a0`).
    pub d_ccsdpt_au: f64,
}

/// Complete pure ab initio Tier-1 monovalent summary with focal nonlinear `CBS-EA-CCSD(T)`
/// energies, all-order Brueckner + full-core 4c TDHF-RPA principal dipoles `D1, D2`, and
/// static scalar ground polarizability `alpha_0` (zero empirical inputs).
#[derive(Debug, Clone, Serialize)]
pub struct Tier1CcsdptSummary {
    pub z: u32,
    pub z_net: u32,
    /// Lowest `ns1/2` focal `CBS-EA-CCSD(T)` energy breakdown (`Ha`).
    pub s_state: CbsSdptState,
    /// Lowest `np1/2` focal `CBS-EA-CCSD(T)` energy breakdown (`Ha`).
    pub p1_state: CbsSdptState,
    /// Lowest `np3/2` focal `CBS-EA-CCSD(T)` energy breakdown (`Ha`).
    pub p3_state: CbsSdptState,
    /// Pure ab initio dimensionless Brueckner scaling factors `lambda_BO` matching `Sigma^(inf)`
    /// to focal `CBS-EA-CCSD(T)` for `(ns1/2, np1/2, np3/2)`.
    pub lambda_bo_s: f64,
    pub lambda_bo_p1: f64,
    pub lambda_bo_p3: f64,
    /// Principal `D1` (`ns1/2 -> np1/2`) reduced E1 dipole breakdown (`e a0`).
    pub d1: CcsdptDipoleBreakdown,
    /// Principal `D2` (`ns1/2 -> np3/2`) reduced E1 dipole breakdown (`e a0`).
    pub d2: CcsdptDipoleBreakdown,
    /// Static 4c RPA core polarizability (`a0^3`).
    pub alpha_core_au: f64,
    /// Static 4c Pauli-blocking counterterm `Delta alpha_vc` (`a0^3`).
    pub delta_alpha_vc_au: f64,
    /// Remaining high-`n` / continuum `np` tail in 4c DF+RPA (`a0^3`).
    pub alpha_tail_au: f64,
    /// Total ab initio static ground polarizability `alpha_0` (`a0^3`).
    pub alpha0_ccsdpt_au: f64,
    /// Closed-core `CCSD` iterations and final residual.
    pub core_cc_iterations: usize,
    pub core_cc_residual: f64,
    /// Stage convergence flags (`SCF`, static `4c RPA`, and overall `ccsd_converged`).
    pub scf_converged: bool,
    pub rpa_converged: bool,
    /// True iff `SCF`, static `RPA`, closed-core `CCSD`, and all three valence `EA-CCSD` solves converged with finite residuals.
    pub ccsd_converged: bool,
}

/// Dynamic imaginary-frequency electric-dipole polarizability curve `alpha_1(i * xi)` and
/// homonuclear ground-state van der Waals coefficient `C6(A, A)` (`E_h a0^6`) evaluated on the
/// pure ab initio four-component `DCB + QED + CBS-EA-CCSD(T)` + warm-started 4c TDHF-RPA engine.
#[derive(Debug, Clone, Serialize)]
pub struct DcbImagPolCurve {
    pub z: u32,
    pub z_net: u32,
    /// Number of Gauss-Legendre imaginary-frequency quadrature nodes.
    pub n_quad: usize,
    /// Rational frequency-mapping scale `xi0` (`Ha`) in `xi(t) = xi0 * (1 + t) / (1 - t)`.
    pub xi0_au: f64,
    /// Imaginary-frequency quadrature nodes `xi_k` (`Ha`).
    pub xi_nodes: Vec<f64>,
    /// Quadrature weights including the rational Jacobian `w_k * dxi/dt` (`Ha`).
    pub weights_jac: Vec<f64>,
    /// Total scalar dynamic polarizability `alpha(i * xi_k)` (`a0^3`).
    pub alpha_imag_au: Vec<f64>,
    /// Closed-core 4c TDHF-RPA dynamic polarizability `alpha_core(i * xi_k)` (`a0^3`).
    pub alpha_core_imag_au: Vec<f64>,
    /// Static `xi = 0` scalar ground polarizability (`a0^3`), matching `alpha0_ccsdpt_au`.
    pub alpha0_au: f64,
    /// Homonuclear Casimir-Polder dispersion coefficient `C6(A, A) = (3/pi) int alpha^2 dxi` (`E_h a0^6`).
    pub c6_homo_au: f64,
    /// True if every imaginary-frequency 4c TDHF-RPA node converged.
    pub all_rpa_converged: bool,
}

/// Evaluate homonuclear or heteronuclear ground-state van der Waals `C6(A, B)` (`E_h a0^6`)
/// from two matched four-component imaginary-frequency polarizability curves via Casimir-Polder
/// quadrature `C6(A, B) = (3 / pi) * sum_k w_k * J_k * alpha_A(i xi_k) * alpha_B(i xi_k)`.
pub fn c6_from_imag_curves_au(a: &DcbImagPolCurve, b: &DcbImagPolCurve) -> f64 {
    assert_eq!(
        a.n_quad, b.n_quad,
        "c6_from_imag_curves_au requires matched quadrature node counts ({} vs {})",
        a.n_quad, b.n_quad
    );
    assert!(
        (a.xi0_au - b.xi0_au).abs() < 1.0e-12,
        "c6_from_imag_curves_au requires matched xi0 scales ({} vs {})",
        a.xi0_au,
        b.xi0_au
    );
    let integral: f64 = a
        .weights_jac
        .iter()
        .zip(a.alpha_imag_au.iter().zip(b.alpha_imag_au.iter()))
        .map(|(&wj, (&aa, &ab))| wj * aa * ab)
        .sum();
    (3.0 / PI) * integral
}

/// Run the complete pure ab initio 4c focal nonlinear `CBS-EA-CCSD(T)` + all-order Brueckner +
/// full-core 4c TDHF-RPA monovalent calculation (`ns, np1/2, np3/2` energies, `D1, D2`, `alpha_0`).
pub fn run_tier1_monovalent_ccsdpt(
    df: &DiracFockAtom,
    cfg: &Tier1CcsdptConfig,
) -> Tier1CcsdptSummary {
    let rpa0 = Rpa4cSolution::solve(df, 1, 0.0);
    run_tier1_monovalent_ccsdpt_with_rpa(df, &rpa0, cfg)
}

/// Fallible version of [`run_tier1_monovalent_ccsdpt`] that returns `Err` whenever Dirac-Fock SCF,
/// static 4c TDHF-RPA, closed-core CCSD, any valence `EA-CCSD` state, or Brueckner matching fails
/// to converge or produces a non-finite residual/observable.
pub fn try_run_tier1_monovalent_ccsdpt(
    df: &DiracFockAtom,
    cfg: &Tier1CcsdptConfig,
) -> Result<Tier1CcsdptSummary> {
    let rpa0 = Rpa4cSolution::solve(df, 1, 0.0);
    try_run_tier1_monovalent_ccsdpt_with_rpa(df, &rpa0, cfg)
}

struct CcsdptBruecknerBundle {
    summary: Tier1CcsdptSummary,
    br_s: DiracSpinor,
    br_p1_spec: Vec<DiracSpinor>,
    br_p3_spec: Vec<DiracSpinor>,
}

/// Same as [`run_tier1_monovalent_ccsdpt`], reusing a precomputed static dipole `Rpa4cSolution` (`L = 1, omega = 0`).
pub fn run_tier1_monovalent_ccsdpt_with_rpa(
    df: &DiracFockAtom,
    rpa0: &Rpa4cSolution,
    cfg: &Tier1CcsdptConfig,
) -> Tier1CcsdptSummary {
    run_tier1_monovalent_ccsdpt_internal(df, rpa0, cfg, false)
        .expect("run_tier1_monovalent_ccsdpt_with_rpa failed on missing valence orbitals")
        .summary
}

/// Fallible version of [`run_tier1_monovalent_ccsdpt_with_rpa`] returning `Err` on any SCF, RPA,
/// core CCSD, valence `EA-CCSD`, or Brueckner convergence failure.
pub fn try_run_tier1_monovalent_ccsdpt_with_rpa(
    df: &DiracFockAtom,
    rpa0: &Rpa4cSolution,
    cfg: &Tier1CcsdptConfig,
) -> Result<Tier1CcsdptSummary> {
    Ok(run_tier1_monovalent_ccsdpt_internal(df, rpa0, cfg, true)?.summary)
}

fn run_tier1_monovalent_ccsdpt_internal(
    df: &DiracFockAtom,
    rpa0: &Rpa4cSolution,
    cfg: &Tier1CcsdptConfig,
    strict_convergence: bool,
) -> Result<CcsdptBruecknerBundle> {
    if rpa0.rank_l != 1 || rpa0.omega_au.abs() >= 1.0e-12 {
        bail!(
            "run_tier1_monovalent_ccsdpt_with_rpa requires static L=1 omega=0 RPA (got L={}, omega={})",
            rpa0.rank_l,
            rpa0.omega_au
        );
    }
    if strict_convergence && !df.scf_converged {
        bail!("4c Dirac-Fock SCF failed to converge (Z={}, iters={})", df.cfg.z, df.scf_iterations);
    }
    if strict_convergence && !rpa0.converged {
        bail!(
            "4c static dipole TDHF-RPA failed to converge (Z={}, iters={})",
            df.cfg.z,
            rpa0.iterations
        );
    }

    let vs_df = df
        .lowest_valence(0, 0.5)
        .ok_or_else(|| anyhow::anyhow!("missing valence s1/2 orbital (Z={})", df.cfg.z))?;
    let vp1_df = df
        .lowest_valence(1, 0.5)
        .ok_or_else(|| anyhow::anyhow!("missing valence p1/2 orbital (Z={})", df.cfg.z))?;
    let vp3_df = df
        .lowest_valence(1, 1.5)
        .ok_or_else(|| anyhow::anyhow!("missing valence p3/2 orbital (Z={})", df.cfg.z))?;

    let bare_state = |sp: &DiracSpinor| CbsSdptState {
        n: sp.n,
        kappa: sp.kappa,
        l: sp.l,
        j: sp.j,
        e_dhf_au: sp.energy_au,
        de_sd_au: 0.0,
        de_pt_au: 0.0,
        de_b33_au: 0.0,
        de_t4_proj_au: 0.0,
        de_t4_var_au: 0.0,
        de_t_blk_au: 0.0,
        de_cbs_tail_au: 0.0,
        e_final_au: sp.energy_au,
        iterations: 0,
        final_residual: 0.0,
        converged: true,
    };

    let (
        s_state,
        p1_state,
        p3_state,
        br_s,
        br_p1_spec,
        br_p3_spec,
        lam_s,
        lam_p1,
        lam_p3,
        core_cc_iterations,
        core_cc_residual,
        ccsd_converged,
    ) = if df.core_orbitals.is_empty() {
        let p1_all = df.spectrum.get(&1).cloned().unwrap_or_default();
        let p3_all = df.spectrum.get(&-2).cloned().unwrap_or_default();
        (
            bare_state(vs_df),
            bare_state(vp1_df),
            bare_state(vp3_df),
            vs_df.clone(),
            p1_all,
            p3_all,
            1.0,
            1.0,
            1.0,
            0usize,
            0.0_f64,
            df.scf_converged && rpa0.converged,
        )
    } else {
        let l_full = df.cfg.l_max;
        let scfg_full = SigmaInfConfig {
            l_max: l_full,
            n_virt_per_kappa: cfg.n_virt_full.min(df.grid.n_spans * 2),
            n_omega: cfg.n_omega,
            core_min_energy_au: cfg.core_min_full_au,
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 16,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng_full = SigmaInfEngine::build(df, scfg_full);
        let target_states = [(-1, 0), (1, 0), (-2, 0)];
        let fno_cfg = if cfg.use_fno {
            let core_cut = outer_core_energy_cutoff(df, cfg.max_outer_shells);
            Some(crate::dcb::fno::FnoConfig::for_valence_states(
                &target_states,
                cfg.l_cc.min(l_full),
                cfg.n_virt_cc,
                core_cut,
            ))
        } else {
            None
        };
        let (core_iters, core_res, core_conv, mut cbs_map) = solve_cbs_ccsdpt_states_detailed(
            df,
            &eng_full,
            &target_states,
            cfg.l_cc.min(l_full),
            cfg.n_virt_cc,
            cfg.max_outer_shells,
            cfg.max_cc_iters,
            cfg.cc_tol,
            true,
            fno_cfg.as_ref(),
        )?;
        let s_st = cbs_map
            .remove(&(-1, 0))
            .ok_or_else(|| anyhow::anyhow!("missing CBS-CCSD(T) s1/2 state"))?;
        let p1_st = cbs_map
            .remove(&(1, 0))
            .ok_or_else(|| anyhow::anyhow!("missing CBS-CCSD(T) p1/2 state"))?;
        let p3_st = cbs_map
            .remove(&(-2, 0))
            .ok_or_else(|| anyhow::anyhow!("missing CBS-CCSD(T) p3/2 state"))?;

        if strict_convergence {
            if !core_conv {
                bail!(
                    "closed-core CCSD failed to converge (Z={}, iters={}/{}, residual={:.3e}, tol={:.1e})",
                    df.cfg.z,
                    core_iters,
                    cfg.max_cc_iters,
                    core_res,
                    cfg.cc_tol
                );
            }
            for (lbl, st) in [("s1/2", &s_st), ("p1/2", &p1_st), ("p3/2", &p3_st)] {
                if !st.converged {
                    bail!(
                        "valence EA-CCSD failed to converge for {lbl} (Z={}, iters={}/{}, residual={:.3e}, tol={:.1e})",
                        df.cfg.z,
                        st.iterations,
                        cfg.max_cc_iters,
                        st.final_residual,
                        cfg.cc_tol
                    );
                }
            }
        }

        let (br_s, lam_s) = eng_full
            .solve_brueckner_state_to_target(df, -1, 0, s_st.e_final_au)
            .ok_or_else(|| anyhow::anyhow!("failed to solve Brueckner s1/2 state"))?;
        let (br_p1_spec, lam_p1) = eng_full
            .solve_brueckner_spectrum_to_target(df, 1, 0, p1_st.e_final_au)
            .ok_or_else(|| anyhow::anyhow!("failed to solve Brueckner p1/2 spectrum"))?;
        let (br_p3_spec, lam_p3) = eng_full
            .solve_brueckner_spectrum_to_target(df, -2, 0, p3_st.e_final_au)
            .ok_or_else(|| anyhow::anyhow!("failed to solve Brueckner p3/2 spectrum"))?;
        let conv = df.scf_converged
            && rpa0.converged
            && core_conv
            && s_st.converged
            && p1_st.converged
            && p3_st.converged;
        (
            s_st, p1_st, p3_st, br_s, br_p1_spec, br_p3_spec, lam_s, lam_p1, lam_p3, core_iters,
            core_res, conv,
        )
    };

    let br_p1 = &br_p1_spec[0];
    let br_p3 = &br_p3_spec[0];

    let d1 = CcsdptDipoleBreakdown {
        z_df: df.reduced_e1_df(vp1_df, vs_df),
        z_rpa_df: rpa0.reduced_matrix_element(df, vp1_df, vs_df),
        z_bo_bare: df.reduced_e1_df(br_p1, &br_s),
        d_ccsdpt_au: rpa0.reduced_matrix_element(df, br_p1, &br_s),
    };
    let d2 = CcsdptDipoleBreakdown {
        z_df: df.reduced_e1_df(vp3_df, vs_df),
        z_rpa_df: rpa0.reduced_matrix_element(df, vp3_df, vs_df),
        z_bo_bare: df.reduced_e1_df(br_p3, &br_s),
        d_ccsdpt_au: rpa0.reduced_matrix_element(df, br_p3, &br_s),
    };

    let pref = 1.0 / 3.0;
    let alpha_main = pref * d1.d_ccsdpt_au * d1.d_ccsdpt_au
        / (p1_state.e_final_au - s_state.e_final_au)
        + pref * d2.d_ccsdpt_au * d2.d_ccsdpt_au / (p3_state.e_final_au - s_state.e_final_au);

    let main_p_n = [(1, vp1_df.n), (-2, vp3_df.n)];
    let mut alpha_tail_au = 0.0;
    for &(kap, jp) in &[(1i32, 0.5f64), (-2i32, 1.5f64)] {
        let (eff_p, eff_q) = rpa0.apply_to_spinor(df, 1, jp, vs_df);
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
                let mut d_rpa = 0.0;
                for iq in 0..df.grid.n_quad() {
                    d_rpa += df.grid.w[iq] * (m.p[iq] * eff_p[iq] + m.q[iq] * eff_q[iq]);
                }
                alpha_tail_au += pref * df.reduced_e1_df(m, vs_df) * d_rpa / de;
            }
        }
    }
    let delta_alpha_vc_au = rpa0.delta_alpha_vc_au(df, vs_df);
    let alpha0_ccsdpt_au = alpha_main + alpha_tail_au + rpa0.alpha_core_au + delta_alpha_vc_au;

    let summary = Tier1CcsdptSummary {
        z: df.cfg.z,
        z_net: df.cfg.z_net,
        s_state,
        p1_state,
        p3_state,
        lambda_bo_s: lam_s,
        lambda_bo_p1: lam_p1,
        lambda_bo_p3: lam_p3,
        d1,
        d2,
        alpha_core_au: rpa0.alpha_core_au,
        delta_alpha_vc_au,
        alpha_tail_au,
        alpha0_ccsdpt_au,
        core_cc_iterations,
        core_cc_residual,
        scf_converged: df.scf_converged,
        rpa_converged: rpa0.converged,
        ccsd_converged,
    };
    if strict_convergence
        && !(summary.alpha0_ccsdpt_au.is_finite()
            && summary.d1.d_ccsdpt_au.is_finite()
            && summary.d2.d_ccsdpt_au.is_finite())
    {
        bail!("non-finite observable produced by 4c CBS-EA-CCSD(T) solver (Z={})", df.cfg.z);
    }
    Ok(CcsdptBruecknerBundle { summary, br_s, br_p1_spec, br_p3_spec })
}

/// Run pure ab initio 4c `DCB + QED + CBS-EA-CCSD(T)` + warm-started 4c imaginary-frequency
/// TDHF-RPA to compute both [`Tier1CcsdptSummary`] and the full dynamic polarizability curve
/// `alpha(i * xi)` plus homonuclear ground-state dispersion coefficient `C6(A, A)` (`E_h a0^6`).
///
/// Uses `n_quad` Gauss-Legendre nodes (`48` recommended; clamped to `>= 16`) on the standard
/// rational mapping `xi(t) = xi0 * (1 + t) / (1 - t)` with `xi0 = 0.25 Ha`.
/// Both principal transitions and excited/continuum `p` tail transitions are evaluated in the
/// correlated orthonormal Brueckner basis (`br_s`, `{br_p[0..n_b]} U {df_virt[n_b..]}`) using
/// Dalgarno-interchange double-dressed dynamic 4c RPA matrix elements `|<n || d_RPA(i*xi) || br_s>|^2`,
/// paired with the matching double-dressed valence-core Pauli-blocking counterterm.
pub fn compute_dcb_ccsdpt_imag_pol_and_c6(
    df: &DiracFockAtom,
    cfg: &Tier1CcsdptConfig,
    n_quad: usize,
) -> (Tier1CcsdptSummary, DcbImagPolCurve) {
    let n_quad = n_quad.max(16);
    let xi0_au = 0.25_f64;
    let ws = Rpa4cWorkspace::new(df, 1);
    let rpa0 = ws.solve_imag(0.0, None);
    let CcsdptBruecknerBundle { summary, br_s, br_p1_spec, br_p3_spec } =
        run_tier1_monovalent_ccsdpt_internal(df, &rpa0, cfg, false)
            .expect("compute_dcb_ccsdpt_imag_pol_and_c6 failed on missing valence orbitals");

    let nq = df.grid.n_quad();
    let pref = 1.0 / 3.0;
    let e_s = summary.s_state.e_final_au;

    // Complete orthonormal p1/2 and p3/2 spectra:
    //   br_p_spec[0]        = principal CBS-EA-CCSD(T) Brueckner state (p1/2 or p3/2)
    //   br_p_spec[1..n_b]   = excited/continuum Brueckner p states
    //   df.spectrum[n_occ+n_b..] = orthogonal high-energy DF continuum states
    // Core p orbitals are strictly orthogonal to br_s (which lives in the virtual span).
    let channel_specs: [(i32, f64, &[DiracSpinor]); 2] =
        [(1, 0.5, &br_p1_spec), (-2, 1.5, &br_p3_spec)];
    let mut val_p_states: [Vec<(&DiracSpinor, f64)>; 2] = [Vec::new(), Vec::new()];
    let mut core_p_states: [Vec<(&DiracSpinor, f64)>; 2] = [Vec::new(), Vec::new()];

    for (slot, &(kap, _jp, br_spec)) in channel_specs.iter().enumerate() {
        for m in br_spec {
            let de = m.energy_au - e_s;
            if de > 1.0e-8 {
                val_p_states[slot].push((m, de));
            }
        }
        let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
        let n_b = br_spec.len();
        if let Some(spec) = df.spectrum.get(&kap) {
            for m in spec.iter().skip(n_occ + n_b) {
                let de = m.energy_au - e_s;
                if de > 1.0e-8 {
                    val_p_states[slot].push((m, de));
                }
            }
        }
        for oc in df.core_orbitals.iter().filter(|c| c.kappa == kap) {
            let de = e_s - oc.energy_au;
            if de.abs() > 1.0e-8 {
                core_p_states[slot].push((oc, de));
            }
        }
    }

    let (nodes, weights) = gauss_legendre_nodes_weights(n_quad);
    let mut xi_nodes = Vec::with_capacity(n_quad);
    let mut weights_jac = Vec::with_capacity(n_quad);
    let mut alpha_imag_au = Vec::with_capacity(n_quad);
    let mut alpha_core_imag_au = Vec::with_capacity(n_quad);
    let mut all_rpa_converged = rpa0.converged;

    let dot_spinor = |v: &DiracSpinor, eff_p: &[f64], eff_q: &[f64]| -> f64 {
        let mut s = 0.0;
        for iq in 0..nq {
            s += df.grid.w[iq] * (v.p[iq] * eff_p[iq] + v.q[iq] * eff_q[iq]);
        }
        s
    };

    // Evaluate static and imaginary-frequency polarizability on the exact same double-dressed
    // orthonormal Brueckner basis with full-exchange 4c TDHF-RPA (`d_eff(+i*xi) = d_+ + i*d_-`),
    // so `alpha0_au == lim_{xi->0} alpha(i*xi)` continuously:
    //   Re[ (d_+ + i d_-)^2 / (de - i*xi) ] = [ de (d_+^2 - d_-^2) - 2 xi d_+ d_- ] / (de^2 + xi^2)
    // For Pauli-blocked core states (`e_c < e_s`, `de = e_s - e_c > 0`), `Delta_{cs} = -de`, so:
    //   Re[ (d_+ + i d_-)^2 / (-de - i*xi) ] = -[ de (d_+^2 - d_-^2) + 2 xi d_+ d_- ] / (de^2 + xi^2)
    let eval_alpha_at_rpa = |rpa: &Rpa4cSolution, xi: f64| -> f64 {
        let xi2 = xi * xi;
        let mut alpha_val = 0.0;
        let mut delta_vc = 0.0;
        for (slot, &(_kap, jp, _)) in channel_specs.iter().enumerate() {
            let ((ep, eq), (op, oq)) = rpa.apply_to_spinor_even_odd(df, 1, jp, &br_s);
            for &(m, de) in &val_p_states[slot] {
                let d_plus = dot_spinor(m, &ep, &eq);
                let d_odd = dot_spinor(m, &op, &oq);
                alpha_val += pref
                    * (de * (d_plus * d_plus - d_odd * d_odd) - 2.0 * xi * d_plus * d_odd)
                    / (de * de + xi2);
            }
            for &(oc, de) in &core_p_states[slot] {
                let d_plus = dot_spinor(oc, &ep, &eq);
                let d_odd = dot_spinor(oc, &op, &oq);
                delta_vc -= pref
                    * (de * (d_plus * d_plus - d_odd * d_odd) + 2.0 * xi * d_plus * d_odd)
                    / (de * de + xi2);
            }
        }
        alpha_val + rpa.alpha_core_au + delta_vc
    };
    let alpha0_curve = eval_alpha_at_rpa(&rpa0, 0.0);
    let mut warm: Option<Rpa4cSolution> = Some(rpa0);

    for (&t, &wt) in nodes.iter().zip(weights.iter()) {
        let one_m_t = 1.0 - t;
        let xi = xi0_au * (1.0 + t) / one_m_t;
        let jac = 2.0 * xi0_au / (one_m_t * one_m_t);

        let rpa_xi = ws.solve_imag(xi, warm.as_ref());
        all_rpa_converged &= rpa_xi.converged;
        let alpha_tot = eval_alpha_at_rpa(&rpa_xi, xi);

        xi_nodes.push(xi);
        weights_jac.push(wt * jac);
        alpha_imag_au.push(alpha_tot);
        alpha_core_imag_au.push(rpa_xi.alpha_core_au);
        warm = Some(rpa_xi);
    }

    let integral: f64 =
        weights_jac.iter().zip(alpha_imag_au.iter()).map(|(&wj, &a)| wj * a * a).sum();
    let c6_homo_au = (3.0 / PI) * integral;

    let curve = DcbImagPolCurve {
        z: df.cfg.z,
        z_net: df.cfg.z_net,
        n_quad,
        xi0_au,
        xi_nodes,
        weights_jac,
        alpha_imag_au,
        alpha_core_imag_au,
        alpha0_au: alpha0_curve,
        c6_homo_au,
        all_rpa_converged,
    };
    (summary, curve)
}

/// Assemble the SPD polarization matrix `M_k(i*Omega) = (1/(2k+1)) sum_{a, m} [2*Delta / (Delta^2 + Omega^2)] b_{am} b_{am}^T`.
fn build_polarization_matrix_imag(
    rk: usize,
    inv_2kp1: f64,
    k: usize,
    omega: f64,
    hole_channels: &[HoleDressedChannel],
    cs: &CoulombSpace,
) -> Mat<f64> {
    let mut m_mat = Mat::<f64>::zeros(rk, rk);
    if rk == 0 {
        return m_mat;
    }
    let om2 = omega * omega;
    for hc in hole_channels {
        let ea = cs.orbs[hc.core_idx].energy_au;
        let b_list = &hc.b_dressed[k];
        for (im, b_opt) in b_list.iter().enumerate() {
            let Some(b) = b_opt else { continue };
            let delta = hc.energies[im] - ea;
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
    for i in 0..rk {
        for j in 0..i {
            m_mat[(i, j)] = m_mat[(j, i)];
        }
    }
    m_mat
}

/// Assemble real-frequency polarization matrix `M_k(omega_real) = (1/(2k+1)) sum_{a, m} [2*Delta / (Delta^2 - omega^2)] b_{am} b_{am}^T`
/// for Cauchy Q-III pole crossing (`|omega_real| < min core gap`).
fn build_polarization_matrix_real(
    rk: usize,
    inv_2kp1: f64,
    k: usize,
    omega_real: f64,
    hole_channels: &[HoleDressedChannel],
    cs: &CoulombSpace,
) -> Mat<f64> {
    let mut m_mat = Mat::<f64>::zeros(rk, rk);
    if rk == 0 {
        return m_mat;
    }
    let om2 = omega_real * omega_real;
    for hc in hole_channels {
        let ea = cs.orbs[hc.core_idx].energy_au;
        let b_list = &hc.b_dressed[k];
        for (im, b_opt) in b_list.iter().enumerate() {
            let Some(b) = b_opt else { continue };
            let delta = hc.energies[im] - ea;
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
    for i in 0..rk {
        for j in 0..i {
            m_mat[(i, j)] = m_mat[(j, i)];
        }
    }
    m_mat
}

/// Compute `W = M (I + M)^{-1} = I - (I + M)^{-1}` stably via Cholesky (with symmetric-eigen fallback).
fn screen_response_matrix(m_mat: &Mat<f64>) -> Mat<f64> {
    let n = m_mat.nrows();
    let mut ipm = m_mat.clone();
    for i in 0..n {
        ipm[(i, i)] += 1.0;
    }
    if let Some(l_mat) = crate::linalg::cholesky_lower(&ipm) {
        let eye = Mat::<f64>::identity(n, n);
        if let Some(l_inv) = crate::linalg::solve_lower_triangular_mat(&l_mat, &eye) {
            let inv = crate::linalg::matmul_tr_a(&l_inv, &l_inv);
            let mut w = -inv;
            for i in 0..n {
                w[(i, i)] += 1.0;
            }
            return crate::linalg::symmetrize(&w);
        }
    }
    // Symmetric eigen fallback for rare near-indefinite real-frequency poles
    let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(m_mat);
    let mut w = Mat::<f64>::zeros(n, n);
    for col in 0..n {
        let lam = eig_vals[col];
        let denom = 1.0 + lam;
        let f = if denom.abs() > 1.0e-12 { lam / denom } else { 0.0 };
        for i in 0..n {
            let fi = f * eig_vecs[(i, col)];
            for j in 0..n {
                w[(i, j)] += fi * eig_vecs[(j, col)];
            }
        }
    }
    crate::linalg::symmetrize(&w)
}

/// Measured low-`n` binding-energy inputs (negative Hartree) for the energy-matched 4c
/// Brueckner + dynamic 4c TDHF-RPA monovalent route (Phase 5.1).
#[derive(Debug, Clone, Serialize)]
pub struct EnergyMatched4cInput {
    pub e_s_au: f64,
    pub e_p1_au: f64,
    pub e_p3_au: f64,
    pub source_label: String,
}

/// Real-frequency 4c dynamic polarizability evaluation from [`EnergyMatched4cMonovalent`].
#[derive(Debug, Clone, Serialize)]
pub struct EnergyMatched4cPol {
    pub wavelength_nm: f64,
    pub omega_au: f64,
    pub alpha_scalar_au: f64,
    pub alpha_vector_au: f64,
    pub alpha_core_au: f64,
    pub delta_alpha_vc_au: f64,
    pub rpa_converged: bool,
    pub provenance: crate::provenance::CalculationProvenance,
}

/// Energy-matched four-component DCB+QED + scaled Brueckner `Sigma^(inf)` + dynamic 4c TDHF-RPA
/// monovalent atom representation (Phase 5.1).
///
/// Explicitly carries [`crate::provenance::CalculationProvenance`] tagging `MeasuredAssisted`
/// whenever measured low-`n` binding energies are supplied.
#[derive(Debug, Clone)]
pub struct EnergyMatched4cMonovalent {
    pub z: u32,
    pub z_net: u32,
    pub e_s_au: f64,
    pub e_p1_au: f64,
    pub e_p3_au: f64,
    pub lambda_s: f64,
    pub lambda_p1: f64,
    pub lambda_p3: f64,
    pub d1_rpa_au: f64,
    pub d2_rpa_au: f64,
    pub alpha_core_0_au: f64,
    pub alpha_core_w2_au: f64,
    pub delta_alpha_vc_0_au: f64,
    pub alpha0_au: f64,
    pub br_s: DiracSpinor,
    pub br_p1_spec: Vec<DiracSpinor>,
    pub br_p3_spec: Vec<DiracSpinor>,
    pub provenance: crate::provenance::CalculationProvenance,
}

impl EnergyMatched4cMonovalent {
    /// Build an energy-matched 4c Brueckner + 4c TDHF-RPA monovalent model from a converged
    /// [`DiracFockAtom`] and explicit measured `(E_s, E_p1, E_p3)` energies (negative Hartree).
    pub fn build(
        df: &DiracFockAtom,
        sigma_cfg: &SigmaInfConfig,
        input: EnergyMatched4cInput,
    ) -> Result<Self> {
        anyhow::ensure!(df.scf_converged, "4c Dirac-Fock SCF did not converge for Z={}", df.cfg.z);
        anyhow::ensure!(
            input.e_s_au < 0.0 && input.e_p1_au > input.e_s_au && input.e_p3_au > input.e_s_au,
            "invalid measured energies (E_s={}, E_p1={}, E_p3={})",
            input.e_s_au,
            input.e_p1_au,
            input.e_p3_au
        );
        let eng = SigmaInfEngine::build(df, sigma_cfg.clone());
        Self::build_from_engine(df, &eng, input)
    }

    pub(super) fn build_from_engine(
        df: &DiracFockAtom,
        eng: &SigmaInfEngine,
        input: EnergyMatched4cInput,
    ) -> Result<Self> {
        let (mut br_s_spec, lambda_s) = eng.checked_principal_spectrum(df, -1, input.e_s_au)?;
        let br_s = br_s_spec.swap_remove(0);
        let (br_p1_spec, lambda_p1) = eng.checked_principal_spectrum(df, 1, input.e_p1_au)?;
        let (br_p3_spec, lambda_p3) = eng.checked_principal_spectrum(df, -2, input.e_p3_au)?;

        let ws = Rpa4cWorkspace::new(df, 1);
        let rpa0 = ws.solve_real(0.0, None);
        anyhow::ensure!(rpa0.converged, "static 4c RPA failed to converge for Z={}", df.cfg.z);
        let w_d1 = input.e_p1_au - input.e_s_au;
        let w_d2 = input.e_p3_au - input.e_s_au;
        let rpa_d1 = ws.solve_real(w_d1, Some(&rpa0));
        anyhow::ensure!(rpa_d1.converged, "4c RPA at D1 frequency failed to converge");
        let rpa_d2 = ws.solve_real(w_d2, Some(&rpa_d1));
        anyhow::ensure!(rpa_d2.converged, "4c RPA at D2 frequency failed to converge");

        let d1_rpa_au = rpa_d1.reduced_matrix_element(df, &br_p1_spec[0], &br_s);
        let d2_rpa_au = rpa_d2.reduced_matrix_element(df, &br_p3_spec[0], &br_s);

        let w_ref = 0.05_f64.min(0.8 * w_d1).max(0.01);
        let rpa_ref = ws.solve_real(w_ref, Some(&rpa0));
        let alpha_core_w2_au = if rpa_ref.converged {
            (rpa_ref.alpha_core_au - rpa0.alpha_core_au) / (w_ref * w_ref)
        } else {
            0.0
        };

        let provenance = crate::provenance::CalculationProvenance::measured_assisted(
            crate::provenance::ElectronicDataSource::SuppliedExternal,
            format!("Z={}, z_net={}", df.cfg.z, df.cfg.z_net),
            Some(format!(
                "energy-matched 4c DCB+QED+scaled Sigma^(inf) (lam_s={lambda_s:.4}, lam_p1={lambda_p1:.4}, lam_p3={lambda_p3:.4}; {})",
                input.source_label
            )),
        );

        let mut model = Self {
            z: df.cfg.z,
            z_net: df.cfg.z_net,
            e_s_au: input.e_s_au,
            e_p1_au: input.e_p1_au,
            e_p3_au: input.e_p3_au,
            lambda_s,
            lambda_p1,
            lambda_p3,
            d1_rpa_au,
            d2_rpa_au,
            alpha_core_0_au: rpa0.alpha_core_au,
            alpha_core_w2_au,
            delta_alpha_vc_0_au: 0.0,
            alpha0_au: 0.0,
            br_s,
            br_p1_spec,
            br_p3_spec,
            provenance,
        };
        let (pol0, _) = model.eval_real_frequency(df, &ws, 0.0, 0.0, Some(&rpa0))?;
        model.alpha0_au = pol0.alpha_scalar_au;
        model.delta_alpha_vc_0_au = pol0.delta_alpha_vc_au;
        Ok(model)
    }

    /// Evaluate exact full-exchange real-frequency dynamic scalar and vector polarizability
    /// `(alpha_0(omega), alpha_v(omega))` using coupled 4c TDHF-RPA (`solve_real`) on the
    /// complete orthonormal Brueckner + DF continuum spectrum + Pauli-blocking counterterm.
    pub fn eval_real_frequency(
        &self,
        df: &DiracFockAtom,
        ws: &Rpa4cWorkspace,
        omega_au: f64,
        de_hfs_au: f64,
        warm: Option<&Rpa4cSolution>,
    ) -> Result<(EnergyMatched4cPol, Rpa4cSolution)> {
        let (pol, rpa, _) = self.resolved_real_frequency(df, ws, omega_au, de_hfs_au, warm)?;
        Ok((pol, rpa))
    }

    pub(super) fn resolved_real_frequency(
        &self,
        df: &DiracFockAtom,
        ws: &Rpa4cWorkspace,
        omega_au: f64,
        de_hfs_au: f64,
        warm: Option<&Rpa4cSolution>,
    ) -> Result<(EnergyMatched4cPol, Rpa4cSolution, super::tuneout_budget::PoleTerms)> {
        use super::tuneout_budget::{DipolePole, PoleTerms};
        let mut terms = PoleTerms::default();
        anyhow::ensure!(
            omega_au.is_finite() && omega_au >= 0.0,
            "omega_au must be finite and >= 0, got {omega_au}"
        );
        let rpa = ws.solve_real(omega_au, warm);
        anyhow::ensure!(
            rpa.converged,
            "real-frequency 4c RPA failed to converge at omega={omega_au:.6} Ha (res={:.3e})",
            rpa.final_residual
        );

        let nq = df.grid.n_quad();
        let dot_spinor = |v: &DiracSpinor, eff_p: &[f64], eff_q: &[f64]| -> f64 {
            let mut s = 0.0;
            for iq in 0..nq {
                s += df.grid.w[iq] * (v.p[iq] * eff_p[iq] + v.q[iq] * eff_q[iq]);
            }
            s
        };

        let e_s = self.e_s_au + de_hfs_au;
        let w2 = omega_au * omega_au;
        let pref = 1.0 / 3.0;
        let mut alpha_val = 0.0_f64;
        let mut alpha_vec = 0.0_f64;
        let mut delta_vc = 0.0_f64;

        let channel_specs: [(i32, f64, &[DiracSpinor]); 2] =
            [(1, 0.5, &self.br_p1_spec), (-2, 1.5, &self.br_p3_spec)];

        for (line, &(kap, jp, br_spec)) in channel_specs.iter().enumerate() {
            let ((ep, eq), (op, oq)) = rpa.apply_to_spinor_even_odd(df, 1, jp, &self.br_s);
            let c_vec = if (jp - 0.5).abs() < 0.1 { -1.0 / 3.0 } else { 1.0 / 6.0 };

            let mut accumulate_val = |m: &DiracSpinor, ordinal: usize| -> Result<()> {
                let de = m.energy_au - e_s;
                if de <= 1.0e-8 {
                    return Ok(());
                }
                if (de - omega_au).abs() < 1.0e-6 {
                    bail!(
                        "real-frequency 4c RPA pole proximity: omega={omega_au:.8} Ha near transition de={de:.8} Ha"
                    );
                }
                let dp = dot_spinor(m, &ep, &eq);
                let dm = dot_spinor(m, &op, &oq);
                let denom = de * de - w2;
                let pole = DipolePole { gap_au: de, even_au: dp, odd_au: dm };
                let scalar = pref * (de * (dp * dp + dm * dm) + 2.0 * omega_au * dp * dm) / denom;
                alpha_val += scalar;
                match ordinal {
                    0 => terms.principal[line] = pole,
                    1 => terms.next[line] = Some(pole),
                    _ => terms.higher_alpha_au += scalar,
                }
                if omega_au > 0.0 {
                    let v_num = omega_au * (dp * dp + dm * dm) + 2.0 * de * dp * dm;
                    alpha_vec += c_vec * v_num / denom;
                }
                Ok(())
            };

            for (ord, m) in br_spec.iter().enumerate() {
                accumulate_val(m, ord)?;
            }
            let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
            let n_b = br_spec.len();
            if let Some(spec) = df.spectrum.get(&kap) {
                for (ord, m) in spec.iter().skip(n_occ).enumerate().skip(n_b) {
                    accumulate_val(m, ord)?;
                }
            }
            for oc in df.core_orbitals.iter().filter(|c| c.kappa == kap) {
                let de = e_s - oc.energy_au;
                if de <= 1.0e-8 {
                    continue;
                }
                let dp = dot_spinor(oc, &ep, &eq);
                let dm = dot_spinor(oc, &op, &oq);
                let denom = de * de - w2;
                let s_num = de * (dp * dp + dm * dm) - 2.0 * omega_au * dp * dm;
                delta_vc -= pref * s_num / denom;
                if omega_au > 0.0 {
                    let v_num = omega_au * (dp * dp + dm * dm) - 2.0 * de * dp * dm;
                    alpha_vec -= c_vec * v_num / denom;
                }
            }
        }

        let pol = EnergyMatched4cPol {
            wavelength_nm: if omega_au > 0.0 {
                crate::constants::omega_au_to_wavelength_nm(omega_au)
            } else {
                0.0
            },
            omega_au,
            alpha_scalar_au: alpha_val + rpa.alpha_core_au + delta_vc,
            alpha_vector_au: alpha_vec,
            alpha_core_au: rpa.alpha_core_au,
            delta_alpha_vc_au: delta_vc,
            rpa_converged: rpa.converged,
            provenance: self.provenance.clone(),
        };
        Ok((pol, rpa, terms))
    }

    /// Pole-safe tune-out wavelength finder between D1 and D2 using warm-started exact real-frequency 4c RPA.
    pub fn find_tune_out_nm(
        &self,
        df: &DiracFockAtom,
        ws: &Rpa4cWorkspace,
        de_hfs_au: f64,
    ) -> Result<f64> {
        let w1 = (self.e_p1_au - (self.e_s_au + de_hfs_au))
            .min(self.e_p3_au - (self.e_s_au + de_hfs_au));
        let w2 = (self.e_p1_au - (self.e_s_au + de_hfs_au))
            .max(self.e_p3_au - (self.e_s_au + de_hfs_au));
        let span = w2 - w1;
        anyhow::ensure!(span > 1.0e-7, "D1-D2 splitting too small ({span:.3e} Ha)");
        let mut lo = w1 + 0.02 * span;
        let mut hi = w2 - 0.02 * span;
        let (p_lo, mut warm) = self.eval_real_frequency(df, ws, lo, de_hfs_au, None)?;
        let (p_hi, warm_hi) = self.eval_real_frequency(df, ws, hi, de_hfs_au, Some(&warm))?;
        warm = warm_hi;
        let mut f_lo = p_lo.alpha_scalar_au;
        let mut f_hi = p_hi.alpha_scalar_au;
        anyhow::ensure!(
            f_lo * f_hi <= 0.0,
            "4c tune-out bracket failed: alpha({lo:.6})={f_lo:.3}, alpha({hi:.6})={f_hi:.3}"
        );
        for _ in 0..48 {
            let mid = 0.5 * (lo + hi);
            let (p_mid, warm_next) =
                self.eval_real_frequency(df, ws, mid, de_hfs_au, Some(&warm))?;
            warm = warm_next;
            let f_mid = p_mid.alpha_scalar_au;
            if f_mid.abs() < 1.0e-6 || (hi - lo).abs() < 1.0e-11 {
                return Ok(crate::constants::omega_au_to_wavelength_nm(mid));
            }
            if f_lo * f_mid <= 0.0 {
                hi = mid;
                f_hi = f_mid;
            } else {
                lo = mid;
                f_lo = f_mid;
            }
        }
        let _ = f_hi;
        Ok(crate::constants::omega_au_to_wavelength_nm(0.5 * (lo + hi)))
    }

    /// Export a compact, versioned [`crate::dcb::cache::DcbCacheRecord`] for fast cached
    /// wavelength/tune-out sweeps (Phase 5.3).
    pub fn to_cache_record(
        &self,
        df: &DiracFockAtom,
        key: &crate::dcb::cache::DcbCacheKey,
    ) -> Result<crate::dcb::cache::DcbCacheRecord> {
        let ws = Rpa4cWorkspace::new(df, 1);
        let rpa0 = ws.solve_real(0.0, None);
        anyhow::ensure!(rpa0.converged, "static 4c RPA failed when building cache record");
        let nq = df.grid.n_quad();
        let dot_spinor = |v: &DiracSpinor, eff_p: &[f64], eff_q: &[f64]| -> f64 {
            let mut s = 0.0;
            for iq in 0..nq {
                s += df.grid.w[iq] * (v.p[iq] * eff_p[iq] + v.q[iq] * eff_q[iq]);
            }
            s
        };

        let mut poles = Vec::new();
        let channel_specs: [(i32, f64, &[DiracSpinor], f64); 2] = [
            (1, 0.5, &self.br_p1_spec, self.d1_rpa_au),
            (-2, 1.5, &self.br_p3_spec, self.d2_rpa_au),
        ];
        for &(kap, jp, br_spec, d_main) in &channel_specs {
            let (ep, eq) = rpa0.apply_to_spinor(df, 1, jp, &self.br_s);
            for (idx, m) in br_spec.iter().enumerate() {
                let de = m.energy_au - self.e_s_au;
                if de <= 1.0e-8 {
                    continue;
                }
                let d_rpa = if idx == 0 { d_main } else { dot_spinor(m, &ep, &eq) };
                if d_rpa.abs() > 1.0e-12 {
                    poles.push(crate::dcb::cache::PoleEntry {
                        jp,
                        de_au: de,
                        d_rpa_au: d_rpa,
                        is_core: false,
                    });
                }
            }
            let n_occ = *df.n_core_by_kappa.get(&kap).unwrap_or(&0);
            let n_b = br_spec.len();
            if let Some(spec) = df.spectrum.get(&kap) {
                for m in spec.iter().skip(n_occ + n_b) {
                    let de = m.energy_au - self.e_s_au;
                    if de <= 1.0e-8 {
                        continue;
                    }
                    let d_rpa = dot_spinor(m, &ep, &eq);
                    if d_rpa.abs() > 1.0e-9 {
                        poles.push(crate::dcb::cache::PoleEntry {
                            jp,
                            de_au: de,
                            d_rpa_au: d_rpa,
                            is_core: false,
                        });
                    }
                }
            }
            for oc in df.core_orbitals.iter().filter(|c| c.kappa == kap) {
                let de = self.e_s_au - oc.energy_au;
                if de <= 1.0e-8 {
                    continue;
                }
                let d_rpa = dot_spinor(oc, &ep, &eq);
                if d_rpa.abs() > 1.0e-12 {
                    poles.push(crate::dcb::cache::PoleEntry {
                        jp,
                        de_au: de,
                        d_rpa_au: d_rpa,
                        is_core: true,
                    });
                }
            }
        }
        let d1_omega_au = self.e_p1_au - self.e_s_au;
        let d2_omega_au = self.e_p3_au - self.e_s_au;
        let valid_omega_max_au = (0.5 * (d1_omega_au + d2_omega_au)).max(0.05) * 3.0;
        let pole_spectrum = crate::dcb::cache::PoleSpectrumCache {
            e_s_au: self.e_s_au,
            d1_omega_au,
            d2_omega_au,
            alpha_core_0_au: self.alpha_core_0_au,
            alpha_core_w2_au: self.alpha_core_w2_au,
            valid_omega_max_au,
            poles,
        };
        Ok(crate::dcb::cache::DcbCacheRecord {
            schema_version: crate::dcb::cache::DCB_CACHE_SCHEMA_VERSION,
            solver_version: key.solver_version.clone(),
            input_hash: key.hash_hex(),
            z: self.z,
            z_net: self.z_net,
            basis_summary: format!(
                "DKB n_spans={}, r_max={:.1} a0, l_max={}, {:?}, {:?}",
                df.cfg.n_spans, df.cfg.r_max, df.cfg.l_max, df.cfg.breit_mode, df.cfg.qed.model
            ),
            valid_domain: format!("real optical omega in [0, {valid_omega_max_au:.4}] Ha"),
            provenance: self.provenance.clone(),
            lambda_s: self.lambda_s,
            lambda_p1: self.lambda_p1,
            lambda_p3: self.lambda_p3,
            d1_rpa_au: self.d1_rpa_au,
            d2_rpa_au: self.d2_rpa_au,
            alpha0_au: self.alpha0_au,
            pole_spectrum,
        })
    }
}

/// One step `(l_cc, n_virt_cc, r_max_bohr)` on a 4c DCB numerical convergence ladder (Phase 6.1).
#[derive(Debug, Clone, Serialize)]
pub struct ConvergenceLadderStep {
    pub l_cc: usize,
    pub n_virt_cc: usize,
    pub r_max_bohr: f64,
    pub i_s_cm: f64,
    pub d1_au: f64,
    pub d2_au: f64,
    pub alpha0_au: f64,
    pub converged: bool,
}

/// Multi-step numerical convergence ladder for a four-component DCB+QED+CBS-EA-CCSD(T) solve.
///
/// Spreads report basis/truncation sensitivity ONLY (`uncertainty_kind =
/// "numerical_truncation_sensitivity"`) and carry `ModelDiscrepancyUnquantified` so missing
/// physics (such as omitted full iterative triples or QED self-energy higher orders) is never
/// conflated with numerical discretization spread.
#[derive(Debug, Clone, Serialize)]
pub struct DcbConvergenceLadder {
    pub z: u32,
    pub z_net: u32,
    pub uncertainty_kind: String,
    pub model_discrepancy_status: crate::uncertainty::ModelDiscrepancyStatus,
    pub steps: Vec<ConvergenceLadderStep>,
    pub i_s_spread_cm: f64,
    pub i_s_last_step_cm: f64,
    pub d1_spread_au: f64,
    pub d2_spread_au: f64,
    pub alpha0_spread_au: f64,
    pub nuclear_radius_sensitivity: Option<NuclearRadiusSensitivity>,
}

/// Default three-step `(l_cc, n_virt_cc, r_max_bohr)` ladder for fast numerical sensitivity checks.
pub fn default_dcb_ladder_steps() -> Vec<(usize, usize, f64)> {
    vec![(3, 14, 40.0), (4, 18, 45.0), (5, 22, 50.0)]
}

/// Evaluate a 4c DCB numerical convergence ladder over successive `(l_cc, n_virt_cc, r_max_bohr)`
/// configurations in one call, explicitly labeling the spread as numerical/truncation sensitivity.
pub fn compute_dcb_convergence_ladder(
    z: u32,
    mass_number_a: Option<u32>,
    z_net: u32,
    ladder_steps: &[(usize, usize, f64)],
) -> Result<DcbConvergenceLadder> {
    anyhow::ensure!(
        ladder_steps.len() >= 2,
        "convergence ladder requires at least 2 (l_cc, n_virt_cc, r_max) steps"
    );
    let mut steps = Vec::with_capacity(ladder_steps.len());
    let mut last_df: Option<DiracFockAtom> = None;

    for &(l_cc, n_virt_cc, r_max) in ladder_steps {
        let mut dcb_cfg = crate::dcb::dirac_fock::DcbConfig::standard(z, mass_number_a, z_net);
        dcb_cfg.r_max = r_max;
        dcb_cfg.n_spans = if r_max <= 42.0 {
            30
        } else if r_max <= 47.0 {
            34
        } else {
            38
        };
        dcb_cfg.order_k = 8;
        dcb_cfg.n_gauss = 9;
        dcb_cfg.l_max = l_cc + 1;
        let df = DiracFockAtom::solve(dcb_cfg);
        let ccsd_cfg = Tier1CcsdptConfig { l_cc, n_virt_cc, ..Tier1CcsdptConfig::default() };
        let sum = try_run_tier1_monovalent_ccsdpt(&df, &ccsd_cfg)?;
        steps.push(ConvergenceLadderStep {
            l_cc,
            n_virt_cc,
            r_max_bohr: r_max,
            i_s_cm: -sum.s_state.e_final_au * HA_TO_CM,
            d1_au: sum.d1.d_ccsdpt_au.abs(),
            d2_au: sum.d2.d_ccsdpt_au.abs(),
            alpha0_au: sum.alpha0_ccsdpt_au,
            converged: sum.scf_converged && sum.rpa_converged && sum.ccsd_converged,
        });
        last_df = Some(df);
    }

    let spread = |vals: &[f64]| -> f64 {
        let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (hi - lo).max(0.0)
    };
    let is_vals: Vec<f64> = steps.iter().map(|s| s.i_s_cm).collect();
    let d1_vals: Vec<f64> = steps.iter().map(|s| s.d1_au).collect();
    let d2_vals: Vec<f64> = steps.iter().map(|s| s.d2_au).collect();
    let a0_vals: Vec<f64> = steps.iter().map(|s| s.alpha0_au).collect();
    let n = steps.len();
    let i_s_last_step_cm = (steps[n - 1].i_s_cm - steps[n - 2].i_s_cm).abs();
    let nuc = last_df.as_ref().and_then(|df| compute_nuclear_radius_sensitivity(df, mass_number_a));

    Ok(DcbConvergenceLadder {
        z,
        z_net,
        uncertainty_kind: "numerical_truncation_sensitivity".to_string(),
        model_discrepancy_status:
            crate::uncertainty::ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
        steps,
        i_s_spread_cm: spread(&is_vals),
        i_s_last_step_cm,
        d1_spread_au: spread(&d1_vals),
        d2_spread_au: spread(&d2_vals),
        alpha0_spread_au: spread(&a0_vals),
        nuclear_radius_sensitivity: nuc,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::HA_TO_CM;
    use crate::dcb::dirac_fock::DcbConfig;

    /// Exact literal Goldstone MBPT(2) direct + exchange oracle using `CoulombSpace::x_k`/`x_tilde_k`.
    fn goldstone_mbpt2_oracle(cs: &CoulombSpace, v_idx: usize, energy_au: f64) -> (f64, f64) {
        let ov = &cs.orbs[v_idx];
        let inv_2jv1 = 1.0 / (2.0 * ov.j + 1.0);
        let k_max = (2 * cs.orbs.iter().map(|o| o.l).max().unwrap_or(0)).min(cs.k_max);

        let mut dir = 0.0;
        let mut tot = 0.0;

        // 2p1h
        for &a in &cs.core_indices {
            let ea = cs.orbs[a].energy_au;
            for &m in &cs.virt_indices {
                let em = cs.orbs[m].energy_au;
                for &n in &cs.virt_indices {
                    let en = cs.orbs[n].energy_au;
                    let denom = energy_au + ea - em - en;
                    for k in 0..=k_max {
                        let xk = cs.x_k(k, v_idx, a, n, m);
                        if xk == 0.0 {
                            continue;
                        }
                        let xt = cs.x_tilde_k(k, v_idx, a, n, m);
                        let fac = inv_2jv1 / (((2 * k + 1) as f64) * denom);
                        dir += fac * xk * xk;
                        tot += fac * xk * xt;
                    }
                }
            }
        }
        // 2h1p
        for &a in &cs.core_indices {
            let ea = cs.orbs[a].energy_au;
            for &b in &cs.core_indices {
                let eb = cs.orbs[b].energy_au;
                for &m in &cs.virt_indices {
                    let em = cs.orbs[m].energy_au;
                    let denom = energy_au + em - ea - eb;
                    for k in 0..=k_max {
                        let xk = cs.x_k(k, v_idx, m, b, a);
                        if xk == 0.0 {
                            continue;
                        }
                        let xt = cs.x_tilde_k(k, v_idx, m, b, a);
                        let fac = inv_2jv1 / (((2 * k + 1) as f64) * denom);
                        dir += fac * xk * xk;
                        tot += fac * xk * xt;
                    }
                }
            }
        }
        (dir, tot - dir)
    }

    #[test]
    fn feynman_bare_sigma2_matches_goldstone_oracle_below_and_at_threshold() {
        // Test on Li (Z=3, 1s^2 core) both at E = eps_2s AND at threshold E = 0.0 (crossing 2s, 3s, 2p poles!)
        let mut dcfg = DcbConfig::coulomb_only(3, Some(7), 1);
        dcfg.r_max = 35.0;
        dcfg.n_spans = 24;
        dcfg.order_k = 7;
        dcfg.n_gauss = 9;
        dcfg.l_max = 3;
        let df = DiracFockAtom::solve(dcfg);

        let scfg = SigmaInfConfig {
            l_max: 3,
            n_virt_per_kappa: 14,
            n_omega: 24,
            omega_scale: 1.2,
            include_screening: false,
            include_hole_particle: false,
            include_exchange_screening: false,
            extrapolate_l_max: false,
            ..SigmaInfConfig::default()
        };
        let eng = SigmaInfEngine::build(&df, scfg);
        let v2s = eng.cs.lowest_valence_idx(-1).unwrap();
        let e2s = eng.cs.orbs[v2s].energy_au;

        for &e_test in &[e2s, -0.05, 0.0] {
            let (g_dir, g_ex) = goldstone_mbpt2_oracle(&eng.cs, v2s, e_test);
            let f_dir = eng.sigma_direct_matrix(&[v2s], e_test, false, None)[(0, 0)];
            let f_ex = eng.sigma_exchange_matrix(&[v2s], e_test, false, false, None)[(0, 0)];
            assert!(
                (f_dir - g_dir).abs() < 1.0e-8,
                "E={e_test}: direct mismatch feynman={f_dir:.12} goldstone={g_dir:.12} diff={:.3e}",
                (f_dir - g_dir).abs()
            );
            assert!(
                (f_ex - g_ex).abs() < 1.0e-11,
                "E={e_test}: exchange mismatch feynman={f_ex:.12} goldstone={g_ex:.12} diff={:.3e}",
                (f_ex - g_ex).abs()
            );
        }
    }

    #[test]
    #[ignore = "heavy multi-atom benchmark; run with cargo test --release -- --ignored"]
    fn ab_initio_sigma_inf_rb_and_cs_benchmark() {
        // Pure ab initio Rb (Z=37) and Cs (Z=55) benchmark against NIST & ampsci Table II!
        for &(name, z, a, states) in &[
            (
                "Rb",
                37u32,
                85u32,
                &[
                    ("5s1/2", -1i32, 0usize, 33690.81_f64),
                    ("5p1/2", 1, 0, 21111.86),
                    ("5p3/2", -2, 0, 20874.26),
                    ("4d3/2", 2, 0, 14335.60),
                    ("4d5/2", -3, 0, 14336.05),
                    ("6s1/2", -1, 1, 13557.62),
                    ("6p1/2", 1, 1, 9976.19),
                    ("6p3/2", -2, 1, 9898.69),
                ][..],
            ),
            (
                "Cs",
                55u32,
                133u32,
                &[
                    ("6s1/2", -1i32, 0usize, 31406.47_f64),
                    ("6p1/2", 1, 0, 20228.20),
                    ("6p3/2", -2, 0, 19674.16),
                    ("5d3/2", 2, 0, 16907.21),
                    ("5d5/2", -3, 0, 16809.62),
                    ("7s1/2", -1, 1, 12870.94),
                    ("7p1/2", 1, 1, 9641.12),
                    ("7p3/2", -2, 1, 9460.06),
                ][..],
            ),
        ] {
            let mut dcfg = DcbConfig::standard(z, Some(a), 1);
            dcfg.r_max = 45.0;
            dcfg.n_spans = 42;
            dcfg.order_k = 9;
            dcfg.n_gauss = 11;
            dcfg.l_max = 6;
            let t0 = std::time::Instant::now();
            let df = DiracFockAtom::solve(dcfg);
            let scfg = SigmaInfConfig {
                l_max: 6,
                n_virt_per_kappa: 34,
                n_omega: 20,
                core_min_energy_au: Some(-60.0),
                ..SigmaInfConfig::default()
            };
            let eng = SigmaInfEngine::build(&df, scfg);
            let dt_build = t0.elapsed().as_secs_f64();
            eprintln!(
                "\n=== {name} (Z={z}) pure ab initio Sigma^(inf) (build {dt_build:.2}s, f_k={:.3?}) ===",
                &eng.screening_factors[..eng.screening_factors.len().min(6)]
            );
            for &(label, kap, order, exp_cm) in states {
                let st = eng.solve_brueckner_state(&df, kap, order).unwrap();
                let dhf_cm = -st.e_dhf_au * HA_TO_CM;
                let ds2_cm = -st.de_sigma2_au * HA_TO_CM;
                let br_cm = -st.e_brueckner_au * HA_TO_CM;
                let lex_cm = -st.de_l_extrap_au * HA_TO_CM;
                let fin_cm = -st.e_final_au * HA_TO_CM;
                let diff = fin_cm - exp_cm;
                let pct = 100.0 * diff / exp_cm;
                eprintln!(
                    "  {label:6}: DHF={dhf_cm:8.1} dS2={ds2_cm:+7.1} Br={br_cm:8.1} lEx={lex_cm:+6.1} Final={fin_cm:8.1} Expt={exp_cm:8.1} Diff={diff:+7.1} cm^-1 ({pct:+.3}%)"
                );
            }
        }
    }

    #[test]
    #[ignore = "heavy multi-atom benchmark; run with cargo test --release -- --ignored"]
    fn cbs_ccsdpt_four_atom_accuracy_rb_cs_ba_plus_fr() {
        type StateRef<'a> = (&'a str, i32, f64);
        type AtomRef<'a> = (&'a str, u32, u32, u32, &'a [StateRef<'a>]);
        let atoms: &[AtomRef<'_>] = &[
            (
                "Rb",
                37,
                85,
                1,
                &[
                    ("5s1/2", -1, 33690.81),
                    ("5p1/2", 1, 21111.86),
                    ("5p3/2", -2, 20874.26),
                    ("4d3/2", 2, 14335.60),
                    ("4d5/2", -3, 14336.05),
                ],
            ),
            (
                "Cs",
                55,
                133,
                1,
                &[
                    ("6s1/2", -1, 31406.47),
                    ("6p1/2", 1, 20228.20),
                    ("6p3/2", -2, 19674.16),
                    ("5d3/2", 2, 16907.21),
                    ("5d5/2", -3, 16809.62),
                ],
            ),
            (
                "Ba+",
                56,
                138,
                2,
                &[
                    ("6s1/2", -1, 80686.30),
                    ("6p1/2", 1, 60424.72),
                    ("6p3/2", -2, 58733.89),
                    ("5d3/2", 2, 75812.45),
                    ("5d5/2", -3, 75011.55),
                ],
            ),
            (
                "Fr",
                87,
                212,
                1,
                &[
                    ("7s1/2", -1, 32848.87),
                    ("7p1/2", 1, 20611.46),
                    ("7p3/2", -2, 18924.87),
                    ("6d3/2", 2, 16618.99),
                    ("6d5/2", -3, 16419.30),
                ],
            ),
        ];

        for &(name, z, a, z_net, states) in atoms {
            let mut dcfg = DcbConfig::standard(z, Some(a), z_net);
            dcfg.r_max = 42.0 / (z_net as f64);
            dcfg.n_spans = 40;
            dcfg.order_k = 9;
            dcfg.n_gauss = 11;
            dcfg.l_max = 6;
            let df = DiracFockAtom::solve(dcfg);
            let kappas: Vec<i32> = states.iter().map(|s| s.1).collect();

            for &(l_cc, nv_cc) in &[(3usize, 16usize), (4usize, 16usize)] {
                if l_cc == 4 && name != "Rb" && name != "Cs" {
                    continue;
                }
                let t0 = std::time::Instant::now();
                let res = solve_cbs_ccsdpt_channels(&df, &kappas, l_cc, nv_cc, 5);
                let dt = t0.elapsed().as_secs_f64();
                eprintln!(
                    "\n=== {name} (Z={z}, z_net={z_net}) pure ab initio CBS-CCSDvT (l_cc={l_cc}, nv={nv_cc}, {dt:.2}s) ==="
                );
                for &(label, kap, exp_cm) in states {
                    let st = &res[&kap];
                    let fin_cm = -st.e_final_au * HA_TO_CM;
                    let diff_cm = fin_cm - exp_cm;
                    let pct = 100.0 * diff_cm / exp_cm;
                    eprintln!(
                        "  {label:6}: CCSD={:+7.1} pT={:+6.1} B33={:+5.1} T4p={:+6.1} Tblk={:+6.1} Tail(Inf1)={:+6.1} | err={diff_cm:+6.1} cm^-1 ({pct:+.3}%)",
                        -st.de_sd_au * HA_TO_CM,
                        -st.de_pt_au * HA_TO_CM,
                        -st.de_b33_au * HA_TO_CM,
                        -st.de_t4_proj_au * HA_TO_CM,
                        -st.de_t_blk_au * HA_TO_CM,
                        -st.de_cbs_tail_au * HA_TO_CM,
                    );
                    let tol_pct = if l_cc == 4 || name == "Ba+" {
                        0.25
                    } else if name == "Fr" && label.ends_with("s1/2") {
                        0.60
                    } else {
                        0.85
                    };
                    assert!(
                        pct.abs() < tol_pct,
                        "{name} {label} (l_cc={l_cc}) CBS-EA-CCSD(T) error too large: {diff_cm:+.1} cm^-1 ({pct:+.3}%)"
                    );
                }
            }
        }
    }
}
