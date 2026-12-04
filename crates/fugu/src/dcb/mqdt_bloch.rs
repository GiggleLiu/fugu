//! Pure ab initio multi-channel Relativistic Dirac-Bloch $R$-Matrix -> MQDT reaction-matrix
//! solver (`K_{alpha, beta}(E)` and perturbed Rydberg quantum defects `mu(E)`) for divalent
//! alkaline-earth and Yb-like atoms (`He`, `24Mg`, `40Ca`, `88Sr`, `138Ba`, `174Yb`).
//!
//! Physics architecture (Greene & Kim 1987 / Aymar-Greene-Luc-Koenig RMP 68, 1015 (1996)):
//! 1. **Compact Dirac-Bloch reaction sphere (`r_0 ~ 22-26 a0`, `V^{N-2}` core):**
//!    Solves `DiracFockAtom` (`z_net = 2`) with `to_bloch_basis()`, builds `SigmaInfEngine`, and
//!    diagonalizes the two-valence `CI + Sigma_1^(inf) + Sigma_2^(RPA)` Hamiltonian
//!    ([`DivalentCiSpace`]) inside `r <= r_0` for a chosen `(J, parity)` symmetry sector.
//! 2. **Multi-channel surface amplitudes + exact diagonal Bloch Buttle completion:**
//!    Projects every 2-electron CI eigenstate `|Psi_k>` onto target-ion + outer-electron channels
//!    `alpha = (t_alpha, kappa_alpha)` at `r = r_0`:
//!    `w_{alpha, k} = sum_{m in kappa_alpha} <(t_alpha, m) J |_A Psi_k> u_m(r_0)`
//!    and adds the exact high-energy omitted Bloch completion `R_Buttle(E - E_alpha)`, ensuring
//!    machine-precision (`< 1e-12`) identity with single-electron Dirac-Bloch in the `V_12 = 0` limit.
//! 3. **Exact closed-channel Schur elimination + outer core-polarization matching:**
//!    Imposes exact inward Numerov decaying boundary conditions `P'_c = L_out_c(E - E_c) P_c` on
//!    all closed target channels (`4d, 5p` in `Sr`; `5d, 6p` in `Yb`; `2s, 2p` in `He`) at any
//!    binding energy, reduces to the exact `N_open x N_open` effective reaction matrix `K_eff(E)`
//!    in Seaton Coulomb functions `(f, g)` (`Z_net = 1`), and propagates the open channels outside
//!    `r > r_0` through the residual outer dipole polarizability `-1/r - alpha_d_outer/(2 r^4)`.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

use colmat::{Col, Mat};
use serde::Serialize;

use crate::angular::{lande_gj, lande_gj_ls, wigner6j, wigner9j};
use crate::constants::{C_AU, G_S};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, DiracSpinor};
use crate::dcb::ci_mbpt::{phase_f, CiSectorSolution, DivalentCiConfig, DivalentCiSpace};
use crate::dcb::dirac_fock::{all_kappas_up_to_l, DcbConfig, DiracFockAtom};
use crate::dcb::ritz_qdt::{wrap_half, BlochQdtCbsConfig};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::dcb::sigma_inf::{solve_cbs_ccsdpt_states_with_eng, SigmaInfConfig, SigmaInfEngine};
use crate::numerov::outer_logderiv_numerov_znet;
use crate::seaton::SeatonInterpolator;

/// One coupled ionization channel `alpha = (target ionic orbital t, outer electron kappa)`.
#[derive(Debug, Clone)]
pub struct MqdtChannel {
    /// Target ionic Brueckner orbital index in [`DivalentCiSpace::orbs`].
    pub target_orb_id: usize,
    /// Target ionic channel `kappa_t` (e.g. `-1` for `5s1/2`, `2` for `4d3/2`, `-3` for `4d5/2`).
    pub target_kappa: i32,
    /// Target ionic threshold energy `E_alpha` (Hartrees relative to `V^{N-2}` core).
    pub threshold_au: f64,
    /// Outer Rydberg electron Dirac `kappa_out`.
    pub outer_kappa: i32,
    /// Outer Rydberg electron orbital angular momentum `l_out`.
    pub outer_l: usize,
    /// Outer Rydberg electron total angular momentum `j_out`.
    pub outer_j: f64,
    /// True if this channel belongs to the lowest (`ns1/2`) open ionization threshold.
    pub is_open: bool,
}

/// Precomputed multi-channel Dirac-Bloch $R$-matrix data for one `(J, parity)` symmetry sector.
pub struct BlochMqdtSector {
    pub j_tot: usize,
    pub parity: usize,
    pub r0: f64,
    /// Lowest (`ns1/2`) ionization threshold energy `E_ion0` (Ha relative to `V^{N-2}` core).
    pub threshold0_au: f64,
    /// Residual outer ionic dipole polarizability `alpha_d_outer` (`a0^3`) applied for `r > r_0`
    /// on open channels (`-1/r - alpha_d_outer / (2 r^4)`).
    pub alpha_d_outer_au: f64,
    /// Ordered channels: open channels first, followed by closed perturber channels.
    pub channels: Vec<MqdtChannel>,
    /// Number of open channels (`1` for `0+, 0-`; `2` for `1-, 2+`).
    pub n_open: usize,
    /// CI eigenstate total energies `E_k` (Ha relative to `V^{N-2}` core).
    pub ci_energies_au: Vec<f64>,
    /// Surface amplitude matrix `W[(alpha, k)]` (`n_ch x n_ci`).
    pub w_surf: Mat<f64>,
    /// CI eigenvector matrix (`n_csf x n_ci`) for exact inner-sphere open/closed decomposition.
    ci_eigvecs: Mat<f64>,
    /// True for each CI CSF `(a, b)` that includes the open (`ns1/2`) ionic target orbital.
    ci_csf_is_open: Vec<bool>,
    /// Sparse symmetric upper-triangle entries `(i, j, s_ij)` (`i <= j`) of the normalized
    /// relativistic two-electron spin operator `<CSF_i || S^{(1)} || CSF_j> / sqrt(J(J+1)(2J+1))`
    /// for exact inner-sphere Landé `g_J` evaluation (empty for `J = 0`).
    ci_spin_triples: Vec<(usize, usize, f64)>,
    /// Precomputed bare DHF Bloch channel matrices & smooth Chebyshev Buttle completion.
    buttle_data: Vec<ButtleChannelData>,
    /// Precomputed `Z_net = 1` Seaton Coulomb interpolator at `r_0`.
    seaton: SeatonInterpolator,
}

struct ButtleChannelData {
    /// Exact omitted Bloch eigenpairs `(E_m, 0.5 * u_m^2)` outside the CI subspace (negative-energy
    /// positron states, occupied core states, and omitted high-energy continuum states), yielding
    /// `R_Buttle(eps) = sum_m (0.5 * u_m^2) / (E_m - eps)` exact to machine precision with zero
    /// removable poles anywhere in the valence CI energy spectrum.
    omitted_poles: Vec<(f64, f64)>,
    #[cfg(test)]
    ci_dhf_e: Vec<f64>,
}

impl ButtleChannelData {
    fn build(
        bas: &crate::dcb::bspline::DkbChannelBasis,
        h_bloch: &Mat<f64>,
        u_vec: &Col<f64>,
        n_occ: usize,
        n_k: usize,
    ) -> Self {
        let (evals, evecs) = bas.solve_eigen(h_bloch);
        let e_cut = -C_AU * C_AU;
        let mut omitted_poles = Vec::with_capacity(evals.len().saturating_sub(n_k));
        #[cfg(test)]
        let mut ci_dhf_e = Vec::with_capacity(n_k);
        let mut pos_idx = 0usize;
        for (m, &em) in evals.iter().enumerate() {
            let is_included_ci = if em > e_cut {
                let inc = pos_idx >= n_occ && pos_idx < n_occ + n_k;
                #[cfg(test)]
                if inc {
                    ci_dhf_e.push(em);
                }
                pos_idx += 1;
                inc
            } else {
                false
            };
            if is_included_ci {
                continue;
            }
            let u_m = crate::linalg::dot(u_vec.as_ref(), evecs.col(m));
            let half_u2 = 0.5 * u_m * u_m;
            if half_u2 > 1.0e-30 {
                omitted_poles.push((em, half_u2));
            }
        }
        Self {
            omitted_poles,
            #[cfg(test)]
            ci_dhf_e,
        }
    }

    /// Evaluate the exact pole-free high-energy Bloch Buttle completion `R_Buttle(eps)`.
    #[inline]
    fn eval(&self, eps: f64) -> f64 {
        let mut acc = 0.0;
        for &(em, half_u2) in &self.omitted_poles {
            acc += half_u2 / (em - eps);
        }
        acc
    }
}

/// Evaluated effective open-channel MQDT data at one bound energy `E < E_ion0`.
#[derive(Debug, Clone)]
pub struct BlochMqdtEval {
    /// Channel energy `eps = E - E_ion0 < 0` in Hartrees.
    pub eps_au: f64,
    /// Effective principal quantum number `nu = 1 / sqrt(-2 eps)` relative to `E_ion0`.
    pub nu: f64,
    /// Effective `N_open x N_open` open-channel reaction matrix `K_eff(E)` after eliminating all
    /// closed channels and matching to the outer `r > r_0` polarization potential.
    pub k_eff: Mat<f64>,
    /// Pre-symmetrization asymmetry `max_{i,j} |K_raw[i,j] - K_raw[j,i]|` (diagnostic of exact Wronskian/Bloch reciprocity).
    pub k_asymmetry: f64,
    /// Eigen-quantum-defects `mu_rho(E) = atan(lambda_rho) / pi` in `(-0.5, 0.5]`, sorted descending.
    pub eigen_mus: Vec<f64>,
    /// Columns are the normalized open-channel eigenvectors of `K_eff(E)` (mixing amplitudes!).
    pub eigen_vecs: Mat<f64>,
}

/// One resolved bound Rydberg level from multi-channel Dirac-Bloch MQDT.
#[derive(Debug, Clone, Serialize)]
pub struct AbInitioDivalentLevel {
    /// Effective quantum number `nu = 1 / sqrt(-2 * (E_ion0 - E))` relative to `E_ion0`.
    pub nu: f64,
    /// Fractional quantum defect `mu = -nu (mod 1)` in `(-0.5, 0.5]`.
    pub mu_mod1: f64,
    /// Binding energy `E_ion0 - E > 0` in Hartrees.
    pub binding_au: f64,
    /// Open-channel `jj`-coupled eigenvector weights `|Z_o|^2` (summing to `1.0`).
    pub open_weights: Vec<f64>,
    /// Exact open-channel bound-state normalization fraction `|Z_open|^2` in `[0, 1]`.
    pub open_channel_fraction: f64,
    /// Exact closed-channel perturber admixture `1 - open_channel_fraction` in `[0, 1]`.
    pub closed_channel_fraction: f64,
    /// Open-channel `LS`-projected singlet (`S = 0`) weight in `[0, 1]`.
    pub ls_singlet_weight: f64,
    /// Open-channel `LS`-projected triplet (`S = 1`) weight in `[0, 1]`.
    pub ls_triplet_weight: f64,
    /// Channel-weighted perturbed Landé `g_J` factor (captures singlet-triplet & perturber mixing).
    pub lande_gj: f64,
}

/// Full divalent Bloch-MQDT workspace sharing one `DiracFockAtom` (`r_0`), one `SigmaInfEngine`,
/// and one [`DivalentCiSpace`] across all `(J, parity)` symmetry sectors!
pub struct DivalentBlochMqdtWorkspace {
    pub z: u32,
    pub r0: f64,
    pub df_bloch: DiracFockAtom,
    pub u_r0_map: BTreeMap<i32, Vec<f64>>,
    pub eng_bloch: SigmaInfEngine,
    pub ci: DivalentCiSpace,
    /// Core `V^{N-2}` dipole polarizability (`a0^3`, e.g. `Sr2+ = 5.82`, `Yb2+ = 6.37`).
    pub alpha_d_core_au: f64,
    /// Full ab initio `Ion+` (`ns1/2`) static dipole polarizability (`a0^3`, e.g. `Sr+ ~ 91`, `He+ = 0.281`).
    pub alpha_d_ion_au: f64,
}

impl DivalentBlochMqdtWorkspace {
    /// Build a complete pure ab initio divalent Dirac-Bloch MQDT workspace on a compact reaction
    /// sphere `r_0` (`24.0 a0` recommended for `Mg..Yb`, `18.0 a0` for `He`).
    pub fn build(z: u32, mass_number: Option<u32>, r0: f64, ci_cfg: DivalentCiConfig) -> Self {
        Self::build_with_cbs_targets(z, mass_number, r0, ci_cfg, &[], None)
    }

    /// Build a divalent Dirac-Bloch MQDT workspace with optional pure ab initio `CBS-EA-CCSD(T)`
    /// calibration of the `ord = 0` ionic target thresholds (`target_kappas`, e.g.
    /// `&[-1, 2, -3, 1, -2]` for `5s, 4d, 5p` in `Sr+` or `6s, 5d, 6p` in `Yb+`).
    ///
    /// Note: always sets `ci_cfg.sigma1_eval_at_threshold = true` so outer Rydberg/continuum
    /// orbitals (`ord >= 1`) experience threshold `Sigma_1(E = 0.0)` while `ord = 0` ionic targets
    /// retain their bound-state threshold energies. When `cbs = Some(cbs_cfg)`, solves nonlinear
    /// `CBS-EA-CCSD(T)` on `df_r0` (`Z_net = 2`, where all `ord = 0` ionic target orbitals sit
    /// un-squeezed inside `r_0`), rejects any single-reference intruder divergences via
    /// [`SigmaInfEngine::is_cbs_state_intruder_free`], and populates
    /// `ci_cfg.target_energies_override` directly without rescaling `ord >= 1` Rydberg orbitals.
    pub fn build_with_cbs_targets(
        z: u32,
        mass_number: Option<u32>,
        r0: f64,
        mut ci_cfg: DivalentCiConfig,
        target_kappas: &[i32],
        cbs: Option<BlochQdtCbsConfig>,
    ) -> Self {
        let mut dcfg = DcbConfig::standard(z, mass_number, 2);
        dcfg.r_max = r0;
        dcfg.n_spans = 36;
        dcfg.order_k = 8;
        dcfg.n_gauss = 9;
        let max_l_req = 6.max(ci_cfg.l_ci).max(cbs.map_or(0, |c| c.l_cc));
        dcfg.l_max = max_l_req;
        let df_r0 = DiracFockAtom::solve(dcfg);

        let rpa1 = Rpa4cSolution::solve(&df_r0, 1, 0.0);
        let alpha_d_core_au = rpa1.alpha_core_au;

        let (df_bloch, u_r0_map) = df_r0.to_bloch_basis();
        let scfg = SigmaInfConfig {
            l_max: df_bloch.cfg.l_max,
            n_virt_per_kappa: 28.min(df_bloch.grid.n_spans * 2),
            n_omega: 14,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 16,
            extrapolate_l_max: true,
            ..SigmaInfConfig::default()
        };
        let eng_bloch = SigmaInfEngine::build(&df_bloch, scfg.clone());

        // Evaluate the Brueckner scattering basis at threshold `E = 0.0` so `ord >= 1`
        // Rydberg/continuum orbitals experience exact near-threshold `Sigma_1(E = 0)`.
        ci_cfg.sigma1_eval_at_threshold = true;

        // Optional pure ab initio `CBS-EA-CCSD(T)` ionic target threshold calibration on `df_r0`
        if let (Some(cbs_cfg), true) = (
            cbs,
            !df_r0.core_orbitals.is_empty() && ci_cfg.include_sigma1 && !target_kappas.is_empty(),
        ) {
            let target_e = solve_cbs_target_energies(&df_r0, target_kappas, cbs_cfg);
            for (kap, e_cbs) in target_e {
                ci_cfg.target_energies_override.insert(kap, e_cbs);
            }
        }

        let ci = DivalentCiSpace::build(&df_bloch, &eng_bloch, Some(&u_r0_map), ci_cfg);

        // Compute pure ab initio 4c RPA-screened `Ion+` (`ns1/2`) static dipole polarizability:
        //   `alpha_d(Ion+) = alpha_d(core) + (1/3) sum_{p in p1/2, p3/2} |<ns || d_RPA || p>|^2 / (E_p - E_ns)`
        let alpha_d_ion_au = compute_ion_plus_alpha_d(&df_bloch, &rpa1, &ci);

        Self { z, r0, df_bloch, u_r0_map, eng_bloch, ci, alpha_d_core_au, alpha_d_ion_au }
    }

    /// Default coupled ionic target subshells for divalent atoms of nuclear charge `z`:
    /// - Light atoms (`Z <= 18`: `He`, `Be`, `Mg`): `ns1/2, np1/2, np3/2` (`&[-1, 1, -2]`).
    /// - Heavy atoms (`Z > 18`: `Ca`, `Sr`, `Ba`, `Yb`): `ns1/2, (n-1)d3/2, (n-1)d5/2, np1/2, np3/2`
    ///   (`&[-1, 2, -3, 1, -2]`).
    pub fn default_target_kappas(z: u32) -> &'static [i32] {
        if z <= 18 {
            &[-1, 1, -2]
        } else {
            &[-1, 2, -3, 1, -2]
        }
    }

    /// Build all 8 standard Rydberg `(J, parity)` symmetry sectors (`0+`, `1+`, `0-`, `1-`, `2-`,
    /// `2+`, `3+`, `3-`) in one call over `target_kappas` (covering `1S0, 3S1, 3P0, 3P1, 1P1, 3P2,
    /// 3D1, 3D2, 1D2, 3D3, 1F3, 3F2, 3F3`).
    pub fn build_standard_sectors(
        &self,
        target_kappas: &[i32],
    ) -> BTreeMap<&'static str, BlochMqdtSector> {
        let mut out = BTreeMap::new();
        for &(label, j, par) in &[
            ("0+", 0usize, 0usize),
            ("1+", 1, 0),
            ("0-", 0, 1),
            ("1-", 1, 1),
            ("2-", 2, 1),
            ("2+", 2, 0),
            ("3+", 3, 0),
            ("3-", 3, 1),
        ] {
            out.insert(label, self.build_sector(j, par, target_kappas));
        }
        out
    }

    /// Build an interacting multi-channel Dirac-Bloch MQDT sector for `(j_tot, parity)` over
    /// `target_kappas` (with `target_kappas[0]` as the lowest open ionization threshold, e.g.
    /// `-1` for `ns1/2`, and full outer core-polarization matching enabled).
    pub fn build_sector(
        &self,
        j_tot: usize,
        parity: usize,
        target_kappas: &[i32],
    ) -> BlochMqdtSector {
        self.build_sector_with_options(j_tot, parity, target_kappas, true, true)
    }

    /// Build a multi-channel Dirac-Bloch MQDT sector with explicit ablation toggles
    /// (`include_v12 = false` for the non-interacting single-electron oracle;
    /// `include_outer_pol = false` to omit outer `r > r_0` dipole polarization).
    pub fn build_sector_with_options(
        &self,
        j_tot: usize,
        parity: usize,
        target_kappas: &[i32],
        include_v12: bool,
        include_outer_pol: bool,
    ) -> BlochMqdtSector {
        let sector = self.ci.solve_sector_with_v12(j_tot, parity, include_v12);
        self.build_sector_from_ci(&sector, target_kappas, include_outer_pol)
    }

    /// Build a [`BlochMqdtSector`] from a pre-solved [`CiSectorSolution`].
    pub fn build_sector_from_ci(
        &self,
        sector: &CiSectorSolution,
        target_kappas: &[i32],
        include_outer_pol: bool,
    ) -> BlochMqdtSector {
        assert!(
            !target_kappas.is_empty(),
            "build_sector_from_ci requires at least one open target kappa"
        );
        let mut seen = BTreeSet::new();
        for &tk in target_kappas {
            assert!(
                seen.insert(tk),
                "build_sector_from_ci received duplicate target kappa {tk} in {target_kappas:?}"
            );
        }
        let j_tot = sector.j_tot;
        let parity = sector.parity % 2;
        let jf = j_tot as f64;
        let open_target_kap = target_kappas[0];
        let open_target_orb = self.ci.target_orbital(open_target_kap).unwrap_or_else(|| {
            panic!("open target kappa {open_target_kap} does not exist in DivalentCiSpace")
        });
        let open_target_orb_id = open_target_orb.id;
        let threshold0_au = open_target_orb.energy_au;
        for &tk in &target_kappas[1..] {
            if let Some(orb) = self.ci.target_orbital(tk) {
                assert!(
                    orb.energy_au >= threshold0_au - 1.0e-6,
                    "closed target kappa {tk} (E={:.6} Ha) lies below open target kappa {open_target_kap} (E={:.6} Ha); put the lowest threshold first",
                    orb.energy_au,
                    threshold0_au
                );
            }
        }

        let outer_kappas = all_kappas_up_to_l(self.ci.cfg.l_ci);
        let mut open_chs = Vec::new();
        let mut closed_chs = Vec::new();

        for &tkap in target_kappas {
            let Some(torb) = self.ci.target_orbital(tkap) else {
                continue;
            };
            let is_open = tkap == open_target_kap;
            for &okap in &outer_kappas {
                let ol = l_from_kappa(okap);
                let oj = j_from_kappa(okap);
                if (torb.l + ol) % 2 != parity {
                    continue;
                }
                if jf < (torb.j - oj).abs() - 1.0e-9 || jf > torb.j + oj + 1.0e-9 {
                    continue;
                }
                if !self.ci.orbs_by_kap.contains_key(&okap) {
                    continue;
                }
                let ch = MqdtChannel {
                    target_orb_id: torb.id,
                    target_kappa: tkap,
                    threshold_au: torb.energy_au,
                    outer_kappa: okap,
                    outer_l: ol,
                    outer_j: oj,
                    is_open,
                };
                if is_open {
                    open_chs.push(ch);
                } else {
                    closed_chs.push(ch);
                }
            }
        }

        let n_open = open_chs.len();
        let mut channels = open_chs;
        channels.extend(closed_chs);
        let n_ch = channels.len();
        let n_ci = sector.energies_au.len();

        // Assemble multi-channel surface amplitude matrix `W[(alpha, k)]`
        let mut w_surf = Mat::<f64>::zeros(n_ch, n_ci);
        for (alpha, ch) in channels.iter().enumerate() {
            let jt = self.ci.orbs[ch.target_orb_id].j;
            let outer_ids = &self.ci.orbs_by_kap[&ch.outer_kappa];
            for &m_id in outer_ids {
                let u_m = self.ci.orbs[m_id].u_r0;
                if u_m.abs() < 1.0e-18 {
                    continue;
                }
                let jm = self.ci.orbs[m_id].j;
                for k in 0..n_ci {
                    let amp = sector.pair_amplitude(ch.target_orb_id, m_id, jt, jm, k);
                    if amp != 0.0 {
                        w_surf[(alpha, k)] += amp * u_m;
                    }
                }
            }
        }

        // Precompute exact pole-free diagonal Bloch Buttle completion per channel
        let mut buttle_data = Vec::with_capacity(n_ch);
        for ch in &channels {
            let kap = ch.outer_kappa;
            let bas = &self.df_bloch.bases[&kap];
            let h_b = &self.df_bloch.fock_mats[&kap];
            let u_vec = crate::linalg::col_from_slice(&self.u_r0_map[&kap]);
            let n_occ = *self.df_bloch.n_core_by_kappa.get(&kap).unwrap_or(&0);
            let n_k = self.ci.orbs_by_kap[&kap].len();
            buttle_data.push(ButtleChannelData::build(bas, h_b, &u_vec, n_occ, n_k));
        }

        let max_l = channels.iter().map(|c| c.outer_l).max().unwrap_or(3).max(3);
        let seaton = SeatonInterpolator::new_znet(self.r0, max_l, 1.0);
        let alpha_d_outer_au = if include_outer_pol { self.alpha_d_ion_au } else { 0.0 };

        let ci_csf_is_open: Vec<bool> = sector
            .csfs
            .iter()
            .map(|&(a, b)| a == open_target_orb_id || b == open_target_orb_id)
            .collect();
        let ci_spin_triples = build_ci_spin_triples(&self.df_bloch, &self.ci, sector);

        BlochMqdtSector {
            j_tot,
            parity,
            r0: self.r0,
            threshold0_au,
            alpha_d_outer_au,
            channels,
            n_open,
            ci_energies_au: sector.energies_au.clone(),
            w_surf,
            ci_eigvecs: sector.eigvecs.clone(),
            ci_csf_is_open,
            ci_spin_triples,
            buttle_data,
            seaton,
        }
    }
}

/// One-electron spin reduced matrix element `<(s=1/2, l) j_bra || s^{(1)} || (s=1/2, l) j_ket>`
/// in the spin-first `(s, l) j` coupling order matching `angular::ck_j` (Edmonds 7.1.7).
#[inline]
fn spin_reduced_1e(l: usize, j_bra: f64, j_ket: f64) -> f64 {
    let lf = l as f64;
    let ph = phase_f(0.5 + lf + j_ket + 1.0);
    let fac = ((2.0 * j_bra + 1.0) * (2.0 * j_ket + 1.0)).sqrt() * 1.5_f64.sqrt();
    ph * fac * wigner6j(0.5, j_bra, lf, j_ket, 0.5, 1.0)
}

/// Build the sparse upper-triangle entries `(i, j, s_ij)` (`i <= j`) of the normalized
/// two-electron spin operator `<CSF_i || S^{(1)} || CSF_j> / sqrt(J(J+1)(2J+1))` so that for
/// any inner-sphere CI state vector `v`, the exact Landé `g_J` expectation is
/// `1 + (G_S - 1) * (v^T S_op v) / (v^T v)`.
fn build_ci_spin_triples(
    df_bloch: &DiracFockAtom,
    ci: &DivalentCiSpace,
    sector: &CiSectorSolution,
) -> Vec<(usize, usize, f64)> {
    let j_tot = sector.j_tot;
    let n_csf = sector.csfs.len();
    if j_tot == 0 || n_csf == 0 {
        return Vec::new();
    }
    let jf = j_tot as f64;
    let denom = (jf * (jf + 1.0) * (2.0 * jf + 1.0)).sqrt();
    let two_jp1 = 2.0 * jf + 1.0;

    // Precompute exact radial overlaps `S_{ac}` for same-`l` Brueckner spinors:
    // within a single `kappa`, Brueckner orbitals are orthonormal (`delta_{ac}`);
    // across spin-orbit partners `(l, j=l-1/2)` and `(l, j=l+1/2)`, compute exact `<P_a | P_c>`.
    let n_orb = ci.orbs.len();
    let mut p_grids: Vec<Option<Vec<f64>>> = vec![None; n_orb];
    for (id, orb) in ci.orbs.iter().enumerate() {
        if orb.l >= 1 {
            p_grids[id] = build_brueckner_spinor(df_bloch, orb).map(|sp| sp.p);
        }
    }
    let w_quad = &df_bloch.grid.w;
    let mut rad_ov = vec![0.0_f64; n_orb * n_orb];
    for a in 0..n_orb {
        rad_ov[a * n_orb + a] = 1.0;
        let oa = &ci.orbs[a];
        for c in (a + 1)..n_orb {
            let oc = &ci.orbs[c];
            if oa.l != oc.l || oa.kappa == oc.kappa {
                continue;
            }
            if let (Some(pa), Some(pc)) = (&p_grids[a], &p_grids[c]) {
                let mut s = 0.0;
                for iq in 0..w_quad.len() {
                    s += w_quad[iq] * pa[iq] * pc[iq];
                }
                rad_ov[a * n_orb + c] = s;
                rad_ov[c * n_orb + a] = s;
            }
        }
    }

    let dir_s = |a: usize, b: usize, c: usize, d: usize| -> f64 {
        let oa = &ci.orbs[a];
        let ob = &ci.orbs[b];
        let oc = &ci.orbs[c];
        let od = &ci.orbs[d];
        let mut val = 0.0;
        if b == d && oa.l == oc.l {
            let ov = rad_ov[a * n_orb + c];
            if ov.abs() > 1.0e-14 {
                val += ov
                    * phase_f(oa.j + ob.j + jf + 1.0)
                    * two_jp1
                    * wigner6j(oa.j, jf, ob.j, jf, oc.j, 1.0)
                    * spin_reduced_1e(oa.l, oa.j, oc.j);
            }
        }
        if a == c && ob.l == od.l {
            let ov = rad_ov[b * n_orb + d];
            if ov.abs() > 1.0e-14 {
                val += ov
                    * phase_f(oa.j + od.j + jf + 1.0)
                    * two_jp1
                    * wigner6j(ob.j, jf, oa.j, jf, od.j, 1.0)
                    * spin_reduced_1e(ob.l, ob.j, od.j);
            }
        }
        val
    };

    let mut triples = Vec::new();
    for (i, &(a, b)) in sector.csfs.iter().enumerate() {
        let norm_ab = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        for (j, &(c, d)) in sector.csfs.iter().enumerate().skip(i) {
            // Quick filter: one spectator orbital must match across direct or exchange pairings
            if b != d && a != c && b != c && a != d {
                continue;
            }
            let norm_cd = if c == d { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            let ex_sign = -phase_f(ci.orbs[c].j + ci.orbs[d].j - jf);
            let s_val =
                norm_ab * norm_cd * (dir_s(a, b, c, d) + ex_sign * dir_s(a, b, d, c)) / denom;
            if s_val.abs() > 1.0e-14 {
                triples.push((i, j, s_val));
            }
        }
    }
    triples
}

/// Compute pure ab initio `CBS-EA-CCSD(T)` `ord = 0` ionic target threshold energies on `df_r0`
/// (with the unwrapped effective quantum-number intruder-pole divergence guard).
fn solve_cbs_target_energies(
    df_r0: &DiracFockAtom,
    target_kappas: &[i32],
    cbs_cfg: BlochQdtCbsConfig,
) -> BTreeMap<i32, f64> {
    let mut energies = BTreeMap::new();
    let pen_states: Vec<(i32, usize)> = target_kappas
        .iter()
        .copied()
        .filter(|&k| l_from_kappa(k) <= 3 && df_r0.spectrum.contains_key(&k))
        .map(|k| (k, 0usize))
        .collect();
    if pen_states.is_empty() {
        return energies;
    }

    let scfg_r0 = SigmaInfConfig {
        l_max: df_r0.cfg.l_max,
        n_virt_per_kappa: 32.min(df_r0.grid.n_spans * 2),
        n_omega: 14,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: cbs_cfg.n_virt_cc.min(18),
        extrapolate_l_max: true,
        ..SigmaInfConfig::default()
    };
    let eng_r0 = SigmaInfEngine::build(df_r0, scfg_r0);
    let cbs_res = solve_cbs_ccsdpt_states_with_eng(
        df_r0,
        &eng_r0,
        &pen_states,
        cbs_cfg.l_cc,
        cbs_cfg.n_virt_cc,
        5,
    );

    for ((kap, ord), st) in cbs_res {
        if eng_r0.is_cbs_state_intruder_free(df_r0, kap, ord, &st) {
            energies.insert(kap, st.e_final_au);
        }
    }
    energies
}

/// Reconstruct a normalized 4-component Brueckner [`DiracSpinor`] on `df.grid` from its
/// DHF virtual expansion coefficients in [`DivalentCiSpace`].
fn build_brueckner_spinor(
    df: &DiracFockAtom,
    orb: &crate::dcb::ci_mbpt::CiValenceOrbital,
) -> Option<DiracSpinor> {
    let spec = df.spectrum.get(&orb.kappa)?;
    let n_occ = *df.n_core_by_kappa.get(&orb.kappa).unwrap_or(&0);
    let nq = df.grid.n_quad();
    let mut p = vec![0.0; nq];
    let mut q = vec![0.0; nq];
    for (i, &c) in orb.dhf_coeffs.iter().enumerate() {
        let Some(sp) = spec.get(n_occ + i) else { continue };
        for iq in 0..nq {
            p[iq] += c * sp.p[iq];
            q[iq] += c * sp.q[iq];
        }
    }
    Some(DiracSpinor {
        n: orb.n,
        kappa: orb.kappa,
        l: orb.l,
        j: orb.j,
        energy_au: orb.energy_au,
        p,
        q,
        dp_plus: Vec::new(),
        dq_minus: Vec::new(),
        coeffs: Vec::new(),
    })
}

/// Compute pure ab initio 4c RPA-screened static dipole polarizability of the `Ion+` (`ns1/2`)
/// ground state from the Brueckner spinors & energies in [`DivalentCiSpace`].
fn compute_ion_plus_alpha_d(
    df_bloch: &DiracFockAtom,
    rpa1: &Rpa4cSolution,
    ci: &DivalentCiSpace,
) -> f64 {
    let alpha_d_core_au = rpa1.alpha_core_au;
    let Some(s_orb) = ci.target_orbital(-1) else {
        return alpha_d_core_au;
    };
    let Some(s_spinor) = build_brueckner_spinor(df_bloch, s_orb) else {
        return alpha_d_core_au;
    };
    let mut alpha_val = 0.0_f64;
    for &pkap in &[1i32, -2i32] {
        let Some(p_orbs) = ci.orbs_by_kap.get(&pkap) else {
            continue;
        };
        for &p_id in p_orbs {
            let p_orb = &ci.orbs[p_id];
            let de = p_orb.energy_au - s_orb.energy_au;
            if de <= 1.0e-5 {
                continue;
            }
            let Some(p_spinor) = build_brueckner_spinor(df_bloch, p_orb) else {
                continue;
            };
            let d_red = rpa1.reduced_matrix_element(df_bloch, &s_spinor, &p_spinor);
            // For `j = 1/2`: `alpha_0 = (2/3) * (1/(2j+1)) * sum |<s || d_RPA || p>|^2 / dE = (1/3) sum |d|^2 / dE`
            alpha_val += (d_red * d_red) / (3.0 * de);
        }
    }
    alpha_d_core_au + alpha_val
}

/// Exact `jj`-coupled two-electron Landé `g_J` factor for `(l1, j1)` and `(l2, j2)` coupled to `J`.
fn jj_pair_lande_gj(l1: usize, j1: f64, l2: usize, j2: f64, j_tot: usize) -> f64 {
    if j_tot == 0 {
        return 0.0;
    }
    let jf = j_tot as f64;
    let jj = jf * (jf + 1.0);
    let g1 = lande_gj(l1, j1);
    let g2 = lande_gj(l2, j2);
    let c1 = (jj + j1 * (j1 + 1.0) - j2 * (j2 + 1.0)) / (2.0 * jj);
    let c2 = (jj + j2 * (j2 + 1.0) - j1 * (j1 + 1.0)) / (2.0 * jj);
    g1 * c1 + g2 * c2
}

struct BoundarySystem {
    e_eval: f64,
    eps0: f64,
    p_mat: Mat<f64>,
    x_co: Option<Mat<f64>>,
    m1: Mat<f64>,
    m2: Mat<f64>,
    wronsk: Vec<f64>,
}

/// Match eigenchannels between two adjacent `nu` steps (`v0` -> `v1`) by maximizing eigenvector
/// overlap `|v0[:, a] . v1[:, b]|`, preventing mis-tracking across eigenvalue crossings or
/// `mu = +0.5 <-> -0.5` branch wraps.
fn match_eigenchannels(v0: &Mat<f64>, v1: &Mat<f64>) -> Vec<usize> {
    let n = v0.ncols();
    if n <= 1 {
        return (0..n).collect();
    }
    if n == 2 {
        let diag = crate::linalg::dot(v0.col(0), v1.col(0)).abs()
            + crate::linalg::dot(v0.col(1), v1.col(1)).abs();
        let anti = crate::linalg::dot(v0.col(0), v1.col(1)).abs()
            + crate::linalg::dot(v0.col(1), v1.col(0)).abs();
        return if diag >= anti { vec![0, 1] } else { vec![1, 0] };
    }
    let mut perm = vec![0usize; n];
    let mut used0 = vec![false; n];
    let mut used1 = vec![false; n];
    for _ in 0..n {
        let mut best = (-1.0_f64, 0usize, 0usize);
        for (a, &u0) in used0.iter().enumerate() {
            if u0 {
                continue;
            }
            for (b, &u1) in used1.iter().enumerate() {
                if u1 {
                    continue;
                }
                let ov = crate::linalg::dot(v0.col(a), v1.col(b)).abs();
                if ov > best.0 {
                    best = (ov, a, b);
                }
            }
        }
        used0[best.1] = true;
        used1[best.2] = true;
        perm[best.1] = best.2;
    }
    perm
}

impl BlochMqdtSector {
    /// Project an open-channel `jj`-coupled eigenvector `z_open` onto the exact `LS`-coupled
    /// singlet (`S = 0`) and triplet (`S = 1`) basis via Wigner 9j recoupling when the open
    /// target is an `s_{1/2}` (`kappa = -1`) threshold, returning
    /// `(ls_singlet_weight, ls_triplet_weight, lande_gj_open)`.
    ///
    /// For non-`s_{1/2}` open thresholds (`target_kappa != -1`), returns `(0.0, 0.0, gj_jj)`
    /// using the exact `jj`-coupled two-electron Landé `g_J` expectation.
    pub fn open_channel_ls_projection(&self, z_open: &[f64]) -> (f64, f64, f64) {
        let no = self.n_open.min(z_open.len());
        if no == 0 {
            return (0.0, 0.0, 0.0);
        }
        let open_tkap = self.channels[0].target_kappa;
        if open_tkap != -1 {
            let l1 = l_from_kappa(open_tkap);
            let j1 = j_from_kappa(open_tkap);
            let mut w_sum = 0.0_f64;
            let mut gj_num = 0.0_f64;
            for (o, &zo) in z_open.iter().enumerate().take(no) {
                let w = zo * zo;
                let ch = &self.channels[o];
                w_sum += w;
                gj_num += w * jj_pair_lande_gj(l1, j1, ch.outer_l, ch.outer_j, self.j_tot);
            }
            return (0.0, 0.0, if w_sum > 1.0e-15 { gj_num / w_sum } else { 0.0 });
        }

        let jf = self.j_tot as f64;
        let mut distinct_ls: Vec<usize> = self.channels[..no].iter().map(|ch| ch.outer_l).collect();
        distinct_ls.sort_unstable();
        distinct_ls.dedup();

        let mut w_singlet = 0.0_f64;
        let mut w_triplet = 0.0_f64;
        let mut gj_num = 0.0_f64;

        for l_o in distinct_ls {
            let lf = l_o as f64;
            for s_int in [0usize, 1usize] {
                let sf = s_int as f64;
                if jf < (lf - sf).abs() - 1.0e-9 || jf > lf + sf + 1.0e-9 {
                    continue;
                }
                let mut amp = 0.0_f64;
                for (o, &zo) in z_open.iter().enumerate().take(no) {
                    let ch = &self.channels[o];
                    if ch.outer_l != l_o {
                        continue;
                    }
                    // `angular::ck_j` uses the relativistic Dirac `(s = 1/2, l) j` coupling order
                    // (spin first, orbit second), so the exact unitary `jj -> LS` recoupling is:
                    let u = (2.0 * (2.0 * ch.outer_j + 1.0) * (2.0 * lf + 1.0) * (2.0 * sf + 1.0))
                        .sqrt()
                        * wigner9j(0.5, 0.0, 0.5, 0.5, lf, ch.outer_j, sf, lf, jf);
                    amp += u * zo;
                }
                let w = amp * amp;
                if s_int == 0 {
                    w_singlet += w;
                } else {
                    w_triplet += w;
                }
                gj_num += w * lande_gj_ls(l_o, sf, jf);
            }
        }
        let w_tot = w_singlet + w_triplet;
        if w_tot > 1.0e-15 {
            (w_singlet / w_tot, w_triplet / w_tot, gj_num / w_tot)
        } else {
            (0.0, 0.0, 0.0)
        }
    }

    /// Evaluate the outer-polarized rotated Seaton Coulomb pair `(f_rot, f'_rot, g_rot, g'_rot)`
    /// at `r_0` for channel energy `eps0 < 0` and orbital angular momentum `l_o`.
    ///
    /// Rotating `(f, g)` by `phi = pi * dmu_pol`:
    ///   `f_rot =  cos(phi) f + sin(phi) g`, `g_rot = -sin(phi) f + cos(phi) g`
    /// preserves the exact Wronskian `W = f_rot g'_rot - f'_rot g_rot = f g' - f' g` and keeps
    /// `K_eff` strictly symmetric even when open channels have distinct `l_o` (e.g. `3S1 / 3D1`).
    fn eval_rotated_fg(&self, eps0: f64, l_o: usize) -> (f64, f64, f64, f64) {
        let (f, fp, g, gp) = self.seaton.eval_fg(eps0, l_o);
        if self.alpha_d_outer_au > 0.0 {
            let l_pol =
                outer_logderiv_numerov_znet(eps0, l_o, self.r0, self.alpha_d_outer_au, 0.0, 1.0);
            let l_coul = outer_logderiv_numerov_znet(eps0, l_o, self.r0, 0.0, 0.0, 1.0);
            let mu_pol = (f * l_pol - fp).atan2(g * l_pol - gp) / PI;
            let mu_coul = (f * l_coul - fp).atan2(g * l_coul - gp) / PI;
            let dmu = wrap_half(mu_coul - mu_pol);
            let (s, c) = (PI * dmu).sin_cos();
            (c * f + s * g, c * fp + s * gp, -s * f + c * g, -s * fp + c * gp)
        } else {
            (f, fp, g, gp)
        }
    }

    /// Assemble the reduced open-channel Dirac boundary matching system `(M1, M2, W)` and
    /// closed-channel Schur elimination operator `X_co` at total energy `e_tot_au < threshold0_au`.
    fn eval_boundary_system(&self, e_tot_au: f64) -> Option<BoundarySystem> {
        let n_ch = self.channels.len();
        let no = self.n_open;
        if no == 0 || e_tot_au >= self.threshold0_au - 1.0e-9 {
            return None;
        }

        // Dodge exact CI poles by a negligible 1e-9 Ha shift
        let mut e_eval = e_tot_au;
        if self.ci_energies_au.iter().any(|&ek| (ek - e_eval).abs() < 1.0e-9) {
            e_eval += 3.7e-9;
        }
        let eps0 = e_eval - self.threshold0_au;
        if eps0 >= -1.0e-10 {
            return None;
        }

        let r_rel = self.eval_r_rel_matrix(e_eval, true);

        // Build Dirac boundary matrices `(P, P')`:
        //   `P = R_rel`, `P' = diag(rel_fac_a) - diag(kappa_a / r0) * R_rel`
        let p_mat = r_rel.clone();
        let mut dp_mat = Mat::<f64>::zeros(n_ch, n_ch);
        for a in 0..n_ch {
            let ch = &self.channels[a];
            let eps_a = e_eval - ch.threshold_au;
            let rel_fac = 1.0 + (eps_a + 1.0 / self.r0) / (2.0 * C_AU * C_AU);
            let kap_over_r0 = (ch.outer_kappa as f64) / self.r0;
            for b in 0..n_ch {
                dp_mat[(a, b)] = (if a == b { rel_fac } else { 0.0 }) - kap_over_r0 * r_rel[(a, b)];
            }
        }

        // Exact Schur elimination of closed channels (`c = no..n_ch`) via inward Numerov log-derivatives
        let (p_eff, dp_eff, x_co) = if n_ch > no {
            let nc = n_ch - no;
            let mut m_co = Mat::<f64>::zeros(nc, no);
            let mut m_cc = Mat::<f64>::zeros(nc, nc);
            for ic in 0..nc {
                let a = no + ic;
                let ch = &self.channels[a];
                let eps_c = (e_eval - ch.threshold_au).min(-1.0e-5);
                let l_out_c =
                    outer_logderiv_numerov_znet(eps_c, ch.outer_l, self.r0, 0.0, 0.0, 1.0);
                for j in 0..no {
                    m_co[(ic, j)] = dp_mat[(a, j)] - l_out_c * p_mat[(a, j)];
                }
                for jc in 0..nc {
                    m_cc[(ic, jc)] = dp_mat[(a, no + jc)] - l_out_c * p_mat[(a, no + jc)];
                }
            }
            let x_co = crate::linalg::lu_solve_mat(&m_cc, &m_co)?;
            let p_oo = p_mat.submatrix(0, 0, no, no).to_owned();
            let p_oc = p_mat.submatrix(0, no, no, nc).to_owned();
            let dp_oo = dp_mat.submatrix(0, 0, no, no).to_owned();
            let dp_oc = dp_mat.submatrix(0, no, no, nc).to_owned();
            (
                p_oo - crate::linalg::matmul(&p_oc, &x_co),
                dp_oo - crate::linalg::matmul(&dp_oc, &x_co),
                Some(x_co),
            )
        } else {
            (p_mat.clone(), dp_mat, None)
        };

        let mut m1 = Mat::<f64>::zeros(no, no);
        let mut m2 = Mat::<f64>::zeros(no, no);
        let mut wronsk = vec![1.0_f64; no];
        for o in 0..no {
            let l_o = self.channels[o].outer_l;
            let (fr, fpr, gr, gpr) = self.eval_rotated_fg(eps0, l_o);
            wronsk[o] = fr * gpr - fpr * gr;
            for j in 0..no {
                m1[(o, j)] = gr * dp_eff[(o, j)] - gpr * p_eff[(o, j)];
                m2[(o, j)] = fr * dp_eff[(o, j)] - fpr * p_eff[(o, j)];
            }
        }

        Some(BoundarySystem { e_eval, eps0, p_mat, x_co, m1, m2, wronsk })
    }

    /// Evaluate the exact inner-sphere two-electron Landé `g_J` expectation
    /// `1 + (G_S - 1) * (v^T S_op v) / (v^T v)` for a CI eigenvector `v_csf` (returns `0.0` for `J = 0`).
    fn inner_spin_expectation(&self, v_csf: &Col<f64>) -> f64 {
        let mut spin_exp = 0.0_f64;
        for &(i, j, s_ij) in &self.ci_spin_triples {
            if i == j {
                spin_exp += v_csf[i] * v_csf[i] * s_ij;
            } else {
                spin_exp += 2.0 * v_csf[i] * v_csf[j] * s_ij;
            }
        }
        spin_exp
    }

    /// Compute exact bound-state normalization observables `(open_channel_fraction,
    /// closed_channel_fraction, ls_singlet_weight, ls_triplet_weight, lande_gj)` at a resolved
    /// Lu-Fano bound root `nu_root` with open-channel eigenvector `z_open`.
    fn eval_bound_observables(&self, nu_root: f64, z_open: &[f64]) -> (f64, f64, f64, f64, f64) {
        let (ls_s, ls_t, gj_open) = self.open_channel_ls_projection(z_open);
        let n_ch = self.channels.len();
        let no = self.n_open;
        if no == 0 {
            return (1.0, 0.0, ls_s, ls_t, gj_open);
        }

        let e_tot = self.threshold0_au - 0.5 / (nu_root * nu_root);
        let Some(bs) = self.eval_boundary_system(e_tot) else {
            return (1.0, 0.0, ls_s, ls_t, gj_open);
        };

        // Recover boundary vector `x_o` without singularity at any `nu_root`
        let nu_eval = 1.0 / (-2.0 * bs.eps0).sqrt();
        let (sin_p, cos_p) = (PI * nu_eval).sin_cos();
        let x_o = if cos_p.abs() >= sin_p.abs() {
            let rhs = Col::from_fn(no, |o| -bs.wronsk[o] * cos_p * z_open[o]);
            match crate::linalg::lu_solve_vec(&bs.m1, &rhs) {
                Some(v) => v,
                None => return (1.0, 0.0, ls_s, ls_t, gj_open),
            }
        } else {
            let rhs = Col::from_fn(no, |o| bs.wronsk[o] * sin_p * z_open[o]);
            match crate::linalg::lu_solve_vec(&bs.m2, &rhs) {
                Some(v) => v,
                None => return (1.0, 0.0, ls_s, ls_t, gj_open),
            }
        };

        let mut x_full = Col::<f64>::zeros(n_ch);
        for o in 0..no {
            x_full[o] = x_o[o];
        }
        if let Some(x_co) = &bs.x_co {
            let x_c = crate::linalg::matvec(x_co, &x_o);
            for ic in 0..(n_ch - no) {
                x_full[no + ic] = -x_c[ic];
            }
        }

        // Exact outer `[r_0, inf)` open-channel norm via non-singular Wronskian Green's identity:
        //   `int_{r_0}^{inf} u_o(r)^2 dr = (1/2) * (u_o(r_0) * du'_o/dE - u'_o(r_0) * du_o/dE)`
        // avoiding double-counting `[0, r_0]` (already counted in `n_in_open`) and remaining
        // non-singular even at radial nodes where `u_o(r_0) = 0`.
        let mut n_out_open = 0.0_f64;
        let h_open = (1.0e-5 * bs.eps0.abs()).max(1.0e-9).min(0.25 * bs.eps0.abs());
        let eps_m = bs.eps0 - h_open;
        let eps_p = bs.eps0 + h_open;
        let (sin_m, cos_m) = (PI / (-2.0 * eps_m).sqrt()).sin_cos();
        let (sin_p2, cos_p2) = (PI / (-2.0 * eps_p).sqrt()).sin_cos();
        for (o, &zo) in z_open.iter().enumerate().take(no) {
            if zo.abs() < 1.0e-15 {
                continue;
            }
            let l_o = self.channels[o].outer_l;
            let (f0, fp0, g0, gp0) = self.eval_rotated_fg(bs.eps0, l_o);
            let (fm, fpm, gm, gpm) = self.eval_rotated_fg(eps_m, l_o);
            let (fp_e, fpp_e, gp_e, gpp_e) = self.eval_rotated_fg(eps_p, l_o);
            let u0 = f0 * cos_p + g0 * sin_p;
            let up0 = fp0 * cos_p + gp0 * sin_p;
            let um = fm * cos_m + gm * sin_m;
            let upm = fpm * cos_m + gpm * sin_m;
            let up_e = fp_e * cos_p2 + gp_e * sin_p2;
            let upp_e = fpp_e * cos_p2 + gpp_e * sin_p2;
            let du_de = (up_e - um) / (2.0 * h_open);
            let dup_de = (upp_e - upm) / (2.0 * h_open);
            let wronsk_e = (u0 * dup_de - up0 * du_de).max(0.0);
            n_out_open += 0.5 * zo * zo * wronsk_e;
        }

        // Exact outer `[r_0, inf)` closed-channel norm via Green's identity `N_{out, c} = (1/2) P_c(r0)^2 dL/dE`
        let p_vec = crate::linalg::matvec(&bs.p_mat, &x_full);
        let mut n_out_closed = 0.0_f64;
        let mut gj_closed_out_num = 0.0_f64;
        for c in no..n_ch {
            let ch = &self.channels[c];
            let pc = p_vec[c];
            if pc.abs() < 1.0e-15 {
                continue;
            }
            let eps_c = (bs.e_eval - ch.threshold_au).min(-1.0e-5);
            let h = (1.0e-4 * eps_c.abs()).max(1.0e-6);
            let l_plus = outer_logderiv_numerov_znet(
                (eps_c + h).min(-1.0e-6),
                ch.outer_l,
                self.r0,
                0.0,
                0.0,
                1.0,
            );
            let l_minus =
                outer_logderiv_numerov_znet(eps_c - h, ch.outer_l, self.r0, 0.0, 0.0, 1.0);
            let dlde = ((l_plus - l_minus) / (2.0 * h)).max(0.0);
            let nc_norm = 0.5 * pc * pc * dlde;
            n_out_closed += nc_norm;
            gj_closed_out_num += nc_norm
                * jj_pair_lande_gj(
                    l_from_kappa(ch.target_kappa),
                    j_from_kappa(ch.target_kappa),
                    ch.outer_l,
                    ch.outer_j,
                    self.j_tot,
                );
        }

        // Exact coherent inner-sphere `[0, r_0]` CI norm split into open vs closed CSFs
        let n_ci = self.ci_energies_au.len();
        let mut c_vec = Col::<f64>::zeros(n_ci);
        for k in 0..n_ci {
            let de = self.ci_energies_au[k] - bs.e_eval;
            let inv_2de = if de.abs() > 1.0e-12 {
                0.5 / de
            } else {
                let sgn = if de < 0.0 { -1.0 } else { 1.0 };
                0.5 * sgn * 1.0e12
            };
            let mut dot = 0.0;
            for b in 0..n_ch {
                dot += self.w_surf[(b, k)] * x_full[b];
            }
            c_vec[k] = inv_2de * dot;
        }
        let v_csf = crate::linalg::matvec(&self.ci_eigvecs, &c_vec);
        let mut n_in_open = 0.0_f64;
        let mut n_in_closed = 0.0_f64;
        for (i, &amp) in crate::linalg::col_as_slice(&v_csf).iter().enumerate() {
            let w = amp * amp;
            if self.ci_csf_is_open[i] {
                n_in_open += w;
            } else {
                n_in_closed += w;
            }
        }

        let n_in = n_in_open + n_in_closed;
        let n_open_tot = n_in_open + n_out_open;
        let n_closed_tot = n_in_closed + n_out_closed;
        let n_tot = (n_open_tot + n_closed_tot).max(1.0e-30);
        let open_frac = (n_open_tot / n_tot).clamp(0.0, 1.0);
        let closed_frac = 1.0 - open_frac;

        // Exact total Landé `g_J` combining coherent inner-sphere two-electron spin expectation
        // (`n_in + (G_S - 1) * v_csf^T S_op v_csf`) with outer open and closed regions.
        let lande_gj = if self.j_tot == 0 {
            0.0
        } else {
            let gj_in_num = n_in + (G_S - 1.0) * self.inner_spin_expectation(&v_csf);
            (gj_in_num + n_out_open * gj_open + gj_closed_out_num) / n_tot
        };

        (open_frac, closed_frac, ls_s, ls_t, lande_gj)
    }

    /// Evaluate the smooth diagonal high-energy Bloch Buttle correction `R_Buttle(eps)` for channel `alpha`.
    pub fn buttle_correction(&self, alpha: usize, eps_raw: f64) -> f64 {
        self.buttle_data[alpha].eval(eps_raw)
    }

    /// Evaluate the exact `N_ch x N_ch` relativistic Dirac-Bloch $R$-matrix `R_rel(E)` at total energy `e_tot_au`.
    pub fn eval_r_rel_matrix(&self, e_tot_au: f64, include_buttle: bool) -> Mat<f64> {
        let n_ch = self.channels.len();
        let n_ci = self.ci_energies_au.len();
        let mut r_rel = Mat::<f64>::zeros(n_ch, n_ch);
        for k in 0..n_ci {
            let de = self.ci_energies_au[k] - e_tot_au;
            let inv_2de = if de.abs() > 1.0e-12 {
                0.5 / de
            } else {
                let sgn = if de < 0.0 { -1.0 } else { 1.0 };
                0.5 * sgn * 1.0e12
            };
            for a in 0..n_ch {
                let wa = self.w_surf[(a, k)] * inv_2de;
                if wa == 0.0 {
                    continue;
                }
                for b in a..n_ch {
                    r_rel[(a, b)] += wa * self.w_surf[(b, k)];
                }
            }
        }
        for a in 0..n_ch {
            for b in 0..a {
                r_rel[(a, b)] = r_rel[(b, a)];
            }
            if include_buttle {
                let eps_a = e_tot_au - self.channels[a].threshold_au;
                r_rel[(a, a)] += self.buttle_correction(a, eps_a);
            }
        }
        r_rel
    }

    /// Evaluate the reduced `N_open x N_open` effective reaction matrix `K_eff(E)` and eigen-quantum-defects
    /// at total energy `e_tot_au < threshold0_au`, eliminating all closed channels via exact inward
    /// Numerov decaying boundary conditions and matching open channels to outer `-1/r - alpha_d/(2 r^4)`.
    pub fn eval_open_mqdt(&self, e_tot_au: f64) -> Option<BlochMqdtEval> {
        let bs = self.eval_boundary_system(e_tot_au)?;
        let no = self.n_open;
        let eps0 = e_tot_au - self.threshold0_au;
        let nu = 1.0 / (-2.0 * eps0).sqrt();

        // `K_raw = W^{-1} * M2 * M1^{-1} * W`
        let m1_inv = crate::linalg::lu_try_inverse(&bs.m1)?;
        let mut k_raw = crate::linalg::matmul(&bs.m2, &m1_inv);
        for i in 0..no {
            for j in 0..no {
                k_raw[(i, j)] *= bs.wronsk[j] / bs.wronsk[i];
            }
        }
        let mut k_asymmetry = 0.0_f64;
        for i in 0..no {
            for j in (i + 1)..no {
                k_asymmetry = k_asymmetry.max((k_raw[(i, j)] - k_raw[(j, i)]).abs());
            }
        }
        let k_eff = crate::linalg::symmetrize(&k_raw);

        let (eig_vals, eig_vecs) = crate::linalg::symmetric_eigen(&k_eff);
        let mut pairs: Vec<(f64, usize)> =
            eig_vals.iter().enumerate().map(|(idx, &lam)| (lam.atan() / PI, idx)).collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

        let eigen_mus: Vec<f64> = pairs.iter().map(|&(mu, _)| mu).collect();
        let mut eigen_vecs = Mat::<f64>::zeros(no, no);
        for (col, &(_, idx)) in pairs.iter().enumerate() {
            for row in 0..no {
                eigen_vecs[(row, col)] = eig_vecs[(row, idx)];
            }
        }

        Some(BlochMqdtEval { eps_au: eps0, nu, k_eff, k_asymmetry, eigen_mus, eigen_vecs })
    }

    /// Find all bound Rydberg states in effective quantum-number window `[nu_min, nu_max]` by
    /// solving the exact multi-channel Lu-Fano quantization condition:
    ///   `eigenvalue_rho(K_eff(E)) + tan(pi * nu(E)) == 0  <=>  wrap_half(nu(E) + mu_rho(E)) == 0`.
    ///
    /// Automatically clamps `nu_min` to the valid Seaton Chebyshev domain (`>= max(2.6, 1.15 * max_l)`),
    /// tracks eigenchannels across eigenvalue crossings and `mu = +0.5 <-> -0.5` branch wraps by
    /// eigenvector overlap, and preserves near-degenerate orthogonal doublets (e.g. `1F3 / 3F3`).
    pub fn find_bound_levels(
        &self,
        nu_min: f64,
        nu_max: f64,
        d_nu: f64,
    ) -> Vec<AbInitioDivalentLevel> {
        let mut levels: Vec<AbInitioDivalentLevel> = Vec::new();
        let mut level_z_vecs: Vec<Vec<f64>> = Vec::new();
        if self.n_open == 0 || d_nu <= 0.0 || !nu_min.is_finite() || !nu_max.is_finite() {
            return levels;
        }
        let max_open_l = self.channels[..self.n_open].iter().map(|c| c.outer_l).max().unwrap_or(0);
        let nu_safe_min = 2.6_f64.max(1.15 * (max_open_l as f64));
        let nu_start = nu_min.max(nu_safe_min);
        if nu_max <= nu_start {
            return levels;
        }

        let n_steps = ((nu_max - nu_start) / d_nu).ceil().max(1.0) as usize;
        let step = (nu_max - nu_start) / (n_steps as f64);

        let eval_at_nu = |nu: f64| -> Option<BlochMqdtEval> {
            let e_tot = self.threshold0_au - 0.5 / (nu * nu);
            self.eval_open_mqdt(e_tot)
        };

        let mut prev_nu = nu_start;
        let mut prev_ev = eval_at_nu(prev_nu);

        for i in 1..=n_steps {
            let cur_nu = nu_start + step * (i as f64);
            let cur_ev = eval_at_nu(cur_nu);
            if let (Some(ev0), Some(ev1)) = (&prev_ev, &cur_ev) {
                // Match eigenchannels across `[prev_nu, cur_nu]` by eigenvector overlap
                let perm = match_eigenchannels(&ev0.eigen_vecs, &ev1.eigen_vecs);
                for (rho0, &rho1) in perm.iter().enumerate() {
                    // Branch-cut-free quantization residual `wrap_half(nu + mu)` in `[-0.5, 0.5)`:
                    // continuous across `mu = +0.5 <-> -0.5` wraps, discontinuous only at `r = +-0.5`.
                    let r0 = wrap_half(prev_nu + ev0.eigen_mus[rho0]);
                    let r1 = wrap_half(cur_nu + ev1.eigen_mus[rho1]);
                    let upward_zero = r0 <= 0.0 && r1 >= 0.0 && (r1 - r0) < 0.90;
                    let small_cross = r0 * r1 <= 0.0 && (r1 - r0).abs() < 0.45;
                    if !(upward_zero || small_cross) {
                        continue;
                    }

                    // Bisect while tracking the active eigenchannel eigenvector continuously
                    let mut v_a = ev0.eigen_vecs.col(rho0).to_owned();
                    let mut v_b = ev1.eigen_vecs.col(rho1).to_owned();
                    if crate::linalg::dot(v_a.as_ref(), v_b.as_ref()) < 0.0 {
                        v_b = -v_b;
                    }
                    let mut a = prev_nu;
                    let mut b = cur_nu;
                    let mut fa = r0;
                    let mut converged = true;
                    for _ in 0..48 {
                        let mid = 0.5 * (a + b);
                        let Some(evm) = eval_at_nu(mid) else {
                            converged = false;
                            break;
                        };
                        let v_ref = &v_a + &v_b;
                        let j_mid = (0..self.n_open)
                            .max_by(|&j1, &j2| {
                                crate::linalg::dot(v_ref.as_ref(), evm.eigen_vecs.col(j1))
                                    .abs()
                                    .total_cmp(
                                        &crate::linalg::dot(v_ref.as_ref(), evm.eigen_vecs.col(j2))
                                            .abs(),
                                    )
                            })
                            .unwrap_or(0);
                        let fm = wrap_half(mid + evm.eigen_mus[j_mid]);
                        let mut v_m = evm.eigen_vecs.col(j_mid).to_owned();
                        if crate::linalg::dot(v_ref.as_ref(), v_m.as_ref()) < 0.0 {
                            v_m = -v_m;
                        }
                        if fm.abs() < 1.0e-12 || (b - a).abs() < 1.0e-10 {
                            a = mid;
                            b = mid;
                            v_a = v_m.clone();
                            v_b = v_m;
                            break;
                        }
                        if fa * fm <= 0.0 {
                            b = mid;
                            v_b = v_m;
                        } else {
                            a = mid;
                            fa = fm;
                            v_a = v_m;
                        }
                    }
                    if !converged {
                        continue;
                    }
                    let nu_root = 0.5 * (a + b);
                    let Some(ev_root) = eval_at_nu(nu_root) else {
                        continue;
                    };
                    let v_ref = &v_a + &v_b;
                    let j_root = (0..self.n_open)
                        .max_by(|&j1, &j2| {
                            crate::linalg::dot(v_ref.as_ref(), ev_root.eigen_vecs.col(j1))
                                .abs()
                                .total_cmp(
                                    &crate::linalg::dot(v_ref.as_ref(), ev_root.eigen_vecs.col(j2))
                                        .abs(),
                                )
                        })
                        .unwrap_or(0);
                    if wrap_half(nu_root + ev_root.eigen_mus[j_root]).abs() >= 1.0e-6 {
                        continue;
                    }

                    let mu_mod1 = wrap_half(-nu_root);
                    let mut z_open = Vec::with_capacity(self.n_open);
                    let mut weights = Vec::with_capacity(self.n_open);
                    for row in 0..self.n_open {
                        let z = ev_root.eigen_vecs[(row, j_root)];
                        z_open.push(z);
                        weights.push(z * z);
                    }

                    // Deduplicate only when both `nu` AND eigenchannel eigenvector match,
                    // preserving near-degenerate orthogonal doublets (e.g. `1F3 / 3F3`).
                    let is_dup = levels.iter().zip(level_z_vecs.iter()).any(|(lv, z_lv)| {
                        if (lv.nu - nu_root).abs() >= 1.0e-4 {
                            return false;
                        }
                        let ov: f64 = z_lv.iter().zip(z_open.iter()).map(|(x, y)| x * y).sum();
                        ov.abs() > 0.5
                    });
                    if !is_dup {
                        let (open_frac, closed_frac, ls_s, ls_t, gj) =
                            self.eval_bound_observables(nu_root, &z_open);
                        levels.push(AbInitioDivalentLevel {
                            nu: nu_root,
                            mu_mod1,
                            binding_au: 0.5 / (nu_root * nu_root),
                            open_weights: weights,
                            open_channel_fraction: open_frac,
                            closed_channel_fraction: closed_frac,
                            ls_singlet_weight: ls_s,
                            ls_triplet_weight: ls_t,
                            lande_gj: gj,
                        });
                        level_z_vecs.push(z_open);
                    }
                }
            }
            prev_nu = cur_nu;
            prev_ev = cur_ev;
        }
        levels.sort_by(|a, b| a.nu.total_cmp(&b.nu));
        levels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noninteracting_bloch_mqdt_matches_exact_1e_dirac_bloch_to_1e_12() {
        // Exact mathematical oracle: with `V_12 = 0` and `Sigma_1 = 0`, the multi-channel
        // 2-electron Dirac-Bloch R-matrix + Chebyshev Buttle completion MUST equal the exact
        // 1-electron Dirac-Bloch R-matrix `0.5 * u^T (H_Bloch - eps S)^{-1} u` on BOTH
        // single-channel `0+` (`s1/2`) AND multi-channel `1-` (`p1/2, p3/2`, zero off-diagonal),
        // including smoothly across removable `ci_dhf_e` poles!
        let ci_cfg = DivalentCiConfig {
            l_ci: 2,
            n_orb_per_kappa: 8,
            n_orb_high_l: 4,
            include_sigma1: false,
            include_sigma2: false,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ws = DivalentBlochMqdtWorkspace::build(2, Some(4), 16.0, ci_cfg);

        // 1. Single-channel `0+` (`s1/2`)
        let sec0 = ws.build_sector_with_options(0, 0, &[-1], false, false);
        assert_eq!(sec0.n_open, 1);
        let e_t = sec0.threshold0_au;
        let eval_1e_lu = |kap: i32, eps: f64| -> f64 {
            let bas = &ws.df_bloch.bases[&kap];
            let h_b = &ws.df_bloch.fock_mats[&kap];
            let u_vec = crate::linalg::col_from_slice(&ws.u_r0_map[&kap]);
            let l_mat = crate::linalg::cholesky_lower(&bas.overlap).unwrap();
            let eye = Mat::<f64>::identity(bas.n_dim, bas.n_dim);
            let l_inv = crate::linalg::solve_lower_triangular_mat(&l_mat, &eye).unwrap();
            let mut m = crate::linalg::matmul_tr_b(&crate::linalg::matmul(&l_inv, h_b), &l_inv);
            for i in 0..m.nrows() {
                m[(i, i)] -= eps;
            }
            let u_o = crate::linalg::matvec(&l_inv, &u_vec);
            let x = crate::linalg::lu_solve_vec(&m, &u_o).unwrap();
            0.5 * crate::linalg::dot(u_o.as_ref(), x.as_ref())
        };
        let eval_1e_spec = |kap: i32, eps: f64| -> f64 {
            let bas = &ws.df_bloch.bases[&kap];
            let h_b = &ws.df_bloch.fock_mats[&kap];
            let u_vec = crate::linalg::col_from_slice(&ws.u_r0_map[&kap]);
            let (evals, evecs) = bas.solve_eigen(h_b);
            let mut acc = 0.0;
            for (m, &em) in evals.iter().enumerate() {
                let um = crate::linalg::dot(u_vec.as_ref(), evecs.col(m));
                acc += 0.5 * um * um / (em - eps);
            }
            acc
        };
        for &eps in &[-0.05_f64, -0.04, -0.012, -0.001] {
            let r_2e = sec0.eval_r_rel_matrix(e_t + eps, true)[(0, 0)];
            let r_spec = eval_1e_spec(-1, eps);
            let r_lu = eval_1e_lu(-1, eps);
            let rel_spec = (r_2e - r_spec).abs() / (1.0 + r_spec.abs());
            let rel_lu = (r_2e - r_lu).abs() / (1.0 + r_lu.abs());
            assert!(
                rel_spec < 5.0e-12,
                "V12=0 0+ spectral mismatch at eps={eps}: 2e={r_2e:.14} vs spec={r_spec:.14} (rel={rel_spec:.3e})"
            );
            // Independent LU check: `||H_Dirac|| ~ 10^6` gives `~1e-10` LU conditioning near poles.
            assert!(
                rel_lu < 1.0e-8,
                "V12=0 0+ LU mismatch at eps={eps}: 2e={r_2e:.14} vs lu={r_lu:.14} (rel={rel_lu:.3e})"
            );
        }

        // 2. Multi-channel `1-` (`p1/2` and `p3/2` open channels)
        let sec1m = ws.build_sector_with_options(1, 1, &[-1], false, false);
        assert_eq!(sec1m.n_open, 2);
        for &eps in &[-0.04_f64, -0.012, -0.001] {
            let r_mat = sec1m.eval_r_rel_matrix(e_t + eps, true);
            for a in 0..2 {
                let kap = sec1m.channels[a].outer_kappa;
                let r_spec = eval_1e_spec(kap, eps);
                let r_lu = eval_1e_lu(kap, eps);
                let rel_spec = (r_mat[(a, a)] - r_spec).abs() / (1.0 + r_spec.abs());
                let rel_lu = (r_mat[(a, a)] - r_lu).abs() / (1.0 + r_lu.abs());
                assert!(
                    rel_spec < 5.0e-12 && rel_lu < 1.0e-8,
                    "V12=0 1- diag[{a}] (kap={kap}) mismatch at eps={eps}: rel_spec={rel_spec:.3e}, rel_lu={rel_lu:.3e}"
                );
            }
            assert!(
                r_mat[(0, 1)].abs() < 1.0e-13 && r_mat[(1, 0)].abs() < 1.0e-13,
                "V12=0 1- off-diagonal not zero at eps={eps}: {:.3e}",
                r_mat[(0, 1)]
            );
        }

        // 3. Verify exact C^infty Buttle evaluation directly across a removable `ci_dhf_e` pole
        let e_pole = sec0.buttle_data[0]
            .ci_dhf_e
            .iter()
            .copied()
            .find(|&eb| (-0.60..=0.05).contains(&eb))
            .expect("expected a DHF Bloch pole inside valence energy range");
        let b_m = sec0.buttle_correction(0, e_pole - 1.0e-5);
        let b_0 = sec0.buttle_correction(0, e_pole);
        let b_p = sec0.buttle_correction(0, e_pole + 1.0e-5);
        let interp_err = (b_0 - 0.5 * (b_m + b_p)).abs();
        assert!(
            b_0.is_finite() && interp_err < 1.0e-10,
            "Buttle correction not smooth at removable pole e={e_pole:.6}: b_m={b_m:.9}, b_0={b_0:.9}, b_p={b_p:.9}"
        );
    }

    #[test]
    fn helium_ab_initio_bloch_mqdt_quantum_defects_oracle() {
        // Exact interacting two-electron Bloch MQDT oracle on He (`Z = 2, n_core = 0`):
        // reproduces experimental He Rydberg quantum defects (`1S0 = 0.1397`, `3S1 = 0.2967`,
        // `3P = 0.0684`, `1P1 = -0.0121`) directly at `n = 30`, verifies exact inner-sphere
        // two-electron Landé `g_J` on `1-` & `2+`, near-degenerate `3-` (`1F3/3F3`) doublet
        // preservation, and `nu_min <= 0` domain clamping.
        let ci_cfg = DivalentCiConfig {
            l_ci: 3,
            n_orb_per_kappa: 12,
            n_orb_high_l: 6,
            include_sigma1: false,
            include_sigma2: false,
            include_l_extrap_sigma1: false,
            ..DivalentCiConfig::default()
        };
        let ws = DivalentBlochMqdtWorkspace::build(2, Some(4), 18.0, ci_cfg);
        let targets = [-1, 1, -2];
        let e30 = -0.5 / (30.0 * 30.0);

        let sec_1s0 = ws.build_sector(0, 0, &targets);
        let ev_1s0 = sec_1s0.eval_open_mqdt(sec_1s0.threshold0_au + e30).unwrap();

        let sec_3s1 = ws.build_sector(1, 0, &targets);
        let ev_3s1 = sec_3s1.eval_open_mqdt(sec_3s1.threshold0_au + e30).unwrap();

        let sec_3p0 = ws.build_sector(0, 1, &targets);
        let ev_3p0 = sec_3p0.eval_open_mqdt(sec_3p0.threshold0_au + e30).unwrap();

        let sec_p1 = ws.build_sector(1, 1, &targets);
        let ev_p1 = sec_p1.eval_open_mqdt(sec_p1.threshold0_au + e30).unwrap();

        let sec_d2 = ws.build_sector(2, 0, &targets);
        let sec_f3 = ws.build_sector(3, 1, &targets);

        let mu_1s0 = ev_1s0.eigen_mus[0];
        let mu_3s1 = ev_3s1.eigen_mus[0];
        let mu_3p0 = ev_3p0.eigen_mus[0];
        let mu_3p1 = ev_p1.eigen_mus[0];
        let mu_1p1 = ev_p1.eigen_mus[1];

        eprintln!(
            "He Bloch-MQDT (r0=18, n=30, alpha_d_He+={:.4}, asym_1+={:.2e}, asym_1-={:.2e}): 1S0={mu_1s0:+.5} (exp +0.1397) | 3S1={mu_3s1:+.5} (exp +0.2967) | 3P0={mu_3p0:+.5} 3P1={mu_3p1:+.5} (exp +0.0684) | 1P1={mu_1p1:+.5} (exp -0.0121)",
            ws.alpha_d_ion_au, ev_3s1.k_asymmetry, ev_p1.k_asymmetry
        );
        // Verify exact pre-symmetrization reciprocity of 2x2 K_raw on BOTH `1-` (p1/2, p3/2) AND `1+` (s1/2, d3/2)
        assert!(ev_p1.k_asymmetry < 1.0e-8, "He 1- K_raw asymmetry = {:.3e}", ev_p1.k_asymmetry);
        assert!(
            ev_3s1.k_asymmetry < 1.0e-8,
            "He 1+ (l=0,2) K_raw asymmetry = {:.3e}",
            ev_3s1.k_asymmetry
        );
        assert!((ws.alpha_d_ion_au - 0.28125).abs() < 0.002, "He+ alpha_d = {}", ws.alpha_d_ion_au);
        assert!((mu_1s0 - 0.1397).abs() < 0.008, "He 1S0 mu={mu_1s0:+.5} vs +0.1397");
        assert!((mu_3s1 - 0.2967).abs() < 0.005, "He 3S1 mu={mu_3s1:+.5} vs +0.2967");
        assert!((mu_3p0 - 0.0684).abs() < 0.005, "He 3P0 mu={mu_3p0:+.5} vs +0.0684");
        assert!((mu_3p1 - 0.0684).abs() < 0.005, "He 3P1 mu={mu_3p1:+.5} vs +0.0684");
        assert!((mu_1p1 - (-0.0121)).abs() < 0.005, "He 1P1 mu={mu_1p1:+.5} vs -0.0121");

        // Verify exact inner-sphere `ci_spin_triples` Landé `g_J` on compact He `1-` (1s2p 3P1/1P1)
        // AND on inner-sphere-dominated bound He `2+` (`1s 3d / 1s 4d 3D2 & 1D2`) where Bloch boundary
        // matching cancels the `kappa/r0` box splitting and restores pure `LS` `g_J = 1.16705 / 1.00000`!
        let gj_ci_3p1 =
            1.0 + (G_S - 1.0) * sec_p1.inner_spin_expectation(&sec_p1.ci_eigvecs.col(0).to_owned());
        let gj_ci_1p1 =
            1.0 + (G_S - 1.0) * sec_p1.inner_spin_expectation(&sec_p1.ci_eigvecs.col(1).to_owned());
        assert!(
            (gj_ci_3p1 - 1.50116).abs() < 1.0e-3 && (gj_ci_1p1 - 1.0).abs() < 1.0e-3,
            "He inner-sphere 1- CI Lande g_J mismatch: 3P1={gj_ci_3p1:.6}, 1P1={gj_ci_1p1:.6}"
        );
        let he_d2_low = sec_d2.find_bound_levels(2.8, 4.5, 0.04);
        let n_d2_singlet = he_d2_low.iter().filter(|lv| (lv.lande_gj - 1.0).abs() < 0.005).count();
        let n_d2_triplet =
            he_d2_low.iter().filter(|lv| (lv.lande_gj - 1.16705).abs() < 0.005).count();
        assert_eq!(
            (he_d2_low.len(), n_d2_singlet, n_d2_triplet),
            (4, 2, 2),
            "He low-n 2+ (3D2/1D2, inner-sphere dominated) Lande g_J mismatch: {:?}",
            he_d2_low
                .iter()
                .map(|lv| (lv.nu, lv.open_channel_fraction, lv.lande_gj))
                .collect::<Vec<_>>()
        );

        // Verify exact `jj -> LS` singlet/triplet recoupling sign and Landé `g_J` on He `1-` (`3P1 / 1P1`)!
        let z_3p1 = [ev_p1.eigen_vecs[(0, 0)], ev_p1.eigen_vecs[(1, 0)]];
        let z_1p1 = [ev_p1.eigen_vecs[(0, 1)], ev_p1.eigen_vecs[(1, 1)]];
        let (s_3p1, t_3p1, gj_3p1) = sec_p1.open_channel_ls_projection(&z_3p1);
        let (s_1p1, t_1p1, gj_1p1) = sec_p1.open_channel_ls_projection(&z_1p1);
        assert!(
            t_3p1 > 0.999 && s_3p1 < 0.001 && (gj_3p1 - 1.50116).abs() < 0.002,
            "He 3P1 LS projection wrong: S={s_3p1:.5}, T={t_3p1:.5}, g_J={gj_3p1:.5}"
        );
        assert!(
            s_1p1 > 0.999 && t_1p1 < 0.001 && (gj_1p1 - 1.0).abs() < 0.002,
            "He 1P1 LS projection wrong: S={s_1p1:.5}, T={t_1p1:.5}, g_J={gj_1p1:.5}"
        );

        // Exercise Lu-Fano bound-level finder `find_bound_levels` + exact channel normalization on He `1S0` & `1-`
        let he_levels = sec_1s0.find_bound_levels(9.0, 12.0, 0.05);
        assert_eq!(
            he_levels.len(),
            3,
            "Expected 3 He 1S0 levels in nu=[9, 12], got {}",
            he_levels.len()
        );
        for (idx, lv) in he_levels.iter().enumerate() {
            let expected_nu = (10 + idx) as f64 - 0.1397;
            assert!(
                (lv.nu - expected_nu).abs() < 0.01,
                "He 1S0 level {idx}: nu={:.5} vs {expected_nu:.5}",
                lv.nu
            );
            assert!((lv.open_weights[0] - 1.0).abs() < 1.0e-12);
            assert!(
                lv.open_channel_fraction > 0.998 && lv.closed_channel_fraction < 0.002,
                "He 1S0 open_frac={:.5}",
                lv.open_channel_fraction
            );
            assert!(lv.ls_singlet_weight > 0.9999 && lv.lande_gj.abs() < 1.0e-12);
        }
        let he_p1 = sec_p1.find_bound_levels(9.5, 11.5, 0.05);
        assert!(he_p1.len() >= 4, "Expected >=4 He 1- (3P1, 1P1) levels in [9.5, 11.5]");
        for lv in &he_p1 {
            assert!(
                lv.open_channel_fraction > 0.995,
                "He 1- open_frac={:.5} at nu={:.4}",
                lv.open_channel_fraction,
                lv.nu
            );
            assert!(
                (lv.lande_gj - 1.0).abs() < 0.01 || (lv.lande_gj - 1.50116).abs() < 0.01,
                "He 1- unexpected Lande g_J={:.5}",
                lv.lande_gj
            );
        }

        // Verify near-degenerate orthogonal doublet preservation on He `3-` (`10F3 / 11F3`, splitting < 1e-3):
        // in He `1s nf`, relativistic fine structure exceeds tiny `f`-wave exchange so both doublets sit in
        // intermediate/`jj` coupling (`g_J ~ 1.048, 1.035`), obeying the exact Zeeman trace rule
        // `g_J(a) + g_J(b) = g(1F3) + g(3F3) = 2 + (G_S - 1) / 12 = 2.08353`.
        let he_f3 = sec_f3.find_bound_levels(9.5, 11.5, 0.05);
        assert_eq!(
            he_f3.len(),
            4,
            "Expected 4 He 3- (10F3/11F3 near-degenerate doublets) in [9.5, 11.5], got {}",
            he_f3.len()
        );
        let expected_trace = 2.0 + (G_S - 1.0) / 12.0;
        for pair in he_f3.as_chunks::<2>().0 {
            let split = (pair[1].nu - pair[0].nu).abs();
            let trace = pair[0].lande_gj + pair[1].lande_gj;
            assert!(
                split < 2.0e-3 && (trace - expected_trace).abs() < 2.0e-3,
                "He 3- doublet mismatch: split={split:.5}, g_J=({:.5}, {:.5}), trace={trace:.5} vs {expected_trace:.5}",
                pair[0].lande_gj,
                pair[1].lande_gj
            );
        }

        // Verify `nu_min <= 0.0` safe clamping inside `find_bound_levels` (no NaN or panic)
        let clamped = sec_1s0.find_bound_levels(-1.0, 5.5, 0.05);
        assert!(
            clamped.len() >= 2 && clamped.iter().all(|lv| lv.nu >= 2.6 && lv.nu.is_finite()),
            "find_bound_levels failed safe clamping for nu_min=-1.0: got {} levels",
            clamped.len()
        );
    }

    #[test]
    fn be9_core_correlated_bloch_mqdt_and_branch_wrap_test() {
        // Fast non-ignored core-correlated (`1s^2` core, `Sigma_1^(inf) + Sigma_2^(RPA)`) Bloch-MQDT
        // verification on `9Be` (`Z = 4`). Also exercises `find_bound_levels` right at the
        // `mu = +-0.5` branch cut (`9Be 3S1` has `mu ~ +-0.50`!).
        let ci_cfg = DivalentCiConfig {
            l_ci: 2,
            n_orb_per_kappa: 10,
            n_orb_high_l: 6,
            include_sigma1: true,
            include_sigma2: true,
            include_l_extrap_sigma1: true,
            ..DivalentCiConfig::default()
        };
        let targets = DivalentBlochMqdtWorkspace::default_target_kappas(4);
        let ws = DivalentBlochMqdtWorkspace::build(4, Some(9), 20.0, ci_cfg);
        assert!(
            (ws.alpha_d_ion_au - 24.49).abs() / 24.49 < 0.04,
            "9Be+ alpha_d = {:.3} vs 24.49",
            ws.alpha_d_ion_au
        );

        let e30 = -0.5 / (30.0 * 30.0);
        let sec_0p = ws.build_sector(0, 0, targets);
        let sec_1p = ws.build_sector(1, 0, targets);
        let sec_1m = ws.build_sector(1, 1, targets);
        let ev_0p = sec_0p.eval_open_mqdt(sec_0p.threshold0_au + e30).unwrap();
        let ev_1p = sec_1p.eval_open_mqdt(sec_1p.threshold0_au + e30).unwrap();
        let ev_1m = sec_1m.eval_open_mqdt(sec_1m.threshold0_au + e30).unwrap();
        assert!(ev_1p.k_asymmetry < 1.0e-6, "9Be 1+ asym={:.3e}", ev_1p.k_asymmetry);
        assert!(ev_1m.k_asymmetry < 1.0e-6, "9Be 1- asym={:.3e}", ev_1m.k_asymmetry);
        assert!(
            ev_0p.eigen_mus[0].is_finite()
                && ev_1p.eigen_mus.len() == 2
                && ev_1m.eigen_mus.len() == 2
        );

        // `9Be 1+` has `3S1` near `mu ~ +-0.5` and `3D1` near `mu ~ +0.03`: verify `find_bound_levels`
        // finds BOTH `3S1` and `3D1` cleanly across `nu in [8.2, 11.2]` (6 bound levels, 3 per series)
        // with zero missed levels across any `mu = +0.5 <-> -0.5` branch wrap!
        let levels_1p = sec_1p.find_bound_levels(8.2, 11.2, 0.04);
        assert_eq!(
            levels_1p.len(),
            6,
            "Expected 6 bound levels (3x 3S1 + 3x 3D1) in 9Be 1+ nu=[8.2, 11.2], got {}: {:?}",
            levels_1p.len(),
            levels_1p.iter().map(|lv| (lv.nu, lv.mu_mod1, lv.lande_gj)).collect::<Vec<_>>()
        );
        for lv in &levels_1p {
            assert!(lv.open_channel_fraction > 0.90 && lv.lande_gj.is_finite());
        }
    }

    #[test]
    #[ignore = "heavy divalent multi-channel Bloch MQDT benchmark for 88Sr and 174Yb"]
    fn sr88_and_yb174_ab_initio_bloch_mqdt_rydberg_benchmark() {
        // Pure ab initio multi-channel Dirac-Bloch MQDT benchmark on `88Sr` (`5s, 4d3/2, 4d5/2,
        // 5p1/2, 5p3/2` coupled channels) and `174Yb` (`6s, 5d3/2, 5d5/2, 6p1/2, 6p3/2`)
        // comparing fast `Sigma^(inf)` and `CBS-EA-CCSD(T)`-calibrated target tiers directly
        // against Vaillant 2024 (`atoms/88Sr.json`) and Peper 2025 / Lehec 2018!
        use crate::atoms::load_atom;
        use crate::constants::HA_TO_CM;
        use crate::divalent::DivalentAtom;

        for &(name, z, a, targets, cbs_opt) in &[
            ("88Sr (Sigma^inf)", 38u32, 88u32, &[-1i32, 2, -3, 1, -2][..], None),
            (
                "88Sr (CBS-EA-CCSD(T))",
                38u32,
                88u32,
                &[-1i32, 2, -3, 1, -2][..],
                Some(BlochQdtCbsConfig { l_cc: 4, n_virt_cc: 16 }),
            ),
            ("174Yb (Sigma^inf)", 70u32, 174u32, &[-1i32, 2, -3, 1, -2][..], None),
            (
                "174Yb (CBS-EA-CCSD(T))",
                70u32,
                174u32,
                &[-1i32, 2, -3, 1, -2][..],
                Some(BlochQdtCbsConfig { l_cc: 4, n_virt_cc: 16 }),
            ),
        ] {
            let t0 = std::time::Instant::now();
            let ci_cfg = DivalentCiConfig {
                l_ci: 3,
                n_orb_per_kappa: 12,
                n_orb_high_l: 8,
                ..DivalentCiConfig::default()
            };
            let ws = DivalentBlochMqdtWorkspace::build_with_cbs_targets(
                z,
                Some(a),
                24.0,
                ci_cfg,
                targets,
                cbs_opt,
            );
            let atom_key = if z == 38 { "88Sr" } else { "174Yb" };
            let div_ref = DivalentAtom::new(load_atom(atom_key).unwrap()).unwrap();

            let e40 = -0.5 / (40.0 * 40.0);
            let sec_0p = ws.build_sector(0, 0, targets);
            let sec_1p = ws.build_sector(1, 0, targets);
            let sec_0m = ws.build_sector(0, 1, targets);
            let sec_1m = ws.build_sector(1, 1, targets);
            let sec_2p = ws.build_sector(2, 0, targets);
            let dt = t0.elapsed().as_secs_f64();

            let ev_0p = sec_0p.eval_open_mqdt(sec_0p.threshold0_au + e40).unwrap();
            let ev_1p = sec_1p.eval_open_mqdt(sec_1p.threshold0_au + e40).unwrap();
            let ev_0m = sec_0m.eval_open_mqdt(sec_0m.threshold0_au + e40).unwrap();
            let ev_1m = sec_1m.eval_open_mqdt(sec_1m.threshold0_au + e40).unwrap();
            let ev_2p = sec_2p.eval_open_mqdt(sec_2p.threshold0_au + e40).unwrap();

            let ref_mu = |n: usize, l: usize, s: usize, j: f64| -> f64 {
                div_ref.level(n, l, s, j).map(|lv| wrap_half(lv.quantum_defect)).unwrap_or(f64::NAN)
            };

            let e_s = ws.ci.target_orbital(-1).unwrap().energy_au;
            let e_d3 = ws.ci.target_orbital(2).unwrap().energy_au;
            let e_d5 = ws.ci.target_orbital(-3).unwrap().energy_au;
            let e_p1 = ws.ci.target_orbital(1).unwrap().energy_au;
            let e_p3 = ws.ci.target_orbital(-2).unwrap().energy_au;

            eprintln!(
                "\n=== {name} (Z={z}) PURE AB INITIO BLOCH-MQDT ({dt:.1}s, alpha_d_core={:.2}, alpha_d_ion+={:.2} a0^3, asym_1+={:.2e}, asym_2+={:.2e}) ===",
                ws.alpha_d_core_au, ws.alpha_d_ion_au, ev_1p.k_asymmetry, ev_2p.k_asymmetry
            );
            eprintln!(
                "  Ion+ thresholds rel. to ns1/2 (cm^-1): d3/2={:.1} d5/2={:.1} p1/2={:.1} p3/2={:.1} | cbs_targets={}",
                (e_d3 - e_s) * HA_TO_CM,
                (e_d5 - e_s) * HA_TO_CM,
                (e_p1 - e_s) * HA_TO_CM,
                (e_p3 - e_s) * HA_TO_CM,
                ws.ci.cfg.target_energies_override.len(),
            );
            eprintln!(
                "  n=40 mod-1 defects: 1S0={:+.4} (ref {:+.4}) | 3S1/3D1={:+.4}/{:+.4} (ref 3S1 {:+.4}) | 3P0={:+.4} (ref {:+.4}) | 3P1/1P1={:+.4}/{:+.4} (ref {:+.4}/{:+.4}) | 1D2/3D2={:+.4}/{:+.4} (ref {:+.4}/{:+.4})",
                ev_0p.eigen_mus[0],
                ref_mu(40, 0, 0, 0.0),
                ev_1p.eigen_mus[0],
                ev_1p.eigen_mus.get(1).copied().unwrap_or(0.0),
                ref_mu(40, 0, 1, 1.0),
                ev_0m.eigen_mus[0],
                ref_mu(40, 1, 1, 0.0),
                ev_1m.eigen_mus[0],
                ev_1m.eigen_mus[1],
                ref_mu(40, 1, 1, 1.0),
                ref_mu(40, 1, 0, 1.0),
                ev_2p.eigen_mus[0],
                ev_2p.eigen_mus[1],
                ref_mu(40, 2, 0, 2.0),
                ref_mu(40, 2, 1, 2.0),
            );
            assert!(
                ev_1p.k_asymmetry < 1.0e-5,
                "{name} 1+ K_raw asymmetry {:.3e}",
                ev_1p.k_asymmetry
            );
            assert!(
                ev_2p.k_asymmetry < 1.0e-5,
                "{name} 2+ K_raw asymmetry {:.3e}",
                ev_2p.k_asymmetry
            );

            if z == 38 {
                assert!(
                    (ws.alpha_d_ion_au - 91.3).abs() / 91.3 < 0.03,
                    "{name} alpha_d_ion+ = {:.2} vs 91.3",
                    ws.alpha_d_ion_au
                );
                assert!(
                    wrap_half(ev_0p.eigen_mus[0] - ref_mu(40, 0, 0, 0.0)).abs() < 0.01,
                    "{name} 1S0 error too large"
                );
                assert!(
                    wrap_half(ev_1p.eigen_mus[0] - ref_mu(40, 0, 1, 1.0)).abs() < 0.01,
                    "{name} 3S1 error too large"
                );
                assert!(
                    wrap_half(ev_0m.eigen_mus[0] - ref_mu(40, 1, 1, 0.0)).abs() < 0.01,
                    "{name} 3P0 error too large"
                );
                assert!(
                    wrap_half(ev_1m.eigen_mus[0] - ref_mu(40, 1, 1, 1.0)).abs() < 0.01,
                    "{name} 3P1 error too large"
                );
            } else {
                assert!(
                    (ws.alpha_d_ion_au - 62.0).abs() / 62.0 < 0.05,
                    "{name} alpha_d_ion+ = {:.2} vs 62.0",
                    ws.alpha_d_ion_au
                );
                // Compare against Lehec 2018 / Peper 2025 high-n experimental defects (`1S0=+0.278`,
                // `3S1=+0.438..+0.466`, `1D2=-0.288`, `3D2=-0.252`)
                assert!(
                    wrap_half(ev_0p.eigen_mus[0] - 0.2783).abs() < 0.05,
                    "{name} 1S0 mu={:+.4} vs +0.2783",
                    ev_0p.eigen_mus[0]
                );
                assert!(
                    wrap_half(ev_1p.eigen_mus[0] - 0.438).abs() < 0.05,
                    "{name} 3S1 mu={:+.4} vs +0.438",
                    ev_1p.eigen_mus[0]
                );
                assert!(
                    wrap_half(ev_2p.eigen_mus[0] - ref_mu(40, 2, 0, 2.0)).abs() < 0.04,
                    "{name} 1D2 mu={:+.4} vs {:+.4}",
                    ev_2p.eigen_mus[0],
                    ref_mu(40, 2, 0, 2.0)
                );
            }

            if name == "88Sr (CBS-EA-CCSD(T))" {
                eprintln!("  88Sr 2+ (1D2/3D2) ab initio eigen_mus vs nu (10..40):");
                for &nu_s in &[10.5_f64, 12.5, 14.5, 16.5, 20.5, 25.5, 30.5, 40.0] {
                    let ev =
                        sec_2p.eval_open_mqdt(sec_2p.threshold0_au - 0.5 / (nu_s * nu_s)).unwrap();
                    eprintln!(
                        "    nu={nu_s:5.1}: mu = [{:+.4}, {:+.4}]",
                        ev.eigen_mus[0], ev.eigen_mus[1]
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "heavy 88Sr l_ci=4 / l_cc=5 convergence, r0-plateau, and 4d6s perturber benchmark"]
    fn sr88_lci4_lcc5_convergence_and_perturber_benchmark() {
        use crate::atoms::load_atom;
        use crate::constants::HA_TO_CM;
        use crate::divalent::DivalentAtom;

        let div_ref = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
        let ref_mu = |n: usize, l: usize, s: usize, j: f64| -> f64 {
            div_ref.level(n, l, s, j).map(|lv| wrap_half(lv.quantum_defect)).unwrap_or(f64::NAN)
        };
        let targets = DivalentBlochMqdtWorkspace::default_target_kappas(38);
        let e40 = -0.5 / (40.0 * 40.0);

        // 1. Reaction-sphere `r0` plateau stability check (`r0 = 20` vs `r0 = 24`, fast Sigma^inf)
        let mut s_mus = Vec::new();
        for &r0 in &[20.0_f64, 24.0] {
            let ci_cfg = DivalentCiConfig {
                l_ci: 3,
                n_orb_per_kappa: 12,
                n_orb_high_l: 8,
                ..DivalentCiConfig::default()
            };
            let ws = DivalentBlochMqdtWorkspace::build(38, Some(88), r0, ci_cfg);
            let sec_0p = ws.build_sector(0, 0, targets);
            let sec_0m = ws.build_sector(0, 1, targets);
            let m_1s0 = sec_0p.eval_open_mqdt(sec_0p.threshold0_au + e40).unwrap().eigen_mus[0];
            let m_3p0 = sec_0m.eval_open_mqdt(sec_0m.threshold0_au + e40).unwrap().eigen_mus[0];
            eprintln!("  [88Sr r0={r0:.0} plateau] 1S0={m_1s0:+.5}, 3P0={m_3p0:+.5}");
            s_mus.push((m_1s0, m_3p0));
        }
        assert!(
            wrap_half(s_mus[0].0 - s_mus[1].0).abs() < 0.012
                && wrap_half(s_mus[0].1 - s_mus[1].1).abs() < 0.012,
            "88Sr r0=20 vs r0=24 plateau drift exceeded 0.012: {:?}",
            s_mus
        );

        // 2. High-accuracy `l_ci = 4, l_cc = 5` test on 88Sr (testing g-wave correlation + Sr+ 4d l_cc=5)
        let t0 = std::time::Instant::now();
        let ci_cfg = DivalentCiConfig {
            l_ci: 4,
            n_orb_per_kappa: 12,
            n_orb_high_l: 8,
            ..DivalentCiConfig::default()
        };
        let ws = DivalentBlochMqdtWorkspace::build_with_cbs_targets(
            38,
            Some(88),
            24.0,
            ci_cfg,
            targets,
            Some(BlochQdtCbsConfig { l_cc: 5, n_virt_cc: 16 }),
        );
        let secs = ws.build_standard_sectors(targets);
        let dt = t0.elapsed().as_secs_f64();

        let e_s = ws.ci.target_orbital(-1).unwrap().energy_au;
        let e_d3 = ws.ci.target_orbital(2).unwrap().energy_au;
        let e_d5 = ws.ci.target_orbital(-3).unwrap().energy_au;
        let e_p1 = ws.ci.target_orbital(1).unwrap().energy_au;
        let e_p3 = ws.ci.target_orbital(-2).unwrap().energy_au;

        eprintln!(
            "\n=== 88Sr HIGH-ACCURACY (l_ci=4, l_cc=5, {dt:.1}s, alpha_d_ion+={:.2}) ===",
            ws.alpha_d_ion_au
        );
        eprintln!(
            "  Sr+ thresholds (cm^-1): d3/2={:.1} (14555.9) d5/2={:.1} (14836.2) p1/2={:.1} (23715.2) p3/2={:.1} (24516.6)",
            (e_d3 - e_s) * HA_TO_CM,
            (e_d5 - e_s) * HA_TO_CM,
            (e_p1 - e_s) * HA_TO_CM,
            (e_p3 - e_s) * HA_TO_CM,
        );
        let mut evs = BTreeMap::new();
        for &lbl in &["0+", "1+", "0-", "1-", "2-", "2+", "3+", "3-"] {
            let sec = &secs[lbl];
            let ev = sec.eval_open_mqdt(sec.threshold0_au + e40).unwrap();
            eprintln!(
                "  sector {lbl:2}: n=40 eigen_mus={:+.4?} (asym={:.2e})",
                ev.eigen_mus, ev.k_asymmetry
            );
            assert!(ev.k_asymmetry < 1.0e-5, "88Sr {lbl} K_raw asymmetry = {:.3e}", ev.k_asymmetry);
            evs.insert(lbl, ev);
        }
        eprintln!(
            "  Vaillant 2024 refs (n=40): 1S0={:+.4} 3S1={:+.4} 3P0={:+.4} 3P1={:+.4} 1P1={:+.4} 3P2={:+.4} 3D1={:+.4} 1D2={:+.4} 3D2={:+.4} 3D3={:+.4} 1F3={:+.4}",
            ref_mu(40, 0, 0, 0.0),
            ref_mu(40, 0, 1, 1.0),
            ref_mu(40, 1, 1, 0.0),
            ref_mu(40, 1, 1, 1.0),
            ref_mu(40, 1, 0, 1.0),
            ref_mu(40, 1, 1, 2.0),
            ref_mu(40, 2, 1, 1.0),
            ref_mu(40, 2, 0, 2.0),
            ref_mu(40, 2, 1, 2.0),
            ref_mu(40, 2, 1, 3.0),
            ref_mu(40, 3, 0, 3.0),
        );
        assert!((ws.alpha_d_ion_au - 91.3).abs() / 91.3 < 0.03);
        assert!(wrap_half(evs["0+"].eigen_mus[0] - ref_mu(40, 0, 0, 0.0)).abs() < 0.01);
        assert!(wrap_half(evs["1+"].eigen_mus[0] - ref_mu(40, 0, 1, 1.0)).abs() < 0.01);
        assert!(wrap_half(evs["0-"].eigen_mus[0] - ref_mu(40, 1, 1, 0.0)).abs() < 0.01);
        assert!(wrap_half(evs["1-"].eigen_mus[0] - ref_mu(40, 1, 1, 1.0)).abs() < 0.01);
        assert!(wrap_half(evs["2-"].eigen_mus[1] - ref_mu(40, 1, 1, 2.0)).abs() < 0.01);
        assert!(wrap_half(evs["3-"].eigen_mus[0] - ref_mu(40, 3, 0, 3.0)).abs() < 0.015);

        // Inspect 2+ (1D2/3D2) perturbed Lu-Fano ladder with LS mixing, closed-channel fraction & Landé g_J
        let d2_levels = secs["2+"].find_bound_levels(9.0, 24.0, 0.025);
        let max_closed =
            d2_levels.iter().map(|lv| lv.closed_channel_fraction).fold(0.0_f64, f64::max);
        let min_gj = d2_levels.iter().map(|lv| lv.lande_gj).fold(f64::INFINITY, f64::min);
        let max_gj = d2_levels.iter().map(|lv| lv.lande_gj).fold(f64::NEG_INFINITY, f64::max);
        eprintln!(
            "  88Sr 2+ (1D2/3D2) Lu-Fano ladder (nu=9..24, count={}, max_closed_frac={max_closed:.3}, g_J=[{min_gj:.4}, {max_gj:.4}]):",
            d2_levels.len()
        );
        for lv in d2_levels.iter().take(16) {
            eprintln!(
                "    nu={:7.4}  mu={:+.4}  open={:.3}  closed={:.3}  S/T=({:.2}/{:.2})  g_J={:.4}",
                lv.nu,
                lv.mu_mod1,
                lv.open_channel_fraction,
                lv.closed_channel_fraction,
                lv.ls_singlet_weight,
                lv.ls_triplet_weight,
                lv.lande_gj
            );
        }
        assert!(
            max_closed > 0.05 && min_gj < 1.03 && max_gj > 1.14,
            "Expected 88Sr 2+ perturber admixture & singlet-triplet g_J sweep, got max_closed={max_closed:.4}, g_J=[{min_gj:.4}, {max_gj:.4}]"
        );
    }

    #[test]
    #[ignore = "heavy periodic-table divalent Bloch-MQDT benchmark across He, Be, Mg, Ca, Sr, Ba, Yb"]
    fn periodic_table_divalent_bloch_mqdt_benchmark() {
        // Pure ab initio zero-parameter divalent Bloch-MQDT survey across all 7 closed-core
        // alkaline-earth and Yb-like species (`He, 9Be, 24Mg, 40Ca, 88Sr, 138Ba, 174Yb`) and
        // all 8 standard `(J, parity)` sectors!
        use crate::atoms::load_atom;
        use crate::divalent::DivalentAtom;

        let e40 = -0.5 / (40.0 * 40.0);

        for &(name, z, a, r0, alpha_ref, has_catalog) in &[
            ("4He", 2u32, 4u32, 18.0_f64, 0.28125_f64, false),
            ("9Be", 4, 9, 20.0, 24.49, false),
            ("24Mg", 12, 24, 22.0, 35.04, true),
            ("40Ca", 20, 40, 24.0, 76.1, true),
            ("88Sr", 38, 88, 24.0, 91.3, true),
            ("138Ba", 56, 138, 26.0, 123.9, true),
            ("174Yb", 70, 174, 24.0, 62.0, true),
        ] {
            let t0 = std::time::Instant::now();
            let ci_cfg = DivalentCiConfig {
                l_ci: 3,
                n_orb_per_kappa: 12,
                n_orb_high_l: 8,
                include_sigma1: z > 2,
                include_sigma2: z > 2,
                include_l_extrap_sigma1: z > 2,
                ..DivalentCiConfig::default()
            };
            let targets = DivalentBlochMqdtWorkspace::default_target_kappas(z);
            let ws = DivalentBlochMqdtWorkspace::build(z, Some(a), r0, ci_cfg);
            let secs = ws.build_standard_sectors(targets);
            let dt = t0.elapsed().as_secs_f64();

            let ev_0p = secs["0+"].eval_open_mqdt(secs["0+"].threshold0_au + e40).unwrap();
            let ev_1p = secs["1+"].eval_open_mqdt(secs["1+"].threshold0_au + e40).unwrap();
            let ev_0m = secs["0-"].eval_open_mqdt(secs["0-"].threshold0_au + e40).unwrap();
            let ev_1m = secs["1-"].eval_open_mqdt(secs["1-"].threshold0_au + e40).unwrap();
            let ev_2m = secs["2-"].eval_open_mqdt(secs["2-"].threshold0_au + e40).unwrap();
            let ev_2p = secs["2+"].eval_open_mqdt(secs["2+"].threshold0_au + e40).unwrap();
            let ev_3p = secs["3+"].eval_open_mqdt(secs["3+"].threshold0_au + e40).unwrap();
            let ev_3m = secs["3-"].eval_open_mqdt(secs["3-"].threshold0_au + e40).unwrap();

            let rel_alpha = 100.0 * (ws.alpha_d_ion_au - alpha_ref) / alpha_ref;
            eprintln!(
                "\n=== {name} (Z={z}, {dt:.1}s) | alpha_d(core)={:.2}, alpha_d(Ion+)={:.2} vs ref {alpha_ref:.2} ({rel_alpha:+.1}%) ===",
                ws.alpha_d_core_au, ws.alpha_d_ion_au
            );
            eprintln!(
                "  ab (n=40): 1S0={:+.4} 1+={:+.4}/{:+.4} 3P0={:+.4} 1-={:+.4}/{:+.4} 2-={:+.4}/{:+.4} 2+={:+.4}/{:+.4} 3D3={:+.4} 3-={:+.4}/{:+.4}",
                ev_0p.eigen_mus[0],
                ev_1p.eigen_mus[0],
                ev_1p.eigen_mus.get(1).copied().unwrap_or(0.0),
                ev_0m.eigen_mus[0],
                ev_1m.eigen_mus[0],
                ev_1m.eigen_mus.get(1).copied().unwrap_or(0.0),
                ev_2m.eigen_mus[0],
                ev_2m.eigen_mus.get(1).copied().unwrap_or(0.0),
                ev_2p.eigen_mus[0],
                ev_2p.eigen_mus.get(1).copied().unwrap_or(0.0),
                ev_3p.eigen_mus[0],
                ev_3m.eigen_mus[0],
                ev_3m.eigen_mus.get(1).copied().unwrap_or(0.0),
            );
            if has_catalog {
                if let Ok(atom) = load_atom(name) {
                    if let Ok(div) = DivalentAtom::new(atom) {
                        let rm = |l: usize, s: usize, j: f64| -> f64 {
                            div.level(40, l, s, j)
                                .map(|lv| wrap_half(lv.quantum_defect))
                                .unwrap_or(f64::NAN)
                        };
                        let r_1s0 = rm(0, 0, 0.0);
                        let r_3s1 = rm(0, 1, 1.0);
                        let r_3p0 = rm(1, 1, 0.0);
                        eprintln!(
                            "  cat(n=40): 1S0={r_1s0:+.4} 3S1={r_3s1:+.4} 3P0={r_3p0:+.4} 3P1/1P1={:+.4}/{:+.4} 3P2={:+.4} 1D2/3D2={:+.4}/{:+.4} 3D3={:+.4} 1F3={:+.4}",
                            rm(1, 1, 1.0),
                            rm(1, 0, 1.0),
                            rm(1, 1, 2.0),
                            rm(2, 0, 2.0),
                            rm(2, 1, 2.0),
                            rm(2, 1, 3.0),
                            rm(3, 0, 3.0),
                        );
                        if r_1s0.is_finite() {
                            assert!(
                                wrap_half(ev_0p.eigen_mus[0] - r_1s0).abs() < 0.06,
                                "{name} 1S0={:+.4} vs cat {r_1s0:+.4}",
                                ev_0p.eigen_mus[0]
                            );
                        }
                        if r_3s1.is_finite() {
                            let d_3s1 = ev_1p
                                .eigen_mus
                                .iter()
                                .map(|&m| wrap_half(m - r_3s1).abs())
                                .fold(f64::INFINITY, f64::min);
                            assert!(
                                d_3s1 < 0.06,
                                "{name} 3S1 min err={d_3s1:.4} ({:+.4?} vs {r_3s1:+.4})",
                                ev_1p.eigen_mus
                            );
                        }
                        if r_3p0.is_finite() {
                            assert!(
                                wrap_half(ev_0m.eigen_mus[0] - r_3p0).abs() < 0.06,
                                "{name} 3P0={:+.4} vs cat {r_3p0:+.4}",
                                ev_0m.eigen_mus[0]
                            );
                        }
                    }
                }
            }
            assert!(
                rel_alpha.abs() < 8.0,
                "{name} Ion+ alpha_d={:.2} deviated >8% from ref {alpha_ref:.2}",
                ws.alpha_d_ion_au
            );
            for (lbl, ev) in
                [("1+", &ev_1p), ("1-", &ev_1m), ("2-", &ev_2m), ("2+", &ev_2p), ("3-", &ev_3m)]
            {
                assert!(
                    ev.k_asymmetry < 1.0e-5,
                    "{name} {lbl} K_raw asymmetry = {:.3e}",
                    ev.k_asymmetry
                );
            }
        }
    }
}
