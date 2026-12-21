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

use colmat::linalg::solvers::{PartialPivLu, Solve};
use colmat::{c64, Accum, Col, Mat, Par};
use serde::Serialize;

use crate::angular::{ck_j, lande_gj, lande_gj_ls, wigner6j, wigner9j};
use crate::constants::{C_AU, G_S};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, DiracSpinor};
use crate::dcb::ci_mbpt::{phase_f, CiSectorSolution, DivalentCiConfig, DivalentCiSpace};
use crate::dcb::dirac_fock::{all_kappas_up_to_l, DcbConfig, DiracFockAtom};
use crate::dcb::ritz_qdt::{wrap_half, BlochQdtCbsConfig};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::dcb::sigma_inf::{solve_cbs_ccsdpt_states_with_eng, SigmaInfConfig, SigmaInfEngine};
use crate::numerov::{outer_boundary_uv_norm_numerov_znet, outer_logderiv_numerov_znet};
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
    /// Exact symmetric outer-region electric-dipole coupling matrix `a^(1)_{alpha, beta}` entering
    /// `V_{alpha, beta}(r) = a^(1)_{alpha, beta} / r^2` for `r > r_0`.
    pub outer_dipole_mat: Mat<f64>,
    /// Exact symmetric outer-region electric-quadrupole coupling matrix `a^(2)_{alpha, beta}`
    /// entering `V_{alpha, beta}(r) = a^(2)_{alpha, beta} / r^3` for `r > r_0`.
    pub outer_quadrupole_mat: Mat<f64>,
    /// Non-double-counted per-channel residual static dipole polarizability (`a0^3`) applied over
    /// `r_0 < r <= r_1` when outer-region multi-channel coupling is active.
    pub alpha_d_rem_au: Vec<f64>,
    /// Asymptotic outer matching radius (`a0`) when outer-region multi-channel coupling is active.
    pub outer_r_match: f64,
    /// Enable 4th-order Manolopoulos outer-region multi-channel propagation (`r_0 -> r_1`).
    pub use_outer_channel_coupling: bool,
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
    /// Relative least-squares outer-region matching residual `||Q^H S - R_-||_F / ||R_-||_F`
    /// (`0.0` when uncoupled `r_0` matching is used).
    pub outer_match_residual: f64,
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
    /// Precomputed 4c RPA-screened reduced electric-dipole matrix elements `<t_a || T_RPA^(1) || t_b>`
    /// between `ord = 0` ionic target orbitals in `ci`.
    pub(crate) target_e1_me: BTreeMap<(usize, usize), f64>,
    /// Precomputed 4c RPA-screened reduced electric-quadrupole matrix elements `<t_a || T_RPA^(2) || t_b>`
    /// between `ord = 0` ionic target orbitals in `ci`.
    pub(crate) target_e2_me: BTreeMap<(usize, usize), f64>,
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
        let rpa2 = Rpa4cSolution::solve(&df_r0, 2, 0.0);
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
        let (target_e1_me, target_e2_me) =
            compute_target_multipole_tables(&df_bloch, &rpa1, &rpa2, &ci);

        Self {
            z,
            r0,
            df_bloch,
            u_r0_map,
            eng_bloch,
            ci,
            alpha_d_core_au,
            alpha_d_ion_au,
            target_e1_me,
            target_e2_me,
        }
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
    /// `include_outer_pol = false` to omit outer `r > r_0` dipole polarization and coupling).
    pub fn build_sector_with_options(
        &self,
        j_tot: usize,
        parity: usize,
        target_kappas: &[i32],
        include_v12: bool,
        include_outer_pol: bool,
    ) -> BlochMqdtSector {
        let sector = self.ci.solve_sector_with_v12(j_tot, parity, include_v12);
        self.build_sector_from_ci_with_coupling(
            &sector,
            target_kappas,
            include_outer_pol,
            include_outer_pol && include_v12,
        )
    }

    /// Build a [`BlochMqdtSector`] from a pre-solved [`CiSectorSolution`].
    pub fn build_sector_from_ci(
        &self,
        sector: &CiSectorSolution,
        target_kappas: &[i32],
        include_outer_pol: bool,
    ) -> BlochMqdtSector {
        self.build_sector_from_ci_with_coupling(
            sector,
            target_kappas,
            include_outer_pol,
            include_outer_pol,
        )
    }

    fn build_sector_from_ci_with_coupling(
        &self,
        sector: &CiSectorSolution,
        target_kappas: &[i32],
        include_outer_pol: bool,
        include_outer_coupling: bool,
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

        let (outer_dipole_mat, outer_quadrupole_mat, alpha_d_rem_au, has_coupling) =
            if include_outer_coupling {
                let (mut a1, mut a2) =
                    (Mat::<f64>::zeros(n_ch, n_ch), Mat::<f64>::zeros(n_ch, n_ch));
                let mut any_nz = false;
                for alpha in 0..n_ch {
                    let ca = &channels[alpha];
                    let j_ta = self.ci.orbs[ca.target_orb_id].j;
                    for beta in alpha..n_ch {
                        let cb = &channels[beta];
                        let j_tb = self.ci.orbs[cb.target_orb_id].j;
                        if let Some(&t1) =
                            self.target_e1_me.get(&(ca.target_orb_id, cb.target_orb_id))
                        {
                            let c1 = ck_j(ca.outer_l, ca.outer_j, cb.outer_l, cb.outer_j, 1);
                            if c1 != 0.0 {
                                let w6 = wigner6j(j_ta, ca.outer_j, jf, cb.outer_j, j_tb, 1.0);
                                let val = phase_f(ca.outer_j + j_tb + jf) * w6 * t1 * c1;
                                if val.abs() > 1.0e-14 {
                                    any_nz = true;
                                }
                                a1[(alpha, beta)] = val;
                                a1[(beta, alpha)] = val;
                            }
                        }
                        if let Some(&t2) =
                            self.target_e2_me.get(&(ca.target_orb_id, cb.target_orb_id))
                        {
                            let c2 = ck_j(ca.outer_l, ca.outer_j, cb.outer_l, cb.outer_j, 2);
                            if c2 != 0.0 {
                                let w6 = wigner6j(j_ta, ca.outer_j, jf, cb.outer_j, j_tb, 2.0);
                                let val = phase_f(ca.outer_j + j_tb + jf) * w6 * t2 * c2;
                                if val.abs() > 1.0e-14 {
                                    any_nz = true;
                                }
                                a2[(alpha, beta)] = val;
                                a2[(beta, alpha)] = val;
                            }
                        }
                    }
                }
                let mut alpha_rem = vec![self.alpha_d_core_au; n_ch];
                for alpha in 0..n_open {
                    let mut alpha_explicit = 0.0_f64;
                    for beta in 0..n_ch {
                        let de = channels[beta].threshold_au - channels[alpha].threshold_au;
                        if de > 1.0e-6 {
                            let v = a1[(alpha, beta)];
                            alpha_explicit += 2.0 * v * v / de;
                        }
                    }
                    alpha_rem[alpha] =
                        (self.alpha_d_ion_au - alpha_explicit).max(self.alpha_d_core_au);
                }
                (a1, a2, alpha_rem, any_nz)
            } else {
                (Mat::zeros(n_ch, n_ch), Mat::zeros(n_ch, n_ch), vec![0.0; n_ch], false)
            };
        let use_outer_channel_coupling = include_outer_coupling && has_coupling;
        let outer_r_match =
            if use_outer_channel_coupling { (self.r0 + 66.0).max(90.0) } else { self.r0 };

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
            outer_dipole_mat,
            outer_quadrupole_mat,
            alpha_d_rem_au,
            outer_r_match,
            use_outer_channel_coupling,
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

type TargetMultipoleMap = BTreeMap<(usize, usize), f64>;

/// Precompute 4c RPA-screened reduced electric-dipole (`k = 1`) and electric-quadrupole (`k = 2`)
/// matrix elements between all `ord = 0` ionic target orbitals in [`DivalentCiSpace`].
fn compute_target_multipole_tables(
    df_bloch: &DiracFockAtom,
    rpa1: &Rpa4cSolution,
    rpa2: &Rpa4cSolution,
    ci: &DivalentCiSpace,
) -> (TargetMultipoleMap, TargetMultipoleMap) {
    let mut e1_map = BTreeMap::new();
    let mut e2_map = BTreeMap::new();
    let targets: Vec<_> = ci
        .orbs
        .iter()
        .filter(|o| o.ord == 0)
        .filter_map(|o| build_brueckner_spinor(df_bloch, o).map(|sp| (o, sp)))
        .collect();
    for i in 0..targets.len() {
        let (oa, sa) = &targets[i];
        for (ob, sb) in targets.iter().skip(i) {
            let ph = phase_f(oa.j - ob.j);
            if oa.l.abs_diff(ob.l) == 1 && (oa.j - ob.j).abs() <= 1.0 + 1.0e-9 {
                let d = rpa1.reduced_matrix_element(df_bloch, sa, sb);
                e1_map.insert((oa.id, ob.id), d);
                if oa.id != ob.id {
                    e1_map.insert((ob.id, oa.id), ph * d);
                }
            }
            if (oa.l + ob.l).is_multiple_of(2)
                && oa.l.abs_diff(ob.l) <= 2
                && oa.l + ob.l >= 2
                && (oa.j - ob.j).abs() <= 2.0 + 1.0e-9
                && oa.j + ob.j >= 2.0 - 1.0e-9
            {
                let q = rpa2.reduced_matrix_element(df_bloch, sa, sb);
                e2_map.insert((oa.id, ob.id), q);
                if oa.id != ob.id {
                    e2_map.insert((ob.id, oa.id), ph * q);
                }
            }
        }
    }
    (e1_map, e2_map)
}

#[inline]
fn cmat_mul(a: &Mat<c64>, b: &Mat<c64>) -> Mat<c64> {
    let (m, n) = (a.nrows(), b.ncols());
    let mut c = Mat::<c64>::zeros(m, n);
    if m == 0 || n == 0 || a.ncols() == 0 {
        return c;
    }
    colmat::linalg::matmul::matmul(
        c.as_mut(),
        Accum::Replace,
        a.as_ref(),
        b.as_ref(),
        c64::new(1.0, 0.0),
        Par::Seq,
    );
    c
}

#[inline]
fn cmat_solve(a: &Mat<c64>, b: &Mat<c64>) -> Option<Mat<c64>> {
    let lu = PartialPivLu::new(a.as_ref(), Par::Seq);
    let u = lu.U();
    let n = u.nrows().min(u.ncols());
    for i in 0..n {
        let d = u[(i, i)];
        if !d.re.is_finite() || !d.im.is_finite() || (d.re == 0.0 && d.im == 0.0) {
            return None;
        }
    }
    let mut x = b.clone();
    if x.nrows() == 0 || x.ncols() == 0 {
        return Some(x);
    }
    lu.solve_in_place(x.as_mut(), Par::Seq);
    for col in 0..x.ncols() {
        for row in 0..x.nrows() {
            let v = x[(row, col)];
            if !v.re.is_finite() || !v.im.is_finite() {
                return None;
            }
        }
    }
    Some(x)
}

#[inline]
fn manolopoulos_ref_y1_y2(w_ref: f64, h: f64) -> (f64, f64) {
    let z = w_ref * h * h;
    if z.abs() < 1.0e-4 {
        let z2 = z * z;
        let z3 = z2 * z;
        let z4 = z2 * z2;
        let y1 = (1.0 + z / 3.0 - z2 / 45.0 + 2.0 * z3 / 945.0 - z4 / 4725.0) / h;
        let y2 =
            -(1.0 - z / 6.0 + 7.0 * z2 / 360.0 - 31.0 * z3 / 15120.0 + 127.0 * z4 / 604800.0) / h;
        (y1, y2)
    } else if w_ref > 0.0 {
        let kappa = w_ref.sqrt();
        let x = kappa * h;
        if x > 35.0 {
            (kappa, 0.0)
        } else {
            let sh = x.sinh();
            (kappa * x.cosh() / sh, -kappa / sh)
        }
    } else {
        let k = (-w_ref).sqrt();
        let x = k * h;
        let sn = x.sin();
        (k * x.cos() / sn, -k / sn)
    }
}

/// Propagate pure-Coulomb 1D regular/irregular pair `(f, fp, g, gp)` outward across `r_edges`
/// via the symplectic 4th-order Manolopoulos sector map (`W(f, g)` preserved to machine precision).
fn propagate_coulomb_1d(
    mut f: f64,
    mut fp: f64,
    mut g: f64,
    mut gp: f64,
    l: usize,
    eps0: f64,
    r_edges: &[f64],
) -> (f64, f64, f64, f64) {
    let ll = (l * (l + 1)) as f64;
    let w_fn = |r: f64| ll / (r * r) - 2.0 / r - 2.0 * eps0;
    for win in r_edges.windows(2) {
        let (a, b) = (win[0], win[1]);
        let dr = b - a;
        let h = 0.5 * dr;
        let c = 0.5 * (a + b);
        let w_ref = w_fn(c);
        let u_a = w_fn(a) - w_ref;
        let u_b = w_fn(b) - w_ref;
        // Endpoint kick at a
        fp += (h / 3.0) * u_a * f;
        gp += (h / 3.0) * u_a * g;
        // Exact constant-potential transfer across dr = 2*h
        let z = w_ref * dr * dr;
        let (c0, s0, sp) = if z.abs() < 1.0e-4 {
            let z2 = z * z;
            let z3 = z2 * z;
            let c0 = 1.0 + z / 2.0 + z2 / 24.0 + z3 / 720.0;
            let s0 = dr * (1.0 + z / 6.0 + z2 / 120.0 + z3 / 5040.0);
            (c0, s0, w_ref * s0)
        } else if w_ref > 0.0 {
            let k = w_ref.sqrt();
            let x = k * dr;
            let sh = x.sinh();
            (x.cosh(), sh / k, k * sh)
        } else {
            let k = (-w_ref).sqrt();
            let x = k * dr;
            let sn = x.sin();
            (x.cos(), sn / k, -k * sn)
        };
        let fn_ = c0 * f + s0 * fp;
        let fpn = sp * f + c0 * fp;
        let gn = c0 * g + s0 * gp;
        let gpn = sp * g + c0 * gp;
        f = fn_;
        fp = fpn;
        g = gn;
        gp = gpn;
        // Endpoint kick at b
        fp += (h / 3.0) * u_b * f;
        gp += (h / 3.0) * u_b * g;
    }
    (f, fp, g, gp)
}

struct OuterCoupledResult {
    x_plus: Mat<c64>,
    k_raw: Mat<f64>,
    k_asymmetry: f64,
    wronsk: Vec<f64>,
    outer_match_residual: f64,
}

/// Exact 4th-order Manolopoulos (1986) inward complex-outgoing-wave propagator across `[r0, r1]`
/// with multi-channel dipole (`a1 / r^2`), quadrupole (`a2 / r^3`), and non-double-counted
/// residual polarization (`-alpha_d_rem / (2 r^4)`).
#[allow(clippy::too_many_arguments)]
fn propagate_outer_coupled(
    seaton: &SeatonInterpolator,
    r0: f64,
    r1: f64,
    e_eval: f64,
    threshold0_au: f64,
    channel_ls: &[usize],
    channel_thresholds: &[f64],
    n_open: usize,
    a1: &Mat<f64>,
    a2: &Mat<f64>,
    alpha_d_rem: &[f64],
    alpha_d_outer_au: f64,
    p_mat: &Mat<f64>,
    dp_mat: &Mat<f64>,
) -> Option<OuterCoupledResult> {
    let n_ch = channel_ls.len();
    let eps0 = e_eval - threshold0_au;
    let eps_ch: Vec<f64> = channel_thresholds.iter().map(|&et| e_eval - et).collect();
    let ll_ch: Vec<f64> = channel_ls.iter().map(|&l| (l * (l + 1)) as f64).collect();

    let fill_w = |r: f64, w: &mut Mat<f64>| {
        let inv_r = 1.0 / r;
        let inv_r2 = inv_r * inv_r;
        let inv_r3 = inv_r2 * inv_r;
        let inv_r4 = inv_r2 * inv_r2;
        for a in 0..n_ch {
            let diag_base =
                ll_ch[a] * inv_r2 - 2.0 * inv_r - alpha_d_rem[a] * inv_r4 - 2.0 * eps_ch[a];
            w[(a, a)] = diag_base + 2.0 * a1[(a, a)] * inv_r2 + 2.0 * a2[(a, a)] * inv_r3;
            for b in (a + 1)..n_ch {
                let v = 2.0 * a1[(a, b)] * inv_r2 + 2.0 * a2[(a, b)] * inv_r3;
                w[(a, b)] = v;
                w[(b, a)] = v;
            }
        }
    };

    // Adaptive sector edges on [r0, r1] resolving local wavelength and multipole curvature.
    let mut r_edges = vec![r0];
    let mut r_cur = r0;
    while r_cur < r1 - 1.0e-12 {
        let inv_r = 1.0 / r_cur;
        let inv_r2 = inv_r * inv_r;
        let inv_r3 = inv_r2 * inv_r;
        let inv_r4 = inv_r2 * inv_r2;
        let mut w_abs_max = 0.01_f64;
        for a in 0..n_ch {
            let wa = (ll_ch[a] * inv_r2 - 2.0 * inv_r - alpha_d_rem[a] * inv_r4 - 2.0 * eps_ch[a]
                + 2.0 * a1[(a, a)] * inv_r2
                + 2.0 * a2[(a, a)] * inv_r3)
                .abs();
            if wa > w_abs_max {
                w_abs_max = wa;
            }
        }
        let kappa_max = w_abs_max.sqrt();
        let h = (0.15 / kappa_max.max(0.1)).min(0.012 * r_cur).clamp(0.04, 0.8);
        let dr = 2.0 * h;
        let rem = r1 - r_cur;
        if rem <= dr {
            r_edges.push(r1);
            break;
        } else if rem <= 1.3 * dr {
            r_edges.push(r_cur + 0.5 * rem);
            r_edges.push(r1);
            break;
        } else {
            r_cur += dr;
            r_edges.push(r_cur);
        }
    }

    // Exact 1D pure-Coulomb outgoing waves h_plus(r1) for open channels.
    let mut wronsk = Vec::with_capacity(n_open);
    let mut signs = Vec::with_capacity(n_open);
    let mut sqrt_abs_w = Vec::with_capacity(n_open);
    let mut h_plus = Vec::with_capacity(n_open);
    let mut hp_plus = Vec::with_capacity(n_open);
    for &l_o in channel_ls.iter().take(n_open) {
        let (f0, fp0, g0, gp0) = seaton.eval_fg(eps0, l_o);
        let w_o = f0 * gp0 - fp0 * g0;
        let s_o = if w_o >= 0.0 { 1.0 } else { -1.0 };
        let saw = w_o.abs().sqrt();
        let inv_saw = 1.0 / saw;
        let (mut f1, mut fp1, mut g1, mut gp1) =
            propagate_coulomb_1d(f0, fp0, g0, gp0, l_o, eps0, &r_edges);
        if alpha_d_outer_au > 0.0 {
            let l_pol = outer_logderiv_numerov_znet(eps0, l_o, r1, alpha_d_outer_au, 0.0, 1.0);
            let l_coul = outer_logderiv_numerov_znet(eps0, l_o, r1, 0.0, 0.0, 1.0);
            let mu_pol = (f1 * l_pol - fp1).atan2(g1 * l_pol - gp1) / PI;
            let mu_coul = (f1 * l_coul - fp1).atan2(g1 * l_coul - gp1) / PI;
            let dmu = wrap_half(mu_coul - mu_pol);
            let (s, c) = (PI * dmu).sin_cos();
            let (fn_, fpn) = (c * f1 + s * g1, c * fp1 + s * gp1);
            let (gn, gpn) = (-s * f1 + c * g1, -s * fp1 + c * gp1);
            f1 = fn_;
            fp1 = fpn;
            g1 = gn;
            gp1 = gpn;
        }
        wronsk.push(w_o);
        signs.push(s_o);
        sqrt_abs_w.push(saw);
        h_plus.push(c64::new(f1 * inv_saw, s_o * g1 * inv_saw));
        hp_plus.push(c64::new(fp1 * inv_saw, s_o * gp1 * inv_saw));
    }

    // Initialize Z(r1) = -u'/u and transmission matrix G(r1) = [I_open, 0].
    let mut z_mat = Mat::<c64>::zeros(n_ch, n_ch);
    for o in 0..n_open {
        z_mat[(o, o)] = -hp_plus[o] / h_plus[o];
    }
    for c in n_open..n_ch {
        let eps_c = eps_ch[c].min(-1.0e-5);
        let l_out_c =
            outer_logderiv_numerov_znet(eps_c, channel_ls[c], r1, alpha_d_rem[c], 0.0, 1.0);
        z_mat[(c, c)] = c64::new(-l_out_c, 0.0);
    }
    let mut g_mat = Mat::<c64>::zeros(n_open, n_ch);
    for o in 0..n_open {
        g_mat[(o, o)] = c64::new(1.0, 0.0);
    }

    // Inward 4th-order Manolopoulos propagation from r1 -> r0.
    let mut w_a = Mat::<f64>::zeros(n_ch, n_ch);
    let mut w_c = Mat::<f64>::zeros(n_ch, n_ch);
    let mut w_b = Mat::<f64>::zeros(n_ch, n_ch);
    let mut y1 = vec![0.0_f64; n_ch];
    let mut y2 = vec![0.0_f64; n_ch];
    let mut mat_sys = Mat::<c64>::zeros(n_ch, n_ch);
    let mut rhs_y2 = Mat::<c64>::zeros(n_ch, n_ch);
    let mut eye_m_uc = Mat::<f64>::zeros(n_ch, n_ch);

    for m in (0..(r_edges.len() - 1)).rev() {
        let a = r_edges[m];
        let b = r_edges[m + 1];
        let c = 0.5 * (a + b);
        let h = 0.5 * (b - a);

        fill_w(a, &mut w_a);
        fill_w(c, &mut w_c);
        fill_w(b, &mut w_b);

        for i in 0..n_ch {
            let wr = w_c[(i, i)];
            let (yy1, yy2) = manolopoulos_ref_y1_y2(wr, h);
            y1[i] = yy1;
            y2[i] = yy2;
            w_a[(i, i)] -= wr;
            w_c[(i, i)] = 0.0;
            w_b[(i, i)] -= wr;
        }

        // Step 1: endpoint kick at b
        let h3 = h / 3.0;
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)].re += h3 * w_b[(i, j)];
            }
        }

        // Step 2: half-step b -> c
        for i in 0..n_ch {
            for j in 0..n_ch {
                mat_sys[(i, j)] =
                    z_mat[(i, j)] + if i == j { c64::new(y1[i], 0.0) } else { c64::new(0.0, 0.0) };
                rhs_y2[(i, j)] = if i == j { c64::new(y2[i], 0.0) } else { c64::new(0.0, 0.0) };
            }
        }
        let x1 = cmat_solve(&mat_sys, &rhs_y2)?;
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)] = (if i == j { c64::new(y1[i], 0.0) } else { c64::new(0.0, 0.0) })
                    - c64::new(y2[i], 0.0) * x1[(i, j)];
            }
        }
        g_mat = -cmat_mul(&g_mat, &x1);

        // Step 3: midpoint kick Q_c = (4h/3) (I - (h^2/6) U(c))^{-1} U(c)
        let h2_6 = (h * h) / 6.0;
        for i in 0..n_ch {
            for j in 0..n_ch {
                eye_m_uc[(i, j)] = (if i == j { 1.0 } else { 0.0 }) - h2_6 * w_c[(i, j)];
            }
        }
        let q_c = crate::linalg::lu_solve_mat(&eye_m_uc, &w_c)?;
        let h4_3 = (4.0 * h) / 3.0;
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)].re += h4_3 * q_c[(i, j)];
            }
        }

        // Step 4: half-step c -> a
        for i in 0..n_ch {
            for j in 0..n_ch {
                mat_sys[(i, j)] =
                    z_mat[(i, j)] + if i == j { c64::new(y1[i], 0.0) } else { c64::new(0.0, 0.0) };
            }
        }
        let x2 = cmat_solve(&mat_sys, &rhs_y2)?;
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)] = (if i == j { c64::new(y1[i], 0.0) } else { c64::new(0.0, 0.0) })
                    - c64::new(y2[i], 0.0) * x2[(i, j)];
            }
        }
        g_mat = -cmat_mul(&g_mat, &x2);

        // Step 5: endpoint kick at a
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)].re += h3 * w_a[(i, j)];
            }
        }

        // Enforce exact complex symmetry Z = 0.5 * (Z + Z^T).
        for i in 0..n_ch {
            for j in (i + 1)..n_ch {
                let avg = c64::new(
                    0.5 * (z_mat[(i, j)].re + z_mat[(j, i)].re),
                    0.5 * (z_mat[(i, j)].im + z_mat[(j, i)].im),
                );
                z_mat[(i, j)] = avg;
                z_mat[(j, i)] = avg;
            }
        }
    }

    // Form Q = diag(h_plus(r1))^{-1} G(r0), M_+ = P' + Z P, M_- = M_+^*.
    let mut q_mat = Mat::<c64>::zeros(n_open, n_ch);
    let mut q_tr = Mat::<c64>::zeros(n_ch, n_open);
    let mut q_adj = Mat::<c64>::zeros(n_ch, n_open);
    for o in 0..n_open {
        let inv_hp = c64::new(1.0, 0.0) / h_plus[o];
        for a in 0..n_ch {
            let v = g_mat[(o, a)] * inv_hp;
            q_mat[(o, a)] = v;
            q_tr[(a, o)] = v;
            q_adj[(a, o)] = c64::new(v.re, -v.im);
        }
    }

    let p_c = Mat::<c64>::from_fn(n_ch, n_ch, |i, j| c64::new(p_mat[(i, j)], 0.0));
    let mut m_plus = cmat_mul(&z_mat, &p_c);
    for i in 0..n_ch {
        for j in 0..n_ch {
            m_plus[(i, j)].re += dp_mat[(i, j)];
        }
    }
    let m_minus =
        Mat::<c64>::from_fn(n_ch, n_ch, |i, j| c64::new(m_plus[(i, j)].re, -m_plus[(i, j)].im));

    let x_plus = cmat_solve(&m_plus, &q_tr)?;
    let r_minus = -cmat_mul(&m_minus, &x_plus);

    // Normal equations: (Q Q^H) S_cay = Q R_-
    let gram = cmat_mul(&q_mat, &q_adj);
    let rhs_s = cmat_mul(&q_mat, &r_minus);
    let s_cay = cmat_solve(&gram, &rhs_s)?;

    // Relative matching residual ||Q^H S_cay - R_-||_F / ||R_-||_F
    let qh_s = cmat_mul(&q_adj, &s_cay);
    let mut res_sq = 0.0_f64;
    let mut ref_sq = 0.0_f64;
    for a in 0..n_ch {
        for o in 0..n_open {
            let d = qh_s[(a, o)] - r_minus[(a, o)];
            res_sq += d.re * d.re + d.im * d.im;
            let rv = r_minus[(a, o)];
            ref_sq += rv.re * rv.re + rv.im * rv.im;
        }
    }
    let outer_match_residual = if ref_sq > 0.0 { (res_sq / ref_sq).sqrt() } else { 0.0 };

    // Cayley transform K_hat = -i (S_cay - I) (S_cay + I)^{-1}
    let mut s_m_i = s_cay.clone();
    let mut s_p_i = s_cay;
    for o in 0..n_open {
        s_m_i[(o, o)].re -= 1.0;
        s_p_i[(o, o)].re += 1.0;
    }
    let sp_inv_sm = cmat_solve(&s_p_i, &Mat::<c64>::identity(n_open, n_open))?;
    let k_ratio = cmat_mul(&s_m_i, &sp_inv_sm);
    let neg_i = c64::new(0.0, -1.0);
    let mut k_raw = Mat::<f64>::zeros(n_open, n_open);
    for i in 0..n_open {
        for j in 0..n_open {
            let k_hat = neg_i * k_ratio[(i, j)];
            k_raw[(i, j)] = signs[i] * (sqrt_abs_w[j] / sqrt_abs_w[i]) * k_hat.re;
        }
    }
    let mut k_asymmetry = 0.0_f64;
    for i in 0..n_open {
        for j in (i + 1)..n_open {
            k_asymmetry = k_asymmetry.max((k_raw[(i, j)] - k_raw[(j, i)]).abs());
        }
    }

    Some(OuterCoupledResult { x_plus, k_raw, k_asymmetry, wronsk, outer_match_residual })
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

/// Compute exact per-channel outer `[r_0, inf)` bound-state `L^2` norms `int_{r_0}^{inf} u_alpha(r)^2 dr`
/// using the coupled real-symmetric 4th-order Manolopoulos inward propagator on `[r_0, r_1_safe]`
/// followed by exact Chawla-Numerov exterior tails on `[r_1_safe, inf)`.
#[allow(clippy::too_many_arguments)]
fn compute_coupled_outer_channel_norms(
    r0: f64,
    r1: f64,
    e_eval: f64,
    channel_ls: &[usize],
    channel_thresholds: &[f64],
    n_open: usize,
    a1: &Mat<f64>,
    a2: &Mat<f64>,
    alpha_d_rem: &[f64],
    alpha_d_outer_au: f64,
    u0: &Col<f64>,
) -> Option<Vec<f64>> {
    let n_ch = channel_ls.len();
    let eps_ch: Vec<f64> = channel_thresholds.iter().map(|&et| e_eval - et).collect();
    let ll_ch: Vec<f64> = channel_ls.iter().map(|&l| (l * (l + 1)) as f64).collect();

    // Pick a node-free matching radius `r1_safe >= r1` for every open (and closed) channel tail.
    let mut r1_safe = r1;
    let mut best_min_u = -1.0_f64;
    let mut best_r1 = r1;
    for shift in 0..10 {
        let rc = r1 + 0.5 * (shift as f64);
        let mut min_u = f64::INFINITY;
        for (a, &l_a) in channel_ls.iter().enumerate() {
            let is_open = a < n_open;
            let eps_a = if is_open { eps_ch[a] } else { eps_ch[a].min(-1.0e-5) };
            let alpha_a = if is_open { alpha_d_outer_au } else { alpha_d_rem[a] };
            let (u_n, _, _) =
                outer_boundary_uv_norm_numerov_znet(eps_a, l_a, rc, alpha_a, 0.0, 1.0);
            min_u = min_u.min(u_n.abs());
        }
        if min_u > best_min_u {
            best_min_u = min_u;
            best_r1 = rc;
        }
        if min_u >= 0.05 {
            r1_safe = rc;
            break;
        }
    }
    if best_min_u < 0.05 {
        r1_safe = best_r1;
    }

    let fill_w = |r: f64, w: &mut Mat<f64>| {
        let inv_r = 1.0 / r;
        let inv_r2 = inv_r * inv_r;
        let inv_r3 = inv_r2 * inv_r;
        let inv_r4 = inv_r2 * inv_r2;
        for a in 0..n_ch {
            let diag_base =
                ll_ch[a] * inv_r2 - 2.0 * inv_r - alpha_d_rem[a] * inv_r4 - 2.0 * eps_ch[a];
            w[(a, a)] = diag_base + 2.0 * a1[(a, a)] * inv_r2 + 2.0 * a2[(a, a)] * inv_r3;
            for b in (a + 1)..n_ch {
                let v = 2.0 * a1[(a, b)] * inv_r2 + 2.0 * a2[(a, b)] * inv_r3;
                w[(a, b)] = v;
                w[(b, a)] = v;
            }
        }
    };

    let mut r_edges = vec![r0];
    let mut r_cur = r0;
    while r_cur < r1_safe - 1.0e-12 {
        let inv_r = 1.0 / r_cur;
        let inv_r2 = inv_r * inv_r;
        let inv_r3 = inv_r2 * inv_r;
        let inv_r4 = inv_r2 * inv_r2;
        let mut w_abs_max = 0.01_f64;
        for a in 0..n_ch {
            let wa = (ll_ch[a] * inv_r2 - 2.0 * inv_r - alpha_d_rem[a] * inv_r4 - 2.0 * eps_ch[a]
                + 2.0 * a1[(a, a)] * inv_r2
                + 2.0 * a2[(a, a)] * inv_r3)
                .abs();
            if wa > w_abs_max {
                w_abs_max = wa;
            }
        }
        let kappa_max = w_abs_max.sqrt();
        let h = (0.15 / kappa_max.max(0.1)).min(0.012 * r_cur).clamp(0.04, 0.8);
        let dr = 2.0 * h;
        let rem = r1_safe - r_cur;
        if rem <= dr {
            r_edges.push(r1_safe);
            break;
        } else if rem <= 1.3 * dr {
            r_edges.push(r_cur + 0.5 * rem);
            r_edges.push(r1_safe);
            break;
        } else {
            r_cur += dr;
            r_edges.push(r_cur);
        }
    }

    let mut z_end_diag = vec![0.0_f64; n_ch];
    let mut ext_l2_ch = vec![0.0_f64; n_ch];
    let mut z_mat = Mat::<f64>::zeros(n_ch, n_ch);
    for (a, &l_a) in channel_ls.iter().enumerate() {
        let is_open = a < n_open;
        let eps_a = if is_open { eps_ch[a] } else { eps_ch[a].min(-1.0e-5) };
        let alpha_a = if is_open { alpha_d_outer_au } else { alpha_d_rem[a] };
        let (u_n, up_n, ext_l2) =
            outer_boundary_uv_norm_numerov_znet(eps_a, l_a, r1_safe, alpha_a, 0.0, 1.0);
        if u_n.abs() < 1.0e-12 {
            return None;
        }
        let z_val = -up_n / u_n;
        z_end_diag[a] = z_val;
        ext_l2_ch[a] = ext_l2;
        z_mat[(a, a)] = z_val;
    }

    let mut w_a = Mat::<f64>::zeros(n_ch, n_ch);
    let mut w_c = Mat::<f64>::zeros(n_ch, n_ch);
    let mut w_b = Mat::<f64>::zeros(n_ch, n_ch);
    let mut y1 = vec![0.0_f64; n_ch];
    let mut y2 = vec![0.0_f64; n_ch];
    let mut mat_sys = Mat::<f64>::zeros(n_ch, n_ch);
    let mut rhs_y2 = Mat::<f64>::zeros(n_ch, n_ch);
    let mut eye_m_uc = Mat::<f64>::zeros(n_ch, n_ch);
    let mut steps_rev: Vec<(f64, Mat<f64>, Mat<f64>)> = Vec::with_capacity(r_edges.len());

    for m in (0..(r_edges.len() - 1)).rev() {
        let a = r_edges[m];
        let b = r_edges[m + 1];
        let c = 0.5 * (a + b);
        let h = 0.5 * (b - a);
        fill_w(a, &mut w_a);
        fill_w(c, &mut w_c);
        fill_w(b, &mut w_b);
        for i in 0..n_ch {
            let wr = w_c[(i, i)];
            let (yy1, yy2) = manolopoulos_ref_y1_y2(wr, h);
            y1[i] = yy1;
            y2[i] = yy2;
            w_a[(i, i)] -= wr;
            w_c[(i, i)] = 0.0;
            w_b[(i, i)] -= wr;
        }
        let h3 = h / 3.0;
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)] += h3 * w_b[(i, j)];
                mat_sys[(i, j)] = z_mat[(i, j)] + if i == j { y1[i] } else { 0.0 };
                rhs_y2[(i, j)] = if i == j { y2[i] } else { 0.0 };
            }
        }
        let x1 = crate::linalg::lu_solve_mat(&mat_sys, &rhs_y2)?;
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)] = (if i == j { y1[i] } else { 0.0 }) - y2[i] * x1[(i, j)];
            }
        }
        let h2_6 = (h * h) / 6.0;
        for i in 0..n_ch {
            for j in 0..n_ch {
                eye_m_uc[(i, j)] = (if i == j { 1.0 } else { 0.0 }) - h2_6 * w_c[(i, j)];
            }
        }
        let q_c = crate::linalg::lu_solve_mat(&eye_m_uc, &w_c)?;
        let h4_3 = (4.0 * h) / 3.0;
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)] += h4_3 * q_c[(i, j)];
                mat_sys[(i, j)] = z_mat[(i, j)] + if i == j { y1[i] } else { 0.0 };
            }
        }
        let x2 = crate::linalg::lu_solve_mat(&mat_sys, &rhs_y2)?;
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)] = (if i == j { y1[i] } else { 0.0 }) - y2[i] * x2[(i, j)];
            }
        }
        for i in 0..n_ch {
            for j in 0..n_ch {
                z_mat[(i, j)] += h3 * w_a[(i, j)];
            }
        }
        for i in 0..n_ch {
            for j in (i + 1)..n_ch {
                let avg = 0.5 * (z_mat[(i, j)] + z_mat[(j, i)]);
                z_mat[(i, j)] = avg;
                z_mat[(j, i)] = avg;
            }
        }
        steps_rev.push((h, x1, x2));
    }

    // Forward sweep using inward-stabilized step maps `u(c) = -X2 u(a)`, `u(b) = -X1 u(c)`
    // and Simpson quadrature on `[r0, r1_safe]`, then add exact `[r1_safe, inf)` tails.
    let mut norms = vec![0.0_f64; n_ch];
    let mut u_a = u0.clone();
    for (h, x1, x2) in steps_rev.into_iter().rev() {
        let u_c = -crate::linalg::matvec(&x2, &u_a);
        let u_b = -crate::linalg::matvec(&x1, &u_c);
        let h3 = h / 3.0;
        for a in 0..n_ch {
            norms[a] += h3 * (u_a[a] * u_a[a] + 4.0 * u_c[a] * u_c[a] + u_b[a] * u_b[a]);
        }
        u_a = u_b;
    }
    for a in 0..n_ch {
        let ua = u_a[a];
        let upa = -z_end_diag[a] * ua;
        norms[a] += (ua * ua + upa * upa) * ext_l2_ch[a];
    }
    Some(norms)
}

enum BoundaryKind {
    Uncoupled { x_co: Option<Mat<f64>>, m1: Mat<f64>, m2: Mat<f64> },
    Coupled { x_plus: Mat<c64>, k_raw: Mat<f64>, k_asymmetry: f64 },
}

struct BoundarySystem {
    e_eval: f64,
    eps0: f64,
    p_mat: Mat<f64>,
    wronsk: Vec<f64>,
    outer_match_residual: f64,
    kind: BoundaryKind,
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
    /// Toggle 4th-order Manolopoulos outer-region multi-channel propagation (`r_0 -> r_1`)
    /// for controlled ablation tests.
    pub fn with_outer_channel_coupling(mut self, enabled: bool) -> Self {
        self.use_outer_channel_coupling = enabled;
        self
    }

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
        let nu_eval = 1.0 / (-2.0 * eps0).sqrt();
        let r_turn = 2.0 * nu_eval * nu_eval;
        let r1 = (r_turn + 3.0 * nu_eval).clamp(self.r0, self.outer_r_match);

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

        if self.use_outer_channel_coupling && r1 > self.r0 + 0.5 {
            let ch_ls: Vec<usize> = self.channels.iter().map(|c| c.outer_l).collect();
            let ch_th: Vec<f64> = self.channels.iter().map(|c| c.threshold_au).collect();
            let outer = propagate_outer_coupled(
                &self.seaton,
                self.r0,
                r1,
                e_eval,
                self.threshold0_au,
                &ch_ls,
                &ch_th,
                no,
                &self.outer_dipole_mat,
                &self.outer_quadrupole_mat,
                &self.alpha_d_rem_au,
                self.alpha_d_outer_au,
                &p_mat,
                &dp_mat,
            )?;
            return Some(BoundarySystem {
                e_eval,
                eps0,
                p_mat,
                wronsk: outer.wronsk,
                outer_match_residual: outer.outer_match_residual,
                kind: BoundaryKind::Coupled {
                    x_plus: outer.x_plus,
                    k_raw: outer.k_raw,
                    k_asymmetry: outer.k_asymmetry,
                },
            });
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
                let l_out_c = outer_logderiv_numerov_znet(
                    eps_c,
                    ch.outer_l,
                    self.r0,
                    self.alpha_d_rem_au[a],
                    0.0,
                    1.0,
                );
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

        Some(BoundarySystem {
            e_eval,
            eps0,
            p_mat,
            wronsk,
            outer_match_residual: 0.0,
            kind: BoundaryKind::Uncoupled { x_co, m1, m2 },
        })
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

        // Recover boundary vector `x_full` without singularity at any `nu_root`
        let nu_eval = 1.0 / (-2.0 * bs.eps0).sqrt();
        let (sin_p, cos_p) = (PI * nu_eval).sin_cos();
        let x_full = match &bs.kind {
            BoundaryKind::Uncoupled { x_co, m1, m2 } => {
                let x_o = if cos_p.abs() >= sin_p.abs() {
                    let rhs = Col::from_fn(no, |o| -bs.wronsk[o] * cos_p * z_open[o]);
                    match crate::linalg::lu_solve_vec(m1, &rhs) {
                        Some(v) => v,
                        None => return (1.0, 0.0, ls_s, ls_t, gj_open),
                    }
                } else {
                    let rhs = Col::from_fn(no, |o| bs.wronsk[o] * sin_p * z_open[o]);
                    match crate::linalg::lu_solve_vec(m2, &rhs) {
                        Some(v) => v,
                        None => return (1.0, 0.0, ls_s, ls_t, gj_open),
                    }
                };
                let mut xf = Col::<f64>::zeros(n_ch);
                for o in 0..no {
                    xf[o] = x_o[o];
                }
                if let Some(x_co) = x_co {
                    let x_c = crate::linalg::matvec(x_co, &x_o);
                    for ic in 0..(n_ch - no) {
                        xf[no + ic] = -x_c[ic];
                    }
                }
                xf
            }
            BoundaryKind::Coupled { x_plus, .. } => {
                let mut a_vec = Vec::with_capacity(no);
                for (o, &zo) in z_open.iter().enumerate().take(no) {
                    let s_o = if bs.wronsk[o] >= 0.0 { 1.0 } else { -1.0 };
                    let (sn, cs) = (s_o * PI * nu_eval).sin_cos();
                    let amp = 0.5 * bs.wronsk[o].abs().sqrt() * zo;
                    a_vec.push(c64::new(amp * cs, amp * sn));
                }
                let neg_2i = c64::new(0.0, -2.0);
                Col::from_fn(n_ch, |alpha| {
                    let mut sum = c64::new(0.0, 0.0);
                    for (o, &ao) in a_vec.iter().enumerate() {
                        sum += x_plus[(alpha, o)] * ao;
                    }
                    (neg_2i * sum).re
                })
            }
        };

        // Compute exact outer `[r_0, inf)` open- and closed-channel norms:
        // - In the coupled branch, propagate the coupled real bound-state wavefunction across
        //   `[r_0, r_1_safe]` and add exact Chawla-Numerov exterior tails on `[r_1_safe, inf)`.
        // - In the uncoupled branch, use the exact per-channel Wronskian Green's identities at `r_0`.
        let p_vec = crate::linalg::matvec(&bs.p_mat, &x_full);
        let coupled_norms = if matches!(&bs.kind, BoundaryKind::Coupled { .. }) {
            let r_turn = 2.0 * nu_eval * nu_eval;
            let r1 = (r_turn + 3.0 * nu_eval).clamp(self.r0, self.outer_r_match);
            let ch_ls: Vec<usize> = self.channels.iter().map(|c| c.outer_l).collect();
            let ch_th: Vec<f64> = self.channels.iter().map(|c| c.threshold_au).collect();
            compute_coupled_outer_channel_norms(
                self.r0,
                r1,
                bs.e_eval,
                &ch_ls,
                &ch_th,
                no,
                &self.outer_dipole_mat,
                &self.outer_quadrupole_mat,
                &self.alpha_d_rem_au,
                self.alpha_d_outer_au,
                &p_vec,
            )
        } else {
            None
        };
        let (n_out_open, n_out_closed, gj_closed_out_num) = if let Some(cn) = coupled_norms {
            let n_o: f64 = cn[..no].iter().sum();
            let mut n_c = 0.0_f64;
            let mut gj_c = 0.0_f64;
            for (c, &nc_norm) in cn.iter().enumerate().skip(no) {
                let ch = &self.channels[c];
                n_c += nc_norm;
                gj_c += nc_norm
                    * jj_pair_lande_gj(
                        l_from_kappa(ch.target_kappa),
                        j_from_kappa(ch.target_kappa),
                        ch.outer_l,
                        ch.outer_j,
                        self.j_tot,
                    );
            }
            (n_o, n_c, gj_c)
        } else {
            let mut n_o = 0.0_f64;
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
                n_o += 0.5 * zo * zo * wronsk_e;
            }
            let mut n_c = 0.0_f64;
            let mut gj_c = 0.0_f64;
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
                    self.alpha_d_rem_au[c],
                    0.0,
                    1.0,
                );
                let l_minus = outer_logderiv_numerov_znet(
                    eps_c - h,
                    ch.outer_l,
                    self.r0,
                    self.alpha_d_rem_au[c],
                    0.0,
                    1.0,
                );
                let dlde = ((l_plus - l_minus) / (2.0 * h)).max(0.0);
                let nc_norm = 0.5 * pc * pc * dlde;
                n_c += nc_norm;
                gj_c += nc_norm
                    * jj_pair_lande_gj(
                        l_from_kappa(ch.target_kappa),
                        j_from_kappa(ch.target_kappa),
                        ch.outer_l,
                        ch.outer_j,
                        self.j_tot,
                    );
            }
            (n_o, n_c, gj_c)
        };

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

        let (k_raw, k_asymmetry) = match &bs.kind {
            BoundaryKind::Uncoupled { m1, m2, .. } => {
                // `K_raw = W^{-1} * M2 * M1^{-1} * W`
                let m1_inv = crate::linalg::lu_try_inverse(m1)?;
                let mut k_raw = crate::linalg::matmul(m2, &m1_inv);
                for i in 0..no {
                    for j in 0..no {
                        k_raw[(i, j)] *= bs.wronsk[j] / bs.wronsk[i];
                    }
                }
                let mut asym = 0.0_f64;
                for i in 0..no {
                    for j in (i + 1)..no {
                        asym = asym.max((k_raw[(i, j)] - k_raw[(j, i)]).abs());
                    }
                }
                (k_raw, asym)
            }
            BoundaryKind::Coupled { k_raw, k_asymmetry, .. } => (k_raw.clone(), *k_asymmetry),
        };
        let outer_match_residual = bs.outer_match_residual;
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

        Some(BlochMqdtEval {
            eps_au: eps0,
            nu,
            k_eff,
            k_asymmetry,
            outer_match_residual,
            eigen_mus,
            eigen_vecs,
        })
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
#[path = "../unit_tests/dcb/mqdt_bloch.rs"]
mod tests;
