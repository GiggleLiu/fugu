//! Atomic spectroscopy on a common spherical CCSD reference.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use super::dea::{DeaElectric, DeaHamiltonian, DeaTransitionDensity, DressedDeaOperator};
use super::dispersion::{
    current_peak_rss_bytes, CancelToken, CcWorkspaceEstimate, ResourceBudget, ResourceBudgetError,
    ResourceUsageReport,
};
use super::ea::{EaElectric, EaHRows, EaHamiltonian, EaRoot, EaTensor, EaTransitionResponse};
use super::sdt::{
    solve_ccsdt_core_with_active, ActiveTriplesSpace, EaInactCache, EaKetDriveCache,
    EaSdtCoreFieldResponse, EaSdtElectric, EaSdtHamiltonian, EaSdtTensor, EaSdtTransitionResponse,
    SdtSector, SdtStateCoreDerivative,
};
use super::sector_2p2h::Sector;
use super::tensor::triangle;
use super::triples::CoreTriples;
use super::{CcGroundPolarizabilities, EeElectric, EeResponse, EeSector, EeTensor};
use crate::constants::{l_letter, HA_TO_CM};
use crate::dcb::all_order::{
    residual_converged, solve_ccsd_core, solve_ccsd_core_checked, solve_ccsd_valence, ActiveOrb,
    CcsdCore, CoulombSpace, LccsdConfig,
};
use crate::dcb::breit::BreitMode;
use crate::dcb::bspline::DiracSpinor;
use crate::dcb::dirac_fock::{validate_closed_core, DcbConfig, DiracFockAtom};
use crate::dcb::fno::{
    build_fno_coulomb_space_with_multipoles, compute_valence_2p_ci_virtual_rdm,
    operator_response_virtual_rdms, operator_response_virtual_rdms_by_shell,
    CoreHoleMp2CbsRemainder, FnoConfig,
};
use crate::dcb::hyperfine::{
    a_mhz, add_radiative_m1_hfs_on_orbs, b_mhz, orbital_box_edge_weight, reduced_e2_hfs_on_orbs,
    reduced_m1_on_orbs, NuclearMagnetizationModel, SingleParticleShell, UniformBall,
};
use crate::dcb::ip_ccsd::IpHoleSelfEnergy;
use crate::dcb::multipole::{
    einstein_a_e1_s_inv, einstein_a_e2_s_inv, einstein_a_m1_s_inv, lande_g, reduced_e2_on_orbs,
    reduced_magnetic_dipole_on_orbs, reduced_magnetic_dipole_with_qed_on_orbs,
};
use crate::dcb::qed::{QedConfig, QedModel};

mod cbs;
use crate::{Method, RecoilMode};
use cbs::LowRung;

#[doc(hidden)]
pub const EA_CHANNELS: [i32; 5] = [-1, 1, -2, 2, -3];
const EA_F_CHANNELS: [i32; 2] = [3, -4];
const EE_SECTORS: [(usize, u8, usize); 4] = [(0, 1, 1), (1, 1, 2), (2, 1, 1), (2, 0, 2)];
const DEA_SECTORS: [(usize, u8, usize); 7] =
    [(0, 0, 2), (0, 1, 1), (1, 1, 3), (2, 1, 1), (2, 0, 2), (1, 0, 2), (3, 0, 1)];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NuclearMoments {
    /// Nuclear spin I. Use zero with zero magnetic moment for quadrupole-only input.
    pub spin_i: f64,
    pub mu_nm: f64,
    pub q_barn: Option<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CcSectorKind {
    OneValenceEa,
    ClosedShellEe,
    TwoValenceDea,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcConfig {
    pub z: u32,
    pub mass_number: Option<u32>,
    pub ion_charge: u32,
    pub l_max: usize,
    /// Number of retained virtual orbitals per kappa, including protected orbitals.
    pub n_fno: usize,
    pub n_spans: usize,
    /// Cavity radius in Bohr. Defaults to 40 for EA and 30 for EE.
    pub r_max: Option<f64>,
    /// Keep occupied shells at or above this energy. Zero correlates all shells.
    pub core_min_energy_au: f64,
    pub breit: BreitMode,
    #[serde(default = "default_cc_recoil")]
    pub recoil: RecoilMode,
    pub qed: QedConfig,
    pub nuclear_moments: Option<NuclearMoments>,
    /// Include core response in EA diagonal moments and both directions
    /// of every radiative transition at its signed frequency.
    pub include_relaxed_moments: bool,
    pub include_polarizability: bool,
    pub include_triples: bool,
    /// Number of outermost complete `(n, l)` closed core shells correlated with iterative
    /// `CCSDT`/`EA-EOM-CCSDT` triples when `include_triples` is true (`0` = all active core shells
    /// without cap). Positive values stop before exceeding
    /// `ActiveTriplesSpace::MAX_ACTIVE_TRIPLES_CORE_ELECTRONS` (14 electrons, always retaining at
    /// least the outermost complete `(n, l)` shell); the effective active triples space is
    /// reported in `CcReport::{triples_core_shells, triples_core_electrons}`.
    #[serde(default = "default_triples_core_nl")]
    pub triples_core_nl: usize,
    /// Optional active-space `l_max` override for composite focal-point `CCSD(big) + ΔCCSDT(act)`
    /// on one-valence EA (`None` = single-basis `CCSDT` in the main `(l_max, n_fno, core)` space).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_l_max: Option<usize>,
    /// Optional active-space `n_fno` override for composite focal-point `CCSD(big) + ΔCCSDT(act)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_n_fno: Option<usize>,
    /// Optional active-space `core_min_energy_au` override for composite focal-point
    /// `CCSD(big) + ΔCCSDT(act)`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_core_min_energy_au: Option<f64>,
    /// Optional per-`kappa` virtual orbital cap for projected active-virtual `EA-EOM-CCSDT`
    /// triples (retaining top orbitals by descending electronic NO projection score while keeping
    /// the full SD virtual space).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_virt_per_kappa: Option<usize>,
    /// Optional angular-momentum ceiling `l <= triples_virt_l_max` for projected active-virtual
    /// `EA-EOM-CCSDT` triples (`0` retains only `s`-wave triples).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_virt_l_max: Option<usize>,
    /// Extrapolate energies using the two highest virtual partial-wave cutoffs.
    #[serde(default)]
    pub include_cbs: bool,
    /// Use double-electron-attachment (`DEA-EOM-CCSD`, `2p + 3p1h` on the `X^{2+}` core) instead of
    /// closed-shell `EE-EOM-CCSD` for even-electron two-valence systems (`Be, Mg, Ca, Sr, Ba, Yb, Ra`).
    /// Requires `include_triples = false`.
    #[serde(default)]
    pub use_dea: bool,
}

fn default_triples_core_nl() -> usize {
    3
}

fn default_cc_recoil() -> RecoilMode {
    RecoilMode::RelativisticShabaev
}

impl Default for CcConfig {
    fn default() -> Self {
        Self {
            z: 3,
            mass_number: None,
            ion_charge: 0,
            l_max: 3,
            n_fno: 4,
            n_spans: 32,
            r_max: None,
            core_min_energy_au: -5.0,
            breit: BreitMode::FullStaticBreit,
            recoil: default_cc_recoil(),
            qed: QedConfig::default(),
            nuclear_moments: None,
            include_relaxed_moments: true,
            include_polarizability: true,
            include_triples: false,
            triples_core_nl: default_triples_core_nl(),
            triples_l_max: None,
            triples_n_fno: None,
            triples_core_min_energy_au: None,
            triples_virt_per_kappa: None,
            triples_virt_l_max: None,
            include_cbs: false,
            use_dea: false,
        }
    }
}

impl CcConfig {
    fn has_composite_triples_options(&self) -> bool {
        self.triples_l_max.is_some()
            || self.triples_n_fno.is_some()
            || self.triples_core_min_energy_au.is_some()
    }

    fn is_composite_ea_triples(&self, kind: CcSectorKind) -> bool {
        kind == CcSectorKind::OneValenceEa
            && self.include_triples
            && self.has_composite_triples_options()
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CcStateReport {
    #[serde(rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub field_methods: BTreeMap<String, Vec<Method>>,
    pub label: String,
    pub j: f64,
    /// 0 for even, 1 for odd.
    pub parity: u8,
    pub root_index: usize,
    /// Positive binding energy for a bound EA state, excitation energy for EE.
    pub energy_au: f64,
    pub energy_cm: f64,
    /// Connected triples shift to `energy_cm` (already included in `energy_cm` for iterative or
    /// composite `CCSDT`; additive beyond CCSD for perturbative triples).
    pub triples_shift_cm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cbs_shift_cm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_cbs_shift_cm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cbs_energy_cm: Option<f64>,
    pub g_j: Option<f64>,
    pub g_j_relaxed: Option<f64>,
    pub hfs_a_per_gi_mhz: Option<f64>,
    pub hfs_a_mhz: Option<f64>,
    pub hfs_a_fixed_mhz: Option<f64>,
    pub hfs_b_per_q_mhz_per_barn: Option<f64>,
    pub hfs_b_mhz: Option<f64>,
    pub hfs_b_fixed_mhz: Option<f64>,
    pub alpha0_au: Option<f64>,
    pub alpha2_au: Option<f64>,
    /// Lifetime against the downward lines included in this report.
    pub lifetime_s: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcTransitionReport {
    #[serde(rename = "method")]
    pub methods: Vec<Method>,
    pub upper: String,
    pub lower: String,
    pub multipole: String,
    pub omega_cm: f64,
    pub wavelength_nm: f64,
    /// Reduced transition magnitude. EA and DEA validate the signed biorthogonal product
    /// `sqrt((-1)^{J_a - J_b} M_{ab} M_{ba})`; closed-shell EE uses absolute reduced products.
    pub reduced_me: f64,
    pub units: String,
    pub einstein_a_s_inv: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OmittedTransition {
    pub multipole: String,
    pub upper: String,
    pub lower: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CcReport {
    #[serde(rename = "method")]
    pub methods: Vec<Method>,
    pub field_methods: BTreeMap<String, Vec<Method>>,
    pub z: u32,
    pub mass_number: Option<u32>,
    #[serde(default)]
    pub recoil_mode: RecoilMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recoil_mass_amu: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qed_model: Option<QedModel>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cbs_l_pair: Option<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub core_corr_cbs_au: Option<f64>,
    pub ion_charge: u32,
    pub sector_kind: CcSectorKind,
    pub active_core_electrons: usize,
    /// Occupied active Dirac subshells as (n, kappa).
    pub active_core_shells: Vec<(usize, i32)>,
    /// Effective core electron count correlated with iterative `CCSDT`/`EA-EOM-CCSDT` triples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_core_electrons: Option<usize>,
    /// Effective complete `(n, l)` closed core shell labels (e.g. `["4s", "4p"]`) correlated with
    /// iterative `CCSDT`/`EA-EOM-CCSDT` triples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_core_shells: Option<Vec<String>>,
    /// Active-space `l_max` used for the `ΔCCSDT(act)` step of a composite focal-point EA run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_l_max: Option<usize>,
    /// Active-space `n_fno` used for the `ΔCCSDT(act)` step of a composite focal-point EA run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_n_fno: Option<usize>,
    /// Optional per-`kappa` virtual cap used for projected active-virtual `EA-EOM-CCSDT` triples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_virt_per_kappa: Option<usize>,
    /// Optional angular-momentum ceiling used for projected active-virtual `EA-EOM-CCSDT` triples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_virt_l_max: Option<usize>,
    /// Active-space virtual radial count used for `ΔCCSDT(act)` in a composite EA run or for
    /// projected active-virtual `EA-EOM-CCSDT` triples.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triples_n_virt_radials: Option<usize>,
    pub n_virt_radials: usize,
    pub l_max: usize,
    pub n_fno: usize,
    pub core_corr_au: f64,
    pub ground_alpha0_eom_au: Option<f64>,
    pub ground_alpha0_ccsd_au: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clock_magic_wavelength_nm: Option<f64>,
    pub states: Vec<CcStateReport>,
    pub transitions: Vec<CcTransitionReport>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub omitted_transitions: Vec<OmittedTransition>,
    pub wall_time_s: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setup_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub solve_time_s: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_rss_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_valence_edge_weight: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub box_warning: Option<String>,
}

const CC_BOX_WARN_EDGE_WEIGHT: f64 = 1.0e-4;

#[derive(Clone, Copy)]
struct PropertiesLimits<'a> {
    cancel: Option<&'a CancelToken>,
    #[cfg(not(target_arch = "wasm32"))]
    deadline: Option<Instant>,
    #[cfg(not(target_arch = "wasm32"))]
    timeout_ms: u64,
}

impl<'a> PropertiesLimits<'a> {
    fn bounded(budget: ResourceBudget, cancel: Option<&'a CancelToken>) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        let start = Instant::now();
        #[cfg(target_arch = "wasm32")]
        let _ = budget;
        Self {
            cancel,
            #[cfg(not(target_arch = "wasm32"))]
            deadline: budget.wall_timeout_ms.map(|ms| start + Duration::from_millis(ms)),
            #[cfg(not(target_arch = "wasm32"))]
            timeout_ms: budget.wall_timeout_ms.unwrap_or(0),
        }
    }

    fn unbounded() -> Self {
        Self {
            cancel: None,
            #[cfg(not(target_arch = "wasm32"))]
            deadline: None,
            #[cfg(not(target_arch = "wasm32"))]
            timeout_ms: 0,
        }
    }

    fn check(&self, stage: &'static str) -> Result<()> {
        if self.cancel.is_some_and(CancelToken::is_cancelled) {
            return Err(ResourceBudgetError::Cancelled { stage }.into());
        }
        #[cfg(not(target_arch = "wasm32"))]
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            return Err(ResourceBudgetError::TimeBudgetExceeded {
                timeout_ms: self.timeout_ms,
                stage,
            }
            .into());
        }
        Ok(())
    }
}

fn setup_df_l_max(cfg: &CcConfig, kind: CcSectorKind, occupied_l: usize) -> usize {
    if kind == CcSectorKind::TwoValenceDea && cfg.l_max >= 2 {
        cfg.l_max.max(occupied_l).max(6)
    } else {
        cfg.l_max.max(occupied_l)
    }
}

/// Checked preflight workspace estimate for `compute_cc_properties` (EA, EE, or DEA) before allocation.
pub fn estimate_cc_properties_workspace(cfg: &CcConfig) -> Result<CcWorkspaceEstimate> {
    let kind = cc_sector(cfg)?;
    validate_cc_sector_options(cfg, kind)?;
    if cfg.is_composite_ea_triples(kind) {
        let big_cfg = CcConfig {
            include_triples: false,
            triples_l_max: None,
            triples_n_fno: None,
            triples_core_min_energy_au: None,
            ..cfg.clone()
        };
        let act_cfg = CcConfig {
            l_max: cfg.triples_l_max.unwrap_or(cfg.l_max),
            n_fno: cfg.triples_n_fno.unwrap_or(cfg.n_fno),
            core_min_energy_au: cfg.triples_core_min_energy_au.unwrap_or(cfg.core_min_energy_au),
            include_cbs: false,
            triples_l_max: None,
            triples_n_fno: None,
            triples_core_min_energy_au: None,
            ..cfg.clone()
        };
        let big_est = estimate_cc_properties_workspace(&big_cfg)?;
        let act_est = estimate_cc_properties_workspace(&act_cfg)?;
        return Ok(if act_est.total_bytes >= big_est.total_bytes { act_est } else { big_est });
    }
    let z_net = cfg.ion_charge
        + match kind {
            CcSectorKind::OneValenceEa => 1,
            CcSectorKind::ClosedShellEe => 0,
            CcSectorKind::TwoValenceDea => 2,
        };
    let occupied = validate_closed_core(cfg.z, z_net).map_err(anyhow::Error::msg)?;
    if kind == CcSectorKind::TwoValenceDea {
        ensure!(!occupied.is_empty(), "DEA-EOM-CCSD requires a nonempty closed-shell X^2+ core");
    }
    ensure!(
        cfg.l_max >= 1 && cfg.n_fno >= 1 && cfg.n_spans >= 4,
        "CC properties need l-max >= 1, n-virt >= 1 and n-spans >= 4"
    );
    if let Some(a) = cfg.mass_number {
        ensure!(a >= cfg.z, "isotope mass number A={a} must be >= Z={}", cfg.z);
    }
    let occupied_l = occupied.iter().map(|o| o.1).max().unwrap_or(0);
    let active_l = cfg.l_max.max(occupied_l) as u64;
    let active_channels = active_l.saturating_mul(2).saturating_add(1);
    let virt_l = cfg.l_max as u64;
    let virt_channels = virt_l.saturating_mul(2).saturating_add(1);
    let setup_l = setup_df_l_max(cfg, kind, occupied_l) as u64;
    let channels = setup_l.saturating_mul(2).saturating_add(1);
    let order = DcbConfig::standard(cfg.z, cfg.mass_number, z_net).order_k as u64;
    let grid_points =
        (cfg.n_spans as u64).saturating_mul(order.max(setup_l.saturating_add(3)).saturating_add(2));
    let occupied_orbitals = occupied.len() as u64;
    let retained = cfg.n_fno as u64;
    let orbitals = occupied_orbitals
        .saturating_add(channels.saturating_mul(retained.saturating_add(1).max(24)));
    let product = |dims: &[u64]| dims.iter().copied().fold(8u64, u64::saturating_mul);
    let (radial_bytes, factor_bytes) = super::dispersion::estimate_radial_and_factor_bytes(
        cfg.breit,
        channels,
        grid_points,
        orbitals,
    );
    // FNO retention stops at `cfg.l_max`; keep `occupied_l` separate for integral/setup ranks.
    let retained_virtuals =
        if matches!(kind, CcSectorKind::OneValenceEa | CcSectorKind::TwoValenceDea) {
            let l_low = virt_l.min(2); // l = 1..=min(l_max, 2), two kappa channels each
            let s_orbs = retained;
            let low_orbs = l_low.saturating_mul(2).saturating_mul(retained);
            let f_orbs = if virt_l >= 3 { 2u64.saturating_mul(retained.min(4)) } else { 0 };
            let hi_orbs =
                virt_l.saturating_sub(3).saturating_mul(2).saturating_mul(retained.min(2));
            s_orbs.saturating_add(low_orbs).saturating_add(f_orbs).saturating_add(hi_orbs)
        } else {
            virt_channels.saturating_mul(retained)
        };
    let pairs = |n: u64| n.saturating_mul(n.saturating_add(1)) / 2;
    let hole_ranks = 2 * occupied_l as u64 + 2;
    let doubles = pairs(occupied_orbitals)
        .saturating_mul(pairs(retained_virtuals))
        .saturating_mul(hole_ranks)
        .saturating_mul(3);
    let triples_factor: u64 = if cfg.include_triples { 8 } else { 1 };
    let response_bytes = match kind {
        CcSectorKind::OneValenceEa => {
            let sd_dim =
                occupied_orbitals.saturating_mul(retained_virtuals).saturating_add(doubles);
            // `ea_3p2h_bytes` and `core_3p3h_bytes` are accounted explicitly below, so keep
            // `base` scoped to SD Krylov/response vectors instead of multiplying by `triples_factor`.
            let j_channels = (2 * (2 * virt_l + 1)).max(1);
            let avg_pp_per_ch = pairs(retained_virtuals).saturating_mul(3).div_ceil(j_channels);
            let dense_vvvv_bytes = j_channels
                .saturating_mul(avg_pp_per_ch)
                .saturating_mul(avg_pp_per_ch)
                .saturating_mul(8)
                .min(384 * 1024 * 1024);
            let base = product(&[sd_dim, 64]).saturating_add(dense_vvvv_bytes);
            if cfg.include_triples {
                // Scope iterative CCSDT/EA-EOM-CCSDT triples workspace to the outermost
                // `cfg.triples_core_nl` complete `(n, l)` closed core shells (`0` = all active),
                // matching `ActiveTriplesSpace::new` including its 14-electron cap for positive values.
                let triples_occupied: Vec<_> = if cfg.triples_core_nl == 0 {
                    occupied.clone()
                } else {
                    let mut shells: std::collections::BTreeMap<(usize, usize), usize> =
                        std::collections::BTreeMap::new();
                    for o in &occupied {
                        let deg = 2 * o.3.unsigned_abs() as usize;
                        *shells.entry((o.0, o.1)).or_insert(0) += deg;
                    }
                    let mut by_energy: Vec<((usize, usize), usize)> = shells.into_iter().collect();
                    by_energy.sort_by_key(|&((n, l), _)| std::cmp::Reverse((n + l, n)));
                    let mut keep: std::collections::BTreeSet<(usize, usize)> =
                        std::collections::BTreeSet::new();
                    let mut used_e = 0usize;
                    for (nl, shell_e) in by_energy.into_iter().take(cfg.triples_core_nl) {
                        if !keep.is_empty()
                            && used_e + shell_e > super::sdt::MAX_ACTIVE_TRIPLES_CORE_ELECTRONS
                        {
                            break;
                        }
                        keep.insert(nl);
                        used_e += shell_e;
                    }
                    occupied.iter().copied().filter(|o| keep.contains(&(o.0, o.1))).collect()
                };
                let count_holes = |orbs: &[(usize, usize, f64, i32)]| -> (u64, u64, u64) {
                    let mut hg = 0u64;
                    let mut ht = 0u64;
                    for (ia, oa) in orbs.iter().enumerate() {
                        let ja = 2 * oa.3.unsigned_abs() as i32 - 1; // 2*j_a
                        for (ib, ob) in orbs.iter().enumerate().skip(ia) {
                            let jb = 2 * ob.3.unsigned_abs() as i32 - 1; // 2*j_b
                            let jh_lo = (ja - jb).abs() / 2;
                            let jh_hi = (ja + jb) / 2;
                            for j_h in jh_lo..=jh_hi {
                                if ia == ib && j_h % 2 != 0 {
                                    continue;
                                }
                                hg = hg.saturating_add(1);
                                for oc in orbs.iter().skip(ib) {
                                    let jc = 2 * oc.3.unsigned_abs() as i32 - 1; // 2*j_c
                                    let jt2_lo = (2 * j_h - jc).abs();
                                    let jt2_hi = 2 * j_h + jc;
                                    ht = ht.saturating_add(((jt2_hi - jt2_lo) / 2 + 1) as u64);
                                }
                            }
                        }
                    }
                    let spin_o: u64 =
                        orbs.iter().map(|o| 2u64.saturating_mul(o.3.unsigned_abs() as u64)).sum();
                    (hg, ht, spin_o)
                };
                let (hole_groups, hole_triples, core_spin_orbitals) =
                    count_holes(&triples_occupied);
                let (triples_virt_channels, triples_retained_virtuals) = {
                    let tv_l = cfg.triples_virt_l_max.map_or(virt_l, |ml| virt_l.min(ml as u64));
                    let tv_ch = tv_l.saturating_mul(2).saturating_add(1);
                    let cap =
                        cfg.triples_virt_per_kappa.map_or(retained, |c| retained.min(c as u64));
                    let s_orbs = cap;
                    let low_orbs = tv_l.min(2).saturating_mul(2).saturating_mul(cap);
                    let f_orbs = if tv_l >= 3 { 2u64.saturating_mul(cap.min(4)) } else { 0 };
                    let hi_orbs =
                        tv_l.saturating_sub(3).saturating_mul(2).saturating_mul(cap.min(2));
                    let tv_rad = s_orbs
                        .saturating_add(low_orbs)
                        .saturating_add(f_orbs)
                        .saturating_add(hi_orbs);
                    (tv_ch, tv_rad)
                };
                let ch_denom = triples_virt_channels.max(1);
                let p_triples = triples_retained_virtuals
                    .saturating_mul(triples_retained_virtuals.saturating_add(1))
                    .saturating_mul(triples_retained_virtuals.saturating_add(2))
                    / 6;
                let p_triples = p_triples.saturating_mul(triples_virt_channels);
                let ea_t3_dim = p_triples.saturating_mul(hole_groups) / ch_denom;
                let core_t3_k0 = if core_spin_orbitals >= 3 {
                    p_triples.saturating_mul(hole_triples) / (2u64.saturating_mul(ch_denom))
                } else {
                    0
                };
                let core_t3_resp = if cfg.include_relaxed_moments || cfg.include_polarizability {
                    core_t3_k0.saturating_mul(5)
                } else {
                    0
                };
                // Account for materialized `CoreT3Basis::inactive_scalar` and `InactiveEa3p2h`
                // complements whenever core or virtual triples spaces are projected and response
                // properties are requested.
                let is_core_projected = triples_occupied.len() < occupied.len();
                let is_virt_projected =
                    cfg.triples_virt_per_kappa.is_some() || cfg.triples_virt_l_max.is_some();
                let q3_bytes = if (is_core_projected || is_virt_projected)
                    && (cfg.include_relaxed_moments || cfg.include_polarizability)
                {
                    let (full_hg, full_ht, full_so) = count_holes(&occupied);
                    let full_p_triples = retained_virtuals
                        .saturating_mul(retained_virtuals.saturating_add(1))
                        .saturating_mul(retained_virtuals.saturating_add(2))
                        / 6;
                    let full_p_triples = full_p_triples.saturating_mul(active_channels);
                    let full_core_t3 = if full_so >= 3 {
                        full_p_triples.saturating_mul(full_ht)
                            / (2u64.saturating_mul(active_channels.max(1)))
                    } else {
                        0
                    };
                    let inact_core_t3 = full_core_t3.saturating_sub(core_t3_k0);
                    // CoreT3State (16B) + diagonal (8B) + scratch (8B) = 32B per scalar state.
                    let scalar_q3_bytes = inact_core_t3.saturating_mul(32);
                    let ea_q3_bytes = if is_virt_projected {
                        full_p_triples
                            .saturating_mul(full_hg)
                            .div_ceil(active_channels.max(1))
                            .saturating_mul(16)
                    } else {
                        0
                    };
                    scalar_q3_bytes.saturating_add(ea_q3_bytes)
                } else {
                    0
                };
                // Iterative CCSDT (`Core33Plan`), EA-EOM-CCSDT (Davidson + `EaActionPlan` +
                // `ket_cache`), and response `SdtSector` (`Core33Plan` shared hits + Krylov).
                let core_3p3h_bytes = core_t3_k0.saturating_mul(4096);
                let ea_3p2h_bytes = ea_t3_dim.saturating_mul(4096);
                let resp_bytes = if core_t3_resp > 0 {
                    let act_p_pairs = triples_retained_virtuals
                        .saturating_mul(triples_retained_virtuals.saturating_add(1))
                        / 2;
                    let all_p_pairs =
                        retained_virtuals.saturating_mul(retained_virtuals.saturating_add(1)) / 2;
                    let w_vvvv_cap_bytes = act_p_pairs
                        .saturating_mul(all_p_pairs)
                        .saturating_mul(8)
                        .min(64 * 1024 * 1024);
                    let retained_plans = if cfg.include_polarizability { 3u64 } else { 1u64 };
                    let flat_w_vovo_bytes = (2 * cfg.l_max as u64 + 1)
                        .saturating_mul(retained_virtuals)
                        .saturating_mul(retained_virtuals)
                        .saturating_mul(occupied_orbitals)
                        .saturating_mul(occupied_orbitals)
                        .saturating_mul(8)
                        .min(16 * 1024 * 1024);
                    core_t3_resp
                        .saturating_mul(12_288)
                        .saturating_add(w_vvvv_cap_bytes.saturating_mul(retained_plans + 1))
                        .saturating_add(flat_w_vovo_bytes)
                } else {
                    0
                };
                base.saturating_add(core_3p3h_bytes)
                    .saturating_add(ea_3p2h_bytes)
                    .saturating_add(resp_bytes)
                    .saturating_add(q3_bytes)
            } else {
                base
            }
        }
        CcSectorKind::ClosedShellEe => product(&[
            occupied_orbitals.saturating_mul(retained_virtuals).saturating_add(doubles),
            128u64.saturating_mul(triples_factor),
        ]),
        CcSectorKind::TwoValenceDea => {
            // Include repeated-radial 3p configurations, angular coupling multiplicity (~active_channels),
            // per-peel sparse contraction plans + temporary tensor workspaces (~16*v + 512 words
            // per coupled 3p1h state), plus IP-CCSD 2h1p spectral/Arnoldi self-energy workspaces.
            let triples_with_repeats = retained_virtuals
                .saturating_add(2)
                .saturating_mul(retained_virtuals.saturating_add(1))
                .saturating_mul(retained_virtuals)
                / 6;
            let coupled_3p1h = occupied_orbitals
                .saturating_mul(triples_with_repeats)
                .saturating_mul(active_channels);
            let words_per_state = retained_virtuals.saturating_mul(16).saturating_add(512);
            // Per core channel, `IpHoleSelfEnergy::build` constructs a dense `(n1 + n2)^2`
            // `IpMatrix` and copies its `n2 x n2` `2h1p` block (also retained on direct fallback).
            // Count both peak dense build workspace and quadratic per-channel fallback storage.
            let core_channels =
                occupied.iter().map(|o| o.3).collect::<std::collections::BTreeSet<_>>().len()
                    as u64;
            let n2_ip = pairs(occupied_orbitals)
                .saturating_mul(retained_virtuals)
                .saturating_mul(hole_ranks)
                .div_ceil(active_channels.max(1));
            let dim_ip = occupied_orbitals.saturating_add(n2_ip);
            let ip_bytes = product(&[core_channels.saturating_add(2), dim_ip, dim_ip]);
            // Bare MP2 CBS `2h1p` remainder channels store linear `O(n2_cbs)` pair lists plus
            // rational-Krylov projections (`m <= 41 * n1`), while `BareMp2OpBlock` projects in
            // bounded 64-column chunks or falls back to matrix-free `Direct` evaluation.
            let cbs_virtuals = channels.saturating_mul(retained.saturating_add(1).max(24));
            let n2_cbs = pairs(occupied_orbitals)
                .saturating_mul(cbs_virtuals)
                .saturating_mul(hole_ranks)
                .div_ceil(channels.max(1));
            let cbs_ip_bytes = product(&[core_channels.saturating_add(2), n2_cbs, 128]);
            product(&[coupled_3p1h, words_per_state])
                .saturating_add(product(&[doubles, 256]))
                .saturating_add(ip_bytes)
                .saturating_add(cbs_ip_bytes)
        }
    };
    let total_bytes = radial_bytes.saturating_add(factor_bytes).saturating_add(response_bytes);
    let limiting_dimension = if response_bytes >= factor_bytes && response_bytes >= radial_bytes {
        if kind == CcSectorKind::TwoValenceDea {
            "cc_3p1h_amplitudes"
        } else if cfg.include_triples {
            "cc_triples_amplitudes"
        } else {
            "cc_2p2h_amplitudes"
        }
    } else if factor_bytes >= radial_bytes {
        "orbital_coulomb_factors"
    } else {
        "radial_bspline_grid"
    };
    Ok(CcWorkspaceEstimate {
        total_bytes,
        radial_bytes,
        factor_bytes,
        response_bytes,
        limiting_dimension,
        grid_points,
        channels,
        occupied_orbitals,
        retained_virtuals,
    })
}

/// Check `compute_cc_properties` workspace requirements against `budget` before allocating.
pub fn check_cc_properties_budget(
    cfg: &CcConfig,
    budget: ResourceBudget,
) -> Result<CcWorkspaceEstimate> {
    super::dispersion::enforce_workspace_budget(estimate_cc_properties_workspace(cfg)?, budget)
}

/// Load a report for this exact configuration, or compute and cache it.
pub fn compute_cc_properties_cached(cfg: &CcConfig, cache_dir: Option<&Path>) -> Result<CcReport> {
    // JSON encodes nonfinite numbers as null, which would alias absent inputs.
    let cache_dir = cache_dir.filter(|_| {
        cfg.r_max.is_none_or(f64::is_finite)
            && cfg.core_min_energy_au.is_finite()
            && cfg.triples_core_min_energy_au.is_none_or(f64::is_finite)
            && cfg.nuclear_moments.as_ref().is_none_or(|n| {
                n.spin_i.is_finite() && n.mu_nm.is_finite() && n.q_barn.is_none_or(f64::is_finite)
            })
    });
    // One-valence EA uses protected response FNOs with the partial-wave pyramid;
    // two-valence DEA uses multiplet-weighted valence FNOs; closed-shell EE uses core-only FNOs.
    let version = match cc_sector(cfg)? {
        CcSectorKind::ClosedShellEe => 10,
        CcSectorKind::TwoValenceDea => 17,
        CcSectorKind::OneValenceEa => 20,
    };
    let prefix = format!("cc_report_v{version}_z{}_q{}", cfg.z, cfg.ion_charge);
    let recoil_mass_amu = (cfg.recoil != RecoilMode::None)
        .then(|| crate::dcb::dirac_fock::resolved_nuclear_mass_amu(cfg.z, cfg.mass_number));
    let expected_qed_model = cfg.qed.any_enabled().then_some(cfg.qed.model);
    crate::disk_cache::load_or_compute_json(
        cache_dir,
        &prefix,
        &(env!("CARGO_PKG_VERSION"), cfg, recoil_mass_amu),
        true,
        |r: &CcReport| cc_report_cache_matches(r, cfg, recoil_mass_amu, expected_qed_model),
        || compute_cc_properties(cfg),
    )
}

fn cc_report_cache_matches(
    r: &CcReport,
    cfg: &CcConfig,
    recoil_mass_amu: Option<f64>,
    expected_qed_model: Option<QedModel>,
) -> bool {
    let expected_cbs =
        if cfg.include_cbs { cfg.l_max.checked_sub(1).map(|lo| (lo, cfg.l_max)) } else { None };
    let projected_virt = cfg.triples_virt_per_kappa.is_some() || cfg.triples_virt_l_max.is_some();
    let radials_ok =
        !projected_virt || r.triples_n_virt_radials.is_some_and(|tv| tv <= r.n_virt_radials);
    r.recoil_mode == cfg.recoil
        && r.recoil_mass_amu == recoil_mass_amu
        && r.qed_model == expected_qed_model
        && r.cbs_l_pair == expected_cbs
        && r.triples_virt_per_kappa == cfg.triples_virt_per_kappa
        && r.triples_virt_l_max == cfg.triples_virt_l_max
        && radials_ok
}

#[doc(hidden)]
pub fn core_cutoff(orbitals: &[DiracSpinor], requested: f64) -> Option<f64> {
    if requested >= 0.0 {
        return None;
    }
    let mut shells = BTreeMap::new();
    for o in orbitals {
        let energy = o.energy_au;
        let (deep, shallow) = shells.entry((o.n, o.l)).or_insert((energy, energy));
        *deep = deep.min(energy);
        *shallow = shallow.max(energy);
    }
    let mut cutoff = shells
        .values()
        .map(|(_, shallow)| *shallow)
        .reduce(f64::max)
        .map_or(requested, |shallowest| requested.min(shallowest));

    loop {
        // Lowering the cutoff past one doublet can admit another with an
        // overlapping energy range. Close those shells as well.
        let closed = shells
            .values()
            .filter(|(_, shallow)| *shallow >= cutoff)
            .map(|(deep, _)| *deep)
            .fold(cutoff, f64::min);
        if closed == cutoff {
            return Some(cutoff);
        }
        cutoff = closed;
    }
}

/// Select the `max_nl_shells` outermost complete `(n, l)` closed core shells without ever
/// splitting a spin-orbit doublet. Returns `None` when the core has `<= max_nl_shells` shells.
#[doc(hidden)]
pub fn outer_closed_nl_cutoff(orbitals: &[DiracSpinor], max_nl_shells: usize) -> Option<f64> {
    if max_nl_shells == 0 {
        return None;
    }
    let mut shells: BTreeMap<(usize, usize), (f64, f64)> = BTreeMap::new();
    for o in orbitals {
        let energy = o.energy_au;
        let (deep, shallow) = shells.entry((o.n, o.l)).or_insert((energy, energy));
        *deep = deep.min(energy);
        *shallow = shallow.max(energy);
    }
    if shells.len() <= max_nl_shells {
        return None;
    }
    let mut ordered: Vec<(f64, f64)> = shells.into_values().collect();
    // Sort shallowest (least bound) first.
    ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
    let requested = ordered[max_nl_shells - 1].0;
    core_cutoff(orbitals, requested)
}

fn cc_sector(cfg: &CcConfig) -> Result<CcSectorKind> {
    let electrons = cfg.z.checked_sub(cfg.ion_charge).context("ion charge exceeds Z")?;
    ensure!(electrons > 0, "CC properties require at least one electron");
    if cfg.use_dea {
        ensure!(
            electrons >= 2 && electrons % 2 == 0,
            "DEA-EOM-CCSD requires an even-electron atom or ion with at least 2 electrons"
        );
        return Ok(CcSectorKind::TwoValenceDea);
    }
    Ok(if electrons % 2 == 1 { CcSectorKind::OneValenceEa } else { CcSectorKind::ClosedShellEe })
}

fn resolved_magnetization_model(df: &DiracFockAtom, cfg: &CcConfig) -> NuclearMagnetizationModel {
    if let Some(nm) = &cfg.nuclear_moments {
        let mass_a =
            cfg.mass_number.unwrap_or_else(|| crate::dcb::nucleus::default_mass_number(cfg.z));
        if let Some(rec) = crate::nuclear_data::NuclearData::get(cfg.z, mass_a) {
            return SingleParticleShell::from_nuclear_data(
                &df.cfg.nuclear,
                cfg.z,
                mass_a,
                nm.spin_i,
                &rec.parity,
                nm.mu_nm,
            );
        }
    }
    UniformBall::from_nuclear_model(&df.cfg.nuclear)
}

/// Shared protected-response FNO configuration for one-valence EA calculations.
///
/// Retains the leading electronic MP2 natural orbitals (`P_el`) and augments the orthogonal
/// complement (`Q_el = I - P_el`) with bare-denominator equal-weight `{E1, M1_hfs, E2_hfs}`
/// core and valence first-order response RDMs on `l <= 3` while protecting `g`-wave (`l >= 4`)
/// correlation orbitals via `response_aug_max_by_l`.
#[allow(clippy::too_many_arguments)]
pub(in crate::dcb) fn build_ea_fno_config(
    df: &DiracFockAtom,
    full: &CoulombSpace,
    targets: &[(i32, usize)],
    frozen_by_kap: &BTreeMap<i32, usize>,
    l_max: usize,
    n_fno: usize,
    cutoff: Option<f64>,
    kernel_rank_tol: f64,
    min_secondary_by_l: BTreeMap<usize, usize>,
) -> FnoConfig {
    let hfs_m1 =
        reduced_m1_on_orbs(df, &full.orbs, UniformBall::from_nuclear_model(&df.cfg.nuclear));
    let hfs_e2 = reduced_e2_hfs_on_orbs(
        df,
        &full.orbs,
        UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear),
    );
    let mut response_aug_rdms = Vec::with_capacity(6);
    for (name, mat) in [("E1", &full.z_e1[..]), ("M1_hfs", &hfs_m1[..]), ("E2_hfs", &hfs_e2[..])] {
        let (d_core, d_val) =
            operator_response_virtual_rdms_by_shell(full, mat, targets, frozen_by_kap);
        response_aug_rdms.push((format!("{name}_core"), d_core));
        response_aug_rdms.push((format!("{name}_val"), d_val));
    }
    let mut response_aug_max_by_l = BTreeMap::new();
    response_aug_max_by_l.insert(0, 4);
    response_aug_max_by_l.insert(1, 3);
    response_aug_max_by_l.insert(2, 2);
    response_aug_max_by_l.insert(3, 2);
    for l in 4..=l_max {
        response_aug_max_by_l.insert(l, 0);
    }
    FnoConfig {
        l_max,
        n_virt_keep_per_kappa: n_fno,
        max_virt_keep_by_l: crate::dcb::fno::partial_wave_pyramid_caps(l_max, n_fno),
        min_secondary_by_l,
        frozen_valence_by_kappa: frozen_by_kap.clone(),
        valence_states: targets.to_vec(),
        response_aug_rdms,
        response_aug_max_per_kappa: 2,
        response_aug_max_by_l,
        core_min_energy_au: cutoff,
        kernel_rank_tol,
        compute_fno_mp2_diagnostics: false,
        ..FnoConfig::default()
    }
}

pub(super) fn closed_shell_reference(cfg: &CcConfig) -> Result<(CoulombSpace, CcsdCore)> {
    let kind = cc_sector(cfg)?;
    ensure!(kind == CcSectorKind::ClosedShellEe, "dispersion requires a closed-shell CC reference");
    ensure!(
        !cfg.include_cbs,
        "CBS partial-wave extrapolation is not supported for CCSD dispersion"
    );
    let (_, cs, cc, _, _, _) = cc_reference(cfg, kind, PropertiesLimits::unbounded())?;
    Ok((cs, cc))
}

type CcReference = (
    DiracFockAtom,
    CoulombSpace,
    CcsdCore,
    LccsdConfig,
    Option<CoreHoleMp2CbsRemainder>,
    Option<(LowRung, f64)>,
);

fn cc_reference(
    cfg: &CcConfig,
    kind: CcSectorKind,
    limits: PropertiesLimits<'_>,
) -> Result<CcReference> {
    let z_net = cfg.ion_charge
        + match kind {
            CcSectorKind::OneValenceEa => 1,
            CcSectorKind::ClosedShellEe => 0,
            CcSectorKind::TwoValenceDea => 2,
        };
    let occupied = validate_closed_core(cfg.z, z_net).map_err(anyhow::Error::msg)?;
    if kind == CcSectorKind::TwoValenceDea {
        ensure!(!occupied.is_empty(), "DEA-EOM-CCSD requires a nonempty closed-shell X^2+ core");
    }
    ensure!(cfg.n_fno > 0, "FNO count must be positive");
    ensure!(cfg.n_spans >= 4, "at least four B-spline spans are required");
    ensure!(cfg.l_max >= 1, "l_max must be at least one");
    if let Some(a) = cfg.mass_number {
        ensure!(a >= cfg.z, "isotope mass number A={a} must be >= Z={}", cfg.z);
    }
    ensure!(cfg.core_min_energy_au.is_finite(), "core energy cutoff must be finite");
    if let Some(n) = &cfg.nuclear_moments {
        ensure!(
            n.spin_i.is_finite()
                && n.spin_i >= 0.0
                && n.mu_nm.is_finite()
                && (n.spin_i > 0.0 || n.mu_nm == 0.0)
                && n.q_barn.is_none_or(f64::is_finite),
            "invalid nuclear spin or moments"
        );
    }

    let occupied_l = occupied.iter().map(|&(_, l, _, _)| l).max().unwrap_or(0);
    let mut df_cfg = DcbConfig::standard(cfg.z, cfg.mass_number, z_net);
    df_cfg.l_max = setup_df_l_max(cfg, kind, occupied_l);
    df_cfg.n_spans = cfg.n_spans;
    df_cfg.r_max =
        cfg.r_max.unwrap_or(if kind == CcSectorKind::ClosedShellEe { 30.0 } else { 40.0 });
    ensure!(df_cfg.r_max.is_finite() && df_cfg.r_max > 0.0, "invalid cavity radius");
    df_cfg.order_k = df_cfg.order_k.max(df_cfg.l_max + 3);
    df_cfg.n_gauss = df_cfg.order_k + 2;
    df_cfg.breit_mode = cfg.breit;
    df_cfg.breit_in_scf = cfg.breit != BreitMode::None;
    df_cfg.recoil_mode = cfg.recoil;
    df_cfg.recoil_in_scf = cfg.recoil != RecoilMode::None;
    df_cfg.qed = cfg.qed;
    df_cfg.qed_in_scf = cfg.qed.any_enabled();
    let df = DiracFockAtom::solve(df_cfg);
    ensure!(df.scf_converged, "DF residual {:e}", df.scf_final_dv);

    let cutoff = core_cutoff(&df.core_orbitals, cfg.core_min_energy_au);
    let active_l = df
        .core_orbitals
        .iter()
        .filter(|o| cutoff.is_none_or(|min| o.energy_au >= min))
        .map(|o| o.l)
        .max()
        .unwrap_or(0);
    let (recoil_mode, recoil_mass_me) = df.correlated_recoil();
    let mut solver_cfg = LccsdConfig {
        l_max: cfg.l_max,
        k_max: 2 * cfg.l_max.max(active_l)
            + usize::from(df.correlated_breit_mode() != crate::dcb::breit::BreitMode::None),
        breit_mode: df.correlated_breit_mode(),
        recoil_mode,
        recoil_mass_me,
        n_virt_per_kappa: 24.max(cfg.n_fno + 1),
        core_min_energy_au: cutoff,
        kernel_rank_tol: 1e-12,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
    limits.check("coulomb_space")?;
    let full = CoulombSpace::build(&df, &solver_cfg);
    limits.check("fno_config")?;
    let targets: Vec<_> = EA_CHANNELS
        .into_iter()
        .filter(|k| full.lowest_valence_idx(*k).is_some())
        .map(|k| (k, 0))
        .collect();
    let mut fno = FnoConfig {
        compute_fno_mp2_diagnostics: false,
        kernel_rank_tol: solver_cfg.kernel_rank_tol,
        ..FnoConfig::for_valence_states(&targets, cfg.l_max, cfg.n_fno, cutoff)
    };
    match kind {
        CcSectorKind::OneValenceEa => {
            fno = build_ea_fno_config(
                &df,
                &full,
                &targets,
                &fno.frozen_valence_by_kappa,
                cfg.l_max,
                cfg.n_fno,
                cutoff,
                solver_cfg.kernel_rank_tol,
                BTreeMap::new(),
            );
        }
        CcSectorKind::ClosedShellEe => {
            fno.core_weight = 1.0;
            fno.valence_weight = 0.0;
        }
        CcSectorKind::TwoValenceDea => {
            // Pure electronic valence + core + E1-response natural-orbital basis: intentionally
            // excludes nuclear M1 response RDMs (which disproportionately pull compact short-range
            // `p_{1/2}` spinors into small FNO budgets and unbalance `3P` spin-orbit splittings
            // and `1S0-3P1` intercombination E1 amplitudes). Dedicated divalent hyperfine solves
            // in `hyperfine_a` construct their own M1-adapted FNO basis.
            let d_2p = compute_valence_2p_ci_virtual_rdm(&full);
            let empty_frz = BTreeMap::new();
            let (d_e1_core, d_e1_val) =
                operator_response_virtual_rdms(&full, &full.z_e1, &targets, &empty_frz);
            fno.frozen_valence_by_kappa.clear();
            fno.core_weight = 0.25;
            fno.valence_weight = 0.50;
            fno.max_virt_keep_by_l =
                crate::dcb::fno::partial_wave_pyramid_caps(cfg.l_max, cfg.n_fno);
            fno.extra_virtual_rdms.push((4.0, d_2p));
            fno.extra_virtual_rdms.push((0.25, d_e1_core));
            fno.extra_virtual_rdms.push((0.25, d_e1_val));
        }
    }
    let solve_core = |cs: &CoulombSpace, solver: &LccsdConfig| -> Result<CcsdCore> {
        let cc = solve_ccsd_core_checked(cs, solver, &mut || limits.check("ccsd_core"))?;
        limits.check("ccsd_core")?;
        Ok(cc)
    };
    if cfg.include_cbs {
        limits.check("cbs_low_setup")?;
        let l_max = cfg.l_max - 1;
        let k_max =
            2 * l_max.max(active_l) + usize::from(df.correlated_breit_mode() != BreitMode::None);
        let mut fno_lo = fno.clone();
        fno_lo.l_max = l_max;
        if matches!(kind, CcSectorKind::OneValenceEa | CcSectorKind::TwoValenceDea) {
            fno_lo.max_virt_keep_by_l =
                crate::dcb::fno::partial_wave_pyramid_caps(l_max, cfg.n_fno);
        }
        let solver_lo =
            LccsdConfig { l_max, k_max, n_virt_per_kappa: cfg.n_fno, ..solver_cfg.clone() };
        let (cs_lo, cs_hi_opt, dea_rem_lo, dea_rem_hi) = if kind == CcSectorKind::TwoValenceDea {
            let full_lo = CoulombSpace::build(
                &df,
                &LccsdConfig {
                    l_max,
                    k_max,
                    n_virt_per_kappa: solver_cfg.n_virt_per_kappa,
                    ..solver_cfg.clone()
                },
            );
            let targets_lo: Vec<_> = EA_CHANNELS
                .into_iter()
                .filter(|k| full_lo.lowest_valence_idx(*k).is_some())
                .map(|k| (k, 0))
                .collect();
            let d_2p_lo = compute_valence_2p_ci_virtual_rdm(&full_lo);
            let empty_frz = BTreeMap::new();
            let (d_e1_core_lo, d_e1_val_lo) =
                operator_response_virtual_rdms(&full_lo, &full_lo.z_e1, &targets_lo, &empty_frz);
            fno_lo.valence_states = targets_lo;
            fno_lo.extra_virtual_rdms.clear();
            fno_lo.extra_virtual_rdms.push((4.0, d_2p_lo));
            fno_lo.extra_virtual_rdms.push((0.25, d_e1_core_lo));
            fno_lo.extra_virtual_rdms.push((0.25, d_e1_val_lo));
            let cs_lo =
                build_fno_coulomb_space_with_multipoles(&df, &full_lo, &fno_lo, k_max).cs_fno;
            drop(full_lo);
            let cs_hi =
                build_fno_coulomb_space_with_multipoles(&df, &full, &fno, solver_cfg.k_max).cs_fno;
            let (rem_lo, rem_hi) = CoreHoleMp2CbsRemainder::compute_for_dea_pair(
                &df,
                full,
                &cs_lo,
                &cs_hi,
                cfg.l_max,
                24.max(cfg.n_fno + 1),
                cutoff,
            );
            (cs_lo, Some(cs_hi), Some(rem_lo), Some(rem_hi))
        } else {
            let cs_lo = build_fno_coulomb_space_with_multipoles(&df, &full, &fno_lo, k_max).cs_fno;
            let cs_hi =
                build_fno_coulomb_space_with_multipoles(&df, &full, &fno, solver_cfg.k_max).cs_fno;
            drop(full);
            (cs_lo, Some(cs_hi), None, None)
        };
        let cc_lo = solve_core(&cs_lo, &solver_lo)?;
        ensure!(cc_lo.is_converged(), "CBS low-rung CCSD residual {:e}", cc_lo.core.final_residual);
        let low_start = Instant::now();
        let rung = LowRung::solve(
            cfg,
            kind,
            &df,
            &cs_lo,
            &cc_lo,
            &solver_lo,
            dea_rem_lo.as_ref(),
            limits,
        )?;
        drop(dea_rem_lo);
        let dt = low_start.elapsed().as_secs_f64();
        let cs = match cs_hi_opt {
            Some(c) => c,
            None => {
                limits.check("cbs_high_setup")?;
                let full_hi = CoulombSpace::build(&df, &solver_cfg);
                build_fno_coulomb_space_with_multipoles(&df, &full_hi, &fno, solver_cfg.k_max)
                    .cs_fno
            }
        };
        solver_cfg.n_virt_per_kappa = cfg.n_fno;
        let cc = solve_core(&cs, &solver_cfg)?;
        ensure!(cc.is_converged(), "CCSD residual {:e}", cc.core.final_residual);
        return Ok((df, cs, cc, solver_cfg, dea_rem_hi, Some((rung, dt))));
    }
    limits.check("cbs_high_setup")?;
    let cs = build_fno_coulomb_space_with_multipoles(&df, &full, &fno, solver_cfg.k_max).cs_fno;
    let dea_cbs_rem = if kind == CcSectorKind::TwoValenceDea {
        Some(CoreHoleMp2CbsRemainder::compute_for_dea(
            &df,
            full,
            &cs,
            cfg.l_max,
            24.max(cfg.n_fno + 1),
            cutoff,
        ))
    } else {
        drop(full);
        None
    };
    solver_cfg.n_virt_per_kappa = cfg.n_fno;
    let cc = solve_core(&cs, &solver_cfg)?;
    ensure!(cc.is_converged(), "CCSD residual {:e}", cc.core.final_residual);

    Ok((df, cs, cc, solver_cfg, dea_cbs_rem, None))
}

/// Solve DF and nonlinear CCSD, then evaluate atomic properties in the EA or EE sector.
pub fn compute_cc_properties(cfg: &CcConfig) -> Result<CcReport> {
    Ok(compute_cc_properties_inner(cfg, PropertiesLimits::unbounded())?.0)
}

/// Bounded version of [`compute_cc_properties`] enforcing checked workspace preflight,
/// wall-clock timeout, cooperative cancellation, and split setup/solve resource telemetry.
pub fn compute_cc_properties_bounded(
    cfg: &CcConfig,
    budget: ResourceBudget,
    cancel: Option<&CancelToken>,
) -> Result<(CcReport, ResourceUsageReport)> {
    let est = check_cc_properties_budget(cfg, budget)?;
    let limits = PropertiesLimits::bounded(budget, cancel);
    limits.check("preflight")?;
    let (report, setup_time_s, solve_time_s) = compute_cc_properties_inner(cfg, limits)?;
    #[cfg(not(target_arch = "wasm32"))]
    let workers = rayon::current_num_threads();
    #[cfg(target_arch = "wasm32")]
    let workers = 1usize;
    let usage = ResourceUsageReport {
        setup_time_s,
        solve_time_s,
        wall_time_s: report.wall_time_s,
        cache_status: "uncached",
        estimated_workspace_bytes: est.total_bytes,
        limiting_dimension: est.limiting_dimension,
        peak_rss_bytes: report.peak_rss_bytes,
        workers,
        observables: report.states.len() + report.transitions.len(),
    };
    Ok((report, usage))
}

/// Two-point partial-wave complete-basis-set (CBS) extrapolation weight for `E(L) = E_inf + A (L + 1/2)^{-3}`.
///
/// Returns `w = (l_low + 1/2)^3 / ((l_high + 1/2)^3 - (l_low + 1/2)^3)` so that
/// `E_cbs = E(l_high) + w * (E(l_high) - E(l_low))`.
pub fn cbs_partial_wave_weight(l_low: usize, l_high: usize) -> f64 {
    assert!(l_high > l_low, "CBS extrapolation requires l_high > l_low (got {l_low}, {l_high})");
    let lo3 = ((l_low as f64) + 0.5).powi(3);
    let hi3 = ((l_high as f64) + 0.5).powi(3);
    lo3 / (hi3 - lo3)
}

fn validate_cbs_options(cfg: &CcConfig, _kind: CcSectorKind) -> Result<()> {
    if cfg.include_cbs {
        ensure!(
            cfg.l_max >= 3,
            "CBS partial-wave extrapolation requires l_max >= 3 (got {})",
            cfg.l_max
        );
    }
    Ok(())
}

fn validate_cc_sector_options(cfg: &CcConfig, sector_kind: CcSectorKind) -> Result<()> {
    validate_cbs_options(cfg, sector_kind)?;
    if sector_kind == CcSectorKind::TwoValenceDea {
        ensure!(!cfg.include_triples, "connected triples are not yet implemented for DEA-EOM-CCSD");
    }
    if cfg.triples_virt_per_kappa.is_some() || cfg.triples_virt_l_max.is_some() {
        ensure!(cfg.include_triples, "projected triples virtual options require include_triples");
        ensure!(
            sector_kind == CcSectorKind::OneValenceEa,
            "projected triples virtual options are only supported for one-valence EA"
        );
        ensure!(
            !cfg.has_composite_triples_options(),
            "projected triples virtual options cannot be combined with composite triples basis overrides"
        );
        if let Some(cap) = cfg.triples_virt_per_kappa {
            ensure!(cap >= 1, "triples_virt_per_kappa ({cap}) must be >= 1");
        }
        if let Some(ml) = cfg.triples_virt_l_max {
            ensure!(ml <= cfg.l_max, "triples_virt_l_max ({ml}) must be <= l_max ({})", cfg.l_max);
        }
    }
    if cfg.has_composite_triples_options() {
        ensure!(cfg.include_triples, "composite triples basis options require include_triples");
        ensure!(
            sector_kind == CcSectorKind::OneValenceEa,
            "composite triples basis options are only supported for one-valence EA"
        );
        let t_l = cfg.triples_l_max.unwrap_or(cfg.l_max);
        let t_n = cfg.triples_n_fno.unwrap_or(cfg.n_fno);
        ensure!(
            t_l >= 1 && t_l <= cfg.l_max,
            "triples_l_max ({t_l}) must be in 1..=l_max ({})",
            cfg.l_max
        );
        ensure!(
            t_n >= 1 && t_n <= cfg.n_fno,
            "triples_n_fno ({t_n}) must be in 1..=n_fno ({})",
            cfg.n_fno
        );
        ensure!(
            cfg.triples_core_min_energy_au.is_none_or(f64::is_finite),
            "triples_core_min_energy_au must be finite"
        );
    }
    Ok(())
}

fn init_cc_report(
    cfg: &CcConfig,
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    cc: &CcsdCore,
    sector_kind: CcSectorKind,
    setup_time_s: f64,
) -> CcReport {
    let max_valence_edge_weight = EA_CHANNELS
        .into_iter()
        .filter_map(|kappa| {
            let occ = df.n_core_by_kappa.get(&kappa).copied().unwrap_or(0);
            df.spectrum.get(&kappa)?.get(occ)
        })
        .map(|orb| orbital_box_edge_weight(df, orb))
        .fold(None::<f64>, |acc, w| Some(acc.map_or(w, |cur| cur.max(w))));
    let box_warning = max_valence_edge_weight
        .filter(|&w| w > CC_BOX_WARN_EDGE_WEIGHT)
        .map(|w| {
            format!(
                "outer-10% probability {:.3e} in the {} a0 cavity exceeds {:.1e}; increase --r-max for diffuse excited states",
                w, df.cfg.r_max, CC_BOX_WARN_EDGE_WEIGHT
            )
        });
    let (recoil_mode, _) = df.correlated_recoil();
    let recoil_mass_amu = (recoil_mode != RecoilMode::None).then_some(df.cfg.nuclear_mass_amu);
    CcReport {
        methods: vec![Method::Ccsd],
        field_methods: BTreeMap::new(),
        z: cfg.z,
        mass_number: cfg.mass_number,
        recoil_mode,
        recoil_mass_amu,
        qed_model: cfg.qed.any_enabled().then_some(cfg.qed.model),
        cbs_l_pair: None,
        core_corr_cbs_au: None,
        ion_charge: cfg.ion_charge,
        sector_kind,
        active_core_electrons: cs
            .core_indices
            .iter()
            .map(|&i| (2.0 * cs.orbs[i].j + 1.0) as usize)
            .sum(),
        active_core_shells: cs
            .core_indices
            .iter()
            .map(|&i| (cs.orbs[i].n, cs.orbs[i].kappa))
            .collect(),
        triples_core_electrons: None,
        triples_core_shells: None,
        triples_l_max: None,
        triples_n_fno: None,
        triples_virt_per_kappa: None,
        triples_virt_l_max: None,
        triples_n_virt_radials: None,
        n_virt_radials: cs.virt_indices.len(),
        l_max: cfg.l_max,
        n_fno: cfg.n_fno,
        core_corr_au: cc.e_corr_core_au,
        ground_alpha0_eom_au: None,
        ground_alpha0_ccsd_au: None,
        clock_magic_wavelength_nm: None,
        states: Vec::new(),
        transitions: Vec::new(),
        omitted_transitions: Vec::new(),
        wall_time_s: 0.0,
        setup_time_s: Some(setup_time_s),
        solve_time_s: None,
        peak_rss_bytes: None,
        max_valence_edge_weight,
        box_warning,
    }
}

fn build_ea_active_space(
    df: &DiracFockAtom,
    l_max: usize,
    n_fno: usize,
    core_min_energy_au: f64,
) -> Result<(CoulombSpace, CcsdCore, LccsdConfig)> {
    let cutoff = core_cutoff(&df.core_orbitals, core_min_energy_au);
    let active_l = df
        .core_orbitals
        .iter()
        .filter(|o| cutoff.is_none_or(|min| o.energy_au >= min))
        .map(|o| o.l)
        .max()
        .unwrap_or(0);
    let (recoil_mode, recoil_mass_me) = df.correlated_recoil();
    let mut solver_cfg = LccsdConfig {
        l_max,
        k_max: 2 * l_max.max(active_l) + usize::from(df.correlated_breit_mode() != BreitMode::None),
        breit_mode: df.correlated_breit_mode(),
        recoil_mode,
        recoil_mass_me,
        n_virt_per_kappa: 24.max(n_fno + 1),
        core_min_energy_au: cutoff,
        kernel_rank_tol: 1e-12,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
    let full = CoulombSpace::build(df, &solver_cfg);
    let targets: Vec<_> = EA_CHANNELS
        .into_iter()
        .filter(|k| full.lowest_valence_idx(*k).is_some())
        .map(|k| (k, 0))
        .collect();
    let fno_base = FnoConfig::for_valence_states(&targets, l_max, n_fno, cutoff);
    let fno = build_ea_fno_config(
        df,
        &full,
        &targets,
        &fno_base.frozen_valence_by_kappa,
        l_max,
        n_fno,
        cutoff,
        solver_cfg.kernel_rank_tol,
        BTreeMap::new(),
    );
    let cs = build_fno_coulomb_space_with_multipoles(df, &full, &fno, solver_cfg.k_max).cs_fno;
    drop(full);
    solver_cfg.n_virt_per_kappa = n_fno;
    let cc = solve_ccsd_core(&cs, &solver_cfg);
    ensure!(cc.is_converged(), "composite active-space CCSD residual {:e}", cc.core.final_residual);
    Ok((cs, cc, solver_cfg))
}

fn add_delta(big: &mut Option<f64>, sd: Option<f64>, sdt: Option<f64>) -> bool {
    if let (Some(b), Some(s), Some(t)) = (*big, sd, sdt) {
        *big = Some(b + (t - s));
        true
    } else {
        false
    }
}

fn apply_composite_ea_delta(
    report: &mut CcReport,
    act_sd: &CcReport,
    act_sdt: &CcReport,
    include_relaxed: bool,
) {
    report.methods = Method::combine(&report.methods, &[Method::Ccsdt]);
    report.triples_core_electrons = act_sdt.triples_core_electrons;
    report.triples_core_shells = act_sdt.triples_core_shells.clone();
    report.triples_l_max = Some(act_sdt.l_max);
    report.triples_n_fno = Some(act_sdt.n_fno);
    report.triples_n_virt_radials = Some(act_sdt.n_virt_radials);
    let dt_core = act_sdt.core_corr_au - act_sd.core_corr_au;
    report.core_corr_au += dt_core;
    if let Some(c) = &mut report.core_corr_cbs_au {
        *c += dt_core;
        let entry = report.field_methods.entry("core_corr_cbs_au".into()).or_default();
        *entry = Method::combine(entry, &[Method::Ccsdt]);
    }
    let big_gs = report.states.first().map(|s| s.label.clone());
    let sd_gs = act_sd.states.first().map(|s| s.label.as_str());
    let sdt_gs = act_sdt.states.first().map(|s| s.label.as_str());

    for s in &mut report.states {
        let Some(s_sd) = act_sd.states.iter().find(|r| r.label == s.label) else { continue };
        let Some(s_sdt) = act_sdt.states.iter().find(|r| r.label == s.label) else { continue };
        let dt_au = s_sdt.energy_au - s_sd.energy_au;
        let dt_cm = dt_au * HA_TO_CM;
        s.energy_au += dt_au;
        s.energy_cm += dt_cm;
        s.triples_shift_cm = Some(dt_cm);
        s.methods = Method::combine(&s.methods, &[Method::EaEomCcsdt]);
        s.field_methods.insert("triples_shift_cm".into(), vec![Method::EaEomCcsdt]);
        if let Some(cbs) = &mut s.cbs_energy_cm {
            *cbs += dt_cm;
            let entry = s.field_methods.entry("cbs_energy_cm".into()).or_default();
            *entry = Method::combine(entry, &[Method::EaEomCcsdt]);
        }
        let mut resp_updated = false;
        resp_updated |= add_delta(&mut s.g_j, s_sd.g_j, s_sdt.g_j);
        if add_delta(&mut s.g_j_relaxed, s_sd.g_j_relaxed, s_sdt.g_j_relaxed) {
            let entry = s.field_methods.entry("g_j_relaxed".into()).or_default();
            *entry = Method::combine(entry, &[Method::EaCcsdtResponse]);
            resp_updated = true;
        }
        for (big_f, sd_f, sdt_f, key) in [
            (
                &mut s.hfs_a_per_gi_mhz,
                s_sd.hfs_a_per_gi_mhz,
                s_sdt.hfs_a_per_gi_mhz,
                "hfs_a_per_gi_mhz",
            ),
            (
                &mut s.hfs_b_per_q_mhz_per_barn,
                s_sd.hfs_b_per_q_mhz_per_barn,
                s_sdt.hfs_b_per_q_mhz_per_barn,
                "hfs_b_per_q_mhz_per_barn",
            ),
            (&mut s.hfs_a_mhz, s_sd.hfs_a_mhz, s_sdt.hfs_a_mhz, "hfs_a_mhz"),
            (&mut s.hfs_b_mhz, s_sd.hfs_b_mhz, s_sdt.hfs_b_mhz, "hfs_b_mhz"),
        ] {
            if add_delta(big_f, sd_f, sdt_f) && include_relaxed {
                let entry = s.field_methods.entry(key.into()).or_default();
                *entry = Method::combine(entry, &[Method::EaCcsdtResponse]);
                resp_updated = true;
            }
        }
        let _ = add_delta(&mut s.hfs_a_fixed_mhz, s_sd.hfs_a_fixed_mhz, s_sdt.hfs_a_fixed_mhz);
        let _ = add_delta(&mut s.hfs_b_fixed_mhz, s_sd.hfs_b_fixed_mhz, s_sdt.hfs_b_fixed_mhz);
        for (big_f, sd_f, sdt_f, key) in [
            (&mut s.alpha0_au, s_sd.alpha0_au, s_sdt.alpha0_au, "alpha0_au"),
            (&mut s.alpha2_au, s_sd.alpha2_au, s_sdt.alpha2_au, "alpha2_au"),
        ] {
            if add_delta(big_f, sd_f, sdt_f) {
                let entry = s.field_methods.entry(key.into()).or_default();
                *entry = Method::combine(entry, &[Method::EaCcsdtResponse]);
                resp_updated = true;
            }
        }
        if resp_updated && include_relaxed {
            s.methods = Method::combine(&s.methods, &[Method::EaCcsdtResponse]);
        }
    }

    match report.sector_kind {
        CcSectorKind::OneValenceEa => {
            report.states.sort_by(|a, b| b.energy_au.total_cmp(&a.energy_au));
        }
        CcSectorKind::ClosedShellEe | CcSectorKind::TwoValenceDea => {
            report.states.sort_by(|a, b| a.energy_au.total_cmp(&b.energy_au));
        }
    }

    let new_gs = report.states.first();
    let gs_aligned = big_gs.is_some()
        && big_gs.as_deref() == sd_gs
        && sd_gs == sdt_gs
        && new_gs.map(|s| s.label.as_str()) == big_gs.as_deref();
    if gs_aligned {
        if add_delta(
            &mut report.ground_alpha0_ccsd_au,
            act_sd.ground_alpha0_ccsd_au,
            act_sdt.ground_alpha0_ccsd_au,
        ) {
            let entry = report.field_methods.entry("ground_alpha0_ccsd_au".into()).or_default();
            *entry = Method::combine(entry, &[Method::EaCcsdtResponse]);
        }
    } else {
        report.ground_alpha0_ccsd_au = new_gs.and_then(|s| s.alpha0_au);
        if let Some(s) = new_gs.filter(|s| s.alpha0_au.is_some()) {
            let methods = s
                .field_methods
                .get("alpha0_au")
                .cloned()
                .unwrap_or_else(|| vec![Method::EaCcsdResponse]);
            report.field_methods.insert("ground_alpha0_ccsd_au".into(), methods);
        } else {
            report.field_methods.remove("ground_alpha0_ccsd_au");
        }
    }

    fn find_tr<'a>(rep: &'a CcReport, tr: &CcTransitionReport) -> Option<&'a CcTransitionReport> {
        rep.transitions.iter().find(|cand| {
            cand.multipole == tr.multipole
                && ((cand.upper == tr.upper && cand.lower == tr.lower)
                    || (cand.upper == tr.lower && cand.lower == tr.upper))
        })
    }
    for tr in &mut report.transitions {
        if let (Some(tr_sd), Some(tr_sdt)) = (find_tr(act_sd, tr), find_tr(act_sdt, tr)) {
            tr.reduced_me += tr_sdt.reduced_me - tr_sd.reduced_me;
            tr.methods = Method::combine(&tr.methods, &[Method::EaEomCcsdt]);
            if include_relaxed {
                tr.methods = Method::combine(&tr.methods, &[Method::EaCcsdtResponse]);
            }
        }
    }

    update_transition_rates_from_energies(report);
    for s in report.states.iter_mut().filter(|s| s.lifetime_s.is_some()) {
        let entry = s.field_methods.entry("lifetime_s".into()).or_default();
        let extra: &[Method] = if include_relaxed {
            &[Method::EaEomCcsdt, Method::EaCcsdtResponse]
        } else {
            &[Method::EaEomCcsdt]
        };
        *entry = Method::combine(entry, extra);
    }
}

fn compute_cc_properties_inner(
    cfg: &CcConfig,
    limits: PropertiesLimits<'_>,
) -> Result<(CcReport, f64, f64)> {
    let start = Instant::now();
    limits.check("setup")?;
    let sector_kind = cc_sector(cfg)?;
    validate_cc_sector_options(cfg, sector_kind)?;
    if cfg.is_composite_ea_triples(sector_kind) {
        let big_cfg = CcConfig {
            include_triples: false,
            triples_l_max: None,
            triples_n_fno: None,
            triples_core_min_energy_au: None,
            ..cfg.clone()
        };
        let (df, cs_big, cc_big, solver_big, _, low_big) =
            cc_reference(&big_cfg, sector_kind, limits)?;
        let (low_big, low_solve_time_s) = match low_big {
            Some((rung, dt)) => (Some(rung), dt),
            None => (None, 0.0),
        };
        let setup_time_s = (start.elapsed().as_secs_f64() - low_solve_time_s).max(0.0);
        limits.check("cc_reference")?;
        let mut report = init_cc_report(cfg, &df, &cs_big, &cc_big, sector_kind, setup_time_s);
        let solve_start = Instant::now();
        let mag_model = resolved_magnetization_model(&df, cfg);
        let ops_big = Operators::new(&df, &cs_big, mag_model);
        ea_properties_ccsd(
            &big_cfg,
            &df,
            &cs_big,
            &cc_big,
            &solver_big,
            &ops_big,
            limits,
            &mut report,
        )?;
        if let Some(lo) = low_big {
            lo.apply(&mut report);
        }
        drop(ops_big);
        drop(cc_big);
        drop(cs_big);

        let t_l = cfg.triples_l_max.unwrap_or(cfg.l_max);
        let t_n = cfg.triples_n_fno.unwrap_or(cfg.n_fno);
        let t_core = cfg.triples_core_min_energy_au.unwrap_or(cfg.core_min_energy_au);
        limits.check("composite_active_setup")?;
        let (cs_act, cc_act, solver_act) = build_ea_active_space(&df, t_l, t_n, t_core)?;
        let act_sd_cfg = CcConfig {
            l_max: t_l,
            n_fno: t_n,
            core_min_energy_au: t_core,
            include_cbs: false,
            include_triples: false,
            triples_l_max: None,
            triples_n_fno: None,
            triples_core_min_energy_au: None,
            ..cfg.clone()
        };
        let act_sdt_cfg = CcConfig { include_triples: true, ..act_sd_cfg.clone() };
        let ops_act = Operators::new(&df, &cs_act, mag_model);
        let mut act_sd_report =
            init_cc_report(&act_sd_cfg, &df, &cs_act, &cc_act, sector_kind, 0.0);
        let mut act_sdt_report =
            init_cc_report(&act_sdt_cfg, &df, &cs_act, &cc_act, sector_kind, 0.0);
        ea_properties_ccsd(
            &act_sd_cfg,
            &df,
            &cs_act,
            &cc_act,
            &solver_act,
            &ops_act,
            limits,
            &mut act_sd_report,
        )?;
        ea_properties_ccsdt(
            &act_sdt_cfg,
            &df,
            &cs_act,
            &cc_act,
            &solver_act,
            &ops_act,
            limits,
            &mut act_sdt_report,
        )?;
        apply_composite_ea_delta(
            &mut report,
            &act_sd_report,
            &act_sdt_report,
            cfg.include_relaxed_moments,
        );
        let solve_time_s = solve_start.elapsed().as_secs_f64() + low_solve_time_s;
        report.solve_time_s = Some(solve_time_s);
        report.wall_time_s = start.elapsed().as_secs_f64();
        report.peak_rss_bytes = current_peak_rss_bytes();
        return Ok((report, setup_time_s, solve_time_s));
    }
    let (df, cs, cc, solver_cfg, dea_cbs_rem, low) = cc_reference(cfg, sector_kind, limits)?;
    let (low, low_solve_time_s) = match low {
        Some((rung, dt)) => (Some(rung), dt),
        None => (None, 0.0),
    };
    let setup_time_s = (start.elapsed().as_secs_f64() - low_solve_time_s).max(0.0);
    limits.check("cc_reference")?;
    let mut report = init_cc_report(cfg, &df, &cs, &cc, sector_kind, setup_time_s);
    let solve_start = Instant::now();
    let mag_model = resolved_magnetization_model(&df, cfg);
    let operators = Operators::new(&df, &cs, mag_model);
    match sector_kind {
        CcSectorKind::OneValenceEa => {
            ea_properties(cfg, &df, &cs, &cc, &solver_cfg, &operators, limits, &mut report)?;
        }
        CcSectorKind::ClosedShellEe => {
            let matching = low.as_ref().map(|lo| lo.ee_matching(&cs, &df.grid.w, cfg.l_max));
            ee_properties(cfg, &cs, &cc, &operators, limits, &mut report, matching.as_ref())?;
        }
        CcSectorKind::TwoValenceDea => {
            let matching = low.as_ref().map(|lo| lo.dea_matching(&cs, &df.grid.w, cfg.l_max));
            dea_properties(
                cfg,
                &df,
                &cs,
                &cc,
                dea_cbs_rem.as_ref(),
                &operators,
                limits,
                &mut report,
                matching.as_ref(),
            )?;
        }
    }
    if let Some(lo) = low {
        lo.apply(&mut report);
    }
    let solve_time_s = solve_start.elapsed().as_secs_f64() + low_solve_time_s;
    report.solve_time_s = Some(solve_time_s);
    report.wall_time_s = start.elapsed().as_secs_f64();
    report.peak_rss_bytes = current_peak_rss_bytes();
    Ok((report, setup_time_s, solve_time_s))
}

struct Operators {
    m1: Vec<f64>,
    e2: Vec<f64>,
    hfs_m1: Vec<f64>,
    hfs_e2: Vec<f64>,
}

impl Operators {
    fn new(df: &DiracFockAtom, cs: &CoulombSpace, mag_model: NuclearMagnetizationModel) -> Self {
        Self::on_orbs(df, &cs.orbs, mag_model)
    }

    fn on_orbs(
        df: &DiracFockAtom,
        orbs: &[ActiveOrb],
        mag_model: NuclearMagnetizationModel,
    ) -> Self {
        let mut hfs_m1 = reduced_m1_on_orbs(df, orbs, mag_model);
        if !matches!(mag_model, NuclearMagnetizationModel::Point)
            && (df.cfg.qed.magnetic || df.cfg.qed.uehling)
        {
            add_radiative_m1_hfs_on_orbs(
                df,
                orbs,
                mag_model,
                df.cfg.qed.magnetic,
                df.cfg.qed.uehling,
                &mut hfs_m1,
            );
        }
        Self {
            m1: if df.cfg.qed.any_enabled() {
                reduced_magnetic_dipole_with_qed_on_orbs(df, orbs)
            } else {
                reduced_magnetic_dipole_on_orbs(df, orbs)
            },
            e2: reduced_e2_on_orbs(df, orbs),
            hfs_m1,
            hfs_e2: reduced_e2_hfs_on_orbs(
                df,
                orbs,
                UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear),
            ),
        }
    }

    fn radiation<'a>(&'a self, cs: &'a CoulombSpace) -> [Radiation<'a>; 3] {
        [
            Radiation {
                name: "E1",
                rank: 1,
                parity: 1,
                units: "e a0",
                matrix: &cs.z_e1,
                rate: einstein_a_e1_s_inv,
            },
            Radiation {
                name: "E2",
                rank: 2,
                parity: 0,
                units: "e a0^2",
                matrix: &self.e2,
                rate: einstein_a_e2_s_inv,
            },
            Radiation {
                name: "M1",
                rank: 1,
                parity: 0,
                units: "mu_B",
                matrix: &self.m1,
                rate: einstein_a_m1_s_inv,
            },
        ]
    }
}

struct Radiation<'a> {
    name: &'static str,
    rank: usize,
    parity: u8,
    units: &'static str,
    matrix: &'a [f64],
    rate: fn(f64, f64, f64) -> f64,
}

impl Radiation<'_> {
    fn allows(&self, lower: &CcStateReport, upper: &CcStateReport) -> bool {
        lower.parity ^ upper.parity == self.parity && triangle(lower.j, upper.j, self.rank as f64)
    }

    fn line(
        &self,
        lower: &CcStateReport,
        upper: &CcStateReport,
        omega: f64,
        reduced_me: f64,
    ) -> CcTransitionReport {
        let omega_cm = omega * HA_TO_CM;
        CcTransitionReport {
            methods: Method::combine(&lower.methods, &upper.methods),
            upper: upper.label.clone(),
            lower: lower.label.clone(),
            multipole: self.name.into(),
            omega_cm,
            wavelength_nm: 1e7 / omega_cm,
            reduced_me,
            units: self.units.into(),
            einstein_a_s_inv: (self.rate)(omega, upper.j, reduced_me),
        }
    }
}

fn set_hyperfine(
    state: &mut CcStateReport,
    nuclear: Option<&NuclearMoments>,
    m1: f64,
    e2: f64,
    ea_fixed: Option<(f64, f64)>,
) {
    let j = state.j;
    let a = |m| if j > 0.0 { a_mhz(m, j, 1.0, 1.0) } else { 0.0 };
    let b = |m| b_mhz(j, 1.0, m);
    state.hfs_a_per_gi_mhz = Some(a(m1));
    state.hfs_b_per_q_mhz_per_barn = Some(b(e2));
    if let Some(n) = nuclear {
        let gi = if n.spin_i > 0.0 { Some(n.mu_nm / n.spin_i) } else { None };
        state.hfs_a_mhz = gi.map(|g| g * a(m1));
        state.hfs_b_mhz = n.q_barn.map(|q| q * b(e2));
        if let Some((mf, qf)) = ea_fixed {
            state.hfs_a_fixed_mhz = gi.map(|g| g * a(mf));
            state.hfs_b_fixed_mhz = n.q_barn.map(|q| q * b(qf));
        }
    }
}

fn update_transition_rates_from_energies(report: &mut CcReport) {
    let energies: BTreeMap<String, (f64, f64)> =
        report.states.iter().map(|s| (s.label.clone(), (s.energy_cm, s.j))).collect();
    report.omitted_transitions.retain_mut(|om| {
        let (Some(&(e_hi, _)), Some(&(e_lo, _))) =
            (energies.get(&om.upper), energies.get(&om.lower))
        else {
            return true;
        };
        let signed_omega_cm = match report.sector_kind {
            CcSectorKind::OneValenceEa => e_lo - e_hi,
            CcSectorKind::ClosedShellEe | CcSectorKind::TwoValenceDea => e_hi - e_lo,
        };
        if !signed_omega_cm.is_finite() || signed_omega_cm.abs() <= 1.0e-12 {
            return false;
        }
        if signed_omega_cm < 0.0 {
            std::mem::swap(&mut om.upper, &mut om.lower);
        }
        true
    });
    report.transitions.retain_mut(|tr| {
        let (Some(&(e_hi, j_hi)), Some(&(e_lo, j_lo))) =
            (energies.get(&tr.upper), energies.get(&tr.lower))
        else {
            return true;
        };
        let signed_omega_cm = match report.sector_kind {
            CcSectorKind::OneValenceEa => e_lo - e_hi,
            CcSectorKind::ClosedShellEe | CcSectorKind::TwoValenceDea => e_hi - e_lo,
        };
        if !signed_omega_cm.is_finite() || signed_omega_cm.abs() <= 1.0e-12 {
            return false;
        }
        let (omega_cm, upper_j) = if signed_omega_cm < 0.0 {
            std::mem::swap(&mut tr.upper, &mut tr.lower);
            (-signed_omega_cm, j_lo)
        } else {
            (signed_omega_cm, j_hi)
        };
        let omega_au = omega_cm / HA_TO_CM;
        tr.omega_cm = omega_cm;
        tr.wavelength_nm = 1e7 / omega_cm;
        tr.einstein_a_s_inv = match tr.multipole.as_str() {
            "E1" => einstein_a_e1_s_inv(omega_au, upper_j, tr.reduced_me),
            "E2" => einstein_a_e2_s_inv(omega_au, upper_j, tr.reduced_me),
            "M1" => einstein_a_m1_s_inv(omega_au, upper_j, tr.reduced_me),
            _ => tr.einstein_a_s_inv,
        };
        true
    });
    finish_lifetimes(report);
}

/// Compute the signed biorthogonal reduced magnitude for an EA transition line.
///
/// Non-finite matrix elements and incompatible angular-momentum parities always fail.
/// A negative biorthogonal line strength fails unless `allow_2p1h_omit` is set (relaxed
/// response active and at least one endpoint strictly `2p1h`-dominated by right-vector norm
/// fraction `> 0.5`), in which case `Ok(None)` lets the caller omit and record the line.
fn ea_transition_reduced_me(
    two_j_lo: usize,
    two_j_hi: usize,
    a: f64,
    b: f64,
    allow_2p1h_omit: bool,
) -> Result<Option<f64>> {
    match super::tensor::biorthogonal_reduced_strength_two_j(two_j_lo, two_j_hi, a, b)? {
        super::tensor::BiorthogonalStrength::Value(val) => Ok(Some(val)),
        super::tensor::BiorthogonalStrength::Negative { .. } if allow_2p1h_omit => Ok(None),
        super::tensor::BiorthogonalStrength::Negative { sign, ab, ba } => anyhow::bail!(
            "negative biorthogonal transition strength S = {sign:+}|{ab:.6e}*{ba:.6e}| (2J_a={two_j_lo}, 2J_b={two_j_hi})"
        ),
    }
}

fn finish_lifetimes(report: &mut CcReport) {
    let omitted_uppers: std::collections::BTreeSet<&str> =
        report.omitted_transitions.iter().map(|om| om.upper.as_str()).collect();
    for state in &mut report.states {
        if omitted_uppers.contains(state.label.as_str()) {
            state.lifetime_s = None;
            state.field_methods.remove("lifetime_s");
            continue;
        }
        let rate: f64 = report
            .transitions
            .iter()
            .filter(|t| t.upper == state.label)
            .map(|t| t.einstein_a_s_inv)
            .sum();
        state.lifetime_s = (rate > 0.0).then(|| rate.recip());
    }
}

fn ea_root(
    sector: &EaHamiltonian<'_>,
    cc: &CcsdCore,
    i: usize,
    solver_cfg: &LccsdConfig,
) -> Result<EaRoot> {
    if let Ok(root) = sector.solve_for_orbital(i, solver_cfg.tol, solver_cfg.max_iters) {
        return Ok(root);
    }
    let cs = sector.hbar.cs;
    let kappa = cs.orbs[i].kappa;
    let val = solve_ccsd_valence(cs, cc, i, solver_cfg);
    ensure!(
        residual_converged(val.final_residual, solver_cfg.tol),
        "EA kappa={kappa} residual {:e}",
        val.final_residual
    );
    sector.root(&val).with_context(|| format!("EA kappa={kappa}"))
}

fn ea_label(orb: &ActiveOrb) -> String {
    format!("{}{}{}/2", orb.n, l_letter(orb.l).to_uppercase(), (2.0 * orb.j) as usize)
}

#[allow(clippy::too_many_arguments)]
fn ea_properties(
    cfg: &CcConfig,
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    cc: &CcsdCore,
    solver_cfg: &LccsdConfig,
    ops: &Operators,
    limits: PropertiesLimits<'_>,
    report: &mut CcReport,
) -> Result<()> {
    if cfg.include_triples {
        ea_properties_ccsdt(cfg, df, cs, cc, solver_cfg, ops, limits, report)
    } else {
        ea_properties_ccsd(cfg, df, cs, cc, solver_cfg, ops, limits, report)
    }
}

#[allow(clippy::too_many_arguments)]
fn ea_properties_ccsdt(
    cfg: &CcConfig,
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    cc: &CcsdCore,
    solver_cfg: &LccsdConfig,
    ops: &Operators,
    limits: PropertiesLimits<'_>,
    report: &mut CcReport,
) -> Result<()> {
    let prof = super::sdt::sdt_prof();
    let t_core = std::time::Instant::now();
    limits.check("ea_ccsdt_core")?;
    let active = ActiveTriplesSpace::with_virt_cap(
        cs,
        cfg.triples_core_nl,
        cfg.triples_virt_per_kappa,
        cfg.triples_virt_l_max,
    );
    let ccsdt = solve_ccsdt_core_with_active(cs, cc, solver_cfg, active)?;
    ensure!(ccsdt.is_converged(), "CCSDT residual {:e}", ccsdt.final_residual);
    report.methods = vec![Method::Ccsdt];
    report.core_corr_au = ccsdt.e_corr_core_au;
    report.triples_core_electrons = Some(ccsdt.active.spin_orbital_count(cs));
    report.triples_core_shells = Some(ccsdt.active.nl_shell_labels(cs));
    report.triples_virt_per_kappa = cfg.triples_virt_per_kappa;
    report.triples_virt_l_max = cfg.triples_virt_l_max;
    if cfg.triples_virt_per_kappa.is_some() || cfg.triples_virt_l_max.is_some() {
        report.triples_n_virt_radials = Some(ccsdt.active.active_virt_ids.len());
    }
    let core_ms = t_core.elapsed().as_secs_f64() * 1e3;

    let t_setup = std::time::Instant::now();
    limits.check("ea_ccsdt_setup")?;
    let mut base = Some(EaSdtHamiltonian::new(&ccsdt, cs, -1)?);
    let even = (cfg.include_relaxed_moments || cfg.include_polarizability)
        .then(|| {
            let b = base.as_ref().unwrap();
            SdtSector::from_shared_hbar3(
                b.ea_sd.hbar.clone(),
                b.h3.clone(),
                ccsdt.active.clone(),
                b.core_t3_basis.clone(),
                b.t3.clone(),
                b.t3_v.clone(),
                0,
                0,
            )
        })
        .transpose()?;
    let vertices =
        even.as_ref().map(|_| Arc::new(EaHRows::new(&base.as_ref().unwrap().ea_sd.hbar)));
    let moment_sectors = even
        .as_ref()
        .filter(|_| cfg.include_relaxed_moments)
        .map(|e| Ok::<_, anyhow::Error>([e.with_symmetry(1, 0)?, e.with_symmetry(2, 0)?]))
        .transpose()?;
    let mut saved_k1_plan = None;
    let mut saved_k2_plan = None;
    const MAX_CACHED_SECTOR_T3: usize = 100_000;
    let field_responses = match (&moment_sectors, &even) {
        (Some(sectors), Some(even)) => {
            let tp1 = prof.then(std::time::Instant::now);
            let plan_k1 = (!sectors[0].t3_basis.is_empty()).then(|| sectors[0].build_plan());
            if let Some(t) = tp1 {
                eprintln!("[sdt-prof] plan_k1 ms={:.1}", t.elapsed().as_secs_f64() * 1e3);
            }
            let f_g = EaSdtCoreFieldResponse::new_with_plan(
                &even.sd,
                &sectors[0],
                &ops.m1,
                plan_k1.as_ref(),
            )?;
            let f_m1 = EaSdtCoreFieldResponse::new_with_plan(
                &even.sd,
                &sectors[0],
                &ops.hfs_m1,
                plan_k1.as_ref(),
            )?;
            if sectors[0].t3_basis.len() <= MAX_CACHED_SECTOR_T3
                && sectors[1].t3_basis.len() <= MAX_CACHED_SECTOR_T3
            {
                saved_k1_plan = plan_k1;
            } else {
                drop(plan_k1);
            }
            let needs_e2 = cfg.l_max >= 3
                || EA_CHANNELS.into_iter().any(|k| {
                    crate::dcb::bspline::j_from_kappa(k) >= 1.0
                        && cs.lowest_valence_idx(k).is_some()
                });
            let f_e2 = if needs_e2 {
                let tp2 = prof.then(std::time::Instant::now);
                let plan_k2 = (!sectors[1].t3_basis.is_empty()).then(|| sectors[1].build_plan());
                if let Some(t) = tp2 {
                    eprintln!("[sdt-prof] plan_k2 ms={:.1}", t.elapsed().as_secs_f64() * 1e3);
                }
                let r = EaSdtCoreFieldResponse::new_with_plan(
                    &even.sd,
                    &sectors[1],
                    &ops.hfs_e2,
                    plan_k2.as_ref(),
                )?;
                if sectors[1].t3_basis.len() <= MAX_CACHED_SECTOR_T3 {
                    saved_k2_plan = plan_k2;
                } else {
                    drop(plan_k2);
                }
                Some(r)
            } else {
                None
            };
            Some((f_g, f_m1, f_e2))
        }
        _ => None,
    };
    if prof {
        eprintln!(
            "[sdt-prof] driver l_max={} core_ms={core_ms:.1} setup_ms={:.1}",
            cfg.l_max,
            t_setup.elapsed().as_secs_f64() * 1e3
        );
    }

    let mut roots = Vec::new();
    // Place `kappa = -1` last so we move `base` directly without rebuilding it.
    let mut ea_channels: Vec<(i32, bool)> =
        EA_CHANNELS.into_iter().filter(|&k| k != -1).map(|k| (k, false)).collect();
    if cfg.l_max >= 3 {
        ea_channels.extend(EA_F_CHANNELS.into_iter().map(|k| (k, true)));
    }
    ea_channels.push((-1, false));
    for (kappa, is_f_channel) in ea_channels {
        let t_ch = std::time::Instant::now();
        limits.check("ea_ccsdt_channel")?;
        let sector = if kappa == -1 {
            base.take().expect("base kappa=-1 sector consumed once")
        } else {
            base.as_ref().expect("base available").with_symmetry(kappa, &ccsdt.active)?
        };
        let (root, label, j, parity) = if !is_f_channel {
            let Some(i) = cs.lowest_valence_idx(kappa) else { continue };
            let orb = &cs.orbs[i];
            if sector.ea_sd.dimension() == 0 {
                continue;
            }
            let mut sd_solved = sector.ea_sd.solve_right(1, 1e-6)?;
            let Some(sd_seed) = sd_solved.pop() else { continue };
            let mut solved = sector.solve_with_right_seeds(1, 1e-9, &[sd_seed])?;
            let Some(root) = solved.pop() else { continue };
            if root.energy >= 0.0 {
                continue;
            }
            (root, ea_label(orb), orb.j, (orb.l % 2) as u8)
        } else {
            if sector.dimension() == 0 {
                continue;
            }
            let mut sd_solved = sector.ea_sd.solve_right(1, 1e-6)?;
            let Some(sd_seed) = sd_solved.pop() else { continue };
            let mut solved = sector.solve_with_right_seeds(1, 1e-9, &[sd_seed])?;
            let Some(root) = solved.pop() else { continue };
            if root.energy >= 0.0 {
                continue;
            }
            let sw = sector.singles_weight(&root);
            if sw >= 0.5 {
                let Some(i) = cs.lowest_valence_idx(kappa) else { continue };
                let orb = &cs.orbs[i];
                let occ = df.n_core_by_kappa.get(&kappa).copied().unwrap_or(0);
                let localized = df
                    .spectrum
                    .get(&kappa)
                    .and_then(|v| v.get(occ))
                    .is_some_and(|sp| orbital_box_edge_weight(df, sp) <= 1.0e-3);
                if !localized {
                    continue;
                }
                (root, ea_label(orb), orb.j, (orb.l % 2) as u8)
            } else {
                let label = sector.dominant_label(&root);
                let j = crate::dcb::bspline::j_from_kappa(kappa);
                let parity = (crate::dcb::bspline::l_from_kappa(kappa) % 2) as u8;
                (root, label, j, parity)
            }
        };
        let solve_ms = t_ch.elapsed().as_secs_f64() * 1e3;
        let t_mom = std::time::Instant::now();
        let binding = -root.energy;
        let mut state = CcStateReport {
            methods: vec![Method::EaEomCcsdt],
            label,
            j,
            parity,
            energy_au: binding,
            energy_cm: binding * HA_TO_CM,
            triples_shift_cm: None,
            ..Default::default()
        };
        let deriv1 = match (&moment_sectors, &vertices) {
            (Some(sectors), Some(vertices)) if triangle(j, j, 1.0) => {
                Some(SdtStateCoreDerivative::new(&sector, &sectors[0], &sector, vertices.clone()))
            }
            _ => None,
        };
        let deriv2 = match (&moment_sectors, &vertices) {
            (Some(sectors), Some(vertices)) if j >= 1.0 && triangle(j, j, 2.0) => {
                Some(SdtStateCoreDerivative::new(&sector, &sectors[1], &sector, vertices.clone()))
            }
            _ => None,
        };
        let ket_cache = moment_sectors
            .as_ref()
            .filter(|_| field_responses.is_some())
            .map(|sectors| EaKetDriveCache::new(&sectors[0], &sector, &root.right));
        let eval_field = |rank,
                          field: Option<&EaSdtCoreFieldResponse>,
                          deriv: Option<&SdtStateCoreDerivative<'_, '_>>,
                          matrix: &[f64]|
         -> Result<(f64, f64)> {
            match (field, deriv) {
                (Some(f), Some(d)) => {
                    f.evaluate_with_drive_cached(&sector, &root, matrix, d, ket_cache.as_ref())
                }
                _ if triangle(j, j, rank as f64) => {
                    let fixed = EaSdtTensor::moment_direct(
                        &sector,
                        &sector,
                        &sector.core_t3_basis,
                        &sector.t3,
                        rank,
                        matrix,
                        &root.left,
                        &root.right,
                    )?;
                    Ok((fixed, fixed))
                }
                _ => Ok((0.0, 0.0)),
            }
        };
        let (f_g, f_m1, f_e2) = match &field_responses {
            Some((fg, fm, fe)) => (Some(fg), Some(fm), fe.as_ref()),
            None => (None, None, None),
        };
        let (g_fixed, g_relaxed) = eval_field(1, f_g, deriv1.as_ref(), &ops.m1)?;
        let (m1_fixed, m1) = eval_field(1, f_m1, deriv1.as_ref(), &ops.hfs_m1)?;
        let (e2_fixed, e2) = eval_field(2, f_e2, deriv2.as_ref(), &ops.hfs_e2)?;
        state.g_j = Some(lande_g(j, g_fixed));
        state.g_j_relaxed = cfg.include_relaxed_moments.then(|| lande_g(j, g_relaxed));
        set_hyperfine(
            &mut state,
            cfg.nuclear_moments.as_ref(),
            m1,
            e2,
            cfg.include_relaxed_moments.then_some((m1_fixed, e2_fixed)),
        );
        if cfg.include_relaxed_moments {
            let moment_methods = vec![Method::EaCcsdtResponse];
            for field in ["g_j_relaxed", "hfs_a_per_gi_mhz", "hfs_b_per_q_mhz_per_barn"] {
                state.field_methods.insert(field.into(), moment_methods.clone());
            }
            if state.hfs_a_mhz.is_some() {
                state.field_methods.insert("hfs_a_mhz".into(), moment_methods.clone());
            }
            if state.hfs_b_mhz.is_some() {
                state.field_methods.insert("hfs_b_mhz".into(), moment_methods);
            }
        }
        if prof {
            eprintln!(
                "[sdt-prof] channel kap={kappa} label={} solve_ms={solve_ms:.1} moments_ms={:.1}",
                state.label,
                t_mom.elapsed().as_secs_f64() * 1e3
            );
        }
        let is_2p1h = sector.doubles_weight(&root) > 0.5;
        roots.push((sector, root, state, ket_cache, is_2p1h));
    }
    roots.sort_by(|a, b| a.1.energy.total_cmp(&b.1.energy));
    let t_tr = std::time::Instant::now();
    let mut tr_fixed_ms = 0.0;
    let mut tr_resp_ms = 0.0;
    let mut tr_count = 0usize;
    let dipole_sector = even
        .as_ref()
        .filter(|_| cfg.include_relaxed_moments || cfg.include_polarizability)
        .map(|e| e.with_symmetry(1, 1))
        .transpose()?;
    let shared_inact_cache: EaInactCache =
        Arc::new(std::sync::Mutex::new(super::dea::FastMap::default()));
    let radiation = ops.radiation(cs).map(|op| {
        let response = match (&even, &vertices, &moment_sectors, &dipole_sector) {
            (Some(even), Some(rows), Some(mom), Some(odd)) => {
                let field = if op.parity == 1 { odd } else { &mom[op.rank - 1] };
                Some(EaSdtTransitionResponse::new_with_cache(
                    &even.sd,
                    field,
                    op.matrix,
                    rows.clone(),
                    Arc::clone(&shared_inact_cache),
                ))
            }
            _ => None,
        };
        (op, response)
    });
    let mut pending_lines = Vec::new();
    let mut pending_omitted = Vec::new();
    let mut saved_e1_plan = None;
    let mut saved_e1_subspace = None;
    // Reverse order runs M1 (consumes k=1 plan), E2 (consumes k=2 plan), then E1
    // so k=1/k=2 plans are dropped before building the E1 plan; `pending_lines` is sorted below.
    for (op_idx, (op, response)) in radiation.iter().enumerate().rev() {
        let mut op_plan = None;
        let mut op_subspace: Option<super::solver::ShiftedSubspace> = None;
        for (i, (upper_sector, upper_root, upper, upper_cache, upper_is_2p1h)) in
            roots.iter().enumerate()
        {
            for (j, (lower_sector, lower_root, lower, lower_cache, lower_is_2p1h)) in
                roots[..i].iter().enumerate()
            {
                let omega = upper_root.energy - lower_root.energy;
                if omega <= 0.0 || !op.allows(lower, upper) {
                    continue;
                }
                limits.check("ea_ccsdt_transitions")?;
                let tf0 = std::time::Instant::now();
                let a_fixed = EaSdtTensor::moment_direct(
                    lower_sector,
                    upper_sector,
                    &lower_sector.core_t3_basis,
                    &lower_sector.t3,
                    op.rank,
                    op.matrix,
                    &lower_root.left,
                    &upper_root.right,
                )?;
                let b_fixed = EaSdtTensor::moment_direct(
                    upper_sector,
                    lower_sector,
                    &upper_sector.core_t3_basis,
                    &upper_sector.t3,
                    op.rank,
                    op.matrix,
                    &upper_root.left,
                    &lower_root.right,
                )?;
                tr_fixed_ms += tf0.elapsed().as_secs_f64() * 1e3;
                tr_count += 1;
                let mut a = a_fixed;
                let mut b = b_fixed;
                if let Some(response) = response {
                    if op_plan.is_none() {
                        let reused = if op.rank == 1 && op.parity == 0 {
                            saved_k1_plan.take()
                        } else if op.rank == 2 && op.parity == 0 {
                            saved_k2_plan.take()
                        } else {
                            None
                        };
                        op_plan = Some(reused.or_else(|| response.build_sector_plan()));
                    }
                    if op_subspace.is_none() {
                        let is_m1 = op.rank == 1
                            && op.parity == 0
                            && std::ptr::eq(op.matrix, ops.m1.as_slice());
                        let vec_bytes =
                            response.drive().len().saturating_mul(std::mem::size_of::<f64>());
                        // Soft 64 MB subspace target (minimum clamp 4 and auxiliary vectors may exceed it).
                        let max_basis = (64_000_000 / (2 * vec_bytes.max(1))).clamp(4, 24);
                        let mut ss = super::solver::ShiftedSubspace::new(max_basis);
                        if is_m1 {
                            if let Some((f_g, _, _)) = &field_responses {
                                let neg_x: Vec<f64> = f_g.response().iter().map(|&v| -v).collect();
                                ss.push(&neg_x, response.drive());
                            }
                        }
                        op_subspace = Some(ss);
                    }
                    let p_ref = op_plan.as_ref().and_then(Option::as_ref);
                    let tr0 = std::time::Instant::now();
                    a += response.correction_with_plan_and_subspace(
                        lower_sector,
                        lower_root,
                        upper_sector,
                        upper_root,
                        p_ref,
                        op_subspace.as_mut(),
                        upper_cache.as_ref(),
                    )?;
                    b += response.correction_with_plan_and_subspace(
                        upper_sector,
                        upper_root,
                        lower_sector,
                        lower_root,
                        p_ref,
                        op_subspace.as_mut(),
                        lower_cache.as_ref(),
                    )?;
                    tr_resp_ms += tr0.elapsed().as_secs_f64() * 1e3;
                }
                ensure!(a.is_finite() && b.is_finite(), "nonfinite EA-CCSDT {} vertex", op.name);
                let two_j_lo = (2.0 * lower.j).round() as usize;
                let two_j_hi = (2.0 * upper.j).round() as usize;
                let allow_2p1h_omit = response.is_some() && (*lower_is_2p1h || *upper_is_2p1h);
                let Some(reduced) =
                    ea_transition_reduced_me(two_j_lo, two_j_hi, a, b, allow_2p1h_omit)?
                else {
                    pending_omitted.push((
                        i,
                        j,
                        op_idx,
                        OmittedTransition {
                            multipole: op.name.into(),
                            upper: upper.label.clone(),
                            lower: lower.label.clone(),
                            reason: "negative_biorthogonal_strength_2p1h_response".into(),
                        },
                    ));
                    continue;
                };
                let mut line = op.line(lower, upper, omega, reduced);
                if response.is_some() {
                    line.methods.push(Method::EaCcsdtResponse);
                }
                pending_lines.push((i, j, op_idx, line));
            }
        }
        if op.parity == 1 && cfg.include_polarizability {
            saved_e1_plan = op_plan.flatten();
            saved_e1_subspace = op_subspace;
        } else {
            drop(op_plan);
        }
    }
    drop(saved_k1_plan);
    drop(saved_k2_plan);
    pending_lines.sort_by_key(|&(i, j, op_idx, _)| (i, j, op_idx));
    for (_, _, _, line) in pending_lines {
        report.transitions.push(line);
    }
    pending_omitted.sort_by_key(|&(i, j, op_idx, _)| (i, j, op_idx));
    for (_, _, _, om) in pending_omitted {
        report.omitted_transitions.push(om);
    }
    if prof {
        eprintln!(
            "[sdt-prof] transitions count={tr_count} fixed_ms={tr_fixed_ms:.1} resp_ms={tr_resp_ms:.1} total_ms={:.1}",
            t_tr.elapsed().as_secs_f64() * 1e3
        );
    }
    for (_, _, _, kc, _) in roots.iter_mut().skip(1) {
        *kc = None;
    }
    drop(radiation);
    drop(shared_inact_cache);
    drop(moment_sectors);
    if cfg.include_polarizability {
        if let (
            Some((sector, root, state, ground_ket_cache, _)),
            Some(even),
            Some(odd),
            Some(vertices),
        ) = (roots.first_mut(), even, dipole_sector, vertices)
        {
            let t_pol = std::time::Instant::now();
            limits.check("ea_ccsdt_polarizability")?;
            let alpha = EaSdtElectric::with_sectors_and_cache(
                sector,
                root,
                &ccsdt.active,
                even,
                odd,
                vertices,
                saved_e1_plan,
                saved_e1_subspace,
                ground_ket_cache.take(),
            )?
            .polarizability(0.0)?;
            if prof {
                eprintln!(
                    "[sdt-prof] polarizability_ms={:.1}",
                    t_pol.elapsed().as_secs_f64() * 1e3
                );
            }
            state.alpha0_au = Some(alpha.total);
            if state.j < 1.0 {
                state.alpha2_au = Some(0.0);
            }
            report.ground_alpha0_ccsd_au = Some(alpha.total);
            report
                .field_methods
                .insert("ground_alpha0_ccsd_au".into(), vec![Method::EaCcsdtResponse]);
            state.field_methods.insert("alpha0_au".into(), vec![Method::EaCcsdtResponse]);
        }
    }

    report.states = roots.into_iter().map(|(_, _, state, _, _)| state).collect();
    finish_lifetimes(report);
    if cfg.include_relaxed_moments {
        for state in report.states.iter_mut().filter(|s| s.lifetime_s.is_some()) {
            state
                .field_methods
                .insert("lifetime_s".into(), vec![Method::EaEomCcsdt, Method::EaCcsdtResponse]);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn ea_properties_ccsd(
    cfg: &CcConfig,
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    cc: &CcsdCore,
    solver_cfg: &LccsdConfig,
    ops: &Operators,
    limits: PropertiesLimits<'_>,
    report: &mut CcReport,
) -> Result<()> {
    limits.check("ea_setup")?;
    let base = EaHamiltonian::new(cs, cc, -1)?;
    base.hbar.ladders.prepare_virtual_matrices();
    let triples = cfg.include_triples.then(|| CoreTriples::new(base.hbar.clone())).transpose()?;
    let scalar = (cfg.include_relaxed_moments || cfg.include_polarizability)
        .then(|| EeSector::from_inner(Sector::build(base.hbar.clone(), 0, 0)));
    let vertices = scalar.as_ref().map(|_| Arc::new(EaHRows::new(&base.hbar)));
    let moment_sectors = cfg
        .include_relaxed_moments
        .then(|| [1, 2].map(|rank| Sector::build(base.hbar.clone(), rank, 0)));
    let field_responses = match (&moment_sectors, &scalar) {
        (Some(sectors), Some(scalar)) => {
            let mut k1_subspace = super::solver::ShiftedSubspace::new(32);
            let f_g = super::ea::EaCoreFieldResponse::new_from_basis(
                &scalar.inner.basis,
                &sectors[0],
                &ops.m1,
                1e-13,
                Some(&mut k1_subspace),
            )?;
            let f_m1 = super::ea::EaCoreFieldResponse::new_from_basis(
                &scalar.inner.basis,
                &sectors[0],
                &ops.hfs_m1,
                1e-13,
                Some(&mut k1_subspace),
            )?;
            let needs_e2 = cfg.l_max >= 3
                || EA_CHANNELS.into_iter().any(|k| {
                    crate::dcb::bspline::j_from_kappa(k) >= 1.0
                        && cs.lowest_valence_idx(k).is_some()
                });
            let f_e2 = if needs_e2 {
                Some(super::ea::EaCoreFieldResponse::new(&scalar.inner, &sectors[1], &ops.hfs_e2)?)
            } else {
                None
            };
            Some((f_g, f_m1, f_e2))
        }
        _ => None,
    };
    let mut roots = Vec::new();
    let mut ea_channels: Vec<(i32, bool)> = EA_CHANNELS.into_iter().map(|k| (k, false)).collect();
    if cfg.l_max >= 3 {
        ea_channels.extend(EA_F_CHANNELS.into_iter().map(|k| (k, true)));
    }
    for (kappa, is_f_channel) in ea_channels {
        limits.check("ea_channel")?;
        let sector = base.with_symmetry(kappa)?;
        let (root, label, j, parity) = if !is_f_channel {
            let Some(i) = cs.lowest_valence_idx(kappa) else { continue };
            let orb = &cs.orbs[i];
            let root = ea_root(&sector, cc, i, solver_cfg)?;
            if root.energy >= 0.0 {
                continue;
            }
            (root, ea_label(orb), orb.j, (orb.l % 2) as u8)
        } else {
            if sector.dimension() == 0 {
                continue;
            }
            let mut right_solved = sector.solve_right(1, 1e-9)?;
            let Some(right_root) = right_solved.pop() else { continue };
            if right_root.energy >= 0.0 {
                continue;
            }
            let sw = right_root.singles_weight;
            let (label, j, parity) = if sw >= 0.5 {
                let Some(i) = cs.lowest_valence_idx(kappa) else { continue };
                let orb = &cs.orbs[i];
                let occ = df.n_core_by_kappa.get(&kappa).copied().unwrap_or(0);
                let localized = df
                    .spectrum
                    .get(&kappa)
                    .and_then(|v| v.get(occ))
                    .is_some_and(|sp| orbital_box_edge_weight(df, sp) <= 1.0e-3);
                if !localized {
                    continue;
                }
                (ea_label(orb), orb.j, (orb.l % 2) as u8)
            } else {
                let label = sector.dominant_label_with_weight(sw, &right_root.right);
                let j = crate::dcb::bspline::j_from_kappa(kappa);
                let parity = (crate::dcb::bspline::l_from_kappa(kappa) % 2) as u8;
                (label, j, parity)
            };
            let mut solved = sector.solve_left_from_right(vec![right_root], 1e-9)?;
            let root = solved.pop().expect("solve_left_from_right returned 1 root");
            (root, label, j, parity)
        };
        let binding = -root.energy;
        let mut state = CcStateReport {
            methods: vec![Method::EaEomCcsd],
            label,
            j,
            parity,
            energy_au: binding,
            energy_cm: binding * HA_TO_CM,
            ..Default::default()
        };
        let triples_relax = match (&triples, &scalar, &vertices) {
            (Some(core), Some(scalar), Some(vertices)) if cfg.include_relaxed_moments => {
                Some(sector.triples_relaxation_with_core_and_relax(
                    &root,
                    core,
                    &scalar.inner,
                    vertices,
                )?)
            }
            _ => None,
        };
        if let Some(rel) = &triples_relax {
            state.triples_shift_cm =
                Some(-(rel.star + rel.ground_direct + rel.ground_relax) * HA_TO_CM);
            state.field_methods.insert("triples_shift_cm".into(), vec![Method::EaEomCcsdTriples]);
        } else if let Some(core) = &triples {
            let shared_relax =
                scalar.as_ref().zip(vertices.as_ref()).map(|(s, v)| (s.inner.as_ref(), v));
            state.triples_shift_cm = Some(
                -sector.triples_with_core_and_relax(&root, core, shared_relax)?.total * HA_TO_CM,
            );
            state.field_methods.insert("triples_shift_cm".into(), vec![Method::EaEomCcsdTriples]);
        }
        let grad1 = match (&moment_sectors, &vertices) {
            (Some(sectors), Some(vertices)) if triangle(j, j, 1.0) => {
                Some(super::ea::ea_moment_gradient(
                    &sector,
                    &root,
                    &sectors[0],
                    vertices.clone(),
                    triples_relax.as_ref(),
                ))
            }
            _ => None,
        };
        let eval_field = |rank,
                          field: Option<&super::ea::EaCoreFieldResponse>,
                          grad: Option<&[f64]>,
                          matrix: &[f64]|
         -> Result<(f64, f64)> {
            match (field, grad) {
                (Some(f), Some(g)) => {
                    f.evaluate_with_gradient(&sector, &root, matrix, g, triples_relax.as_ref())
                }
                _ if triangle(j, j, rank as f64) => {
                    let fixed = EaTensor::new(&sector, &sector, rank, matrix)?
                        .moment(&root.left, &root.right);
                    Ok((fixed, fixed))
                }
                _ => Ok((0.0, 0.0)),
            }
        };
        let (f_g, f_m1, f_e2) = match &field_responses {
            Some((fg, fm, fe)) => (Some(fg), Some(fm), fe.as_ref()),
            None => (None, None, None),
        };
        let (g_fixed, g_relaxed) = eval_field(1, f_g, grad1.as_deref(), &ops.m1)?;
        let (m1_fixed, m1) = eval_field(1, f_m1, grad1.as_deref(), &ops.hfs_m1)?;
        let (e2_fixed, e2) = match (f_e2, &moment_sectors, &vertices) {
            (Some(f), Some(sectors), Some(verts)) if j >= 1.0 && triangle(j, j, 2.0) => f
                .evaluate_with_drive(
                    &sector,
                    &root,
                    &sectors[1],
                    verts.clone(),
                    &ops.hfs_e2,
                    triples_relax.as_ref(),
                )?,
            _ if j >= 1.0 && triangle(j, j, 2.0) => {
                let fixed = EaTensor::new(&sector, &sector, 2, &ops.hfs_e2)?
                    .moment(&root.left, &root.right);
                (fixed, fixed)
            }
            _ => (0.0, 0.0),
        };
        state.g_j = Some(lande_g(j, g_fixed));
        state.g_j_relaxed = cfg.include_relaxed_moments.then(|| lande_g(j, g_relaxed));
        set_hyperfine(
            &mut state,
            cfg.nuclear_moments.as_ref(),
            m1,
            e2,
            cfg.include_relaxed_moments.then_some((m1_fixed, e2_fixed)),
        );
        if cfg.include_relaxed_moments {
            let moment_methods = if triples_relax.is_some() {
                vec![Method::EaCcsdResponse, Method::EaEomCcsdTriples]
            } else {
                vec![Method::EaCcsdResponse]
            };
            for field in ["g_j_relaxed", "hfs_a_per_gi_mhz", "hfs_b_per_q_mhz_per_barn"] {
                state.field_methods.insert(field.into(), moment_methods.clone());
            }
            if state.hfs_a_mhz.is_some() {
                state.field_methods.insert("hfs_a_mhz".into(), moment_methods.clone());
            }
            if state.hfs_b_mhz.is_some() {
                state.field_methods.insert("hfs_b_mhz".into(), moment_methods);
            }
        }
        let is_2p1h = sector.doubles_weight(&root) > 0.5;
        roots.push((sector, root, state, is_2p1h));
    }
    roots.sort_by(|a, b| a.1.energy.total_cmp(&b.1.energy));
    let radiation = ops.radiation(cs);
    let mut pending_lines = Vec::new();
    let mut pending_omitted = Vec::new();
    let subspace_cap = |len: usize| {
        let vec_bytes = len.saturating_mul(std::mem::size_of::<f64>());
        if vec_bytes > 4_000_000 {
            24
        } else {
            32
        }
    };
    // Pass 1 (even operators: M1, E2) while `moment_sectors` and `field_responses` are live.
    for (op_idx, op) in radiation.iter().enumerate() {
        if op.parity == 1 {
            continue;
        }
        let response = match (&scalar, &vertices, &moment_sectors) {
            (Some(scalar), Some(rows), Some(even)) => Some(EaTransitionResponse::new(
                &scalar.inner,
                &even[op.rank - 1],
                op.matrix,
                rows.clone(),
            )),
            _ => None,
        };
        let mut op_subspace = response.as_ref().map(|resp| {
            let mut ss = super::solver::ShiftedSubspace::new(subspace_cap(resp.drive().len()));
            let is_m1 = op.rank == 1 && std::ptr::eq(op.matrix, ops.m1.as_slice());
            if is_m1 {
                if let Some((f_g, _, _)) = &field_responses {
                    let neg_x: Vec<f64> = f_g.response().iter().map(|&v| -v).collect();
                    ss.push(&neg_x, resp.drive());
                }
            }
            ss
        });
        for (i, (upper_sector, upper_root, upper, upper_is_2p1h)) in roots.iter().enumerate() {
            for (j, (lower_sector, lower_root, lower, lower_is_2p1h)) in
                roots[..i].iter().enumerate()
            {
                let omega = upper_root.energy - lower_root.energy;
                if omega <= 0.0 || !op.allows(lower, upper) {
                    continue;
                }
                limits.check("ea_transitions")?;
                let forward = EaTensor::new(lower_sector, upper_sector, op.rank, op.matrix)?;
                let reverse = EaTensor::new(upper_sector, lower_sector, op.rank, op.matrix)?;
                let mut a = forward.moment(&lower_root.left, &upper_root.right);
                let mut b = reverse.moment(&upper_root.left, &lower_root.right);
                if let Some(response) = &response {
                    a += response.correction_with_subspace(
                        lower_sector,
                        lower_root,
                        upper_sector,
                        upper_root,
                        op_subspace.as_mut(),
                    )?;
                    b += response.correction_with_subspace(
                        upper_sector,
                        upper_root,
                        lower_sector,
                        lower_root,
                        op_subspace.as_mut(),
                    )?;
                }
                ensure!(a.is_finite() && b.is_finite(), "nonfinite EA {} vertex", op.name);
                let two_j_lo = (2.0 * lower.j).round() as usize;
                let two_j_hi = (2.0 * upper.j).round() as usize;
                let allow_2p1h_omit = response.is_some() && (*lower_is_2p1h || *upper_is_2p1h);
                let Some(reduced) =
                    ea_transition_reduced_me(two_j_lo, two_j_hi, a, b, allow_2p1h_omit)?
                else {
                    pending_omitted.push((
                        i,
                        j,
                        op_idx,
                        OmittedTransition {
                            multipole: op.name.into(),
                            upper: upper.label.clone(),
                            lower: lower.label.clone(),
                            reason: "negative_biorthogonal_strength_2p1h_response".into(),
                        },
                    ));
                    continue;
                };
                let mut line = op.line(lower, upper, omega, reduced);
                if response.is_some() {
                    line.methods.push(Method::EaCcsdResponse);
                }
                pending_lines.push((i, j, op_idx, line));
            }
        }
    }
    drop(field_responses);
    drop(moment_sectors);
    // Pass 2 (odd operator: E1) after freeing even moment sectors; reuse `dipole_sector` and
    // its Krylov subspace directly for ground-state static polarizability.
    let dipole_sector = (cfg.include_relaxed_moments || cfg.include_polarizability)
        .then(|| Sector::build(base.hbar.clone(), 1, 1));
    let mut e1_subspace: Option<super::solver::ShiftedSubspace> = None;
    for (op_idx, op) in radiation.iter().enumerate() {
        if op.parity != 1 {
            continue;
        }
        let response = match (&scalar, &vertices, &dipole_sector) {
            (Some(scalar), Some(rows), Some(odd)) if cfg.include_relaxed_moments => {
                Some(EaTransitionResponse::new(&scalar.inner, odd, op.matrix, rows.clone()))
            }
            _ => None,
        };
        let mut op_subspace = response
            .as_ref()
            .map(|resp| super::solver::ShiftedSubspace::new(subspace_cap(resp.drive().len())));
        for (i, (upper_sector, upper_root, upper, upper_is_2p1h)) in roots.iter().enumerate() {
            for (j, (lower_sector, lower_root, lower, lower_is_2p1h)) in
                roots[..i].iter().enumerate()
            {
                let omega = upper_root.energy - lower_root.energy;
                if omega <= 0.0 || !op.allows(lower, upper) {
                    continue;
                }
                limits.check("ea_transitions")?;
                let forward = EaTensor::new(lower_sector, upper_sector, op.rank, op.matrix)?;
                let reverse = EaTensor::new(upper_sector, lower_sector, op.rank, op.matrix)?;
                let mut a = forward.moment(&lower_root.left, &upper_root.right);
                let mut b = reverse.moment(&upper_root.left, &lower_root.right);
                if let Some(response) = &response {
                    a += response.correction_with_subspace(
                        lower_sector,
                        lower_root,
                        upper_sector,
                        upper_root,
                        op_subspace.as_mut(),
                    )?;
                    b += response.correction_with_subspace(
                        upper_sector,
                        upper_root,
                        lower_sector,
                        lower_root,
                        op_subspace.as_mut(),
                    )?;
                }
                ensure!(a.is_finite() && b.is_finite(), "nonfinite EA {} vertex", op.name);
                let two_j_lo = (2.0 * lower.j).round() as usize;
                let two_j_hi = (2.0 * upper.j).round() as usize;
                let allow_2p1h_omit = response.is_some() && (*lower_is_2p1h || *upper_is_2p1h);
                let Some(reduced) =
                    ea_transition_reduced_me(two_j_lo, two_j_hi, a, b, allow_2p1h_omit)?
                else {
                    pending_omitted.push((
                        i,
                        j,
                        op_idx,
                        OmittedTransition {
                            multipole: op.name.into(),
                            upper: upper.label.clone(),
                            lower: lower.label.clone(),
                            reason: "negative_biorthogonal_strength_2p1h_response".into(),
                        },
                    ));
                    continue;
                };
                let mut line = op.line(lower, upper, omega, reduced);
                if response.is_some() {
                    line.methods.push(Method::EaCcsdResponse);
                }
                pending_lines.push((i, j, op_idx, line));
            }
        }
        if op.rank == 1 && std::ptr::eq(op.matrix, cs.z_e1.as_slice()) {
            e1_subspace = op_subspace;
        }
    }
    pending_lines.sort_by_key(|&(i, j, op_idx, _)| (i, j, op_idx));
    for (_, _, _, line) in pending_lines {
        report.transitions.push(line);
    }
    pending_omitted.sort_by_key(|&(i, j, op_idx, _)| (i, j, op_idx));
    for (_, _, _, om) in pending_omitted {
        report.omitted_transitions.push(om);
    }
    if cfg.include_polarizability {
        if let Some((sector, root, state, _)) = roots.first_mut() {
            let odd = dipole_sector.map(EeSector::from_inner);
            let alpha = EaElectric::with_sectors(sector, root, scalar, odd, vertices, e1_subspace)?
                .polarizability(0.0)?;
            state.alpha0_au = Some(alpha.total);
            if state.j < 1.0 {
                state.alpha2_au = Some(0.0);
            }
            report.ground_alpha0_ccsd_au = Some(alpha.total);
            report
                .field_methods
                .insert("ground_alpha0_ccsd_au".into(), vec![Method::EaCcsdResponse]);
            state.field_methods.insert("alpha0_au".into(), vec![Method::EaCcsdResponse]);
        }
    }

    report.states = roots.into_iter().map(|(_, _, state, _)| state).collect();
    finish_lifetimes(report);
    if cfg.include_relaxed_moments {
        for state in report.states.iter_mut().filter(|s| s.lifetime_s.is_some()) {
            state
                .field_methods
                .insert("lifetime_s".into(), vec![Method::EaEomCcsd, Method::EaCcsdResponse]);
        }
    }
    Ok(())
}

fn ee_properties(
    cfg: &CcConfig,
    cs: &CoulombSpace,
    cc: &CcsdCore,
    ops: &Operators,
    limits: PropertiesLimits<'_>,
    report: &mut CcReport,
    matching: Option<&cbs::EeMatching<'_>>,
) -> Result<()> {
    limits.check("ee_setup")?;
    let base = EeSector::new(cs, cc, 1, 1)?;
    let triples =
        cfg.include_triples.then(|| CoreTriples::new(base.inner.hbar.clone())).transpose()?;
    let mut ground = CcStateReport {
        methods: vec![Method::Ccsd],
        label: "1S0".into(),
        g_j: Some(0.0),
        ..Default::default()
    };
    set_hyperfine(&mut ground, cfg.nuclear_moments.as_ref(), 0.0, 0.0, None);
    let response = EeResponse::from_dipole_sector(base.clone())?;
    if cfg.include_polarizability {
        let alpha = CcGroundPolarizabilities::from_response(&response)?;
        report.ground_alpha0_eom_au = Some(alpha.ground_alpha0_eom_au);
        report.ground_alpha0_ccsd_au = Some(alpha.ground_alpha0_ccsd_au);
        ground.alpha0_au = Some(alpha.ground_alpha0_ccsd_au);
        ground.alpha2_au = Some(0.0);
        report.field_methods.insert("ground_alpha0_eom_au".into(), vec![Method::EeEomCcsd]);
        report.field_methods.insert("ground_alpha0_ccsd_au".into(), vec![Method::CcsdResponse]);
        ground.field_methods.insert("alpha0_au".into(), vec![Method::CcsdResponse]);
    }

    let radiation = ops.radiation(cs);
    let mut groups = Vec::new();
    for (j, parity, count) in EE_SECTORS {
        limits.check("ee_sector")?;
        let sector = base.with_symmetry(j, parity)?;
        let n = count.min(sector.dimension());
        if n == 0 {
            continue;
        }
        let roots = sector.solve(n, 1e-9).with_context(|| format!("EE J={j}, parity={parity}"))?;
        let parity_name = if parity == 0 { "even" } else { "odd" };
        let diagonal = |rank, matrix: &[f64]| -> Result<Option<EeTensor>> {
            if j * 2 < rank {
                return Ok(None);
            }
            Ok(Some(EeTensor::new(&sector, &sector, rank, matrix)?))
        };
        let g = diagonal(1, &ops.m1)?;
        let a = diagonal(1, &ops.hfs_m1)?;
        let b = diagonal(2, &ops.hfs_e2)?;
        let ground_operator = match (j, parity) {
            (1, 0) => Some(&radiation[2]),
            (2, 0) => Some(&radiation[1]),
            _ => None,
        };
        let ground_response =
            ground_operator.map(|op| EeResponse::for_operator(&sector, op.matrix)).transpose()?;
        let mut states = Vec::new();
        for (index, root) in roots.iter().enumerate() {
            let moment = |tensor: &Option<EeTensor>| -> Result<f64> {
                tensor.as_ref().map_or(Ok(0.0), |t| t.diagonal_moment(root))
            };
            let mut state = CcStateReport {
                methods: vec![Method::EeEomCcsd],
                label: format!("J={j} {parity_name} #{index}"),
                j: j as f64,
                parity,
                root_index: index,
                energy_au: root.omega,
                energy_cm: root.omega * HA_TO_CM,
                g_j: Some(lande_g(j as f64, moment(&g)?)),
                ..Default::default()
            };
            if let Some(core) = &triples {
                limits.check("ee_triples")?;
                state.triples_shift_cm =
                    Some(sector.triples_with_core(root, core)?.total * HA_TO_CM);
                state
                    .field_methods
                    .insert("triples_shift_cm".into(), vec![Method::EeEomCcsdTriples]);
            }
            set_hyperfine(&mut state, cfg.nuclear_moments.as_ref(), moment(&a)?, moment(&b)?, None);
            if cfg.include_polarizability {
                let alpha = EeElectric::new(&sector, root)?
                    .polarizability(0.0)
                    .with_context(|| format!("static polarizability of {}", state.label))?;
                state.alpha0_au = Some(alpha.scalar);
                state.alpha2_au = Some(alpha.tensor);
            }
            let transition = match (j, parity) {
                (1, 1) => Some((&radiation[0], &response)),
                _ => ground_operator.zip(ground_response.as_ref()),
            };
            if let Some((op, vertex)) = transition.filter(|_| root.omega > 0.0) {
                report.transitions.push(op.line(
                    &ground,
                    &state,
                    root.omega,
                    vertex.transition(root)?,
                ));
            }
            states.push(state);
        }
        if let Some(matching) = matching {
            limits.check("ee_cbs")?;
            matching.apply(&sector, &roots, &mut states);
        }
        groups.push((sector, roots, states));
    }

    for (i, (a_sector, a_roots, a_states)) in groups.iter().enumerate() {
        for (b_sector, b_roots, b_states) in &groups[..=i] {
            for op in radiation.iter().filter(|r| r.allows(&a_states[0], &b_states[0])) {
                let same = std::ptr::eq(a_sector, b_sector);
                if same && a_states.len() < 2 {
                    continue;
                }
                let forward = EeTensor::new(a_sector, b_sector, op.rank, op.matrix)?;
                let reverse = (!same)
                    .then(|| EeTensor::new(b_sector, a_sector, op.rank, op.matrix))
                    .transpose()?;
                let rev = reverse.as_ref().unwrap_or(&forward);
                for (a_root, a) in a_roots.iter().zip(a_states) {
                    for (b_root, b) in b_roots.iter().zip(b_states) {
                        if a.energy_au >= b.energy_au && same {
                            continue;
                        }
                        let omega = (a.energy_au - b.energy_au).abs();
                        if omega == 0.0 {
                            continue;
                        }
                        let (lower, upper) =
                            if a.energy_au < b.energy_au { (a, b) } else { (b, a) };
                        let reduced = EeTensor::transition_strength(&forward, rev, a_root, b_root)?;
                        report.transitions.push(op.line(lower, upper, omega, reduced));
                    }
                }
            }
        }
    }
    report.states.push(ground);
    report.states.extend(groups.into_iter().flat_map(|(_, _, states)| states));
    finish_lifetimes(report);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dea_properties(
    cfg: &CcConfig,
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    cc: &CcsdCore,
    cbs_rem: Option<&CoreHoleMp2CbsRemainder>,
    ops: &Operators,
    limits: PropertiesLimits<'_>,
    report: &mut CcReport,
    matching: Option<&cbs::DeaMatching<'_>>,
) -> Result<()> {
    validate_cc_sector_options(cfg, CcSectorKind::TwoValenceDea)?;
    limits.check("dea_setup")?;
    limits.check("dea_hole_response")?;
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    let dea_t0 = std::env::var_os("FUGU_DEA_TIMING").is_some().then(std::time::Instant::now);
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    let mut dea_t_prev = dea_t0;
    let ip_tables = Arc::new(IpHoleSelfEnergy::build_all_with_triples_checked(cs, cc, &|| {
        limits.check("dea_hole_response")
    })?);
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    if let (Some(t0), Some(prev)) = (dea_t0, dea_t_prev) {
        let now = std::time::Instant::now();
        eprintln!(
            "[DEA_TIMING] dea_properties ip_tables: {:.3} s (total {:.3} s)",
            now.duration_since(prev).as_secs_f64(),
            now.duration_since(t0).as_secs_f64()
        );
        dea_t_prev = Some(now);
    }
    let cbs_rem_arc = cbs_rem.cloned().map(Arc::new);
    let cbs_ops = cbs_rem_arc
        .as_deref()
        .map(|r| Operators::on_orbs(df, &r.cbs_2h1p.orbs, resolved_magnetization_model(df, cfg)));
    let radiation = ops.radiation(cs);
    type DeaSectorGroup<'a> =
        (DeaHamiltonian<'a>, Vec<super::dea::DeaRoot>, Vec<f64>, Vec<CcStateReport>);
    let mut groups: Vec<DeaSectorGroup<'_>> = Vec::new();
    let mut e_ion_upper: Option<f64> = None;
    let mut shared_ctx: Option<Arc<super::dea::DeaHoleContext>> = None;
    // Retain static action plans only for E1 intermediate sectors needed by `DeaElectric`
    // (`(0,0), (1,0), (2,0)` for `3P1`, `(1,1)` for `1S0`, `(1,0)` reused for `3P0`).
    let mut saved_plans: std::collections::HashMap<(usize, u8), DeaHamiltonian<'_>> =
        std::collections::HashMap::new();

    for (j, parity, count) in DEA_SECTORS {
        limits.check("dea_sector")?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let sec_t0 = dea_t0.map(|_| std::time::Instant::now());
        let mut sector = match groups.first() {
            None => DeaHamiltonian::new(cs, cc, j, parity)?,
            Some((first, _, _, _)) => first.with_symmetry(j, parity)?,
        };
        let threshold = match e_ion_upper {
            Some(v) => v,
            None => {
                let v = sector.first_ionization_threshold()?;
                e_ion_upper = Some(v);
                v
            }
        };
        let ctx = shared_ctx
            .get_or_insert_with(|| {
                Arc::new(super::dea::DeaHoleContext::with_triples_ref_omega(
                    ip_tables.clone(),
                    cbs_rem_arc.clone(),
                    threshold,
                ))
            })
            .clone();
        sector.set_hole_context(ctx, threshold)?;
        let n = count.min(sector.dimension());
        if n == 0 {
            continue;
        }
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let disc_t0 = dea_t0.map(|_| std::time::Instant::now());
        let right =
            sector.solve_right(n, 1e-6).with_context(|| format!("DEA J={j}, parity={parity}"))?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let disc_s = disc_t0.map_or(0.0, |t| t.elapsed().as_secs_f64());
        // Refine bound states plus near-threshold candidates (within 0.02 Ha of the correlated
        // EA-EOM-CCSD X+ threshold) at their own self-consistent root energy `omega = E_a`, then
        // classify bound states strictly on the converged energies.
        let bound_indices: Vec<usize> = right
            .iter()
            .enumerate()
            .filter(|(_, root)| root.energy < threshold + 0.02)
            .map(|(idx, _)| idx)
            .collect();
        let is_elec_int =
            cfg.include_polarizability && matches!((j, parity), (0, 0) | (1, 0) | (2, 0) | (1, 1));
        if bound_indices.is_empty() {
            if is_elec_int && sector.dimension() > 0 {
                saved_plans.insert((j, parity), sector.take_action_plans());
            }
            continue;
        }
        limits.check("dea_roots")?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let cons_t0 = dea_t0.map(|_| std::time::Instant::now());
        let bound_roots: Vec<_> = sector
            .solve_roots_consistent(&bound_indices, &right, 1e-8)
            .with_context(|| format!("DEA(4p2h) self-consistent J={j}, parity={parity}"))?
            .into_iter()
            .filter(|root| root.energy < threshold)
            .collect();
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let cons_s = cons_t0.map_or(0.0, |t| t.elapsed().as_secs_f64());
        let (_sec_dim, _sec_np, _sec_nt) =
            (sector.dimension(), sector.pairs.len(), sector.triples.len());
        if is_elec_int && sector.dimension() > 0 {
            saved_plans.insert((j, parity), sector.take_action_plans());
        } else {
            sector.release_action_plans();
        }
        if bound_roots.is_empty() {
            continue;
        }
        let parity_name = if parity == 0 { "even" } else { "odd" };
        let mut states = Vec::with_capacity(bound_roots.len());
        for (index, root) in bound_roots.iter().enumerate() {
            let is_ns2_singlet_candidate = if j == 0 && parity == 0 && index == 0 {
                let mut total_2p = 0.0_f64;
                let mut s2_weight = 0.0_f64;
                for (p_idx, pair) in sector.pairs.iter().enumerate() {
                    let w = root.right[p_idx] * root.right[p_idx];
                    total_2p += w;
                    if cs.orbs[pair.a].l == 0 && cs.orbs[pair.b].l == 0 {
                        s2_weight += w;
                    }
                }
                total_2p > 0.0 && s2_weight / total_2p > 0.5
            } else {
                false
            };
            let label = if is_ns2_singlet_candidate {
                "1S0".to_string()
            } else {
                format!("J={j} {parity_name} #{index}")
            };
            states.push(CcStateReport {
                methods: vec![Method::DeaEomCcsd],
                label,
                j: j as f64,
                parity,
                root_index: index,
                energy_au: root.energy,
                energy_cm: root.energy * HA_TO_CM,
                ..Default::default()
            });
        }
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        if let (Some(t0), Some(st)) = (dea_t0, sec_t0) {
            let now = std::time::Instant::now();
            eprintln!(
                "[DEA_TIMING] dea_properties sector (J={j}, p={parity}) dim={_sec_dim} (np={_sec_np}, nt={_sec_nt}): disc={disc_s:.3}s cons={cons_s:.3}s sec={:.3}s (total {:.3} s)",
                now.duration_since(st).as_secs_f64(),
                now.duration_since(t0).as_secs_f64()
            );
            dea_t_prev = Some(now);
        }
        groups.push((sector, bound_roots, Vec::new(), states));
    }

    // Anchor excitation energies to the true lowest bound root across all solved DEA sectors.
    let e0 = groups
        .iter()
        .flat_map(|(_, roots, _, _)| roots.iter())
        .map(|root| root.energy)
        .reduce(f64::min)
        .context("no bound DEA states found below first ionization threshold")?;
    for (sector, roots, _, states) in &mut groups {
        for (root, state) in roots.iter().zip(states.iter_mut()) {
            let omega = (root.energy - e0).max(0.0);
            state.energy_au = omega;
            state.energy_cm = omega * HA_TO_CM;
            if state.label == "1S0" && omega > 1e-12 {
                state.label = format!("J={} even #{}", state.j as usize, state.root_index);
            }
        }
        if let Some(m) = matching {
            m.apply(sector, roots, states);
        }
    }

    // Dress radiation operators once and reuse electronic `dressed_rad[2]` as `op_m1`.
    let dressed_rad: Vec<DressedDeaOperator> = if let Some((first, _, _, _)) = groups.first() {
        radiation
            .iter()
            .enumerate()
            .map(|(idx, r)| {
                let cbs_mat = cbs_rem_arc.as_deref().zip(cbs_ops.as_ref()).map(|(rem, co)| {
                    let mat = match idx {
                        0 => rem.cbs_2h1p.z_e1.as_slice(),
                        1 => co.e2.as_slice(),
                        _ => co.m1.as_slice(),
                    };
                    (rem, mat)
                });
                DressedDeaOperator::for_sector_with_hole_response(
                    first, r.rank, r.parity, r.matrix, &ip_tables, cbs_mat,
                )
            })
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    let (op_hfs_m1, op_hfs_e2) = if let Some((first, _, _, _)) = groups.first() {
        limits.check("dea_operators")?;
        (
            Some(DressedDeaOperator::for_sector_with_hole_response(
                first,
                1,
                0,
                &ops.hfs_m1,
                &ip_tables,
                cbs_rem_arc.as_deref().zip(cbs_ops.as_ref().map(|o| o.hfs_m1.as_slice())),
            )?),
            Some(DressedDeaOperator::for_sector_with_hole_response(
                first,
                2,
                0,
                &ops.hfs_e2,
                &ip_tables,
                cbs_rem_arc.as_deref().zip(cbs_ops.as_ref().map(|o| o.hfs_e2.as_slice())),
            )?),
        )
    } else {
        (None, None)
    };
    debug_assert_eq!(radiation[2].name, "M1");
    let op_m1 = dressed_rad.get(2);

    // Collect all requested directed transition matrix elements grouped by bra state so
    // `BraFoldedCache` is built ONCE per state across normalization, diagonal moments, and
    // outgoing transitions, and dropped immediately after its row finishes.
    type TransKey = (usize, usize, usize, usize, usize); // (op_idx, ga, ra, gb, rb)
    let mut needed: Vec<Vec<(usize, usize, usize, usize)>> = Vec::new();
    let mut offsets: Vec<Vec<usize>> = Vec::with_capacity(groups.len());
    let mut total_states = 0usize;
    for (_, roots, _, _) in &groups {
        let mut row = Vec::with_capacity(roots.len());
        for _ in roots {
            row.push(total_states);
            needed.push(Vec::new());
            total_states += 1;
        }
        offsets.push(row);
    }
    type LineSpec = (usize, usize, usize, usize, usize, f64); // (op_idx, gi, ra, gj, rb, omega)
    let mut line_specs: Vec<LineSpec> = Vec::new();
    for (gi, (_, a_roots, _, a_states)) in groups.iter().enumerate() {
        for (gj, (_, b_roots, _, b_states)) in groups[..=gi].iter().enumerate() {
            let same = gi == gj;
            for (op_idx, op) in
                radiation.iter().enumerate().filter(|(_, r)| r.allows(&a_states[0], &b_states[0]))
            {
                limits.check("dea_transitions")?;
                if same && a_states.len() < 2 {
                    continue;
                }
                for (ra, (_, a)) in a_roots.iter().zip(a_states).enumerate() {
                    for (rb, (_, b)) in b_roots.iter().zip(b_states).enumerate() {
                        if a.energy_au >= b.energy_au && same {
                            continue;
                        }
                        let omega = (a.energy_au - b.energy_au).abs();
                        if omega == 0.0 {
                            continue;
                        }
                        let sa = offsets[gi][ra];
                        let sb = offsets[gj][rb];
                        needed[sa].push((op_idx, op.rank, gj, rb));
                        needed[sb].push((op_idx, op.rank, gi, ra));
                        line_specs.push((op_idx, gi, ra, gj, rb, omega));
                    }
                }
            }
        }
    }
    let mut norms = vec![1.0_f64; total_states];
    let mut diag_props = vec![(0.0_f64, 0.0_f64, 0.0_f64); total_states];
    let mut raw_unnorm: std::collections::HashMap<TransKey, f64> =
        std::collections::HashMap::with_capacity(line_specs.len() * 2);
    for (gi, (a_sector, a_roots, _, _)) in groups.iter().enumerate() {
        let j = a_sector.j_tot;
        for (ra, a_root) in a_roots.iter().enumerate() {
            let sa = offsets[gi][ra];
            limits.check("dea_transitions")?;
            let bra_cache = super::dea::BraFoldedCache::build_for_root(a_sector, a_root)?;
            let na = a_sector.folded_norm_sq_with_bra_cache(a_root, bra_cache.as_ref())?;
            ensure!(na.is_finite() && na > 0.0, "non-positive DEA folded norm^2 ({na})");
            norms[sa] = na;
            let (m1_val, hfs_a_val) = if j * 2 >= 1 {
                let rho1 = DeaTransitionDensity::between_with_bra_cache(
                    a_sector,
                    a_sector,
                    1,
                    a_root,
                    a_root,
                    na,
                    na,
                    bra_cache.as_ref(),
                )?;
                (
                    rho1.expect(op_m1.expect("M1 dressed op"))?,
                    rho1.expect(op_hfs_m1.as_ref().expect("HFS M1 dressed op"))?,
                )
            } else {
                (0.0, 0.0)
            };
            let hfs_b_val = if j * 2 >= 2 {
                let rho2 = DeaTransitionDensity::between_with_bra_cache(
                    a_sector,
                    a_sector,
                    2,
                    a_root,
                    a_root,
                    na,
                    na,
                    bra_cache.as_ref(),
                )?;
                rho2.expect(op_hfs_e2.as_ref().expect("HFS E2 dressed op"))?
            } else {
                0.0
            };
            diag_props[sa] = (m1_val, hfs_a_val, hfs_b_val);
            if needed[sa].is_empty() {
                continue;
            }
            let mut reqs: Vec<(usize, usize, usize, usize)> = Vec::new();
            let mut seen_keys = std::collections::HashSet::with_capacity(needed[sa].len());
            for &(op_idx, op_rank, gj, rb) in &needed[sa] {
                let key = (op_idx, gi, ra, gj, rb);
                if !raw_unnorm.contains_key(&key) && seen_keys.insert(key) {
                    reqs.push((op_idx, op_rank, gj, rb));
                }
            }
            let eval_req = |&(op_idx, op_rank, gj, rb): &(usize, usize, usize, usize)| -> Result<(TransKey, f64)> {
                limits.check("dea_transitions")?;
                let (b_sector, b_roots, _, _) = &groups[gj];
                let val = DeaTransitionDensity::between_unnormalized_with_bra_cache(
                    a_sector,
                    b_sector,
                    op_rank,
                    a_root,
                    &b_roots[rb],
                    bra_cache.as_ref(),
                )?
                .expect(&dressed_rad[op_idx])?;
                Ok(((op_idx, gi, ra, gj, rb), val))
            };
            #[cfg(not(target_arch = "wasm32"))]
            let results: Vec<(TransKey, f64)> = {
                use rayon::prelude::*;
                reqs.par_iter().map(eval_req).collect::<Result<Vec<_>>>()?
            };
            #[cfg(target_arch = "wasm32")]
            let results: Vec<(TransKey, f64)> =
                reqs.iter().map(eval_req).collect::<Result<Vec<_>>>()?;
            for (key, val) in results {
                raw_unnorm.insert(key, val);
            }
        }
    }
    for (gi, (sector, roots, root_norms, states)) in groups.iter_mut().enumerate() {
        let j = sector.j_tot;
        root_norms.clear();
        root_norms.reserve(roots.len());
        for (ra, state) in states.iter_mut().enumerate() {
            let sa = offsets[gi][ra];
            root_norms.push(norms[sa]);
            let (m1_val, hfs_a_val, hfs_b_val) = diag_props[sa];
            state.g_j = Some(if j == 0 { 0.0 } else { lande_g(j as f64, m1_val) });
            set_hyperfine(state, cfg.nuclear_moments.as_ref(), hfs_a_val, hfs_b_val, None);
        }
    }
    for (op_idx, gi, ra, gj, rb, omega) in line_specs {
        let a_sector = &groups[gi].0;
        let b_sector = &groups[gj].0;
        let a = &groups[gi].3[ra];
        let b = &groups[gj].3[rb];
        let (lower, upper) = if a.energy_au < b.energy_au { (a, b) } else { (b, a) };
        let inv_n = 1.0 / (norms[offsets[gi][ra]] * norms[offsets[gj][rb]]).sqrt();
        let ab = raw_unnorm[&(op_idx, gi, ra, gj, rb)] * inv_n;
        let ba = raw_unnorm[&(op_idx, gj, rb, gi, ra)] * inv_n;
        let sign =
            if a_sector.j_tot.abs_diff(b_sector.j_tot).is_multiple_of(2) { 1.0 } else { -1.0 };
        let strength = sign * ab * ba;
        let reduced = if strength < 0.0 && -strength <= 1.0e-8 {
            // Biorthogonal truncation asymmetry can flip the sign of nearly
            // forbidden (|r| <= 1e-4) lines between non-Hermitian roots (e.g.
            // Sc+ J=1 even M1/E2 at small n_fno).
            0.0
        } else {
            super::dea::biorthogonal_reduced_magnitude(a_sector.j_tot, b_sector.j_tot, ab, ba)?
        };
        report.transitions.push(radiation[op_idx].line(lower, upper, omega, reduced));
    }
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    if let (Some(t0), Some(prev)) = (dea_t0, dea_t_prev) {
        let now = std::time::Instant::now();
        eprintln!(
            "[DEA_TIMING] dea_properties transitions: {:.3} s (total {:.3} s)",
            now.duration_since(prev).as_secs_f64(),
            now.duration_since(t0).as_secs_f64()
        );
        dea_t_prev = Some(now);
    }

    if cfg.include_polarizability {
        fn take_dea_intermediates<'a>(
            state_sector: &DeaHamiltonian<'a>,
            root: &super::dea::DeaRoot,
            saved: &mut std::collections::HashMap<(usize, u8), DeaHamiltonian<'a>>,
        ) -> Result<Vec<(usize, DeaHamiltonian<'a>)>> {
            let j_state = state_sector.j_tot;
            let pi_int = state_sector.parity ^ 1;
            let j_lo = j_state.saturating_sub(1);
            let j_hi = j_state + 1;
            let mut intermediates = Vec::new();
            for j_int in j_lo..=j_hi {
                if j_state == 0 && j_int == 0 {
                    continue;
                }
                let int_sec = match saved.remove(&(j_int, pi_int)) {
                    Some(sec) => sec,
                    None => {
                        let mut sec = state_sector.with_symmetry(j_int, pi_int)?;
                        if let Some(ctx) = state_sector.hole_context_arc() {
                            sec.set_hole_context(ctx, root.hole_omega.unwrap_or(root.energy))?;
                        }
                        sec
                    }
                };
                if int_sec.dimension() == 0 {
                    continue;
                }
                intermediates.push((j_int, int_sec));
            }
            Ok(intermediates)
        }

        if let Some(dipole_op) = dressed_rad.first() {
            let mut elec_1s0: Option<(usize, DeaElectric<'_, '_>)> = None;
            let mut elec_3p0: Option<(usize, DeaElectric<'_, '_>)> = None;
            let mut e_1s0 = 0.0_f64;
            let mut e_3p0 = 0.0_f64;
            let mut label_1s0 = String::new();
            let mut label_3p0 = String::new();
            let mut poles_1o: Vec<(f64, String)> = Vec::new();
            let mut poles_1e: Vec<(f64, String)> = Vec::new();
            let mut pol_updates: Vec<(usize, usize, f64, f64, bool)> = Vec::new();

            // Evaluate `3P1` static polarizability first and transfer its `(1, 0)` intermediate
            // for `3P0`. `saved_plans` can still retain up to four parked sector plans `(0, 0)`,
            // `(1, 0)`, `(2, 0)`, `(1, 1)` across the `1S0`/`3P1`/`3P0` sequence.
            for (gi, (sector, roots, _, states)) in groups.iter().enumerate() {
                if sector.j_tot == 1 && sector.parity == 1 {
                    poles_1o
                        .extend(roots.iter().zip(states).map(|(r, s)| (r.energy, s.label.clone())));
                    if let (Some(root), Some(_)) = (roots.first(), states.first()) {
                        limits.check("dea_polarizability")?;
                        let ints = take_dea_intermediates(sector, root, &mut saved_plans)?;
                        let mut elec =
                            DeaElectric::with_hole_context(sector, root, dipole_op, ints)?;
                        let pol = elec.polarizability(sector, 0.0)?;
                        pol_updates.push((gi, 0, pol.alpha0, pol.alpha2, true));
                        if let Some(sec_10) = elec.take_intermediate(1) {
                            saved_plans.insert((1, 0), sec_10);
                        }
                    }
                } else if sector.j_tot == 1 && sector.parity == 0 {
                    poles_1e
                        .extend(roots.iter().zip(states).map(|(r, s)| (r.energy, s.label.clone())));
                }
            }
            saved_plans.remove(&(0, 0));
            saved_plans.remove(&(2, 0));

            for (gi, (sector, roots, _, states)) in groups.iter().enumerate() {
                for (si, (root, state)) in roots.iter().zip(states.iter()).enumerate() {
                    let is_1s0 = state.label == "1S0";
                    let is_3p0 = sector.j_tot == 0 && sector.parity == 1 && si == 0;
                    if is_1s0 {
                        e_1s0 = root.energy;
                        label_1s0 = state.label.clone();
                    } else if is_3p0 {
                        e_3p0 = root.energy;
                        label_3p0 = state.label.clone();
                    } else {
                        continue;
                    }
                    limits.check("dea_polarizability")?;
                    let ints = take_dea_intermediates(sector, root, &mut saved_plans)?;
                    let mut elec = DeaElectric::with_hole_context(sector, root, dipole_op, ints)?;
                    let pol = elec.polarizability(sector, 0.0)?;
                    pol_updates.push((gi, si, pol.alpha0, pol.alpha2, false));
                    if is_1s0 {
                        report.ground_alpha0_ccsd_au = Some(pol.alpha0);
                        report
                            .field_methods
                            .insert("ground_alpha0_ccsd_au".into(), vec![Method::DeaEomCcsd]);
                        elec_1s0 = Some((gi, elec));
                    } else {
                        elec_3p0 = Some((gi, elec));
                    }
                }
            }
            drop(saved_plans);

            if let (Some((g_1s0, mut e0)), Some((g_3p0, mut e1))) = (elec_1s0, elec_3p0) {
                #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
                if let (Some(t0), Some(prev)) = (dea_t0, dea_t_prev) {
                    let now = std::time::Instant::now();
                    eprintln!(
                        "[DEA_TIMING] dea_properties polarizability: {:.3} s (total {:.3} s)",
                        now.duration_since(prev).as_secs_f64(),
                        now.duration_since(t0).as_secs_f64()
                    );
                    dea_t_prev = Some(now);
                }
                let (w_lo, w_hi, step) = (0.025_f64, 0.14_f64, 0.006_f64);
                let e1_strength = |a: &str, b: &str| -> Option<f64> {
                    report.transitions.iter().find_map(|t| {
                        (t.multipole == "E1"
                            && ((t.upper == a && t.lower == b) || (t.upper == b && t.lower == a)))
                            .then_some(t.reduced_me)
                    })
                };
                let mut exclusions: Vec<(f64, f64)> = poles_1o
                    .iter()
                    .map(|(e, lbl)| (e - e_1s0, e1_strength(&label_1s0, lbl)))
                    .chain(
                        poles_1e.iter().map(|(e, lbl)| (e - e_3p0, e1_strength(&label_3p0, lbl))),
                    )
                    .filter_map(|(w, d_opt)| {
                        if w <= 0.01 {
                            return None;
                        }
                        let m = if d_opt.is_none_or(|d| d >= 0.05) { 0.003 } else { 1.0e-4 };
                        (w + m > w_lo && w - m < w_hi)
                            .then_some(((w - m).max(w_lo), (w + m).min(w_hi)))
                    })
                    .collect();
                exclusions.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut merged: Vec<(f64, f64)> = Vec::new();
                for (lo, hi) in exclusions {
                    if let Some(last) = merged.last_mut() {
                        if lo <= last.1 {
                            last.1 = last.1.max(hi);
                            continue;
                        }
                    }
                    merged.push((lo, hi));
                }
                let mut intervals: Vec<(f64, f64)> = Vec::new();
                let mut cur = w_lo;
                for (cut_lo, cut_hi) in merged {
                    if cut_lo - cur >= 1.0e-4 {
                        intervals.push((cur, cut_lo));
                    }
                    cur = cur.max(cut_hi);
                }
                if w_hi - cur >= 1.0e-4 {
                    intervals.push((cur, w_hi));
                }
                let sec_1s0 = &groups[g_1s0].0;
                let sec_3p0 = &groups[g_3p0].0;
                'search: for (a, b) in intervals {
                    let n_steps = (((b - a) / step).ceil() as usize).max(1);
                    let mut prev: Option<(f64, f64)> = None;
                    for k in 0..=n_steps {
                        limits.check("dea_magic_wavelength")?;
                        let w = a + (b - a) * (k as f64 / n_steps as f64);
                        let (Ok(p0), Ok(p1)) = (
                            e0.polarizability_with_tol(sec_1s0, w, 1e-6),
                            e1.polarizability_with_tol(sec_3p0, w, 1e-6),
                        ) else {
                            prev = None;
                            continue;
                        };
                        let diff = p1.alpha0 - p0.alpha0;
                        if diff.is_finite() {
                            if let Some((w_prev, d_prev)) = prev {
                                if d_prev == 0.0 || d_prev.signum() != diff.signum() {
                                    if let Ok(mw) = DeaElectric::magic_wavelength_between(
                                        &mut e1, sec_3p0, &mut e0, sec_1s0, w_prev, w, 1e-6,
                                    ) {
                                        if mw.alpha0_au > 0.0
                                            && mw.residual_au.abs() < 0.01 * mw.alpha0_au
                                        {
                                            report.clock_magic_wavelength_nm =
                                                Some(mw.wavelength_nm);
                                            report.field_methods.insert(
                                                "clock_magic_wavelength_nm".into(),
                                                vec![Method::DeaEomCcsd],
                                            );
                                            break 'search;
                                        }
                                    }
                                }
                            }
                            prev = Some((w, diff));
                        } else {
                            prev = None;
                        }
                    }
                }
            }

            for (gi, si, alpha0, alpha2, has_tensor) in pol_updates {
                let state = &mut groups[gi].3[si];
                state.alpha0_au = Some(alpha0);
                state.alpha2_au = Some(if has_tensor { alpha2 } else { 0.0 });
                state.field_methods.insert("alpha0_au".into(), vec![Method::DeaEomCcsd]);
                if has_tensor {
                    state.field_methods.insert("alpha2_au".into(), vec![Method::DeaEomCcsd]);
                }
            }
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            if let (Some(t0), Some(prev)) = (dea_t0, dea_t_prev) {
                let now = std::time::Instant::now();
                eprintln!(
                    "[DEA_TIMING] dea_properties magic_wavelength: {:.3} s (total {:.3} s)",
                    now.duration_since(prev).as_secs_f64(),
                    now.duration_since(t0).as_secs_f64()
                );
            }
        }
    }

    limits.check("dea_finish")?;
    report.states.extend(groups.into_iter().flat_map(|(_, _, _, states)| states));
    finish_lifetimes(report);
    Ok(())
}

const SPECIALIZED_EA_DEFAULT_BUDGET: ResourceBudget =
    ResourceBudget { memory_limit_bytes: 3_584 * 1024 * 1024, wall_timeout_ms: Some(300_000) };

fn specialized_ea_reference(
    cfg: &CcConfig,
    budget: ResourceBudget,
    limits: PropertiesLimits<'_>,
) -> Result<CcReference> {
    let kind = cc_sector(cfg)?;
    ensure!(kind == CcSectorKind::OneValenceEa, "EA tables require a one-valence EA system");
    // Both tables solve SD only, even when the caller also uses this configuration for triples.
    let table_cfg = CcConfig {
        include_cbs: false,
        include_triples: false,
        triples_l_max: None,
        triples_n_fno: None,
        triples_core_min_energy_au: None,
        triples_virt_per_kappa: None,
        triples_virt_l_max: None,
        include_polarizability: false,
        include_relaxed_moments: true,
        nuclear_moments: None,
        ..cfg.clone()
    };
    check_cc_properties_budget(&table_cfg, budget)?;
    limits.check("ea_preflight")?;
    cc_reference(&table_cfg, kind, limits)
}

/// Compute fixed and core-response-relaxed four-component `EA-EOM-CCSD` Landé `g_J` factors
/// `(g_fixed, g_relaxed)` for the lowest localized valence state of each `EA_CHANNELS` `kappa`.
///
/// Shares the exact `cc_reference` setup and `Sector(1, 0)` magnetic-dipole response solve with
/// [`compute_cc_properties`], while skipping unused HFS, E2, and transition response solves.
pub fn compute_ea_gj_table(cfg: &CcConfig) -> Result<BTreeMap<i32, (f64, f64)>> {
    compute_ea_gj_table_bounded(cfg, SPECIALIZED_EA_DEFAULT_BUDGET, None)
}

/// Budget- and cancellation-bounded variant of [`compute_ea_gj_table`].
pub fn compute_ea_gj_table_bounded(
    cfg: &CcConfig,
    budget: ResourceBudget,
    cancel: Option<&CancelToken>,
) -> Result<BTreeMap<i32, (f64, f64)>> {
    let limits = PropertiesLimits::bounded(budget, cancel);
    let (df, cs, cc, solver_cfg, _, _) = specialized_ea_reference(cfg, budget, limits)?;
    limits.check("ea_gj_setup")?;
    let m1 = if df.cfg.qed.any_enabled() {
        reduced_magnetic_dipole_with_qed_on_orbs(&df, &cs.orbs)
    } else {
        reduced_magnetic_dipole_on_orbs(&df, &cs.orbs)
    };
    let base = EaHamiltonian::new(&cs, &cc, -1)?;
    base.hbar.ladders.prepare_virtual_matrices();
    limits.check("ea_sectors")?;
    let scalar = Sector::build(base.hbar.clone(), 0, 0);
    let k1 = Sector::build(base.hbar.clone(), 1, 0);
    let vertices = Arc::new(EaHRows::new(&base.hbar));
    limits.check("ea_gj_core_field")?;
    let f_g = super::ea::EaCoreFieldResponse::new_from_basis(&scalar.basis, &k1, &m1, 1e-13, None)?;
    let mut out = BTreeMap::new();
    for kappa in EA_CHANNELS {
        limits.check("ea_gj_channel")?;
        let Some(i) = cs.lowest_valence_idx(kappa) else { continue };
        let other_sector;
        let sector = if kappa == -1 {
            &base
        } else {
            other_sector = base.with_symmetry(kappa)?;
            &other_sector
        };
        limits.check("ea_gj_root")?;
        let root = ea_root(sector, &cc, i, &solver_cfg)?;
        limits.check("ea_gj_gradient")?;
        if root.energy >= 0.0 {
            continue;
        }
        let j = crate::dcb::bspline::j_from_kappa(kappa);
        if !triangle(j, j, 1.0) {
            continue;
        }
        let grad1 = super::ea::ea_moment_gradient(sector, &root, &k1, vertices.clone(), None);
        limits.check("ea_gj_response")?;
        let (g_fixed, g_relaxed) = f_g.evaluate_with_gradient(sector, &root, &m1, &grad1, None)?;
        out.insert(kappa, (lande_g(j, g_fixed), lande_g(j, g_relaxed)));
    }
    limits.check("ea_gj_complete")?;
    Ok(out)
}

/// One localized one-valence state stored in [`EaE1Table`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EaE1State {
    pub kappa: i32,
    pub ord: usize,
    pub n: usize,
    pub l: usize,
    pub j: f64,
    pub label: String,
    pub energy_au: f64,
    pub edge_weight: f64,
}

/// One biorthogonal reduced E1 transition amplitude in [`EaE1Table`].
///
/// Signs follow `<L_lower || d || R_upper>` in the biorthogonal eigenstate gauge; multiplying
/// by consistent per-state phase flips `s_lower * s_upper` aligns with any radial sign convention
/// while preserving Hermiticity `<upper || d || lower> = (-1)^{J_upper - J_lower} <lower || d || upper>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EaE1Transition {
    pub lower: usize,
    pub upper: usize,
    pub d_fixed_au: f64,
    pub d_relaxed_au: Option<f64>,
}

/// Precomputed table of localized low-`n` four-component `EA-EOM-CCSD` reduced E1 amplitudes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EaE1Table {
    pub states: Vec<EaE1State>,
    pub transitions: Vec<EaE1Transition>,
}

/// Maximum outer-10% radial box probability allowed for a localized state in [`EaE1Table`].
const EA_E1_MAX_EDGE_WEIGHT: f64 = 1.0e-3;

/// Compute fixed and core-response-relaxed four-component `EA-EOM-CCSD` reduced E1 matrix elements
/// `<k1 || d || k2>` for the lowest localized valence state (`ord == 0`) of each `EA_CHANNELS`
/// `kappa` `{S1/2, P1/2, P3/2, D3/2, D5/2}`.
///
/// Shares the exact `cc_reference`, `ea_root`, `EaTransitionResponse`, and
/// `ea_transition_reduced_me` pipeline with [`compute_cc_properties`], while skipping unused
/// HFS, M1, E2, and polarizability solves.
pub fn compute_ea_e1_table(cfg: &CcConfig) -> Result<EaE1Table> {
    compute_ea_e1_table_bounded(cfg, SPECIALIZED_EA_DEFAULT_BUDGET, None)
}

/// Budget- and cancellation-bounded variant of [`compute_ea_e1_table`].
pub fn compute_ea_e1_table_bounded(
    cfg: &CcConfig,
    budget: ResourceBudget,
    cancel: Option<&CancelToken>,
) -> Result<EaE1Table> {
    let limits = PropertiesLimits::bounded(budget, cancel);
    let (df, cs, cc, solver_cfg, _, _) = specialized_ea_reference(cfg, budget, limits)?;
    limits.check("ea_e1_setup")?;
    let base = EaHamiltonian::new(&cs, &cc, -1)?;
    base.hbar.ladders.prepare_virtual_matrices();
    limits.check("ea_sectors")?;
    let scalar = Sector::build(base.hbar.clone(), 0, 0);
    let dipole_sector = Sector::build(base.hbar.clone(), 1, 1);
    let vertices = Arc::new(EaHRows::new(&base.hbar));

    let mut sectors: Vec<Option<EaHamiltonian<'_>>> = Vec::with_capacity(EA_CHANNELS.len());
    let mut entries: Vec<(usize, EaRoot, EaE1State)> = Vec::new();
    for (ch_idx, &kappa) in EA_CHANNELS.iter().enumerate() {
        limits.check("ea_e1_channel")?;
        let occ = df.n_core_by_kappa.get(&kappa).copied().unwrap_or(0);
        let Some(sp) = df.spectrum.get(&kappa).and_then(|spec| spec.get(occ)) else {
            sectors.push(None);
            continue;
        };
        let edge_weight = orbital_box_edge_weight(&df, sp);
        if edge_weight > EA_E1_MAX_EDGE_WEIGHT {
            sectors.push(None);
            continue;
        }
        let Some(i0) = cs.lowest_valence_idx(kappa) else {
            sectors.push(None);
            continue;
        };
        let sector = if kappa == -1 { None } else { Some(base.with_symmetry(kappa)?) };
        let sec_ref = sector.as_ref().unwrap_or(&base);
        limits.check("ea_e1_root")?;
        let root0 = ea_root(sec_ref, &cc, i0, &solver_cfg)?;
        if root0.energy < 0.0 && sec_ref.singles_weight(&root0) >= 0.5 {
            let l = crate::dcb::bspline::l_from_kappa(kappa);
            let j = crate::dcb::bspline::j_from_kappa(kappa);
            let label =
                format!("{}{}{}/2", sp.n, l_letter(l).to_uppercase(), (2.0 * j).round() as usize);
            entries.push((
                ch_idx,
                root0,
                EaE1State { kappa, ord: 0, n: sp.n, l, j, label, energy_au: 0.0, edge_weight },
            ));
        }
        sectors.push(sector);
    }

    for (_, root, st) in &mut entries {
        st.energy_au = root.energy;
    }
    entries.sort_by(|a, b| a.1.energy.total_cmp(&b.1.energy));

    limits.check("ea_e1_response")?;
    let response = EaTransitionResponse::new(&scalar, &dipole_sector, &cs.z_e1, vertices);
    let cap = if response.drive().len().saturating_mul(std::mem::size_of::<f64>()) > 4_000_000 {
        24
    } else {
        32
    };
    let mut op_subspace = super::solver::ShiftedSubspace::new(cap);

    let sec_for =
        |ch_idx: usize| -> &EaHamiltonian<'_> { sectors[ch_idx].as_ref().unwrap_or(&base) };

    let mut transitions = Vec::new();
    for (hi, (hi_ch, hi_root, hi_st)) in entries.iter().enumerate() {
        let upper_sector = sec_for(*hi_ch);
        for (lo, (lo_ch, lo_root, lo_st)) in entries[..hi].iter().enumerate() {
            let omega = hi_root.energy - lo_root.energy;
            if omega <= 0.0 || lo_st.l.abs_diff(hi_st.l) != 1 || !triangle(lo_st.j, hi_st.j, 1.0) {
                continue;
            }
            limits.check("ea_e1_transition")?;
            let lower_sector = sec_for(*lo_ch);
            let forward = EaTensor::new(lower_sector, upper_sector, 1, &cs.z_e1)?;
            let reverse = EaTensor::new(upper_sector, lower_sector, 1, &cs.z_e1)?;
            let a_fixed = forward.moment(&lo_root.left, &hi_root.right);
            let b_fixed = reverse.moment(&hi_root.left, &lo_root.right);
            ensure!(a_fixed.is_finite() && b_fixed.is_finite(), "nonfinite fixed EA E1 vertex");
            let two_j_lo = (2.0 * lo_st.j).round() as usize;
            let two_j_hi = (2.0 * hi_st.j).round() as usize;
            let fixed_mag = ea_transition_reduced_me(two_j_lo, two_j_hi, a_fixed, b_fixed, false)?
                .expect("fixed EA E1 strength is non-negative");
            let d_fixed_au = if a_fixed < 0.0 { -fixed_mag } else { fixed_mag };

            let mut a_rel = a_fixed;
            let mut b_rel = b_fixed;
            limits.check("ea_e1_forward")?;
            a_rel += response.correction_with_subspace(
                lower_sector,
                lo_root,
                upper_sector,
                hi_root,
                Some(&mut op_subspace),
            )?;
            limits.check("ea_e1_reverse")?;
            b_rel += response.correction_with_subspace(
                upper_sector,
                hi_root,
                lower_sector,
                lo_root,
                Some(&mut op_subspace),
            )?;
            ensure!(a_rel.is_finite() && b_rel.is_finite(), "nonfinite relaxed EA E1 vertex");
            let d_relaxed_au = ea_transition_reduced_me(two_j_lo, two_j_hi, a_rel, b_rel, false)?
                .map(|mag| if a_rel < 0.0 { -mag } else { mag });
            transitions.push(EaE1Transition { lower: lo, upper: hi, d_fixed_au, d_relaxed_au });
        }
    }

    let states = entries.into_iter().map(|(_, _, st)| st).collect();
    limits.check("ea_e1_complete")?;
    Ok(EaE1Table { states, transitions })
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/driver.rs"]
mod tests;
