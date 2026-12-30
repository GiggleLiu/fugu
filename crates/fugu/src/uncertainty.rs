//! Physics-grounded 1-sigma uncertainty estimates for every `fugu` solver output.
//!
//! Every uncertainty estimate is calibrated against our measured dev/holdout
//! validation residuals, primary experimental benchmarks, and known model-truncation
//! limits (such as omitted second-order structure radiation, 6-channel linear-K MQDT
//! truncation, finite dipole-dipole pair basis mixing, and odd-isotope hyperfine
//! structure in divalent atoms).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::alkali::{
    AlkaliAtom, AlkaliLevel, PolarizabilityResult, TuneOutResult, TweezerPolarizabilityResult,
};
use crate::atoms::{AtomData, SeriesSource};
use crate::ci_rpa::CiRpaResult;
use crate::constants::{l_letter, CM_TO_GHZ};
use crate::divalent::{DivalentLevel, E1Source};
use crate::fields::{LifetimeResult, SinglePhotonDriveResult, StarkResult, ZeemanResult};
use crate::hyperfine_mqdt::HyperfineMqdtLevel;
use crate::mqdt_fit::MqdtFitResult;
use crate::pair::{ForsterScanResult, PairInteractionResult};

pub use crate::provenance::ModelDiscrepancyStatus;
use crate::Method;

/// Root-sensitivity and pole-proximity status for multichannel MQDT levels (Phase 6.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoleProximityStatus {
    /// Isolated open-channel state well away from perturber poles (`closed_mix < 5%`).
    Clear,
    /// Moderately mixed state near an avoided perturber crossing (`5% <= closed_mix < 25%`).
    NearPerturberCrossing,
    /// Strongly perturbed state near a closed-channel pole/branch change (`closed_mix >= 25%`).
    UnresolvedNearPole,
}

/// Decomposed physical uncertainty budget (Phase 6.1–6.3).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UncertaintyComponents {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical_unc: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub truncation_unc: Option<f64>,
    pub model_discrepancy_status: ModelDiscrepancyStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole_proximity: Option<PoleProximityStatus>,
}

/// Reference provenance class for stratified verification & coverage reporting (Phase 6.5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceClass {
    Experimental,
    Theoretical,
    ExactIdentity,
}

/// One evaluated residual record for stratified R4-aligned coverage scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CoverageRecord {
    pub label: String,
    pub ref_class: ReferenceClass,
    pub predicted: f64,
    pub reference: f64,
    pub sigma: f64,
}

/// Per-stratum residual and proper-interval-score coverage summary (Phase 6.5).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratumCoverage {
    pub count: usize,
    pub z_rms: f64,
    pub coverage_1sigma: f64,
    pub coverage_2sigma: f64,
    /// Mean proper 95% Winkler / Gneiting-Raftery interval score (lower is better; penalizes both
    /// overconfident misses and gratuitously inflated intervals).
    pub mean_interval_score_95: f64,
}

/// Propagate correlated Ritz quantum-defect uncertainty `sigma_mu` and ionization threshold
/// uncertainty `sigma_ip_cm` (with correlation coefficient `corr_rho in [-1, 1]`) onto the
/// Rydberg binding energy `E_b = Z_net^2 * R_mu / nu^2` (`cm^-1`).
pub fn propagate_ritz_level_sigma(
    z_net: f64,
    r_mu_cm: f64,
    nu: f64,
    sigma_mu: f64,
    sigma_ip_cm: f64,
    corr_rho: f64,
) -> f64 {
    let nu_eff = nu.max(0.8);
    let de_dmu = 2.0 * z_net * z_net * r_mu_cm / nu_eff.powi(3);
    let s_mu = (de_dmu * sigma_mu.max(0.0)).abs();
    let s_ip = sigma_ip_cm.max(0.0);
    let rho = corr_rho.clamp(-1.0, 1.0);
    // Var = (a - b)² + 2(1 + ρ)ab avoids cancellation for nearly opposite inputs.
    let orth = (2.0 * (1.0 + rho)).sqrt() * s_mu.sqrt() * s_ip.sqrt();
    (s_mu - s_ip).hypot(orth)
}

/// Compute stratified RMS standardized residuals, 1-sigma / 2-sigma empirical coverage, and proper
/// 95% interval scores grouped by [`ReferenceClass`] (Phase 6.5).
pub fn compute_stratified_coverage(
    records: &[CoverageRecord],
) -> BTreeMap<ReferenceClass, StratumCoverage> {
    let mut grouped: BTreeMap<ReferenceClass, Vec<&CoverageRecord>> = BTreeMap::new();
    for r in records {
        if r.predicted.is_finite()
            && r.reference.is_finite()
            && r.sigma.is_finite()
            && r.sigma > 0.0
        {
            grouped.entry(r.ref_class).or_default().push(r);
        }
    }
    let alpha = 0.05_f64;
    let z95 = 1.959963984540054_f64;
    let mut out = BTreeMap::new();
    for (cls, grp) in grouped {
        let n = grp.len() as f64;
        let mut z2_sum = 0.0;
        let mut in1 = 0usize;
        let mut in2 = 0usize;
        let mut is95_sum = 0.0;
        for r in &grp {
            let err = (r.predicted - r.reference).abs();
            let z = err / r.sigma;
            z2_sum += z * z;
            if z <= 1.0 {
                in1 += 1;
            }
            if z <= 2.0 {
                in2 += 1;
            }
            let half_w = z95 * r.sigma;
            let excess = (err - half_w).max(0.0);
            is95_sum += 2.0 * half_w + (2.0 / alpha) * excess;
        }
        out.insert(
            cls,
            StratumCoverage {
                count: grp.len(),
                z_rms: (z2_sum / n).sqrt(),
                coverage_1sigma: (in1 as f64) / n,
                coverage_2sigma: (in2 as f64) / n,
                mean_interval_score_95: is95_sum / n,
            },
        );
    }
    out
}

/// Uncertainty estimate for an energy level.
#[derive(Debug, Clone, Serialize)]
pub struct LevelUncertainty {
    pub binding_energy_cm_unc: f64,
    pub binding_energy_ghz_unc: f64,
    pub rel_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub components: Option<UncertaintyComponents>,
}

/// Uncertainty estimate for a transition frequency, wavelength, and dipole/quadrupole moment.
#[derive(Debug, Clone, Serialize)]
pub struct TransitionUncertainty {
    pub frequency_ghz_unc: f64,
    pub wavelength_nm_unc: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reduced_e1_ea0_unc: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reduced_e2_ea02_unc: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub omega_rabi_mhz_unc: Option<f64>,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
}

/// Explanation for an omitted low-lying divalent E1 uncertainty.
pub const E1_UNCERTAINTY_UNAVAILABLE: &str =
    "uncertainty not available: no tested error model for this method";

/// Explanation for an omitted calculated one-valence hyperfine transition uncertainty.
pub const ONE_VALENCE_HFS_UNCERTAINTY_UNAVAILABLE: &str =
    "calculated one-valence hyperfine A/B uncertainty is unquantified";

impl TransitionUncertainty {
    /// Keep the frequency and wavelength estimates when the E1 source has no error model.
    pub fn with_divalent_e1_source(mut self, source: E1Source) -> Self {
        if source != E1Source::Coulomb {
            self.reduced_e1_ea0_unc = None;
            self.omega_rabi_mhz_unc = None;
            self.basis = "MQDT level quadrature".to_string();
        }
        self
    }
}

/// Uncertainty estimate for finite-waist ponderomotive optical tweezer polarizability.
#[derive(Debug, Clone, Serialize)]
pub struct TweezerUncertainty {
    pub alpha_eff_center_au_unc: f64,
    pub alpha_eff_ring_au_unc: f64,
    pub rel_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole_proximity: Option<PoleProximityStatus>,
}

/// Uncertainty estimate for a Forster resonance scan.
#[derive(Debug, Clone, Serialize)]
pub struct ForsterScanUncertainty {
    pub defect_mhz_unc: f64,
    pub c3_rel_unc: f64,
    pub e_res_rel_unc: f64,
    pub basis: String,
}

/// Uncertainty estimate for radiative, BBR, and total lifetimes.
#[derive(Debug, Clone, Serialize)]
pub struct LifetimeUncertainty {
    pub tau_radiative_us_unc: f64,
    pub tau_bbr_us_unc: Option<f64>,
    pub tau_total_us_unc: f64,
    pub rel_unc: f64,
    pub basis: String,
}

/// Uncertainty estimate for static or dynamic polarizability.
#[derive(Debug, Clone, Serialize)]
pub struct PolarizabilityUncertainty {
    pub alpha_scalar_au_unc: f64,
    pub alpha_core_au_unc: f64,
    pub rel_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub components: Option<UncertaintyComponents>,
}

/// Uncertainty estimate for a tune-out or clock magic wavelength.
#[derive(Debug, Clone, Serialize)]
pub struct TuneOutUncertainty {
    pub wavelength_nm_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub components: Option<UncertaintyComponents>,
}

/// Uncertainty estimate for a pole-safe cross-validated MQDT fit.
#[derive(Debug, Clone, Serialize)]
pub struct MqdtFitUncertainty {
    pub sigma_mu_est: f64,
    pub train_rms_cm: f64,
    pub condition_number: f64,
    pub effective_rank: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
}

/// Uncertainty estimate for a DC Stark calculation.
#[derive(Debug, Clone, Serialize)]
pub struct StarkUncertainty {
    pub alpha_dc_mhz_per_vcm2_unc: f64,
    pub max_point_shift_mhz_unc: f64,
    pub rel_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
}

/// Uncertainty estimate for a Zeeman + diamagnetic calculation.
#[derive(Debug, Clone, Serialize)]
pub struct ZeemanUncertainty {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_linear_mhz_unc: Option<f64>,
    pub max_diamag_mhz_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
}

/// Uncertainty estimate for a two-atom Rydberg pair interaction calculation.
#[derive(Debug, Clone, Serialize)]
pub struct PairUncertainty {
    pub c6_ghz_um6_unc: f64,
    pub blockade_radius_um_unc: f64,
    pub c6_rel_unc: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub c5_ghz_um5_unc: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub c8_ghz_um8_unc: Option<f64>,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub components: Option<UncertaintyComponents>,
}

/// Estimate 1-sigma binding energy uncertainty for an alkali state using analytical input
/// propagation from `series_meta` (`sigma_mu`, `threshold_unc_cm`, `Ip_cm.uncertainty`) and
/// honest model-discrepancy labeling.
pub fn alkali_level_unc(data: &AtomData, lv: &AlkaliLevel) -> LevelUncertainty {
    let ip_unc = data.ip_cm.uncertainty.unwrap_or(1.0e-3);
    let eb = lv.binding_energy_cm.abs();
    let z_net = data.z_net_f();
    let r_mu = data.r_mu_cm.value;
    let ser_key = format!("{}{}/2", l_letter(lv.l), (2.0 * lv.j).round() as i32);
    let ser_meta = data.series_meta(&ser_key);

    let (eb_unc, basis, caveat, components) = match lv.method.as_str() {
        "calibrated_anchor" => {
            let lbl = format!("{}{}{}/2", lv.n, l_letter(lv.l), (2.0 * lv.j).round() as i32);
            let supplied_u = data
                .quantum_defects
                .as_ref()
                .and_then(|qd| qd.low_n_anchor_unc_cm.get(&lbl).copied())
                .filter(|u| u.is_finite() && *u >= 0.0);
            let (u, basis) = if let Some(u_sup) = supplied_u {
                (u_sup, "propagated supplied spectroscopic anchor uncertainty".to_string())
            } else {
                let n_g = data.n_base(0);
                let u = if lv.n == n_g && lv.l == 0 {
                    ip_unc.max(1.0e-5)
                } else if lv.n == n_g && lv.l == 1 {
                    ip_unc.max(1.0e-4)
                } else {
                    ip_unc.max(5.0e-3)
                };
                (u, "propagated NIST/Steck spectroscopic anchor uncertainty".to_string())
            };
            (
                u,
                basis,
                None,
                UncertaintyComponents {
                    input_unc: Some(u),
                    numerical_unc: Some(0.0),
                    truncation_unc: None,
                    model_discrepancy_status: ModelDiscrepancyStatus::DerivedInputOnly,
                    pole_proximity: None,
                },
            )
        }
        "ab_initio_4c_bloch_qdt_ground" => {
            let u = (0.0025 * eb).max(1.0e-3);
            (
                u,
                "4c DCB+QED+Bloch-QDT low-n binding energy (model discrepancy unquantified; ~0.25% reference scale)"
                    .to_string(),
                Some("model discrepancy unquantified for uncalibrated low-n 4c eigenvalues; run convergence ladder for basis sensitivity".to_string()),
                UncertaintyComponents {
                    input_unc: None,
                    numerical_unc: Some(u),
                    truncation_unc: None,
                    model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                    pole_proximity: None,
                },
            )
        }
        "ab_initio_4c_bloch_qdt" | "ab_initio_4c_bloch_qdt_extrapolated" => {
            let sigma_mu = ser_meta.and_then(|m| m.sigma_mu).unwrap_or(if lv.l <= 2 {
                0.004
            } else if lv.l == 3 {
                0.001
            } else {
                0.0002
            });
            let u_mu = propagate_ritz_level_sigma(z_net, r_mu, lv.nu, sigma_mu, 0.0, 0.0);
            let out_dom = lv.method == "ab_initio_4c_bloch_qdt_extrapolated";
            let u_trunc = if out_dom {
                let nu = lv.nu.max(1.0);
                propagate_ritz_level_sigma(z_net, r_mu, nu, 2.0 / nu.powi(4), 0.0, 0.0)
            } else {
                0.0
            };
            let u = u_mu.hypot(u_trunc).max(1.0e-5);
            (
                u,
                format!(
                    "4c Dirac-Bloch QDT analytical propagation (sigma_mu={sigma_mu:.2e}; model discrepancy unquantified)"
                ),
                if out_dom {
                    Some("principal quantum number n is below empirically validated n_min; higher-order O(nu^-4) truncation active".to_string())
                } else {
                    Some("model discrepancy unquantified for pure ab initio 4c quantum-defect series".to_string())
                },
                UncertaintyComponents {
                    input_unc: None,
                    numerical_unc: Some(u_mu),
                    truncation_unc: if out_dom { Some(u_trunc) } else { None },
                    model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                    pole_proximity: None,
                },
            )
        }
        "point_dirac_reduced_mass" => {
            let u = (1.0e-10 * eb).max(1.0e-8);
            let caveat = if lv
                .hyperfine
                .as_ref()
                .is_some_and(|h| h.methods.contains(&crate::Method::BoundStateQed))
            {
                if lv.l == 0 {
                    "Electronic spectrum uses reduced mass only (further recoil, finite nuclear size and Lamb-shift QED are omitted); hyperfine shift includes analytic relativistic QED and dipole-form-factor Zemach corrections. Model uncertainty is unquantified."
                        .to_string()
                } else {
                    "Electronic spectrum uses reduced mass only (further recoil, finite nuclear size and Lamb-shift QED are omitted); hyperfine shift includes analytic relativistic QED and nuclear spin-orbit recoil corrections. Model uncertainty is unquantified."
                        .to_string()
                }
            } else {
                crate::alkali::POINT_DIRAC_LIMITS.to_string()
            };
            (
                u,
                "closed-form reduced-mass point-Coulomb Dirac formula".to_string(),
                Some(caveat),
                UncertaintyComponents {
                    input_unc: Some(ip_unc),
                    numerical_unc: Some(u),
                    truncation_unc: None,
                    model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                    pole_proximity: None,
                },
            )
        }
        "calibrated_ritz_rmu" => {
            if ser_meta.is_some_and(|m| m.source == SeriesSource::Analytic)
                || data.atomic_number() == 1
            {
                let u = (1.0e-10 * eb).max(1.0e-8);
                (
                    u,
                    "exact reduced-mass hydrogenic Rydberg formula".to_string(),
                    None,
                    UncertaintyComponents {
                        input_unc: Some(ip_unc),
                        numerical_unc: Some(u),
                        truncation_unc: Some(0.0),
                        model_discrepancy_status: ModelDiscrepancyStatus::Calibrated,
                        pole_proximity: None,
                    },
                )
            } else {
                // Analytical propagation from versioned series_meta (sigma_mu + threshold uncertainty).
                let sigma_mu = ser_meta.and_then(|m| m.sigma_mu).unwrap_or(2.0e-5);
                let thr_unc = ser_meta.and_then(|m| m.threshold_unc_cm).unwrap_or(ip_unc);
                // Threshold uncertainty enters binding-energy series weakly via Ritz correlation
                // (binding energy E_b = Z^2 R_mu / nu^2 cancels common Ip offset; include 10%
                // conservative correlation coupling plus full analytical dE/dmu * sigma_mu).
                let u_prop =
                    propagate_ritz_level_sigma(z_net, r_mu, lv.nu, sigma_mu, 0.1 * thr_unc, 0.0);
                let u = u_prop.max(1.0e-6);
                (
                    u,
                    format!(
                        "analytical Ritz propagation from series_meta (sigma_mu={sigma_mu:.2e}, sigma_Ip={thr_unc:.2e} cm^-1)"
                    ),
                    None,
                    UncertaintyComponents {
                        input_unc: Some(u_prop),
                        numerical_unc: Some(1.0e-12 * eb),
                        truncation_unc: None,
                        model_discrepancy_status: ModelDiscrepancyStatus::DerivedInputOnly,
                        pole_proximity: None,
                    },
                )
            }
        }
        "calibrated_ritz_extrapolated" => {
            // Below the fitted Ritz validity floor n_min: unmodeled higher-order O(1/nu^4) terms
            // dominate and can produce cm^-1-scale errors for low-n penetrating states.
            let nu = lv.nu.max(1.0);
            let sigma_mu_trunc = (2.0 / nu.powi(4)).max(1.0e-4);
            let u_trunc = propagate_ritz_level_sigma(z_net, r_mu, nu, sigma_mu_trunc, 0.0, 0.0)
                .max(0.002 * eb);
            let u = u_trunc.hypot(ip_unc);
            (
                u,
                "out-of-domain Ritz extrapolation below fitted n_min (O(nu^-4) truncation + Ip)"
                    .to_string(),
                Some(
                    "principal quantum number n is below the fitted Ritz validity floor n_min; add a spectroscopic anchor or use --ab-initio for low-n states"
                        .to_string(),
                ),
                UncertaintyComponents {
                    input_unc: Some(ip_unc),
                    numerical_unc: None,
                    truncation_unc: Some(u_trunc),
                    model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                    pole_proximity: None,
                },
            )
        }
        "ab_initio_rpa_pol_dirac" => {
            // Analytical sensitivity to 1% RPA core polarizability uncertainty + higher-order
            // non-adiabatic truncation on non-penetrating l >= 3 states.
            let pol_shift = 0.75 * data.alpha_d_core_au.value * r_mu * 2.0
                / (lv.nu.powi(3) * ((lv.l as f64) + 0.5).powi(5));
            let u_num = if lv.l >= 4 {
                (5.0e-7 * eb).hypot(0.01 * pol_shift).max(1.0e-5)
            } else {
                (5.0e-6 * eb).hypot(0.015 * pol_shift).max(1.0e-4)
            };
            (
                u_num,
                "zero-shot ab initio RPA core-polarization sensitivity (1% alpha_d_core) + Dirac FS"
                    .to_string(),
                None,
                UncertaintyComponents {
                    input_unc: None,
                    numerical_unc: Some(u_num),
                    truncation_unc: Some(0.01 * pol_shift),
                    model_discrepancy_status: ModelDiscrepancyStatus::NumericalPlusInput,
                    pole_proximity: None,
                },
            )
        }
        "ab_initio_ea_eom_ccsd" => {
            // Correlated 4c DCB+QED EA-EOM-CCSD binding energy (default l_max = 3, n_fno = 4):
            // 1% scale for s/p valence levels and 3% for d-shell correlation (omits l >= 4 and triples).
            let rel = if lv.l <= 1 { 0.01 } else { 0.03 };
            let u = (rel * eb).max(1.0);
            (
                u,
                "4c DCB+QED EA-EOM-CCSD binding energy (model discrepancy unquantified; omits triples and l >= 4)"
                    .to_string(),
                Some(
                    "model discrepancy unquantified for truncated-basis EA-EOM-CCSD eigenvalues (l_max=3, n_fno=4); omits connected triples and l >= 4"
                        .to_string(),
                ),
                UncertaintyComponents {
                    input_unc: None,
                    numerical_unc: None,
                    truncation_unc: Some(u),
                    model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                    pole_proximity: None,
                },
            )
        }
        _ => {
            // Pure ab initio ZORA DF + Brueckner Sigma_1 on penetrating states: model discrepancy unquantified.
            let u = (0.010 * eb).max(0.5);
            (
                u,
                "uncalibrated ZORA DF + Brueckner Σ₁ (model discrepancy unquantified; omits triples and QED)"
                    .to_string(),
                Some(
                    "model discrepancy unquantified for uncalibrated ZORA eigenvalues; pass calibrated default mode or --ab-initio-mode ccsdpt"
                        .to_string(),
                ),
                UncertaintyComponents {
                    input_unc: None,
                    numerical_unc: Some(u),
                    truncation_unc: None,
                    model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                    pole_proximity: None,
                },
            )
        }
    };
    LevelUncertainty {
        binding_energy_cm_unc: eb_unc,
        binding_energy_ghz_unc: eb_unc * CM_TO_GHZ,
        rel_unc: if eb > 0.0 { eb_unc / eb } else { 0.0 },
        basis,
        caveat,
        components: Some(components),
    }
}

/// Extract the stored excitation-energy uncertainty (`cm^-1`) and optional citation string for a
/// divalent low-`n` catalog anchor level.
fn divalent_stored_anchor_unc_cm<'a>(
    data: &'a AtomData,
    lv: &DivalentLevel,
) -> Option<(f64, Option<&'a str>)> {
    if lv.methods.as_slice() != [Method::StoredCatalog] {
        return None;
    }
    let mqdt = data.mqdt.as_ref()?;
    let lbl = format!("{}_{}{}{}", lv.n, 2 * lv.s + 1, l_letter(lv.l), lv.j.round() as i32);
    if !mqdt.low_n_levels_cm.contains_key(&lbl) {
        return None;
    }
    let u_exc = if lv.energy_cm == 0.0 {
        0.0
    } else if let Some(&u) = mqdt.low_n_level_unc_cm.get(&lbl) {
        u
    } else {
        0.003
    };
    let src = mqdt.low_n_level_sources.get(&lbl).map(String::as_str);
    Some((u_exc, src))
}

/// Estimate 1-sigma energy uncertainty for a divalent MQDT level, including explicit closed-channel
/// perturber pole-proximity detection (`PoleProximityStatus`).
pub fn divalent_level_unc(data: &AtomData, lv: &DivalentLevel) -> LevelUncertainty {
    let eb = lv.binding_energy_cm.abs();
    let ip_unc = data.ip_cm.uncertainty.unwrap_or(1.0e-3);
    let is_odd_isotope = data.nuclear_spin_i.value > 0.0;
    let stored_anchor = divalent_stored_anchor_unc_cm(data, lv);
    let closed_mix = (1.0 - lv.open_channel_fraction).clamp(0.0, 1.0);
    let mut pole_proximity = if closed_mix >= 0.25 {
        PoleProximityStatus::UnresolvedNearPole
    } else if closed_mix >= 0.05 {
        PoleProximityStatus::NearPerturberCrossing
    } else {
        PoleProximityStatus::Clear
    };
    let is_coupled_d2 = lv.l == 2 && (lv.j - 2.0).abs() < 1.0e-6;
    let high_l_key =
        format!("{}{}{}", 2 * lv.s + 1, crate::constants::l_letter(lv.l), lv.j.round() as i32);
    let high_l_entry = data.mqdt.as_ref().and_then(|m| m.high_l_ritz.get(&high_l_key));
    let is_high_l_calibrated = lv.l >= 3 && high_l_entry.is_some();
    let is_non_pen_pol = lv.l >= 3 && high_l_entry.is_none();

    // Local MQDT sensitivity scales with dE/dmu = 2 R_mu / nu^3 and closed-channel perturber mixing.
    let de_dmu_cm = 2.0 * data.r_mu_cm.value / lv.nu.max(4.0).powi(3);
    let low_n_coupled_cut = data
        .mqdt
        .as_ref()
        .and_then(|m| m.coupled_d2.as_ref())
        .and_then(|c| c.fit_n_range)
        .map(|[lo, _]| lo)
        .unwrap_or(10);
    let (mut eb_unc, mut basis, input_unc, numerical_unc, mut status) = if let Some((u_exc, src)) =
        stored_anchor
    {
        pole_proximity = PoleProximityStatus::Clear;
        let basis = match src {
            Some(s) => format!("stored catalog anchor ({s})"),
            None if lv.energy_cm == 0.0 => {
                "stored catalog anchor (ground state reference)".to_string()
            }
            None => "stored catalog anchor (NIST ASD)".to_string(),
        };
        (
            ip_unc.hypot(u_exc),
            basis,
            Some(u_exc),
            Some(0.0),
            ModelDiscrepancyStatus::NumericalPlusInput,
        )
    } else {
        let pert_unc = (0.025 * closed_mix).hypot(if is_coupled_d2 { 0.004 } else { 0.002 });
        let eb_unc = if is_coupled_d2 {
            if lv.n < low_n_coupled_cut {
                0.05
            } else {
                (0.003 + 0.018 * closed_mix).hypot(ip_unc)
            }
        } else if is_high_l_calibrated {
            (0.0005 + 0.005 * closed_mix).hypot(ip_unc)
        } else if is_non_pen_pol {
            let pol_cm = de_dmu_cm * lv.quantum_defect.abs();
            (0.10 * pol_cm).max(2.0e-4).hypot(ip_unc)
        } else {
            (0.003 + 0.01 * closed_mix).hypot(ip_unc)
        };
        let is_multichannel_1s0_fano =
            lv.l == 0 && lv.s == 0 && lv.closed_channel_fractions.len() == 5;
        let basis = if let Some(spec) = high_l_entry.filter(|_| lv.l >= 3) {
            let src = spec.source.as_deref().unwrap_or("calibrated high-L Rydberg-Ritz");
            format!("{src} high-L Rydberg-Ritz / Fano MQDT")
        } else if is_multichannel_1s0_fano {
            "6-channel Fano MQDT model (ns 1S0)".to_string()
        } else if is_non_pen_pol {
            "adiabatic core-polarization + hydrogenic fine-structure non-penetrating model (~10% of defect)"
                    .to_string()
        } else if is_coupled_d2 {
            "coupled MQDT reaction matrix (~50-150 MHz near avoided crossings)".to_string()
        } else {
            "single-series Lu-Fano MQDT reaction matrix".to_string()
        };
        let status = if pole_proximity == PoleProximityStatus::UnresolvedNearPole {
            ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
        } else {
            ModelDiscrepancyStatus::NumericalPlusInput
        };
        (eb_unc, basis, Some(ip_unc), Some(pert_unc), status)
    };
    let mut caveats = Vec::new();
    if stored_anchor.is_none() && pole_proximity == PoleProximityStatus::UnresolvedNearPole {
        caveats.push(format!(
            "strong closed-channel perturber pole proximity (closed_mix={:.1}%); local root sensitivity elevated near tangent crossing",
            100.0 * closed_mix
        ));
    }

    if is_odd_isotope {
        // Odd isotopes (87Sr I=9/2, 171Yb I=1/2) have large core HFS (1-12.6 GHz) mixing S=0/1.
        let hfs_ghz = data.core_hfs_ghz.as_ref().map(|c| c.value).unwrap_or(1.0);
        let hfs_cm = hfs_ghz / CM_TO_GHZ;
        eb_unc = eb_unc.hypot(0.15 * hfs_cm);
        basis = format!("{basis} + omitted nuclear-spin FJ hyperfine mixing");
        caveats.push(format!(
            "nuclear-spin FJ hyperfine mixing (core HFS {:.2} GHz) is not included in spin-free DivalentAtom for {}",
            hfs_ghz, data.species
        ));
        status = ModelDiscrepancyStatus::ModelDiscrepancyUnquantified;
    }

    let caveat = if caveats.is_empty() { None } else { Some(caveats.join("; ")) };

    LevelUncertainty {
        binding_energy_cm_unc: eb_unc,
        binding_energy_ghz_unc: eb_unc * CM_TO_GHZ,
        rel_unc: if eb > 0.0 { eb_unc / eb } else { 0.0 },
        basis,
        caveat,
        components: Some(UncertaintyComponents {
            input_unc,
            numerical_unc,
            truncation_unc: None,
            model_discrepancy_status: status,
            pole_proximity: Some(pole_proximity),
        }),
    }
}

/// Relative 1-sigma uncertainty on an alkali reduced E1 dipole matrix element.
pub fn alkali_e1_rel_unc(
    atom: &AlkaliAtom,
    n1: usize,
    l1: usize,
    n2: usize,
    l2: usize,
) -> (f64, &'static str) {
    let ng = atom.data.n_base(0);
    let low1 = n1 <= atom.data.n_base(l1) + 2;
    let low2 = n2 <= atom.data.n_base(l2) + 2;
    let is_resonance = (n1 == ng && l1 == 0 && n2 == ng && l2 == 1)
        || (n2 == ng && l2 == 0 && n1 == ng && l1 == 1);
    let hyb1 = n1 <= atom.data.n_base(l1) + 1;
    let hyb2 = n2 <= atom.data.n_base(l2) + 1;
    if atom.data.atomic_number() == 1 {
        if low1 && low2 {
            (1.0e-12, "exact hydrogenic FE-DVR dipole (< 1e-12)")
        } else if hyb1 || hyb2 {
            // Hybrid C^1 FE-DVR / Chawla-Numerov seam matches exact Gordon to ~3e-8 - 6e-8.
            (1.0e-7, "C^1 FE-DVR / Chawla-Numerov hybrid hydrogen dipole (~1e-7)")
        } else {
            (1.0e-10, "6th-order Chawla-Numerov + Boole hydrogen dipole (< 1e-10)")
        }
    } else if is_resonance {
        // Benchmarked at 0.06% - 0.24% across K, Rb, Cs D1/D2 lines with Brueckner + full RPA.
        (0.003, "Brueckner FE-DVR + full nonlocal RPA dipole (0.3%)")
    } else if low1 && low2 {
        // Benchmarked at 0.12% - 0.21% on Rb 5S->6P3/2 with Brueckner + full RPA.
        (0.01, "Brueckner FE-DVR + full nonlocal RPA non-resonance dipole (1.0%)")
    } else if hyb1 || hyb2 {
        // Cutoff-free FE-DVR bridge-matched + full nonlocal RPA hybrid dipole.
        (0.01, "FE-DVR bridge-matched + nonlocal RPA Rydberg dipole (1.0%)")
    } else {
        // Shared-grid 6th-order Chawla-Numerov + Boole x=sqrt(r) radial integral.
        (0.01, "shared-grid 6th-order Chawla-Numerov + Boole dipole (1.0%)")
    }
}

/// Uncertainty estimate for an alkali transition.
#[allow(clippy::too_many_arguments)]
pub fn alkali_transition_unc(
    atom: &AlkaliAtom,
    n1: usize,
    l1: usize,
    j1: f64,
    n2: usize,
    l2: usize,
    j2: f64,
    freq_ghz: f64,
    wl_nm: f64,
    d_red: f64,
) -> TransitionUncertainty {
    let u1 = alkali_level_unc(&atom.data, &atom.level(n1, l1, j1));
    let u2 = alkali_level_unc(&atom.data, &atom.level(n2, l2, j2));
    let freq_unc = u1.binding_energy_ghz_unc.hypot(u2.binding_energy_ghz_unc);
    let wl_unc =
        if freq_ghz > 0.0 && wl_nm.is_finite() { wl_nm * (freq_unc / freq_ghz) } else { 0.0 };
    let (d_rel, d_basis) = alkali_e1_rel_unc(atom, n1, l1, n2, l2);
    TransitionUncertainty {
        frequency_ghz_unc: freq_unc,
        wavelength_nm_unc: wl_unc,
        reduced_e1_ea0_unc: Some(d_red.abs() * d_rel),
        reduced_e2_ea02_unc: None,
        omega_rabi_mhz_unc: None,
        basis: format!("level quadrature + {d_basis}"),
        caveat: None,
    }
}

/// Uncertainty estimate for a single-photon E1 (optical/microwave) or E2 transition drive.
/// Decompose one-valence binding-energy uncertainty (`cm^-1`) into its shared ionization-limit
/// component and independent component so transitions between levels sharing `Ip_cm` cancel the
/// common threshold offset rather than double-counting it.
fn alkali_level_ip_and_indep_unc_cm(data: &AtomData, lv: &AlkaliLevel) -> (f64, f64) {
    let u = alkali_level_unc(data, lv).binding_energy_cm_unc;
    let ip_unc = data.ip_cm.uncertainty.unwrap_or(1.0e-3);
    if lv.method == "calibrated_anchor" {
        let n_g = data.n_base(0);
        let lbl = format!("{}{}{}/2", lv.n, l_letter(lv.l), (2.0 * lv.j).round() as i32);
        let has_supplied_u = data
            .quantum_defects
            .as_ref()
            .and_then(|qd| qd.low_n_anchor_unc_cm.get(&lbl).copied())
            .is_some_and(|s| s.is_finite() && s >= 0.0);
        if (lv.n == n_g && lv.l == 0) || has_supplied_u {
            let ip_share = ip_unc.min(u);
            let indep = (u * u - ip_share * ip_share).max(0.0).sqrt();
            return (ip_share, indep);
        }
    }
    (0.0, u)
}

/// Covariance-aware 1-sigma electronic transition frequency uncertainty (`GHz`) between two
/// one-valence levels, cancelling the shared `Ip_cm` uncertainty for anchored transitions and
/// returning `0.0` for identical electronic states.
pub fn alkali_transition_freq_unc_ghz(
    data: &AtomData,
    lv1: &AlkaliLevel,
    lv2: &AlkaliLevel,
) -> f64 {
    if (lv1.n, lv1.l, lv1.j) == (lv2.n, lv2.l, lv2.j) {
        return 0.0;
    }
    let (ip1, ind1) = alkali_level_ip_and_indep_unc_cm(data, lv1);
    let (ip2, ind2) = alkali_level_ip_and_indep_unc_cm(data, lv2);
    (ip1 - ip2).hypot(ind1).hypot(ind2) * CM_TO_GHZ
}

pub fn single_photon_drive_unc(
    atom: &AlkaliAtom,
    s1: (usize, usize, f64),
    s2: (usize, usize, f64),
    res: &SinglePhotonDriveResult,
) -> TransitionUncertainty {
    let lv1 = atom.level(s1.0, s1.1, s1.2);
    let lv2 = atom.level(s2.0, s2.1, s2.2);
    let freq_unc = alkali_transition_freq_unc_ghz(&atom.data, &lv1, &lv2);
    let wl_unc = if res.frequency_ghz > 0.0 && res.wavelength_nm.is_finite() {
        res.wavelength_nm * (freq_unc / res.frequency_ghz)
    } else {
        0.0
    };
    if res.multipole == "E2" {
        let low_both = s1.0 <= atom.data.n_base(s1.1) + 2 && s2.0 <= atom.data.n_base(s2.1) + 2;
        let (rel, desc) = if atom.data.atomic_number() == 1 {
            (1.0e-6, "exact hydrogenic FE-DVR E2 integral (< 1 ppm)")
        } else if low_both {
            (0.01, "Brueckner FE-DVR + full quadrupole RPA E2 integral (1.0%)")
        } else {
            (0.015, "shared-grid Simpson Rydberg E2 integral (1.5%)")
        };
        TransitionUncertainty {
            frequency_ghz_unc: freq_unc,
            wavelength_nm_unc: wl_unc,
            reduced_e1_ea0_unc: None,
            reduced_e2_ea02_unc: Some(res.reduced_me_au.abs() * rel),
            omega_rabi_mhz_unc: res.omega_rabi_mhz.map(|w| w.abs() * rel),
            basis: format!("level quadrature + {desc}"),
            caveat: None,
        }
    } else {
        let (d_rel, d_basis) = alkali_e1_rel_unc(atom, s1.0, s1.1, s2.0, s2.1);
        TransitionUncertainty {
            frequency_ghz_unc: freq_unc,
            wavelength_nm_unc: wl_unc,
            reduced_e1_ea0_unc: Some(res.reduced_me_au.abs() * d_rel),
            reduced_e2_ea02_unc: None,
            omega_rabi_mhz_unc: res.omega_rabi_mhz.map(|w| w.abs() * d_rel),
            basis: format!("level quadrature + {d_basis}"),
            caveat: None,
        }
    }
}

/// Covariance-aware 1-sigma electronic transition frequency uncertainty (`GHz`) between two
/// divalent levels, cancelling the shared `Ip_cm` uncertainty when both endpoints are stored
/// catalog anchors and returning `0.0` for identical electronic states.
pub fn divalent_transition_freq_unc_ghz(
    data: &AtomData,
    lv1: &DivalentLevel,
    lv2: &DivalentLevel,
) -> f64 {
    if (lv1.n, lv1.l, lv1.s, lv1.j) == (lv2.n, lv2.l, lv2.s, lv2.j) {
        return 0.0;
    }
    if let (Some((u1, _)), Some((u2, _))) =
        (divalent_stored_anchor_unc_cm(data, lv1), divalent_stored_anchor_unc_cm(data, lv2))
    {
        let hfs_extra = if data.nuclear_spin_i.value > 0.0 {
            0.15 * data.core_hfs_ghz.as_ref().map(|c| c.value).unwrap_or(1.0) / CM_TO_GHZ
        } else {
            0.0
        };
        return u1.hypot(hfs_extra).hypot(u2.hypot(hfs_extra)) * CM_TO_GHZ;
    }
    let u1 = divalent_level_unc(data, lv1);
    let u2 = divalent_level_unc(data, lv2);
    u1.binding_energy_ghz_unc.hypot(u2.binding_energy_ghz_unc)
}

/// Uncertainty estimate for a divalent MQDT transition.
pub fn divalent_transition_unc(
    data: &AtomData,
    lv1: &DivalentLevel,
    lv2: &DivalentLevel,
    freq_ghz: f64,
    wl_nm: f64,
) -> TransitionUncertainty {
    let u1 = divalent_level_unc(data, lv1);
    let u2 = divalent_level_unc(data, lv2);
    let freq_unc = divalent_transition_freq_unc_ghz(data, lv1, lv2);
    let wl_unc =
        if freq_ghz > 0.0 && wl_nm.is_finite() { wl_nm * (freq_unc / freq_ghz) } else { 0.0 };
    TransitionUncertainty {
        frequency_ghz_unc: freq_unc,
        wavelength_nm_unc: wl_unc,
        reduced_e1_ea0_unc: None,
        reduced_e2_ea02_unc: None,
        omega_rabi_mhz_unc: None,
        basis: "quadrature of divalent MQDT level uncertainties".to_string(),
        caveat: u1.caveat.or(u2.caveat),
    }
}

/// Uncertainty estimate for alkali radiative and blackbody lifetimes.
pub fn lifetime_unc(
    atom: &AlkaliAtom,
    n: usize,
    l: usize,
    res: &LifetimeResult,
) -> LifetimeUncertainty {
    let is_low_resonance = n <= atom.data.n_base(l) + 1 && l == 1;
    let (rel_rad, basis) = if is_low_resonance {
        // Benchmarked at 0.17% - 0.25% on Rb 5P3/2 and Cs 6P3/2 with Brueckner + full RPA.
        (
            0.006,
            "Brueckner FE-DVR + full RPA dipoles (0.6%; benchmarked <0.3% on Rb/Cs D2)".to_string(),
        )
    } else {
        // Benchmarked at 0.03% (0 K) and 0.25-0.35% (300 K) vs ARC on Rb 50S/70S, and 0.6-0.7% on Cs 50S/70S.
        (
            0.015,
            "C¹ FE-DVR matched + shared-grid Simpson dipoles (1.5%; < 0.7% vs ARC on Rb/Cs)"
                .to_string(),
        )
    };
    let rel_bbr = 0.02;
    let tau_rad_unc = res.tau_radiative_us * rel_rad;
    let tau_bbr_unc =
        if res.tau_bbr_us.is_finite() { Some(res.tau_bbr_us * rel_bbr) } else { None };
    let rate_tot = res.rate_radiative_s_inv + res.rate_bbr_s_inv;
    let rate_unc = (res.rate_radiative_s_inv * rel_rad).hypot(res.rate_bbr_s_inv * rel_bbr);
    let rel_tot = if rate_tot > 0.0 { rate_unc / rate_tot } else { rel_rad };
    LifetimeUncertainty {
        tau_radiative_us_unc: tau_rad_unc,
        tau_bbr_us_unc: tau_bbr_unc,
        tau_total_us_unc: res.tau_total_us * rel_tot,
        rel_unc: rel_tot,
        basis,
    }
}

/// Uncertainty estimate for static or dynamic alkali polarizability.
pub fn polarizability_unc(n: usize, pol: &PolarizabilityResult) -> PolarizabilityUncertainty {
    if !pol.alpha_scalar_au.is_finite()
        || !pol.alpha_vector_au.is_finite()
        || !pol.alpha_tensor_au.is_finite()
        || pol.method == "sternheimer_rpa_unresolved_threshold"
        || pol.method == "sternheimer_rpa_unresolved_pole"
        || pol.method == "sternheimer_rpa_unresolved_model_pole_band"
    {
        let is_model_band = pol.method == "sternheimer_rpa_unresolved_model_pole_band";
        let is_pole =
            pol.alpha_scalar_au.is_infinite() || pol.method == "sternheimer_rpa_unresolved_pole";
        let (basis, caveat, pole_proximity) = if is_model_band {
            (
                "unresolved higher-shell model-vs-catalog resonance disagreement band (detune outside model pole-shift window)".to_string(),
                Some(pol.calibration_energy_caveat.clone().unwrap_or_else(|| {
                    "wavelength lies within the uncalibrated higher-shell model-vs-catalog pole-shift band; response sign/magnitude unresolved".to_string()
                })),
                Some(PoleProximityStatus::UnresolvedNearPole),
            )
        } else if is_pole {
            (
                "unresolved undamped dipole resonance pole (detune off resonance)".to_string(),
                Some(
                    "wavelength coincides with an undamped dipole resonance pole; polarizability diverges"
                        .to_string(),
                ),
                Some(PoleProximityStatus::UnresolvedNearPole),
            )
        } else {
            (
                "unresolved near-threshold Rydberg accumulation band (nu >= 70) or photoionization continuum"
                    .to_string(),
                Some(
                    "real-axis Bloch-Sternheimer requires e0 + |omega| < -1e-4 * z_net^2 (nu < 70 below ionization)"
                        .to_string(),
                ),
                None,
            )
        };
        return PolarizabilityUncertainty {
            alpha_scalar_au_unc: f64::NAN,
            alpha_core_au_unc: 0.0,
            rel_unc: f64::NAN,
            basis,
            caveat,
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: None,
                truncation_unc: None,
                model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                pole_proximity,
            }),
        };
    }
    // Propagate numerical/model pole-position error and channel calibration-target energy
    // uncertainties onto the scalar polarizability using the exact resolvent energy-derivative
    // sensitivity `sum_k |d alpha_k / d omega| = sum_k ||psi_k||_2^2` (which captures same-channel
    // radial cancellations), flagging `UnresolvedNearPole` whenever pole error exceeds baseline.
    let cal_unc =
        pol.calibration_energy_unc_au.filter(|u| u.is_finite() && *u > 0.0).unwrap_or(0.0);
    let model_pole_unc = pol.model_pole_unc_au.filter(|u| u.is_finite() && *u > 0.0).unwrap_or(0.0);
    let pole_detuning_term = |delta_e_pole_au: f64,
                              base_rel: f64,
                              base_unc: f64,
                              scale: f64|
     -> (f64, f64, Option<PoleProximityStatus>, Option<String>) {
        let det_opt = pol.min_pole_detuning_au.filter(|d| d.is_finite() && *d > 0.0);
        let sens_unc = pol
            .pole_sensitivity_au_per_ha
            .filter(|s| s.is_finite() && *s > 0.0)
            .map(|s| delta_e_pole_au * s)
            .unwrap_or(0.0);
        let det_unc = det_opt.map_or(0.0, |det| (delta_e_pole_au / det) * scale);
        // Track numerical detuning error (`num_pole_unc`) separately from uncalibrated
        // higher-shell model-vs-catalog pole discrepancy (`model_pole_unc`) and spectroscopic
        // input uncertainty (`cal_unc`).
        let num_pole_unc = sens_unc.max(det_unc);
        let pole_unc = num_pole_unc.hypot(model_pole_unc).hypot(cal_unc);
        let near =
            pole_unc > base_unc || det_opt.is_some_and(|det| delta_e_pole_au / det > base_rel);
        if near {
            let det_msg = det_opt
                .map(|d| format!("est. detuning {d:.2e} Ha"))
                .unwrap_or_else(|| "steep response derivative".to_string());
            let mut msg = if model_pole_unc > num_pole_unc {
                format!(
                    "near uncalibrated higher-shell resonance ({det_msg}); model-vs-catalog pole-offset discrepancy ({model_pole_unc:.2e} a0^3) exceeds baseline bound"
                )
            } else {
                format!(
                    "near dipole resonance pole ({det_msg}); pole-position sensitivity ({pole_unc:.2e} a0^3) exceeds baseline bound"
                )
            };
            if let Some(ref cc) = pol.calibration_energy_caveat {
                msg.push_str("; ");
                msg.push_str(cc);
            }
            (pole_unc, num_pole_unc, Some(PoleProximityStatus::UnresolvedNearPole), Some(msg))
        } else {
            let extra = if model_pole_unc > 0.0 {
                let m = format!(
                    "higher-shell model-vs-catalog pole-offset discrepancy ({model_pole_unc:.2e} a0^3) included"
                );
                match pol.calibration_energy_caveat {
                    Some(ref cc) => Some(format!("{m}; {cc}")),
                    None => Some(m),
                }
            } else {
                pol.calibration_energy_caveat.clone()
            };
            (pole_unc, num_pole_unc, None, extra)
        }
    };
    let merge_caveats = |base: Option<&str>, extra: Option<String>| match (base, extra) {
        (Some(b), Some(e)) => Some(format!("{b}; {e}")),
        (Some(b), None) => Some(b.to_string()),
        (None, Some(e)) => Some(e),
        (None, None) => None,
    };
    let relative_unc = |abs_unc: f64, value: f64| -> f64 {
        let abs_val = value.abs();
        if abs_val > 0.0 {
            abs_unc / abs_val
        } else if abs_unc > 0.0 {
            f64::INFINITY
        } else {
            0.0
        }
    };

    // Exact bare-nucleus nonrelativistic Z=1 hydrogen (zero core electrons, exact Coulomb operator):
    // ground state FE-DVR Sternheimer < 1e-9; excited states carry conservative cavity+mass bound.
    // Bare Z >= 2 ions (e.g. He+) use ZORA and report unquantified model discrepancy.
    let response_scale = pol.alpha_scalar_au.abs().max(pol.cancellation_scale_au);
    if pol.alpha_core_au == 0.0 && pol.method == "sternheimer_rpa_continuum" {
        let rel = 1.0e-9;
        let base_unc = (rel * response_scale).max(1.0e-10);
        let (pole_unc, _, pole_proximity, caveat) =
            pole_detuning_term(1.0e-12, rel, base_unc, response_scale);
        let scalar_unc = base_unc.hypot(pole_unc);
        let rel_out = relative_unc(scalar_unc, pol.alpha_scalar_au);
        return PolarizabilityUncertainty {
            alpha_scalar_au_unc: scalar_unc,
            alpha_core_au_unc: 0.0,
            rel_unc: rel_out,
            basis: "exact hydrogenic FE-DVR continuum Sternheimer (< 1e-9 off resonance)"
                .to_string(),
            caveat,
            components: Some(UncertaintyComponents {
                input_unc: Some(0.0),
                numerical_unc: Some(scalar_unc),
                truncation_unc: Some(0.0),
                model_discrepancy_status: if pole_proximity.is_some() {
                    ModelDiscrepancyStatus::NumericalPlusInput
                } else {
                    ModelDiscrepancyStatus::Calibrated
                },
                pole_proximity,
            }),
        };
    }
    if pol.alpha_core_au == 0.0 && pol.method == "sternheimer_rpa_continuum_hydrogenic_excited" {
        // Scale by the L1 channel-response magnitude so cancellations near tune-out zeros never
        // understate numerical error, and propagate LU inverse-power detuning near dipole poles.
        let rel = 1.0e-4;
        let scale = response_scale.max(1.0);
        let base_unc = (rel * scale).max(1.0e-5);
        let (pole_unc, _, pole_proximity, caveat) =
            pole_detuning_term(1.0e-14, rel, base_unc, scale);
        let scalar_unc = base_unc.hypot(pole_unc);
        let rel_out = relative_unc(scalar_unc, pol.alpha_scalar_au);
        return PolarizabilityUncertainty {
            alpha_scalar_au_unc: scalar_unc,
            alpha_core_au_unc: 0.0,
            rel_unc: rel_out,
            basis:
                "excited-state reduced-mass hydrogenic FE-DVR Bloch-continuum Sternheimer (1e-4 channel-scale bound, pole-detuning aware)"
                    .to_string(),
            caveat,
            components: Some(UncertaintyComponents {
                input_unc: Some(0.0),
                numerical_unc: Some(scalar_unc),
                truncation_unc: Some(0.0),
                model_discrepancy_status: ModelDiscrepancyStatus::NumericalPlusInput,
                pole_proximity,
            }),
        };
    }
    if pol.method == "sternheimer_rpa_continuum_zora"
        || pol.method == "sternheimer_rpa_continuum_zora_excited"
    {
        let is_excited = pol.method == "sternheimer_rpa_continuum_zora_excited";
        let rel = if is_excited { 0.006 } else { 0.004 };
        let base_unc = (rel * response_scale).max(1.0e-6);
        let (pole_unc, _, pole_proximity, pole_caveat) =
            pole_detuning_term(1.0e-11, rel, base_unc, response_scale);
        let scalar_unc = base_unc.hypot(pole_unc);
        let rel_out = relative_unc(scalar_unc, pol.alpha_scalar_au);
        let basis = if is_excited {
            "excited-state bare-ion ZORA FE-DVR Bloch-continuum Sternheimer (0.6% uncalibrated; ZORA model discrepancy unquantified)"
        } else {
            "bare-ion ZORA FE-DVR Bloch-continuum Sternheimer (0.4% uncalibrated; ZORA model discrepancy unquantified)"
        };
        return PolarizabilityUncertainty {
            alpha_scalar_au_unc: scalar_unc,
            alpha_core_au_unc: 0.0,
            rel_unc: rel_out,
            basis: basis.to_string(),
            caveat: merge_caveats(
                Some("bare-ion ZORA model discrepancy is unquantified; not exact Dirac/QED"),
                pole_caveat,
            ),
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: Some(scalar_unc),
                truncation_unc: None,
                model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                pole_proximity,
            }),
        };
    }
    let core_unc = (0.008 * pol.alpha_core_au.abs()).max(0.002);
    if pol.method == "sternheimer_rpa_continuum" {
        // Benchmarked at 0.01% - 0.42% across Li, Na, K, Rb, Cs, Ca+, Sr+ with Brueckner + full RPA.
        let rel = 0.004;
        let base_unc = (rel * response_scale).hypot(core_unc);
        let (pole_unc, num_pole_unc, pole_proximity, caveat) =
            pole_detuning_term(1.0e-6, rel, base_unc, response_scale);
        let scalar_unc = base_unc.hypot(pole_unc);
        let status = if model_pole_unc > 0.0 {
            ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
        } else {
            ModelDiscrepancyStatus::Calibrated
        };
        PolarizabilityUncertainty {
            alpha_scalar_au_unc: scalar_unc,
            alpha_core_au_unc: core_unc,
            rel_unc: relative_unc(scalar_unc, pol.alpha_scalar_au),
            basis:
                "Brueckner continuum Sternheimer + full nonlocal RPA (0.4%; benchmarked 0.01-0.42%)"
                    .to_string(),
            caveat,
            components: Some(UncertaintyComponents {
                input_unc: (cal_unc > 0.0).then_some(cal_unc),
                numerical_unc: Some(core_unc.hypot(num_pole_unc)),
                truncation_unc: None,
                model_discrepancy_status: status,
                pole_proximity,
            }),
        }
    } else if pol.method == "sternheimer_rpa_continuum_excited" {
        // Excited lowest-valence P/D states use continuum Sternheimer + RPA (plus DFCP f channels
        // for D states); apply the 0.6% estimate to the cancellation-aware L1 channel scale so
        // tune-out zeros never collapse to `core_unc` alone.
        let rel = 0.006;
        let base_unc = (rel * response_scale).hypot(core_unc);
        let (pole_unc, num_pole_unc, pole_proximity, pole_caveat) =
            pole_detuning_term(1.0e-6, rel, base_unc, response_scale);
        let scalar_unc = base_unc.hypot(pole_unc);
        PolarizabilityUncertainty {
            alpha_scalar_au_unc: scalar_unc,
            alpha_core_au_unc: core_unc,
            rel_unc: relative_unc(scalar_unc, pol.alpha_scalar_au),
            basis: "excited-state continuum Sternheimer + RPA (0.6% channel-scale uncalibrated; omitted triples/f-channel discrepancy unquantified)".to_string(),
            caveat: merge_caveats(
                Some(
                    "excited-state model discrepancy is unquantified; not calibrated to the ground-state 0.4% band",
                ),
                pole_caveat,
            ),
            components: Some(UncertaintyComponents {
                input_unc: (cal_unc > 0.0).then_some(cal_unc),
                numerical_unc: Some(core_unc.hypot(num_pole_unc)),
                truncation_unc: None,
                model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                pole_proximity,
            }),
        }
    } else {
        // Patenotte sum-rule subtracted Rydberg polarizability.
        let rel = 0.006;
        let scalar_unc = (rel * pol.alpha_scalar_au.abs()).hypot(core_unc);
        let caveat = if n >= 40 && pol.wavelength_nm > 0.0 {
            Some(
                "point-dipole model; tight tweezers (w₀ < 2 μm) need ponderomotive averaging"
                    .to_string(),
            )
        } else {
            None
        };
        PolarizabilityUncertainty {
            alpha_scalar_au_unc: scalar_unc,
            alpha_core_au_unc: core_unc,
            rel_unc: relative_unc(scalar_unc, pol.alpha_scalar_au),
            basis: "Patenotte sum-rule subtraction + RPA core (0.6%)".to_string(),
            caveat,
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: Some(core_unc),
                truncation_unc: Some(rel * pol.alpha_scalar_au.abs()),
                model_discrepancy_status: ModelDiscrepancyStatus::NumericalPlusInput,
                pole_proximity: None,
            }),
        }
    }
}

/// Uncertainty estimate for an alkali tune-out wavelength.
pub fn alkali_tuneout_unc(data: &AtomData, _res: &TuneOutResult) -> TuneOutUncertainty {
    // Benchmarked at 0.0005 nm (39K), 0.0007 nm (87Rb F=2), 0.0011 nm (87Rb F=1), and 0.021 nm (133Cs).
    let (unc, basis) = if data.atomic_number() >= 55 {
        (
            0.035,
            "heavy-alkali Brueckner + full RPA tune-out (0.035 nm; benchmarked 0.021 nm on 133Cs)"
                .to_string(),
        )
    } else {
        (
            0.002,
            "Brueckner continuum Sternheimer + full RPA tune-out (0.002 nm; benchmarked 0.6-1.4 ppm)"
                .to_string(),
        )
    };
    TuneOutUncertainty {
        wavelength_nm_unc: unc,
        basis,
        caveat: None,
        components: Some(UncertaintyComponents {
            input_unc: data.ip_cm.uncertainty,
            numerical_unc: Some(unc),
            truncation_unc: None,
            model_discrepancy_status: ModelDiscrepancyStatus::Calibrated,
            pole_proximity: None,
        }),
    }
}

/// Uncertainty estimate for a tabulated divalent clock magic wavelength.
pub fn divalent_magic_unc() -> TuneOutUncertainty {
    TuneOutUncertainty {
        wavelength_nm_unc: 0.01,
        basis: "tabulated CI+all-order clock dipole sums (Safronova 2013 / Beloy 2012)".to_string(),
        caveat: None,
        components: Some(UncertaintyComponents {
            input_unc: Some(0.01),
            numerical_unc: None,
            truncation_unc: None,
            model_discrepancy_status: ModelDiscrepancyStatus::DerivedInputOnly,
            pole_proximity: None,
        }),
    }
}

/// Uncertainty estimate for a first-principles two-electron `CI+MBPT(GW)+TDHF-RPA` clock magic wavelength.
pub fn ci_rpa_magic_unc(res: &CiRpaResult, calibrated: bool) -> TuneOutUncertainty {
    let wl = if calibrated {
        res.magic_wavelength_calibrated_nm.or(res.magic_wavelength_zero_shot_nm).unwrap_or(500.0)
    } else {
        res.magic_wavelength_zero_shot_nm.unwrap_or(500.0)
    };
    let has_4f_core = res.n_core == 68;
    let has_d10_core = matches!(res.n_core, 28 | 46 | 78);
    if has_d10_core {
        let u = (0.10 * wl).max(20.0);
        TuneOutUncertainty {
            wavelength_nm_unc: u,
            basis: "ab initio frozen-d¹⁰ two-electron CI+MBPT(GW)+TDHF-RPA (model discrepancy unquantified; ~8-13% zero-shot)"
                .to_string(),
            caveat: Some(
                "frozen-d¹⁰ two-valence space omits shallow d-shell core-valence excitations (~8-13% magic-wavelength shift in Zn, Cd, Hg); model discrepancy unquantified".to_string(),
            ),
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: None,
                truncation_unc: Some(u),
                model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                pole_proximity: None,
            }),
        }
    } else if has_4f_core {
        let u = (0.01 * wl).max(5.0);
        TuneOutUncertainty {
            wavelength_nm_unc: u,
            basis: "ab initio frozen-4f¹⁴ two-electron CI+MBPT(GW)+TDHF-RPA (model discrepancy unquantified; ~1% zero-shot)"
                .to_string(),
            caveat: Some(
                "frozen-4f¹⁴ two-valence space omits the 4f¹³5d6s² ¹P₁ core-excited intruder (~28,857 cm⁻¹ in Yb); model discrepancy unquantified".to_string(),
            ),
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: None,
                truncation_unc: Some(u),
                model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                pole_proximity: None,
            }),
        }
    } else if calibrated {
        let unc = if res.z <= 14.0 { 0.25 } else { (0.004 * wl).max(1.5) };
        TuneOutUncertainty {
            wavelength_nm_unc: unc,
            basis: "energy-calibrated two-electron CI+MBPT(GW)+TDHF-RPA (benchmarked 0.04 nm Mg, 0.94 nm Sr, 3.1 nm Ca)".to_string(),
            caveat: None,
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: Some(unc),
                truncation_unc: None,
                model_discrepancy_status: ModelDiscrepancyStatus::Calibrated,
                pole_proximity: None,
            }),
        }
    } else {
        let unc = (0.009 * wl).max(1.0);
        TuneOutUncertainty {
            wavelength_nm_unc: unc,
            basis: "zero-shot ab initio two-electron CI+MBPT(GW)+TDHF-RPA (benchmarked 0.05-0.91% across Mg, Ca, Sr, Yb)".to_string(),
            caveat: None,
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: Some(unc),
                truncation_unc: None,
                model_discrepancy_status: ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                pole_proximity: None,
            }),
        }
    }
}

/// Uncertainty estimate for ab initio two-electron `CI+MBPT(GW)+TDHF-RPA` static or dynamic polarizability.
pub fn ci_rpa_pol_unc(res: &CiRpaResult, alpha_au: f64, is_3p0: bool) -> PolarizabilityUncertainty {
    let has_4f_core = res.n_core == 68;
    let has_d10_core = matches!(res.n_core, 28 | 46 | 78);
    let rel = if res.n_core == 0 {
        0.001
    } else if has_d10_core {
        0.10
    } else if has_4f_core {
        0.05
    } else if is_3p0 {
        0.025
    } else {
        0.015
    };
    let core_unc = (0.015 * res.alpha_core_0_au.abs()).max(0.005);
    let scalar_unc = (rel * alpha_au.abs()).hypot(core_unc);
    let caveat = if has_d10_core {
        Some(
            "frozen-d¹⁰ two-valence model omits shallow d-shell core-valence excitations (~7.5-9.5% static α₀ offset in Zn, Cd, Hg); model discrepancy unquantified"
                .to_string(),
        )
    } else if has_4f_core {
        Some(
            "frozen-4f¹⁴ two-valence model omits 4f¹³5d6s² core-excited mixing (~3.5-5% static α₀ offset in Yb); model discrepancy unquantified"
                .to_string(),
        )
    } else {
        None
    };
    let status = if has_d10_core || has_4f_core {
        ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
    } else {
        ModelDiscrepancyStatus::Calibrated
    };
    PolarizabilityUncertainty {
        alpha_scalar_au_unc: scalar_unc,
        alpha_core_au_unc: core_unc,
        rel_unc: if alpha_au.abs() > 0.0 { scalar_unc / alpha_au.abs() } else { rel },
        basis: if res.n_core == 0 {
            "exact Coulomb-Sturmian two-electron CI (0.1%; benchmarked 0.05% on He)".to_string()
        } else {
            "two-electron CI+MBPT(GW)+TDHF-RPA (1.5% closed-p-shell; benchmarked 0.4-1.5% across Be, Mg, Ca, Sr, Ba)".to_string()
        },
        caveat,
        components: Some(UncertaintyComponents {
            input_unc: None,
            numerical_unc: Some(core_unc),
            truncation_unc: Some(rel * alpha_au.abs()),
            model_discrepancy_status: status,
            pole_proximity: None,
        }),
    }
}

/// Uncertainty and identifiability summary for a pole-safe Lu-Fano MQDT fit.
pub fn mqdt_fit_unc(res: &MqdtFitResult) -> MqdtFitUncertainty {
    let caveat = if res.status != "ok" {
        res.diagnostic.clone()
    } else if res.sigma_mu_est > 5.0e-4 {
        Some(format!(
            "excess model-form defect scatter σ_μ={:.2e} reflects finite closed-channel truncation (~100 MHz linear-K wall near avoided crossings)",
            res.sigma_mu_est
        ))
    } else {
        None
    };
    MqdtFitUncertainty {
        sigma_mu_est: res.sigma_mu_est,
        train_rms_cm: res.train_rms_cm,
        condition_number: res.condition_number,
        effective_rank: res.effective_rank,
        basis: "cotangent-pole Lu-Fano MQDT with leave-block-out CV and SVD identifiability guard (0 stray poles, 0 branch swaps)".to_string(),
        caveat,
    }
}

/// Uncertainty estimate for a non-perturbative DC Stark map.
pub fn stark_unc(res: &StarkResult) -> StarkUncertainty {
    // Benchmarked at 1.3% vs O'Sullivan & Stoicheff 1985 and < 0.4% vs PairInt for Rb 50S and 70S.
    let base_rel: f64 = 0.015;
    let min_ov = res.points.iter().map(|p| p.overlap_sq).fold(1.0_f64, f64::min);
    let max_shift = res.points.iter().map(|p| p.energy_shift_mhz.abs()).fold(0.0_f64, f64::max);
    let mix_rel = if min_ov < 0.85 { 0.10 * (1.0 - min_ov) } else { 0.0 };
    let eff_rel = base_rel.hypot(mix_rel);
    let caveat = if min_ov < 0.85 {
        Some(format!(
            "strong manifold mixing (min bare overlap {:.3}); increase --dn and --l-max to verify convergence",
            min_ov
        ))
    } else {
        None
    };
    StarkUncertainty {
        alpha_dc_mhz_per_vcm2_unc: res.alpha_dc_mhz_per_vcm2.abs() * base_rel,
        max_point_shift_mhz_unc: max_shift * eff_rel,
        rel_unc: eff_rel,
        basis: "shared-grid Simpson Stark basis (1.5%; benchmarked 1.3% vs O'Sullivan 1985)"
            .to_string(),
        caveat,
    }
}

/// Uncertainty estimate for a magnetic Zeeman + diamagnetic map.
pub fn zeeman_unc(res: &ZeemanResult) -> ZeemanUncertainty {
    let max_lin = res.points.iter().map(|p| p.linear_shift_mhz.abs()).fold(0.0_f64, f64::max);
    let max_dia = res.points.iter().map(|p| p.diamagnetic_shift_mhz.abs()).fold(0.0_f64, f64::max);
    let min_ov = res.points.iter().map(|p| p.overlap_sq).fold(1.0_f64, f64::min);
    let dia_rel = if min_ov < 0.95 { 0.01_f64.hypot(0.10 * (1.0 - min_ov)) } else { 0.01 };
    let gj_methods = res.field_methods.get("lande_gj").map(Vec::as_slice).unwrap_or(&[]);
    let correlated_gj = if gj_methods.contains(&crate::Method::DeaEomCcsd) {
        Some("DEA-EOM-CCSD")
    } else if gj_methods.contains(&crate::Method::EaEomCcsd) {
        Some("EA-EOM-CCSD")
    } else if gj_methods.contains(&crate::Method::EaEomCcsdt) {
        Some("EA-EOM-CCSDT")
    } else if gj_methods.contains(&crate::Method::DcbCi) {
        Some("four-component CI")
    } else {
        None
    };
    let mut caveats = Vec::new();
    if let Some(solver) = correlated_gj {
        caveats.push(format!(
            "correlated {solver} Lande g_J has no automated linear-shift sigma; assess via basis convergence"
        ));
    }
    if min_ov < 0.95 {
        caveats.push(format!(
            "diamagnetic n-mixing active (min overlap {:.3}); increase --dn if shifting near manifold crossing",
            min_ov
        ));
    }
    let (max_linear_mhz_unc, basis) = match correlated_gj {
        Some(solver) => (
            None,
            format!(
                "correlated {solver} Lande g_J (sigma n/a) + Numerov ⟨r²⟩ diamagnetic coupling (1.0%)"
            ),
        ),
        None => (
            Some(max_lin * 5.0e-4),
            "exact Lande g_J (0.05%) + Numerov ⟨r²⟩ diamagnetic coupling (1.0%)".to_string(),
        ),
    };
    ZeemanUncertainty {
        max_linear_mhz_unc,
        max_diamag_mhz_unc: max_dia * dia_rel,
        basis,
        caveat: (!caveats.is_empty()).then(|| caveats.join("; ")),
    }
}

/// Uncertainty estimate for finite-waist ponderomotive optical tweezer polarizability.
pub fn tweezer_pol_unc(res: &TweezerPolarizabilityResult) -> TweezerUncertainty {
    if !res.point_dipole_alpha_au.is_finite() || res.trap_character == "unresolved" {
        return TweezerUncertainty {
            alpha_eff_center_au_unc: f64::NAN,
            alpha_eff_ring_au_unc: f64::NAN,
            rel_unc: f64::NAN,
            basis: "unresolved underlying atomic polarizability".to_string(),
            caveat: Some(res.point_dipole_caveat.clone().unwrap_or_else(|| {
                "underlying atomic polarizability is unresolved at this wavelength (resonance pole or near-threshold/photoionization regime)"
                    .to_string()
            })),
            pole_proximity: res.point_dipole_pole_proximity,
        };
    }
    let rel: f64 = 0.015;
    let (f_core_center, f_core_ring) = match res.beam {
        crate::alkali::TweezerBeam::Gaussian => (1.0, (-1.0_f64).exp()),
        crate::alkali::TweezerBeam::Bottle => (0.0, 1.0),
    };
    // Propagate core RPA uncertainty exclusively through the beam core-intensity factor `f_core`
    // (0 at a hollow bottle-beam center) and valence atomic uncertainty exclusively through the
    // electron-density overlap `eta_pond`, avoiding double-counting of `alpha_core_au_unc`.
    let core_unc =
        res.point_dipole_core_au_unc.filter(|u| u.is_finite() && *u >= 0.0).unwrap_or_else(|| {
            if res.alpha_core_au != 0.0 {
                (0.008 * res.alpha_core_au.abs()).max(0.002)
            } else {
                0.0
            }
        });
    let val_unc =
        res.point_dipole_valence_au_unc.filter(|u| u.is_finite() && *u > 0.0).unwrap_or(0.0);
    let geom_c_unc = rel * res.alpha_eff_center_au.abs();
    let geom_r_unc = rel * res.alpha_eff_ring_au.abs();
    let val_c_unc = val_unc * res.eta_pond_center.abs();
    let val_r_unc = val_unc * res.eta_pond_ring.abs();
    let c_unc = geom_c_unc.hypot(core_unc * f_core_center).hypot(val_c_unc);
    let r_unc = geom_r_unc.hypot(core_unc * f_core_ring).hypot(val_r_unc);
    let (scale_eff, unc_eff) = if res.alpha_eff_center_au.abs() >= res.alpha_eff_ring_au.abs() {
        (res.alpha_eff_center_au.abs(), c_unc)
    } else {
        (res.alpha_eff_ring_au.abs(), r_unc)
    };
    let rel_unc = if scale_eff > 0.0 {
        (unc_eff / scale_eff).max(rel)
    } else if unc_eff > 0.0 {
        f64::INFINITY
    } else {
        rel
    };
    let lam_um = res.wavelength_nm * 1.0e-3;
    let mut caveats = Vec::new();
    if res.waist_um < 0.7 * lam_um {
        caveats.push(format!(
            "tight waist ({:.2} μm < 0.7 λ); non-paraxial vector-beam corrections enter",
            res.waist_um
        ));
    }
    if let Some(ref c) = res.point_dipole_caveat {
        caveats.push(c.clone());
    }
    let near_pole =
        res.point_dipole_pole_proximity == Some(PoleProximityStatus::UnresolvedNearPole);
    let basis = if near_pole || val_c_unc > geom_c_unc || val_r_unc > geom_r_unc {
        "paraxial 2D ponderomotive average + propagated valence/core atomic uncertainty (1.5% beam + atomic sigma)"
    } else {
        "paraxial 2D ponderomotive average + RPA core (1.5%)"
    };
    TweezerUncertainty {
        alpha_eff_center_au_unc: c_unc,
        alpha_eff_ring_au_unc: r_unc,
        rel_unc,
        basis: basis.to_string(),
        caveat: (!caveats.is_empty()).then(|| caveats.join("; ")),
        pole_proximity: res.point_dipole_pole_proximity,
    }
}

/// Uncertainty estimate for a Forster resonance scan.
pub fn forster_scan_unc(_res: &ForsterScanResult) -> ForsterScanUncertainty {
    ForsterScanUncertainty {
        defect_mhz_unc: 3.0,
        c3_rel_unc: 0.006,
        e_res_rel_unc: 0.04,
        basis: "Ritz/RPA level defects (~3 MHz), 6th-order Chawla-Numerov C₃ (0.6%), Stark E_res (4.0%)"
            .to_string(),
    }
}

/// Uncertainty estimate for an alkali pair interaction calculation.
pub fn alkali_pair_unc(l0: usize, res: &PairInteractionResult) -> PairUncertainty {
    if res.c6_au.is_some() {
        let is_hh = res.species == "1H" && res.species2 == "1H";
        let base_rel = if is_hh { 1.0e-11 } else { 0.012 };
        let c6_unc = res.c6_ghz_um6.abs() * base_rel;
        let rb_unc = res.blockade_radius_um * (base_rel / 6.0);
        let basis = if is_hh {
            "continuum-complete FE-DVR Casimir-Polder quadrature (< 1e-11)".to_string()
        } else {
            "continuum-complete FE-DVR + imaginary-frequency RPA Casimir-Polder (1.2%)".to_string()
        };
        return PairUncertainty {
            c6_ghz_um6_unc: c6_unc,
            blockade_radius_um_unc: rb_unc,
            c6_rel_unc: base_rel,
            c5_ghz_um5_unc: None,
            c8_ghz_um8_unc: None,
            basis,
            caveat: None,
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: Some(c6_unc),
                truncation_unc: Some(0.0),
                model_discrepancy_status: if is_hh {
                    ModelDiscrepancyStatus::Calibrated
                } else {
                    ModelDiscrepancyStatus::NumericalPlusInput
                },
                pole_proximity: None,
            }),
        };
    }
    // Propagate Förster-channel cancellation amplification `kappa = sum_k |C_{6,k}| / |C_6|`
    // combined in quadrature with the real discarded-space basis truncation estimate
    // `res.truncation_est_c6_ghz_um6` from `pair.rs` / `pair_3d.rs`.
    let abs_sum: f64 = res.top_forster_channels.iter().map(|c| c.c6_contrib_ghz_um6.abs()).sum();
    let cancel_ratio = if res.forster_cancellation_factor >= 1.0 {
        res.forster_cancellation_factor
    } else if res.c6_ghz_um6.abs() > 1.0e-12 && abs_sum > 0.0 {
        (abs_sum / res.c6_ghz_um6.abs()).max(1.0)
    } else {
        1.0
    };
    let heteronuclear = res.species != res.species2;
    let floor_rel = if l0 == 0 && !heteronuclear { 0.005 } else { 0.006 };
    let base_rel = (floor_rel * cancel_ratio).max(floor_rel);
    // Keep a non-vanishing physical channel floor even at near-exact Förster cancellation (C6 -> 0).
    let c6_abs = res.c6_ghz_um6.abs();
    let chan_unc = (c6_abs * base_rel).max(abs_sum * 0.005);
    let trunc_unc = res.truncation_est_c6_ghz_um6.unwrap_or(0.0).max(0.0);
    let c6_unc = chan_unc.hypot(trunc_unc);
    let eff_rel = if c6_abs > 1.0e-12 { c6_unc / c6_abs } else { base_rel };
    // R_b = (|C6|/Omega)^(1/6) => dR_b / R_b = (1/6) dC6 / |C6|
    let rb_unc = res.blockade_radius_um * (eff_rel / 6.0);
    let min_ov = res.curve.iter().map(|p| p.target_overlap_sq).fold(1.0_f64, f64::min);
    let mut caveats = Vec::new();
    if cancel_ratio > 3.0 {
        caveats.push(format!(
            "strong Forster channel cancellation (kappa={cancel_ratio:.1}x amplifies defect/field/cutoff sensitivity)"
        ));
    }
    if min_ov < 0.85 {
        if res.multipole_order >= 5 {
            caveats.push(format!(
                "short-range mixing (min overlap {:.3}); {}-state basis omits Le Roy overlap",
                min_ov, res.basis_size
            ));
        } else {
            caveats.push(format!(
                "short-range mixing (min overlap {:.3}); {}-state dipole basis omits C₅/C₈",
                min_ov, res.basis_size
            ));
        }
    }
    let caveat = if caveats.is_empty() { None } else { Some(caveats.join("; ")) };
    let c5_unc = if res.multipole_order >= 5 && res.c5_ghz_um5.abs() > 0.0 {
        Some(res.c5_ghz_um5.abs() * 0.025)
    } else {
        None
    };
    let c8_unc = if res.multipole_order >= 4 && res.c8_ghz_um8.abs() > 0.0 {
        Some(res.c8_ghz_um8.abs() * 0.035)
    } else {
        None
    };
    PairUncertainty {
        c6_ghz_um6_unc: c6_unc,
        blockade_radius_um_unc: rb_unc,
        c6_rel_unc: eff_rel,
        c5_ghz_um5_unc: c5_unc,
        c8_ghz_um8_unc: c8_unc,
        basis: format!(
            "Chawla-Numerov + discarded-space truncation (dC6_Q={trunc_unc:.2e}) + Forster cancellation ({cancel_ratio:.1}x; total {:.1}%)",
            100.0 * eff_rel
        ),
        caveat,
        components: Some(UncertaintyComponents {
            input_unc: Some(chan_unc),
            numerical_unc: None,
            truncation_unc: res.truncation_est_c6_ghz_um6,
            model_discrepancy_status: ModelDiscrepancyStatus::NumericalPlusInput,
            pole_proximity: None,
        }),
    }
}

/// Uncertainty estimate for a divalent 1S0 asymptotic C6 calculation.
pub fn divalent_pair_unc(c6_ghz_um6: f64, rb_um: f64) -> PairUncertainty {
    let rel = 0.08;
    PairUncertainty {
        c6_ghz_um6_unc: c6_ghz_um6.abs() * rel,
        blockade_radius_um_unc: rb_um * (rel / 6.0),
        c6_rel_unc: rel,
        c5_ghz_um5_unc: None,
        c8_ghz_um8_unc: None,
        basis: "channel-weighted MQDT dipole-dipole C₆ (8%; R_b propagates as 1/6 relative)"
            .to_string(),
        caveat: None,
        components: Some(UncertaintyComponents {
            input_unc: None,
            numerical_unc: Some(c6_ghz_um6.abs() * rel),
            truncation_unc: None,
            model_discrepancy_status: ModelDiscrepancyStatus::NumericalPlusInput,
            pole_proximity: None,
        }),
    }
}

/// Uncertainty estimate for a nuclear-spin `FJ` hyperfine MQDT level (`171Yb`, `173Yb`, `87Sr`).
pub fn hyperfine_level_unc(lv: &HyperfineMqdtLevel) -> LevelUncertainty {
    let eb = lv.binding_energy_cm.abs();
    let closed_mix = (1.0 - lv.open_channel_fraction).clamp(0.0, 1.0);
    let pole_proximity = if closed_mix >= 0.25 {
        PoleProximityStatus::UnresolvedNearPole
    } else if closed_mix >= 0.05 {
        PoleProximityStatus::NearPerturberCrossing
    } else {
        PoleProximityStatus::Clear
    };
    let is_yb171 = lv.species == "171Yb";
    let is_yb173 = lv.species == "173Yb";
    let is_non_pen = ((is_yb171 || is_yb173) && lv.l >= 5) || (!is_yb171 && !is_yb173 && lv.l >= 4);
    let (unc_ghz, basis) = if is_non_pen {
        (
            0.015,
            "core-polarization jj -> FJ hyperfine MQDT (non-penetrating high-L, ~15 MHz)"
                .to_string(),
        )
    } else if is_yb171 && (lv.l == 3 || lv.l == 4) {
        (
            0.002 + 0.015 * closed_mix,
            "Kuroda 2025 microwave-calibrated FJ / p-f / jj->FJ MQDT (2 MHz median)".to_string(),
        )
    } else if is_yb171 {
        (
            0.004 + 0.02 * closed_mix,
            "Peper/Kuroda 2025 LS -> jj -> FJ frame-transformation MQDT (4 MHz median)".to_string(),
        )
    } else if is_yb173 {
        (
            0.006 + 0.02 * closed_mix,
            "173Yb (I=5/2) LS->jj->FJ & jj->FJ frame transformation with Peper/Kuroda 174Yb defects and Munch 1987 10.4917 GHz core HFS (~6 MHz)"
                .to_string(),
        )
    } else {
        (
            0.006 + 0.02 * closed_mix,
            "LS -> jj -> FJ frame-transformation MQDT (6 MHz median vs Ding/Hummel spectroscopy)"
                .to_string(),
        )
    };
    let unc_cm = unc_ghz / CM_TO_GHZ;
    let caveat = if pole_proximity == PoleProximityStatus::UnresolvedNearPole {
        Some(format!(
            "strong closed-channel perturber pole proximity (closed_mix={:.1}%)",
            100.0 * closed_mix
        ))
    } else {
        None
    };
    LevelUncertainty {
        binding_energy_cm_unc: unc_cm,
        binding_energy_ghz_unc: unc_ghz,
        rel_unc: if eb > 0.0 { unc_cm / eb } else { 0.0 },
        basis,
        caveat,
        components: Some(UncertaintyComponents {
            input_unc: None,
            numerical_unc: Some(unc_cm),
            truncation_unc: None,
            model_discrepancy_status: if pole_proximity == PoleProximityStatus::UnresolvedNearPole {
                ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
            } else {
                ModelDiscrepancyStatus::NumericalPlusInput
            },
            pole_proximity: Some(pole_proximity),
        }),
    }
}

/// Uncertainty estimate for a divalent channel-weighted single-photon E1/E2 transition.
pub fn divalent_single_photon_drive_unc(
    data: &AtomData,
    lv1: &DivalentLevel,
    lv2: &DivalentLevel,
    res: &SinglePhotonDriveResult,
) -> TransitionUncertainty {
    let u1 = divalent_level_unc(data, lv1);
    let u2 = divalent_level_unc(data, lv2);
    let freq_unc = divalent_transition_freq_unc_ghz(data, lv1, lv2);
    let wl_unc = if res.frequency_ghz > 0.0 && res.wavelength_nm.is_finite() {
        res.wavelength_nm * (freq_unc / res.frequency_ghz)
    } else {
        0.0
    };
    let rel = 0.05;
    if res.multipole == "E2" {
        if res
            .matrix_methods
            .iter()
            .any(|m| matches!(m, crate::Method::DeaEomCcsd | crate::Method::DcbCi))
        {
            TransitionUncertainty {
                frequency_ghz_unc: freq_unc,
                wavelength_nm_unc: wl_unc,
                reduced_e1_ea0_unc: None,
                reduced_e2_ea02_unc: None,
                omega_rabi_mhz_unc: None,
                basis:
                    "MQDT level quadrature (correlated DEA-EOM-CCSD/CI E2 uncertainty unquantified)"
                        .to_string(),
                caveat: u1.caveat.or(u2.caveat),
            }
        } else {
            TransitionUncertainty {
                frequency_ghz_unc: freq_unc,
                wavelength_nm_unc: wl_unc,
                reduced_e1_ea0_unc: None,
                reduced_e2_ea02_unc: Some(res.reduced_me_au.abs() * rel),
                omega_rabi_mhz_unc: res.omega_rabi_mhz.map(|w| w.abs() * rel),
                basis: "MQDT level quadrature + channel-weighted Numerov E2 (5%)".to_string(),
                caveat: u1.caveat.or(u2.caveat),
            }
        }
    } else {
        TransitionUncertainty {
            frequency_ghz_unc: freq_unc,
            wavelength_nm_unc: wl_unc,
            reduced_e1_ea0_unc: Some(res.reduced_me_au.abs() * rel),
            reduced_e2_ea02_unc: None,
            omega_rabi_mhz_unc: res.omega_rabi_mhz.map(|w| w.abs() * rel),
            basis: "MQDT level quadrature + channel-weighted E1 dipole (5%)".to_string(),
            caveat: u1.caveat.or(u2.caveat),
        }
    }
}

/// Uncertainty estimate for divalent channel-weighted radiative and BBR lifetimes.
pub fn divalent_lifetime_unc(res: &LifetimeResult) -> LifetimeUncertainty {
    let rel_rad = 0.06;
    let rel_bbr = 0.05;
    let rate_tot = res.rate_radiative_s_inv + res.rate_bbr_s_inv;
    let rate_unc = (res.rate_radiative_s_inv * rel_rad).hypot(res.rate_bbr_s_inv * rel_bbr);
    let rel_tot = if rate_tot > 0.0 { rate_unc / rate_tot } else { rel_rad };
    LifetimeUncertainty {
        tau_radiative_us_unc: res.tau_radiative_us * rel_rad,
        tau_bbr_us_unc: if res.tau_bbr_us.is_finite() {
            Some(res.tau_bbr_us * rel_bbr)
        } else {
            None
        },
        tau_total_us_unc: res.tau_total_us * rel_tot,
        rel_unc: rel_tot,
        basis: "MQDT channel-weighted E1 dipoles + low-n valence decay channels (5-6%)".to_string(),
    }
}

/// A divalent E1 lifetime estimate is available only when every contributing
/// channel has an error model.
pub fn divalent_e1_lifetime_unc(res: &LifetimeResult) -> Option<LifetimeUncertainty> {
    res.top_channels
        .iter()
        .all(|ch| ch.e1_source == Some(E1Source::Coulomb))
        .then(|| divalent_lifetime_unc(res))
}

/// Uncertainty estimate for a divalent or FJ hyperfine pair interaction result.
pub fn divalent_pair_ext_unc(res: &PairInteractionResult, is_fj: bool) -> PairUncertainty {
    if res.c6_au.is_some() {
        let is_he = res.species.ends_with("He") && res.species2.ends_with("He");
        let is_yb = res.species.ends_with("Yb") || res.species2.ends_with("Yb");
        let (rel, basis, status, cp_caveat) = if is_he {
            (
                0.002,
                "two-electron CI+MBPT(GW)+TDHF-RPA Casimir-Polder quadrature (0.2%; 2x alpha_0)"
                    .to_string(),
                ModelDiscrepancyStatus::Calibrated,
                None,
            )
        } else if is_yb {
            (
                0.10,
                "two-electron CI+MBPT(GW)+TDHF-RPA Casimir-Polder quadrature (10%; frozen-4f¹⁴ model discrepancy unquantified)".to_string(),
                ModelDiscrepancyStatus::ModelDiscrepancyUnquantified,
                Some("frozen-4f¹⁴ two-valence Casimir-Polder omits 4f¹³5d6s² core-excited mixing; model discrepancy unquantified".to_string()),
            )
        } else {
            (
                0.03,
                "two-electron CI+MBPT(GW)+TDHF-RPA Casimir-Polder quadrature (3.0%; 2x closed-p-shell alpha_0)".to_string(),
                ModelDiscrepancyStatus::NumericalPlusInput,
                None,
            )
        };
        let c6_unc = res.c6_ghz_um6.abs() * rel;
        let rb_unc = res.blockade_radius_um * (rel / 6.0);
        let mut warnings = res.short_range_warnings.clone();
        if let Some(c) = cp_caveat {
            warnings.push(c);
        }
        let caveat = (!warnings.is_empty()).then(|| warnings.join(" | "));
        return PairUncertainty {
            c6_ghz_um6_unc: c6_unc,
            blockade_radius_um_unc: rb_unc,
            c6_rel_unc: rel,
            c5_ghz_um5_unc: None,
            c8_ghz_um8_unc: None,
            basis,
            caveat,
            components: Some(UncertaintyComponents {
                input_unc: None,
                numerical_unc: Some(c6_unc),
                truncation_unc: None,
                model_discrepancy_status: status,
                pole_proximity: None,
            }),
        };
    }
    let rel = if is_fj { 0.08 } else { 0.06 };
    let min_ov = res.curve.iter().map(|p| p.target_overlap_sq).fold(1.0_f64, f64::min);
    let caveat = if !res.short_range_warnings.is_empty() {
        Some(res.short_range_warnings.join(" | "))
    } else if min_ov < 0.85 {
        Some(format!(
            "strong short-range pair mixing (min overlap {:.3}); {}-state dense pair basis",
            min_ov, res.basis_size
        ))
    } else {
        None
    };
    let c5_unc = if res.multipole_order >= 5 && res.c5_ghz_um5.abs() > 0.0 {
        Some(res.c5_ghz_um5.abs() * 0.08)
    } else {
        None
    };
    let c8_unc = if res.multipole_order >= 4 && res.c8_ghz_um8.abs() > 0.0 {
        Some(res.c8_ghz_um8.abs() * 0.10)
    } else {
        None
    };
    let trunc_unc = res.truncation_est_c6_ghz_um6.unwrap_or(0.0).max(0.0);
    let c6_unc = (res.c6_ghz_um6.abs() * rel).hypot(trunc_unc);
    let eff_rel = if res.c6_ghz_um6.abs() > 1.0e-12 { c6_unc / res.c6_ghz_um6.abs() } else { rel };
    PairUncertainty {
        c6_ghz_um6_unc: c6_unc,
        blockade_radius_um_unc: res.blockade_radius_um * (eff_rel / 6.0),
        c6_rel_unc: eff_rel,
        c5_ghz_um5_unc: c5_unc,
        c8_ghz_um8_unc: c8_unc,
        basis: if is_fj {
            format!(
                "dense FJ MQDT pair Hamiltonian (order R^-{}, {:.1}%; benchmarked vs Peper/Kuroda 2025)",
                res.multipole_order,
                100.0 * eff_rel
            )
        } else {
            format!(
                "dense channel-weighted divalent MQDT pair Hamiltonian (order R^-{}, {:.1}%)",
                res.multipole_order,
                100.0 * eff_rel
            )
        },
        caveat,
        components: Some(UncertaintyComponents {
            input_unc: None,
            numerical_unc: Some(res.c6_ghz_um6.abs() * rel),
            truncation_unc: res.truncation_est_c6_ghz_um6,
            model_discrepancy_status: ModelDiscrepancyStatus::NumericalPlusInput,
            pole_proximity: None,
        }),
    }
}

#[cfg(test)]
#[path = "unit_tests/uncertainty.rs"]
mod tests;
