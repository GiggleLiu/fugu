//! Physics-grounded 1-sigma uncertainty estimates for every `fugu` solver output.
//!
//! Every uncertainty estimate is calibrated against our measured dev/holdout
//! validation residuals, primary experimental benchmarks, and known model-truncation
//! limits (such as omitted second-order structure radiation, 6-channel linear-K MQDT
//! truncation, finite dipole-dipole pair basis mixing, and odd-isotope hyperfine
//! structure in divalent atoms).

use serde::Serialize;

use crate::alkali::{
    AlkaliAtom, AlkaliLevel, PolarizabilityResult, TuneOutResult, TweezerPolarizabilityResult,
};
use crate::atoms::AtomData;
use crate::ci_rpa::CiRpaResult;
use crate::constants::CM_TO_GHZ;
use crate::divalent::DivalentLevel;
use crate::fields::{
    LifetimeResult, SinglePhotonDriveResult, StarkResult, TwoPhotonResult, ZeemanResult,
};
use crate::hyperfine_mqdt::HyperfineMqdtLevel;
use crate::mqdt_fit::MqdtFitResult;
use crate::pair::{ForsterScanResult, PairInteractionResult};

/// Uncertainty estimate for an energy level.
#[derive(Debug, Clone, Serialize)]
pub struct LevelUncertainty {
    pub binding_energy_cm_unc: f64,
    pub binding_energy_ghz_unc: f64,
    pub rel_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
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

/// Uncertainty estimate for finite-waist ponderomotive optical tweezer polarizability.
#[derive(Debug, Clone, Serialize)]
pub struct TweezerUncertainty {
    pub alpha_eff_center_au_unc: f64,
    pub alpha_eff_ring_au_unc: f64,
    pub rel_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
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
}

/// Uncertainty estimate for a tune-out or clock magic wavelength.
#[derive(Debug, Clone, Serialize)]
pub struct TuneOutUncertainty {
    pub wavelength_nm_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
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
    pub max_linear_mhz_unc: f64,
    pub max_diamag_mhz_unc: f64,
    pub basis: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caveat: Option<String>,
}

/// Uncertainty estimate for a two-photon Rydberg excitation budget.
#[derive(Debug, Clone, Serialize)]
pub struct RabiUncertainty {
    pub omega1_mhz_unc: f64,
    pub omega2_mhz_unc: f64,
    pub omega_eff_mhz_unc: f64,
    pub pi_pulse_us_unc: f64,
    pub scatter_prob_unc: f64,
    pub basis: String,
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
}

/// Estimate 1-sigma binding energy uncertainty for an alkali state.
pub fn alkali_level_unc(data: &AtomData, lv: &AlkaliLevel) -> LevelUncertainty {
    let ip_unc = data.ip_cm.uncertainty.unwrap_or(1.0e-3);
    let eb = lv.binding_energy_cm.abs();
    let (eb_unc, basis, caveat) = match lv.method.as_str() {
        "calibrated_anchor" => {
            let n_g = data.n_base(0);
            let u = if lv.n == n_g && lv.l == 0 {
                ip_unc.max(1.0e-5)
            } else if lv.n == n_g && lv.l == 1 {
                ip_unc.max(1.0e-4)
            } else {
                ip_unc.max(5.0e-3)
            };
            (u, "published NIST/Steck spectroscopic anchor".to_string(), None)
        }
        "ab_initio_4c_bloch_qdt_ground" => {
            let u = (0.0025 * eb).max(1.0e-3);
            (
                u,
                "pure ab initio 4c DCB+QED+Bloch-QDT ground/low-n binding energy (~0.25%)"
                    .to_string(),
                None,
            )
        }
        "ab_initio_4c_bloch_qdt" => {
            let sigma_mu = if lv.l <= 2 {
                0.004
            } else if lv.l == 3 {
                0.001
            } else {
                0.0002
            };
            let u = (2.0 * sigma_mu / lv.nu.max(1.0) * eb).max(1.0e-5);
            (
                u,
                format!(
                    "pure ab initio 4c Dirac-Bloch QDT Ritz series (zero empirical defects; sigma_mu ~ {sigma_mu})"
                ),
                None,
            )
        }
        "calibrated_ritz_rmu" => {
            if data.atomic_number() == 1 {
                let u = (1.0e-10 * eb).max(1.0e-8);
                (u, "exact reduced-mass hydrogen Rydberg formula".to_string(), None)
            } else {
                // Holdout-validated alkali extrapolation median 0.22 ppm on binding energy + Ip.
                let u = (5.0e-7 * eb).hypot(ip_unc.min(1.0e-4)).max(1.0e-6);
                (u, "calibrated Ritz series (holdout median 0.22 ppm) + Ip".to_string(), None)
            }
        }
        "calibrated_ritz_extrapolated" => {
            // Below the fitted Ritz validity floor n_min: unmodeled higher-order O(1/nu^4) terms
            // dominate and can produce cm^-1-scale errors for low-n penetrating states.
            let nu = lv.nu.max(1.0);
            let sigma_mu = (2.0 / nu.powi(4)).max(1.0e-4);
            let u = (2.0 * sigma_mu / nu * eb).max(0.002 * eb).hypot(ip_unc);
            (
                u,
                "out-of-domain Ritz extrapolation below fitted n_min (higher-order O(nu^-4) truncation)"
                    .to_string(),
                Some(
                    "principal quantum number n is below the fitted Ritz validity floor n_min; add a spectroscopic anchor or use --ab-initio for low-n states"
                        .to_string(),
                ),
            )
        }
        "ab_initio_rpa_pol_dirac" => {
            // Non-penetrating l >= 4 (G, H, I) match below 0.5 ppm; penetrating l = 3 (F) sit near 5 ppm.
            let pol_shift = 0.75 * data.alpha_d_core_au.value * data.r_mu_cm.value * 2.0
                / (lv.nu.powi(3) * ((lv.l as f64) + 0.5).powi(5));
            if lv.l >= 4 {
                let u = (5.0e-7 * eb).hypot(0.01 * pol_shift).max(1.0e-5);
                (
                    u,
                    "zero-shot ab initio RPA polarization + Dirac FS (l ≥ 4, < 0.5 ppm)"
                        .to_string(),
                    None,
                )
            } else {
                let u = (5.0e-6 * eb).hypot(0.015 * pol_shift).max(1.0e-4);
                (
                    u,
                    "zero-shot ab initio RPA polarization + Dirac FS (l = 3, holdout p95 ~6 ppm)"
                        .to_string(),
                    None,
                )
            }
        }
        _ => {
            // Pure ab initio ZORA DF + Brueckner Sigma_1 on penetrating states (~1.0%; omits QED/triples).
            let u = (0.010 * eb).max(0.5);
            (
                u,
                "uncalibrated ZORA DF + Brueckner Σ₁ (~1.0%; omits triples and QED)".to_string(),
                Some(
                    "pass calibrated default mode (without --ab-initio) for sub-ppm spectroscopy"
                        .to_string(),
                ),
            )
        }
    };
    LevelUncertainty {
        binding_energy_cm_unc: eb_unc,
        binding_energy_ghz_unc: eb_unc * CM_TO_GHZ,
        rel_unc: if eb > 0.0 { eb_unc / eb } else { 0.0 },
        basis,
        caveat,
    }
}

/// Estimate 1-sigma energy uncertainty for a divalent MQDT level.
pub fn divalent_level_unc(data: &AtomData, lv: &DivalentLevel) -> LevelUncertainty {
    let eb = lv.binding_energy_cm.abs();
    let closed_mix = (1.0 - lv.open_channel_fraction).clamp(0.0, 1.0);
    let is_odd_isotope = data.nuclear_spin_i.value > 0.0;
    let is_coupled_d2 = lv.l == 2 && (lv.j - 2.0).abs() < 1.0e-6;
    let is_yb_fg = data.atomic_number() == 70 && (lv.l == 3 || lv.l == 4);
    let is_non_pen_pol = (data.atomic_number() == 70 && lv.l >= 5)
        || (data.atomic_number() == 38 && lv.l >= 4)
        || (data.atomic_number() != 70 && data.atomic_number() != 38 && lv.l >= 3);

    let mut eb_unc = if is_coupled_d2 && data.atomic_number() == 38 {
        // Vaillant 2024 Table III 6-channel linear-K wall: ~4 mcm^-1 (120 MHz) for n>=12,
        // widening below n=10 (~0.1 cm^-1 at n=9).
        if lv.n < 10 {
            0.10
        } else {
            0.004 + 0.02 * closed_mix
        }
    } else if is_coupled_d2 && data.atomic_number() == 70 {
        // Kuroda 2025 Table S6 5-channel Fano MQDT for 174Yb 1,3D2.
        if lv.n < 15 {
            0.03
        } else {
            0.002 + 0.015 * closed_mix
        }
    } else if is_yb_fg {
        // Kuroda 2025 Tables S1, S7, S8 microwave-calibrated 174Yb F & G series (< 1 MHz typical).
        0.0005 + 0.005 * closed_mix
    } else if is_non_pen_pol {
        // Non-penetrating Bockasten core-polarization model (10% of polarization shift, >= 5 MHz).
        let pol_cm = 2.0 * data.r_mu_cm.value * (lv.quantum_defect.abs()) / lv.nu.max(5.0).powi(3);
        (0.10 * pol_cm).max(2.0e-4)
    } else {
        0.003 + 0.01 * closed_mix
    };

    let is_yb_1s0_fano = data.atomic_number() == 70
        && lv.l == 0
        && lv.s == 0
        && lv.closed_channel_fractions.len() == 5;
    let mut basis = if is_yb_fg {
        "Kuroda 2025 microwave-calibrated Fano MQDT (174Yb F/G, sub-MHz to few MHz)".to_string()
    } else if is_yb_1s0_fano {
        "Peper 2025 Table S1 6-channel Fano MQDT model (174Yb 6sns 1S0)".to_string()
    } else if is_non_pen_pol {
        "adiabatic core-polarization + hydrogenic fine-structure non-penetrating model (~10% of defect)"
            .to_string()
    } else if is_coupled_d2 {
        "coupled MQDT reaction matrix (~50-150 MHz near avoided crossings)".to_string()
    } else {
        "single-series Lu-Fano MQDT reaction matrix".to_string()
    };
    let mut caveat = None;

    if is_odd_isotope {
        // Odd isotopes (87Sr I=9/2, 171Yb I=1/2) have large core HFS (1-12.6 GHz) mixing S=0/1.
        let hfs_ghz = data.core_hfs_ghz.as_ref().map(|c| c.value).unwrap_or(1.0);
        let hfs_cm = hfs_ghz / CM_TO_GHZ;
        eb_unc = eb_unc.hypot(0.15 * hfs_cm);
        basis = format!("{basis} + omitted nuclear-spin FJ hyperfine mixing");
        caveat = Some(format!(
            "nuclear-spin FJ hyperfine mixing (core HFS {:.2} GHz) is not yet included for {}",
            hfs_ghz, data.species
        ));
    }

    LevelUncertainty {
        binding_energy_cm_unc: eb_unc,
        binding_energy_ghz_unc: eb_unc * CM_TO_GHZ,
        rel_unc: if eb > 0.0 { eb_unc / eb } else { 0.0 },
        basis,
        caveat,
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
pub fn single_photon_drive_unc(
    atom: &AlkaliAtom,
    s1: (usize, usize, f64),
    s2: (usize, usize, f64),
    res: &SinglePhotonDriveResult,
) -> TransitionUncertainty {
    let u1 = alkali_level_unc(&atom.data, &atom.level(s1.0, s1.1, s1.2));
    let u2 = alkali_level_unc(&atom.data, &atom.level(s2.0, s2.1, s2.2));
    let freq_unc = u1.binding_energy_ghz_unc.hypot(u2.binding_energy_ghz_unc);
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
    let freq_unc = u1.binding_energy_ghz_unc.hypot(u2.binding_energy_ghz_unc);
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
    // Exact bare-nucleus hydrogenic atoms (1H, He+, zero core electrons): FE-DVR Sternheimer < 1e-9.
    if pol.alpha_core_au == 0.0 && pol.method == "sternheimer_rpa_continuum" {
        let rel = 1.0e-9;
        let scalar_unc = (rel * pol.alpha_scalar_au.abs()).max(1.0e-10);
        return PolarizabilityUncertainty {
            alpha_scalar_au_unc: scalar_unc,
            alpha_core_au_unc: 0.0,
            rel_unc: rel,
            basis: "exact hydrogenic FE-DVR continuum Sternheimer (< 1e-9)".to_string(),
            caveat: None,
        };
    }
    let core_unc = (0.008 * pol.alpha_core_au.abs()).max(0.002);
    if pol.method == "sternheimer_rpa_continuum" {
        // Benchmarked at 0.01% - 0.42% across Li, Na, K, Rb, Cs, Ca+, Sr+ with Brueckner + full RPA.
        let rel = 0.004;
        let scalar_unc = (rel * pol.alpha_scalar_au.abs()).hypot(core_unc);
        PolarizabilityUncertainty {
            alpha_scalar_au_unc: scalar_unc,
            alpha_core_au_unc: core_unc,
            rel_unc: if pol.alpha_scalar_au.abs() > 0.0 {
                scalar_unc / pol.alpha_scalar_au.abs()
            } else {
                rel
            },
            basis:
                "Brueckner continuum Sternheimer + full nonlocal RPA (0.4%; benchmarked 0.01-0.42%)"
                    .to_string(),
            caveat: None,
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
            rel_unc: if pol.alpha_scalar_au.abs() > 0.0 {
                scalar_unc / pol.alpha_scalar_au.abs()
            } else {
                rel
            },
            basis: "Patenotte sum-rule subtraction + RPA core (0.6%)".to_string(),
            caveat,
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
    TuneOutUncertainty { wavelength_nm_unc: unc, basis, caveat: None }
}

/// Uncertainty estimate for a tabulated divalent clock magic wavelength.
pub fn divalent_magic_unc() -> TuneOutUncertainty {
    TuneOutUncertainty {
        wavelength_nm_unc: 0.01,
        basis: "tabulated CI+all-order clock dipole sums (Safronova 2013 / Beloy 2012)".to_string(),
        caveat: None,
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
        TuneOutUncertainty {
            wavelength_nm_unc: (0.10 * wl).max(20.0),
            basis: "ab initio frozen-d¹⁰ two-electron CI+MBPT(GW)+TDHF-RPA (~8-13% zero-shot)"
                .to_string(),
            caveat: Some(
                "frozen-d¹⁰ two-valence space omits shallow d-shell core-valence excitations (~8-13% magic-wavelength shift in Zn, Cd, Hg)".to_string(),
            ),
        }
    } else if has_4f_core {
        TuneOutUncertainty {
            wavelength_nm_unc: (0.01 * wl).max(5.0),
            basis: "ab initio frozen-4f¹⁴ two-electron CI+MBPT(GW)+TDHF-RPA (~1% zero-shot)"
                .to_string(),
            caveat: Some(
                "frozen-4f¹⁴ two-valence space omits the 4f¹³5d6s² ¹P₁ core-excited intruder (~28,857 cm⁻¹ in Yb); use default tabulated `fugu tuneout 174Yb` for sub-0.01 nm clock accuracy".to_string(),
            ),
        }
    } else if calibrated {
        let unc = if res.z <= 14.0 { 0.25 } else { (0.004 * wl).max(1.5) };
        TuneOutUncertainty {
            wavelength_nm_unc: unc,
            basis: "energy-calibrated two-electron CI+MBPT(GW)+TDHF-RPA (benchmarked 0.04 nm Mg, 0.94 nm Sr, 3.1 nm Ca)".to_string(),
            caveat: None,
        }
    } else {
        let unc = (0.009 * wl).max(1.0);
        TuneOutUncertainty {
            wavelength_nm_unc: unc,
            basis: "zero-shot ab initio two-electron CI+MBPT(GW)+TDHF-RPA (benchmarked 0.05-0.91% across Mg, Ca, Sr, Yb)".to_string(),
            caveat: None,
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
            "frozen-d¹⁰ two-valence model omits shallow d-shell core-valence excitations (~7.5-9.5% static α₀ offset in Zn, Cd, Hg)"
                .to_string(),
        )
    } else if has_4f_core {
        Some(
            "frozen-4f¹⁴ two-valence model omits 4f¹³5d6s² core-excited mixing (~3.5-5% static α₀ offset in Yb)"
                .to_string(),
        )
    } else {
        None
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
    let caveat = if min_ov < 0.95 {
        Some(format!(
            "diamagnetic n-mixing active (min overlap {:.3}); increase --dn if shifting near manifold crossing",
            min_ov
        ))
    } else {
        None
    };
    ZeemanUncertainty {
        max_linear_mhz_unc: max_lin * 5.0e-4,
        max_diamag_mhz_unc: max_dia * dia_rel,
        basis: "exact Lande g_J (0.05%) + Numerov ⟨r²⟩ diamagnetic coupling (1.0%)".to_string(),
        caveat,
    }
}

/// Propagated uncertainty estimate for a two-photon Rydberg excitation ladder.
pub fn rabi_unc(
    atom: &AlkaliAtom,
    g: (usize, usize),
    e: (usize, usize),
    r: (usize, usize),
    res: &TwoPhotonResult,
) -> RabiUncertainty {
    let (r1, _) = alkali_e1_rel_unc(atom, g.0, g.1, e.0, e.1);
    let (r2, _) = alkali_e1_rel_unc(atom, e.0, e.1, r.0, r.1);
    let reff = r1.hypot(r2);
    // Scatter/pi scales as Gamma_e * (Omega_1 / Omega_2) or (Omega_1^2 / Omega_eff) -> ~ sqrt((2*r1)^2 + r2^2 + r_gamma^2).
    let r_gamma = 0.025;
    let r_scat = (2.0 * r1).hypot(r2).hypot(r_gamma);
    RabiUncertainty {
        omega1_mhz_unc: res.omega1_mhz.abs() * r1,
        omega2_mhz_unc: res.omega2_mhz.abs() * r2,
        omega_eff_mhz_unc: res.omega_eff_mhz.abs() * reff,
        pi_pulse_us_unc: res.pi_pulse_us.abs() * reff,
        scatter_prob_unc: res.scatter_prob_per_pi.abs() * r_scat,
        basis: format!(
            "quadrature of leg dipoles (leg1 {:.1}%, leg2 {:.1}%) + intermediate linewidth",
            100.0 * r1,
            100.0 * r2
        ),
    }
}

/// Uncertainty estimate for finite-waist ponderomotive optical tweezer polarizability.
pub fn tweezer_pol_unc(res: &TweezerPolarizabilityResult) -> TweezerUncertainty {
    let rel: f64 = 0.015;
    let core_unc = (0.015 * res.alpha_core_au.abs()).max(0.005);
    let c_unc = (rel * res.alpha_eff_center_au.abs()).hypot(core_unc);
    let r_unc = (rel * res.alpha_eff_ring_au.abs()).hypot(core_unc);
    let lam_um = res.wavelength_nm * 1.0e-3;
    let caveat = if res.waist_um < 0.7 * lam_um {
        Some(format!(
            "tight waist ({:.2} μm < 0.7 λ); non-paraxial vector-beam corrections enter",
            res.waist_um
        ))
    } else {
        None
    };
    TweezerUncertainty {
        alpha_eff_center_au_unc: c_unc,
        alpha_eff_ring_au_unc: r_unc,
        rel_unc: rel,
        basis: "paraxial 2D ponderomotive average + RPA core (1.5%)".to_string(),
        caveat,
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
        };
    }
    // Propagate Förster-channel cancellation amplification: kappa = sum_k |C_{6,k}| / |C_6|.
    // Uncancelled S states (kappa ~ 1) sit near 0.5%; heavily cancelled D states (e.g. 53D3/2)
    // scale linearly with kappa without artificial truncation.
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
    let c6_unc = (c6_abs * base_rel).max(abs_sum * 0.005);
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
            "6th-order Chawla-Numerov + Schrieffer-Wolff C₆ ({:.1}%, Forster cancellation {:.1}x; R_b propagates as 1/6 relative)",
            100.0 * eff_rel,
            cancel_ratio
        ),
        caveat,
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
    }
}

/// Uncertainty estimate for a nuclear-spin `FJ` hyperfine MQDT level (`171Yb`, `173Yb`, `87Sr`).
pub fn hyperfine_level_unc(lv: &HyperfineMqdtLevel) -> LevelUncertainty {
    let eb = lv.binding_energy_cm.abs();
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
            0.002,
            "Kuroda 2025 microwave-calibrated FJ / p-f / jj->FJ MQDT (2 MHz median)".to_string(),
        )
    } else if is_yb171 {
        (
            0.004,
            "Peper/Kuroda 2025 LS -> jj -> FJ frame-transformation MQDT (4 MHz median)".to_string(),
        )
    } else if is_yb173 {
        (
            0.006,
            "173Yb (I=5/2) LS->jj->FJ & jj->FJ frame transformation with Peper/Kuroda 174Yb defects and Munch 1987 10.4917 GHz core HFS (~6 MHz)"
                .to_string(),
        )
    } else {
        (
            0.006,
            "LS -> jj -> FJ frame-transformation MQDT (6 MHz median vs Ding/Hummel spectroscopy)"
                .to_string(),
        )
    };
    let unc_cm = unc_ghz / CM_TO_GHZ;
    LevelUncertainty {
        binding_energy_cm_unc: unc_cm,
        binding_energy_ghz_unc: unc_ghz,
        rel_unc: if eb > 0.0 { unc_cm / eb } else { 0.0 },
        basis,
        caveat: None,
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
    let freq_unc = u1.binding_energy_ghz_unc.hypot(u2.binding_energy_ghz_unc);
    let wl_unc = if res.frequency_ghz > 0.0 && res.wavelength_nm.is_finite() {
        res.wavelength_nm * (freq_unc / res.frequency_ghz)
    } else {
        0.0
    };
    let rel = 0.05;
    if res.multipole == "E2" {
        TransitionUncertainty {
            frequency_ghz_unc: freq_unc,
            wavelength_nm_unc: wl_unc,
            reduced_e1_ea0_unc: None,
            reduced_e2_ea02_unc: Some(res.reduced_me_au.abs() * rel),
            omega_rabi_mhz_unc: res.omega_rabi_mhz.map(|w| w.abs() * rel),
            basis: "MQDT level quadrature + channel-weighted Numerov E2 (5%)".to_string(),
            caveat: u1.caveat.or(u2.caveat),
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

/// Uncertainty estimate for a divalent channel-weighted two-photon excitation ladder.
pub fn divalent_rabi_unc(res: &TwoPhotonResult) -> RabiUncertainty {
    let r1 = 0.02_f64;
    let r2 = 0.05_f64;
    let reff = r1.hypot(r2);
    let r_scat = (2.0 * r1).hypot(r2).hypot(0.05_f64);
    RabiUncertainty {
        omega1_mhz_unc: res.omega1_mhz.abs() * r1,
        omega2_mhz_unc: res.omega2_mhz.abs() * r2,
        omega_eff_mhz_unc: res.omega_eff_mhz.abs() * reff,
        pi_pulse_us_unc: res.pi_pulse_us.abs() * reff,
        scatter_prob_unc: res.scatter_prob_per_pi.abs() * r_scat,
        basis: "benchmarked resonance leg1 (2%) + MQDT channel-weighted leg2 (5%)".to_string(),
    }
}

/// Uncertainty estimate for a divalent or FJ hyperfine pair interaction result.
pub fn divalent_pair_ext_unc(res: &PairInteractionResult, is_fj: bool) -> PairUncertainty {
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
    PairUncertainty {
        c6_ghz_um6_unc: res.c6_ghz_um6.abs() * rel,
        blockade_radius_um_unc: res.blockade_radius_um * (rel / 6.0),
        c6_rel_unc: rel,
        c5_ghz_um5_unc: c5_unc,
        c8_ghz_um8_unc: c8_unc,
        basis: if is_fj {
            format!(
                "dense FJ MQDT pair Hamiltonian (order R^-{}, 8%; benchmarked vs Peper/Kuroda 2025)",
                res.multipole_order
            )
        } else {
            format!(
                "dense channel-weighted divalent MQDT pair Hamiltonian (order R^-{}, 6%)",
                res.multipole_order
            )
        },
        caveat,
    }
}
