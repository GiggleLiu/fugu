//! Relativistic DFCP + `j`-subshell RPA + continuum Sternheimer + Seaton R-matrix alkali atom model.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::Method;
use anyhow::{bail, Result};
use colmat::{Col, Mat, Scale};
use serde::{Deserialize, Serialize};

use crate::angular::{ck_j, spin_orbit_polar_density, wigner6j};
use crate::atoms::AtomData;
use crate::constants::StateSpec;
use crate::constants::{
    l_letter, omega_au_to_wavelength_nm, wavelength_nm_to_omega_au, A0_UM, ALPHA_FS, CM_TO_GHZ,
    C_AU, C_SI, EPS0_SI, HA_TO_CM, HA_TO_GHZ, HA_TO_MHZ, H_SI, POL_AU_TO_SI, TIME_AU_S,
};
use crate::core_df::{
    apply_rpa_dipole_to_vec, apply_rpa_quadrupole_to_vec, build_fock_exchange, default_cache_dir,
    load_or_solve_core_znet, solve_rel_rpa_core_full, RelativisticCoreData,
};
use crate::fedvr::FeDvr;
use crate::hyperfine_a::{
    hyperfine_a_for_level, hyperfine_a_qdt_scaled_for_level, stored_hyperfine, QdtHyperfineScaling,
    QdtState, WARN_EDGE_WEIGHT,
};
use crate::numerov::{
    integrate_rydberg_wf_sqrt_znet, radial_e1_rydberg_znet, radial_e2_rydberg_znet,
};

pub(crate) mod spectrum;
pub use spectrum::HydrogenSpectrum;
mod ablation;
mod polarizability;
use crate::numerics::gauss_legendre as gauss_legendre_nodes_weights;
pub use ablation::exact_hydrogen_e2_fedvr;
#[cfg(test)]
use ablation::solve_sym_tridiag;
use ablation::sturmian_second_order_r4_sum;
use polarizability::beam_intensity_ratio;
pub use polarizability::{
    compute_ground_c6_au, ponderomotive_beam_overlaps, ponderomotive_beam_overlaps_znet,
};

/// Single alkali bound level result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlkaliLevel {
    #[serde(skip)]
    pub methods: Vec<Method>,
    pub species: String,
    pub n: usize,
    pub l: usize,
    pub j: f64,
    pub energy_au: f64,
    pub binding_energy_cm: f64,
    pub binding_energy_ghz: f64,
    pub nu: f64,
    pub quantum_defect: f64,
    pub method: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hyperfine: Option<AlkaliHyperfineShift>,
}

impl AlkaliLevel {
    /// Unsigned transition frequency in GHz. Within one fine-structure level
    /// the common electronic binding cancels before rounding to GHz.
    pub fn transition_frequency_ghz(&self, other: &Self) -> f64 {
        if self.species == other.species
            && self.method == other.method
            && (self.n, self.l, self.j) == (other.n, other.l, other.j)
            && (self.hyperfine.is_some() || other.hyperfine.is_some())
        {
            let shift = |level: &Self| level.hyperfine.as_ref().map_or(0.0, |hf| hf.shift_mhz);
            (shift(self) - shift(other)).abs() / 1000.0
        } else {
            (self.binding_energy_ghz - other.binding_energy_ghz).abs()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AlkaliHyperfineShift {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    pub f: f64,
    pub a_mhz: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub b_mhz: Option<f64>,
    pub shift_mhz: f64,
    pub kind: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qdt_scaling: Option<QdtHyperfineScaling>,
}

fn magnetic_dipole_shift(a: f64, f: f64, i: f64, j: f64) -> f64 {
    0.5 * a * (f * (f + 1.0) - i * (i + 1.0) - j * (j + 1.0))
}

fn electric_quadrupole_shift(b_mhz: f64, f: f64, i: f64, j: f64) -> f64 {
    if j < 1.0 || i < 1.0 {
        return 0.0;
    }
    let k = f * (f + 1.0) - i * (i + 1.0) - j * (j + 1.0);
    b_mhz * (1.5 * k * (k + 1.0) - 2.0 * i * (i + 1.0) * j * (j + 1.0))
        / (2.0 * i * (2.0 * i - 1.0) * 2.0 * j * (2.0 * j - 1.0))
}

/// Dynamic polarizability result for either ground or Rydberg states.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolarizabilityResult {
    #[serde(skip)]
    pub methods: Vec<Method>,
    pub species: String,
    pub state: String,
    pub wavelength_nm: f64,
    pub omega_au: f64,
    pub alpha_scalar_au: f64,
    pub alpha_vector_au: f64,
    pub alpha_tensor_au: f64,
    pub alpha_core_au: f64,
    /// L1 sum of scalar channel/core response magnitudes (`sum_k |alpha_k|`), used to preserve
    /// honest cancellation-aware uncertainty estimates near tune-out zeros.
    #[serde(default)]
    pub cancellation_scale_au: f64,
    /// Minimum inverse-power detuning estimate `|E_pole - (E_0 +- omega)|` in Hartree across
    /// solved continuum Sternheimer channels, used to propagate near-pole numerical error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_pole_detuning_au: Option<f64>,
    /// Non-negative physical-frequency energy-derivative sensitivity `sum_k |d alpha_k / d omega|`
    /// (`a0^3 / Ha`) from resolvent `L^2` norms, capturing same-channel radial cancellations that
    /// cancel inside `alpha_scalar_au`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pole_sensitivity_au_per_ha: Option<f64>,
    /// Scalar polarizability uncertainty (`a0^3`) propagated from channel calibration-target
    /// energy uncertainties (e.g. out-of-domain Ritz extrapolations for F channels).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_energy_unc_au: Option<f64>,
    /// Scalar polarizability uncertainty (`a0^3`) propagated from uncalibrated model-vs-catalog
    /// pole-position offsets near unpinned higher-shell resonances.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_pole_unc_au: Option<f64>,
    /// Extrapolation or calibration-target caveat propagated from intermediate channels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_energy_caveat: Option<String>,
    pub method: String,
}

impl PolarizabilityResult {
    /// Validate that all polarizability multipoles are finite, returning an explicit diagnostic
    /// error for unresolved near-threshold/photoionization wavelengths (`NaN`) or exact undamped
    /// dipole resonance poles (`INFINITY`).
    pub fn check_finite(&self) -> Result<()> {
        if self.method == "sternheimer_rpa_unresolved_model_pole_band" {
            let detail = self.calibration_energy_caveat.as_deref().unwrap_or(
                "wavelength lies within uncalibrated higher-shell model pole-shift band",
            );
            bail!(
                "wavelength {:.9} nm lies in an unresolved higher-shell model-vs-catalog resonance band for {} {} ({detail}); detune outside the model pole-shift window",
                self.wavelength_nm,
                self.species,
                self.state
            );
        }
        if self.alpha_scalar_au.is_nan()
            || self.alpha_vector_au.is_nan()
            || self.alpha_tensor_au.is_nan()
        {
            bail!(
                "wavelength {:.9} nm falls in the unresolved near-threshold Rydberg accumulation band (nu >= 70) or photoionization continuum for {} {}",
                self.wavelength_nm,
                self.species,
                self.state
            );
        }
        if !self.alpha_scalar_au.is_finite()
            || !self.alpha_vector_au.is_finite()
            || !self.alpha_tensor_au.is_finite()
        {
            bail!(
                "wavelength {:.9} nm hits an unresolved undamped dipole resonance pole for {} {}; detune off resonance",
                self.wavelength_nm,
                self.species,
                self.state
            );
        }
        Ok(())
    }
}

/// Optical tweezer beam profile for finite-waist ponderomotive averaging.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TweezerBeam {
    /// Fundamental Gaussian tweezer `TEM00`: `I(rho, z) = I0 (w0/w(z))^2 exp(-2 rho^2 / w(z)^2)`.
    Gaussian,
    /// Hollow Laguerre-Gaussian bottle beam `LG01`: `I(rho, z) = e * I0 (w0/w(z))^2 (2 rho^2 / w(z)^2) exp(-2 rho^2 / w(z)^2)`.
    Bottle,
}

/// Finite-waist ponderomotive dynamic polarizability and trap-depth result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TweezerPolarizabilityResult {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    pub species: String,
    pub state: String,
    pub mj: f64,
    pub wavelength_nm: f64,
    pub waist_um: f64,
    pub rayleigh_range_um: f64,
    pub beam: TweezerBeam,
    pub point_dipole_alpha_au: f64,
    /// Propagated 1-sigma valence uncertainty (`a0^3`) of the underlying atomic polarizability
    /// (excluding core RPA uncertainty so `tweezer_pol_unc` weights valence by `eta_pond` and
    /// core by `f_core` without double-counting).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_dipole_valence_au_unc: Option<f64>,
    /// Propagated 1-sigma core RPA uncertainty (`a0^3`) of the underlying atomic polarizability,
    /// weighted by the core intensity factor `f_core` (`0` at a bottle-beam center).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_dipole_core_au_unc: Option<f64>,
    /// Pole-proximity status propagated from the underlying atomic point-dipole polarizability.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_dipole_pole_proximity: Option<crate::uncertainty::PoleProximityStatus>,
    /// Diagnostic caveat propagated from the underlying atomic polarizability (e.g. near-pole warning).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_dipole_caveat: Option<String>,
    pub alpha_core_au: f64,
    pub eta_pond_center: f64,
    pub eta_pond_ring: f64,
    pub alpha_eff_center_au: f64,
    pub alpha_eff_ring_au: f64,
    pub trap_character: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_mw: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shift_center_mhz: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub trap_depth_mhz: Option<f64>,
}

/// Tune-out wavelength result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TuneOutResult {
    #[serde(default, rename = "method")]
    pub methods: Vec<Method>,
    #[serde(default)]
    pub field_methods: BTreeMap<String, Vec<Method>>,
    pub species: String,
    pub state: String,
    pub wavelength_nm: f64,
    pub d1_wavelength_nm: f64,
    pub d2_wavelength_nm: f64,
    pub alpha_core_at_tuneout_au: f64,
}

/// Calibrated FE-DVR `f`-channel Hamiltonian, DFCP core-polarization radius `rho`, exact
/// Hellmann-Feynman operator `dH_f / d(e_target)` (including both `V_pol` and the ZORA kinetic
/// mass-factor dependence when `rho` was bracket-calibrated), and lowest valence eigenvector `psi_min`.
#[derive(Debug, Clone)]
pub(super) struct FChannelCacheEntry {
    pub h: Mat<f64>,
    pub rho: f64,
    pub dh_det: Option<Mat<f64>>,
    pub psi_min: Vec<f64>,
}

/// Lazily initialized calibrated `f`-channel (`l = 3`) Hamiltonians cached across wavelength scans
/// so callers that never request `D`-state polarizability pay zero cost.
#[derive(Debug, Default)]
struct CachedFChannels(OnceLock<BTreeMap<i32, FChannelCacheEntry>>);

impl Clone for CachedFChannels {
    fn clone(&self) -> Self {
        let out = OnceLock::new();
        if let Some(map) = self.0.get() {
            let _ = out.set(map.clone());
        }
        Self(out)
    }
}

/// Complete alkali-metal solver combining ab initio ZORA frozen-core Dirac-Fock,
/// relativistic `j`-subshell RPA, continuum Sternheimer response, and calibrated spectroscopy.
#[derive(Debug, Clone)]
pub struct AlkaliAtom {
    pub data: AtomData,
    pub grid: FeDvr,
    pub g_k: Vec<Mat<f64>>,
    pub core: RelativisticCoreData,
    cache_dir: Option<PathBuf>,
    /// Calibrated smooth core-polarization cutoff radii `rho` for low `(l, j)` channels.
    rho_by_lj: BTreeMap<(usize, i32), f64>,
    /// Precomputed low-lying FE-DVR eigenspectra `(evals, evecs)` for `(l, kappa)` channels.
    low_spec: BTreeMap<(usize, i32), (Vec<f64>, Mat<f64>)>,
    /// Precomputed channel Hamiltonians for continuum Sternheimer solves.
    h_by_lj: BTreeMap<(usize, i32), Mat<f64>>,
    /// Pure ZORA Dirac-Fock channel Hamiltonians (`T_ZORA + V_nuc + V_dir + K_ex`) for C^1 Rydberg matching.
    h_df_by_lj: BTreeMap<(usize, i32), Mat<f64>>,
    /// Local DFCP core-polarization seed radii `rho` calibrated to `n_base` for C^1 Rydberg matching.
    rho_dfcp_by_lj: BTreeMap<(usize, i32), f64>,
    /// Lazily cached calibrated `f`-channel (`l = 3`) Hamiltonians for `D`-state polarizability.
    f_spec: CachedFChannels,
    /// Whether spectroscopic low-`n` anchors calibrate `lambda_l`, fine-structure shifts, and `level()`.
    calibrate_brueckner: bool,
}

use crate::angular::kappa_from_lj as kappa_for;

/// Limits of the one-electron spectroscopic energy model.
pub const POINT_DIRAC_LIMITS: &str =
    "Reduced mass only. Further recoil, finite nuclear size and QED are omitted. Model uncertainty is unquantified.";

/// Point-Coulomb Dirac binding energy (cm⁻¹) for one-electron spectroscopy.
/// The isotope Rydberg supplies the reduced mass once. This omits further
/// recoil, finite nuclear size, hyperfine and radiative shifts. It does not
/// change the nonrelativistic Coulomb spectrum used for response calculations.
pub fn point_dirac_binding_cm(data: &AtomData, state: &StateSpec) -> Result<f64> {
    if !data.is_one_valence() || data.atomic_number() != data.z_net {
        bail!("point-Coulomb levels require exactly one electron");
    }
    if state.f.is_some() {
        bail!("point-Coulomb levels omit hyperfine structure; specify a state without F");
    }
    if state.n <= state.l
        || state.s != 0.5
        || state.j < 0.5
        || (state.j - state.l as f64).abs() != 0.5
    {
        bail!("one-electron levels require n > l and j = l ± 1/2");
    }
    let energy = crate::constants::exact_dirac_hydrogen_energy_au(
        data.z_net_f(),
        state.n,
        kappa_for(state.l, state.j),
    );
    let binding = -energy * data.hartree_mu_cm();
    if !binding.is_finite() || binding <= 0.0 {
        bail!("invalid binding energy for the supplied charge and isotope Rydberg");
    }
    Ok(binding)
}

/// Reduced-mass point-Coulomb Dirac level for one-electron spectroscopy,
/// adding the signed hyperfine shift on top of the same electronic energy when `state.f` is set.
pub fn point_dirac_level(
    data: &AtomData,
    state: &StateSpec,
    cache_dir: Option<&Path>,
) -> Result<AlkaliLevel> {
    HydrogenSpectrum::PointDirac.level(data, state, cache_dir)
}

fn apply_hyperfine_shift(
    data: &AtomData,
    cache_dir: Option<&Path>,
    state: &StateSpec,
    level: &mut AlkaliLevel,
) -> Result<()> {
    let Some(f) = state.f else { return Ok(()) };
    let nucleus = data
        .nuclear_record()
        .ok_or_else(|| anyhow::anyhow!("no evaluated nuclear spin for {}", data.species))?;
    let i = nucleus.spin.value;
    state.check_hyperfine_f(i, false)?;
    let (a_mhz, b_mhz, a_methods, source, kind, qdt_scaling) = if let Some(stored) =
        stored_hyperfine(data, state, nucleus)
    {
        (stored.a_mhz, None, stored.methods.to_vec(), stored.source, stored.kind, None)
    } else {
        let mut fine = state.clone();
        fine.f = None;
        let fine_label = fine.display_label();
        let direct = hyperfine_a_for_level(&data.species, &fine_label, cache_dir);
        // For bare-nucleus hydrogenic atoms (no core, exact analytic ν = n and dν/dn = 1),
        // scale diffuse or out-of-box states from a cleanly localized anchor in the same (l, j) channel.
        let is_hydrogenic = data.atomic_number() == data.z_net;
        let hydrogenic_anchor_n = (state.l + 1).max(3);
        let needs_hydrogenic_scale = is_hydrogenic
            && state.n > hydrogenic_anchor_n
            && match &direct {
                Ok(res) => res.box_edge_weight > WARN_EDGE_WEIGHT,
                Err(_) => true,
            };
        let result = if needs_hydrogenic_scale {
            let mut anchor = fine.clone();
            anchor.n = hydrogenic_anchor_n;
            hyperfine_a_qdt_scaled_for_level(
                &data.species,
                &fine_label,
                &anchor.display_label(),
                QdtState { nu: hydrogenic_anchor_n as f64, dnu_dn: 1.0 },
                QdtState { nu: state.n as f64, dnu_dn: 1.0 },
                Method::HydrogenAnalytic,
                cache_dir,
            )
            .or(direct)
        } else {
            direct
        }
        .map_err(|reason| {
            anyhow::anyhow!("no hyperfine constant for this state; give the state without F for the centre of gravity ({reason})")
        })?;
        if state.j >= 1.0 && i >= 1.0 && result.b_mhz.is_none() {
            bail!(
                "F-resolved energy requires the quadrupole constant B ({})",
                result.b_reason.as_deref().unwrap_or("unavailable")
            );
        }
        let base_source =
            result.methods.iter().map(|m| m.display_name()).collect::<Vec<_>>().join(" + ");
        let (source, kind) = if let Some(qdt) = &result.qdt_scaling {
            (
                format!("{base_source} (scaled from {} anchor)", qdt.anchor_state),
                "scaled from anchor",
            )
        } else {
            (base_source, "calculated")
        };
        (result.a_mhz, result.b_mhz, result.methods, source, kind, result.qdt_scaling)
    };
    let mut hfs_methods = a_methods;
    Method::extend(&mut hfs_methods, [Method::AngularAlgebra]);
    Method::extend(&mut level.methods, hfs_methods.iter().copied());
    let shift_mhz = magnetic_dipole_shift(a_mhz, f, i, state.j)
        + b_mhz.map_or(0.0, |b| electric_quadrupole_shift(b, f, i, state.j));
    level.energy_au += shift_mhz / HA_TO_MHZ;
    if !level.energy_au.is_finite() || level.energy_au >= 0.0 {
        bail!("F={f} is unbound after the hyperfine shift");
    }
    level.binding_energy_cm = -level.energy_au * HA_TO_CM;
    level.binding_energy_ghz -= shift_mhz / 1000.0;
    level.nu = data.z_net_f() * (data.r_mu_cm.value / level.binding_energy_cm).sqrt();
    level.quantum_defect = level.n as f64 - level.nu;
    level.hyperfine = Some(AlkaliHyperfineShift {
        methods: hfs_methods,
        f,
        a_mhz,
        b_mhz,
        shift_mhz,
        kind: kind.into(),
        source,
        qdt_scaling,
    });
    Ok(())
}

fn polarizability_channels(
    data: &AtomData,
    window: std::ops::RangeInclusive<usize>,
    l: usize,
    j: f64,
) -> impl Iterator<Item = (usize, f64, std::ops::RangeInclusive<usize>)> + '_ {
    [l.checked_sub(1), l.checked_add(1)].into_iter().flatten().flat_map(move |lp| {
        // Each dipole-allowed partial wave has its own lowest valence level.
        let levels = data.n_base(lp).max(*window.start())..=*window.end();
        [lp as f64 - 0.5, lp as f64 + 0.5]
            .into_iter()
            .filter(move |&jp| jp > 0.0 && (jp - j).abs() <= 1.0 + 1.0e-9)
            .map(move |jp| (lp, jp, levels.clone()))
    })
}

fn vector_polarizability_weight(j: f64, jp: f64) -> f64 {
    let phase = if ((j + jp + 1.0).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    phase * (6.0 * j / ((j + 1.0) * (2.0 * j + 1.0))).sqrt() * wigner6j(1.0, 1.0, 1.0, j, j, jp)
}

// Scalar and vector parts of one E1 line. Both branches use the same
// stretched-state convention as the ground-state Sternheimer response.
fn dipole_response(
    j: f64,
    vector_weight: f64,
    de: f64,
    d2: f64,
    omega: f64,
    subtract: bool,
) -> (f64, f64) {
    let denom = de * de - omega * omega;
    let scalar_weight = 2.0 / (3.0 * (2.0 * j + 1.0));
    if subtract {
        // The oscillator strength sum restores -1/omega² once per scalar sum.
        // For the vector part, de²/(omega*denom) = omega/denom + 1/omega.
        // The added term cancels in a complete sum by dipole commutation.
        (
            scalar_weight * (de.powi(3) * d2) / (omega * omega * denom),
            vector_weight * (de * de * d2) / (omega * denom),
        )
    } else {
        (scalar_weight * (de * d2) / denom, vector_weight * (omega * d2) / denom)
    }
}

pub(crate) fn e2_rate(omega: f64, j_upper: f64, q_red: f64) -> f64 {
    if omega < 1.0e-12 {
        return 0.0;
    }
    (omega.powi(5) * (q_red * q_red)) / (15.0 * C_AU.powi(5) * (2.0 * j_upper + 1.0) * TIME_AU_S)
}

fn tensor_polarizability_weight(j: f64, jp: f64) -> f64 {
    // Mitroy, Safronova & Clark, J. Phys. B 43, 202001 (2010), Eqs. (14), (23).
    // Robertson et al., Comput. Phys. Commun. 261, 107814 (2021), Eq. (16).
    // alpha_2 = C(J) sum (-1)^(J+J') {1 1 2; J J J'} |D|^2 Δ/(Δ^2 - ω^2).
    // C(J) = sqrt(40 J (2J-1) / [3 (J+1) (2J+1) (2J+3)]).
    // Δ = E' - E, and D is the reduced E1 matrix element.
    let prefactor =
        (40.0 * j * (2.0 * j - 1.0) / (3.0 * (j + 1.0) * (2.0 * j + 1.0) * (2.0 * j + 3.0))).sqrt();
    let phase = if ((j + jp).round() as i32).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    phase * prefactor * wigner6j(1.0, 1.0, 2.0, j, j, jp)
}

fn rho_seed_for_z(z: u32) -> f64 {
    match z {
        0..=6 => 1.05,
        7..=14 => 1.60,
        15..=26 => 2.35,
        27..=46 => 2.65,
        47..=70 => 3.15,
        _ => 3.40,
    }
}

impl AlkaliAtom {
    /// Build a complete alkali solver using the default disk cache (`~/.cache/fugu`).
    pub fn new(data: AtomData) -> Result<Self> {
        let cache = default_cache_dir();
        Self::new_with_options(data, cache.as_deref(), true)
    }

    /// Build a pure ab initio (unscaled `lambda_l = 1`, zero fine-structure shift, zero empirical
    /// energy anchor lookup) one-valence solver for direct comparison against calibrated `AlkaliAtom::new`.
    pub fn new_unscaled(data: AtomData) -> Result<Self> {
        let cache = default_cache_dir();
        Self::new_with_options(data, cache.as_deref(), false)
    }

    /// Build a complete one-valence (alkali or singly charged alkali-like ion) solver with an explicit optional cache directory.
    pub fn new_with_cache(data: AtomData, cache_dir: Option<&Path>) -> Result<Self> {
        Self::new_with_options(data, cache_dir, true)
    }

    /// Build a one-valence solver with explicit cache directory and Brueckner calibration mode.
    pub fn new_with_options(
        data: AtomData,
        cache_dir: Option<&Path>,
        calibrate_brueckner: bool,
    ) -> Result<Self> {
        if !data.is_one_valence() {
            bail!("species {} is not a one-valence alkali or alkali-like ion", data.species);
        }
        // Compact 180-node FE-DVR grid spanning [0, 55 a0]: resolves the core to 0.002 a0
        // and contains low-lying s, p, d valence states and continuum Sternheimer response cleanly.
        let edges = FeDvr::graded_edges(55.0, 12, 10, 0.003, 6.0, 1.35);
        let grid = FeDvr::new(edges, 8, true);
        let g_k = grid.build_poisson_kernels(6);
        let core = load_or_solve_core_znet(
            data.atomic_number(),
            data.z_net.max(1),
            &grid,
            &g_k,
            cache_dir,
        )?;

        let mut atom = Self {
            data,
            grid,
            g_k,
            core,
            cache_dir: cache_dir.map(Path::to_path_buf),
            rho_by_lj: BTreeMap::new(),
            low_spec: BTreeMap::new(),
            h_by_lj: BTreeMap::new(),
            h_df_by_lj: BTreeMap::new(),
            rho_dfcp_by_lj: BTreeMap::new(),
            f_spec: CachedFChannels::default(),
            calibrate_brueckner,
        };
        atom.calibrate_low_channels();
        Ok(atom)
    }

    /// Construct a calibrated one-valence solver directly from a precomputed serialized
    /// [`RelativisticCoreData`] JSON string (used by browser WebAssembly to skip the
    /// multi-second first-time ZORA Dirac-Fock + GW Brueckner core solve).
    pub fn from_core_json(data: AtomData, core_json: &str) -> Result<Self> {
        if !data.is_one_valence() {
            bail!("species {} is not a one-valence alkali or alkali-like ion", data.species);
        }
        let edges = FeDvr::graded_edges(55.0, 12, 10, 0.003, 6.0, 1.35);
        let grid = FeDvr::new(edges, 8, true);
        let g_k = grid.build_poisson_kernels(6);
        let core: RelativisticCoreData = serde_json::from_str(core_json)?;
        let z_net = data.z_net.max(1);
        if core.z != data.atomic_number()
            || core.z_net != z_net
            || core.n_grid != grid.n()
            || (core.r_max - grid.r_max).abs() >= 1.0e-6
        {
            bail!(
                "precomputed core mismatch for {} (expected Z={} z_net={} n={} r_max={:.0}, got Z={} z_net={} n={} r_max={:.0})",
                data.species,
                data.atomic_number(),
                z_net,
                grid.n(),
                grid.r_max,
                core.z,
                core.z_net,
                core.n_grid,
                core.r_max
            );
        }
        let mut atom = Self {
            data,
            grid,
            g_k,
            core,
            cache_dir: None,
            rho_by_lj: BTreeMap::new(),
            low_spec: BTreeMap::new(),
            h_by_lj: BTreeMap::new(),
            h_df_by_lj: BTreeMap::new(),
            rho_dfcp_by_lj: BTreeMap::new(),
            f_spec: CachedFChannels::default(),
            calibrate_brueckner: true,
        };
        atom.calibrate_low_channels();
        Ok(atom)
    }

    pub(super) fn v_pol_params(&self) -> (f64, f64) {
        if self.core.orbitals.is_empty() {
            return (0.0, 0.0);
        }
        let ad = self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value);
        let aq_base = if self.data.alpha_q_core_au.value > 0.0 {
            self.data.alpha_q_core_au.value
        } else {
            self.core.alpha_q_rpa_0
        };
        let aq_eff = (aq_base - 6.0 * self.core.beta_rpa_0).max(0.0);
        (ad, aq_eff)
    }

    fn v_pol(&self, r: &[f64], rho: f64, l: usize) -> Vec<f64> {
        if self.core.orbitals.is_empty() {
            return vec![0.0; r.len()];
        }
        let (ad, aq_eff) = self.v_pol_params();
        let p_pow = if l <= 1 { 5.5 } else { 4.0 };
        r.iter()
            .map(|&ri| {
                let x = ri / rho;
                let cut_d = 1.0 - (-x.powf(p_pow)).exp();
                // Regularize the r^-6 quadrupole term with >= r^6 cutoff so it never introduces
                // an unphysical -C/r^2 singularity at the origin (critical for heavy ions' f waves).
                let cut_q = 1.0 - (-x.powi(6)).exp();
                let r2 = ri * ri;
                let r4 = r2 * r2;
                -0.5 * ad * cut_d / r4 - 0.5 * aq_eff * cut_q / (r4 * r2)
            })
            .collect()
    }

    /// Build the relativistic ZORA Dirac-Fock channel Hamiltonian (without correlation) on the FE-DVR grid.
    pub fn build_df_channel_hamiltonian(&self, l: usize, j: f64) -> Mat<f64> {
        let n = self.grid.n();
        let zf = self.data.atomic_number() as f64;
        if self.data.atomic_number() == 1 && self.core.orbitals.is_empty() {
            let mut h = self.grid.t_kin.clone();
            let ll = (l * (l + 1)) as f64;
            for i in 0..n {
                let r = self.grid.r[i];
                h[(i, i)] += -zf / r + 0.5 * ll / (r * r);
            }
            return h;
        }
        let v_loc: Vec<f64> =
            self.grid.r.iter().enumerate().map(|(i, &r)| -zf / r + self.core.v_dir[i]).collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);
        let kap = kappa_for(l, j);
        let mut h = self.grid.build_zora_t(kap, &m_r);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(l, j, &self.core.orbitals, &self.g_k);
        h
    }

    /// Build the relativistic ZORA DFCP channel Hamiltonian on the FE-DVR grid for `(l, j)`.
    /// For bare-nucleus hydrogen (`Z = 1`, zero core electrons), uses the exact non-relativistic
    /// Coulomb operator so continuum Sternheimer matches exact `alpha_0(1S) = 4.50000000 a0^3`.
    pub fn build_channel_hamiltonian(&self, l: usize, j: f64, rho: f64) -> Mat<f64> {
        let n = self.grid.n();
        let zf = self.data.atomic_number() as f64;
        if self.data.atomic_number() == 1 && self.core.orbitals.is_empty() {
            return self.build_df_channel_hamiltonian(l, j);
        }
        let v_pol = self.v_pol(&self.grid.r, rho, l);
        let v_loc: Vec<f64> = self
            .grid
            .r
            .iter()
            .enumerate()
            .map(|(i, &r)| -zf / r + self.core.v_dir[i] + v_pol[i])
            .collect();
        let m_r = FeDvr::zora_mass_factor(&v_loc);
        let kap = kappa_for(l, j);
        let mut h = self.grid.build_zora_t(kap, &m_r);
        for i in 0..n {
            h[(i, i)] += v_loc[i];
        }
        h += build_fock_exchange(l, j, &self.core.orbitals, &self.g_k);
        h
    }

    pub(super) fn calibrate_dfcp_rho(
        &self,
        l: usize,
        j: f64,
        e_target: f64,
        rho_fallback: f64,
    ) -> f64 {
        if self.core.orbitals.is_empty() {
            return rho_fallback;
        }
        let n = self.grid.n();
        let zf = self.data.atomic_number() as f64;
        let kap = kappa_for(l, j);
        let n_core_l = crate::constants::core_shells_by_l_znet(
            self.data.atomic_number(),
            self.data.z_net.max(1),
            l,
        );
        // Exchange is independent of the local polarization cutoff `rho`: build once.
        let k_ex = build_fock_exchange(l, j, &self.core.orbitals, &self.g_k);
        let f = |rh: f64| -> f64 {
            let v_pol = self.v_pol(&self.grid.r, rh, l);
            let v_loc: Vec<f64> = self
                .grid
                .r
                .iter()
                .enumerate()
                .map(|(i, &r)| -zf / r + self.core.v_dir[i] + v_pol[i])
                .collect();
            let m_r = FeDvr::zora_mass_factor(&v_loc);
            let mut h = self.grid.build_zora_t(kap, &m_r);
            for i in 0..n {
                h[(i, i)] += v_loc[i];
            }
            h += &k_ex;
            let vals = crate::linalg::symmetric_eigenvalues(&h);
            vals[n_core_l.min(vals.len() - 1)] - e_target
        };
        let mut a = 0.25f64;
        let mut b = 6.0f64;
        let mut fa = f(a);
        let fb = f(b);
        if fa * fb <= 0.0 {
            for _ in 0..56 {
                let m = 0.5 * (a + b);
                let fm = f(m);
                if fm.abs() < 1.0e-14 || (b - a).abs() < 1.0e-14 {
                    a = m;
                    b = m;
                    break;
                }
                if fa * fm <= 0.0 {
                    b = m;
                } else {
                    a = m;
                    fa = fm;
                }
            }
            0.5 * (a + b)
        } else {
            rho_fallback
        }
    }

    /// Close any residual Bloch-boundary or bisection shift on the lowest calibrated valence
    /// eigenstate of channel `(l, j)` (`l <= 3`) so the open-boundary Bloch-Whittaker Hamiltonian
    /// pins `E_bloch(n_base(l), l, j)` to `e_target` (< 1e-14 Ha) while staying strictly orthogonal
    /// (`1e-16`) to all core and higher-n eigenstates of `h`.
    pub(super) fn close_bloch_channel_energy(
        &self,
        h: &mut Mat<f64>,
        l: usize,
        j: f64,
        e_target: f64,
        vpol_rho: Option<f64>,
    ) -> (Vec<f64>, Mat<f64>) {
        let (mut evals, mut evecs) = crate::linalg::symmetric_eigen(h);
        let n0 = self.data.n_base(l);
        let Some(idx0) = n0.checked_sub(l + 1) else {
            return (evals, evecs);
        };
        if idx0 >= evals.len() {
            return (evals, evecs);
        }
        let n_grid = self.grid.n();
        let kap = kappa_for(l, j);
        let z_net_f = self.data.z_net_f();
        let zf = self.data.atomic_number() as f64;
        let extra = polarizability::outer_extension_edges(e_target, z_net_f, self.grid.r_max);
        let (ad_pol, aq_pol) = self.v_pol_params();
        let (ad_out, aq_out) = if vpol_rho.is_some() { (ad_pol, aq_pol) } else { (0.0, 0.0) };
        for _ in 0..5 {
            let psi0_in = crate::linalg::mat_col_as_slice(&evecs, idx0);
            let (grid_ext, h_free, w_b, m_b) = self.grid.extend_hamiltonian_outer(
                h,
                &extra,
                false,
                Some(kap),
                |r| {
                    let v_p = vpol_rho.map(|rho| self.v_pol(&[r], rho, l)[0]).unwrap_or(0.0);
                    -z_net_f / r + v_p
                },
                |ik, r| {
                    let v_coul = if let Some(idx) = ik {
                        -zf / r + self.core.v_dir[idx]
                    } else {
                        -z_net_f / r
                    };
                    let v_p = vpol_rho.map(|rho| self.v_pol(&[r], rho, l)[0]).unwrap_or(0.0);
                    v_coul + v_p
                },
            );
            let kap_r = (kap as f64) / grid_ext.r_max;
            let e_inf = match polarizability::refine_bloch_bound_state(
                &h_free,
                w_b,
                m_b,
                kap_r,
                l,
                grid_ext.r_max,
                ad_out,
                aq_out,
                z_net_f,
                evals[idx0],
                psi0_in,
            ) {
                Some((e_ref, _)) => e_ref,
                None => evals[idx0],
            };
            let de = e_target - e_inf;
            if de.abs() <= 1.0e-14 {
                break;
            }
            for col in 0..n_grid {
                let dc = de * psi0_in[col];
                for row in 0..n_grid {
                    h[(row, col)] += psi0_in[row] * dc;
                }
            }
            let (ev_next, ec_next) = crate::linalg::symmetric_eigen(h);
            evals = ev_next;
            evecs = ec_next;
        }
        (evals, evecs)
    }

    fn calibrate_low_channels(&mut self) {
        let z = self.data.atomic_number();
        let z_net = self.data.z_net.max(1);
        let rho0 = if z_net > 1 { 0.75 * rho_seed_for_z(z) } else { rho_seed_for_z(z) };
        let h_cm = self.data.hartree_mu_cm();
        let n_grid = self.grid.n();

        let targets = [(0usize, 0.5f64), (1, 0.5), (1, 1.5), (2, 1.5), (2, 2.5)];
        // Precompute spin-orbit-averaged Brueckner scale `lambda_l` for l = 1, 2 so fine-structure
        // ZORA residuals (~5-15 cm^-1) are absorbed as a pure relativistic energy shift rather than
        // distorting the p1/2 vs p3/2 radial wavefunction ratio (which governs D2/D1 tune-out!).
        let mut lam_by_l: BTreeMap<usize, f64> = BTreeMap::new();
        if self.calibrate_brueckner {
            for l_grp in [1usize, 2usize] {
                let j_lo = l_grp as f64 - 0.5;
                let j_hi = l_grp as f64 + 0.5;
                let k_lo = kappa_for(l_grp, j_lo);
                let k_hi = kappa_for(l_grp, j_hi);
                let n0 = self.data.n_base(l_grp);
                let lbl_lo = format!("{}{}{}/2", n0, l_letter(l_grp), (2.0 * j_lo).round() as i32);
                let lbl_hi = format!("{}{}{}/2", n0, l_letter(l_grp), (2.0 * j_hi).round() as i32);
                let et_lo = self
                    .data
                    .quantum_defects
                    .as_ref()
                    .and_then(|qd| qd.low_n_anchors.get(&lbl_lo))
                    .map(|(eb_cm, _)| -eb_cm / h_cm);
                let et_hi = self
                    .data
                    .quantum_defects
                    .as_ref()
                    .and_then(|qd| qd.low_n_anchors.get(&lbl_hi))
                    .map(|(eb_cm, _)| -eb_cm / h_cm);
                if let (Some(elo), Some(ehi), Some(b_lo), Some(b_hi)) = (
                    et_lo,
                    et_hi,
                    self.core.brueckner.iter().find(|b| b.l == l_grp && b.kappa == k_lo),
                    self.core.brueckner.iter().find(|b| b.l == l_grp && b.kappa == k_hi),
                ) {
                    let w_lo = 2.0 * j_lo + 1.0;
                    let w_hi = 2.0 * j_hi + 1.0;
                    let e_cog_t = (w_lo * elo + w_hi * ehi) / (w_lo + w_hi);
                    let h_df_lo = self.build_df_channel_hamiltonian(l_grp, j_lo);
                    let h_df_hi = self.build_df_channel_hamiltonian(l_grp, j_hi);
                    let v_lo = crate::linalg::mat_from_col_slice(n_grid, b_lo.m_act, &b_lo.v_act);
                    let s_lo =
                        crate::linalg::mat_from_col_slice(b_lo.m_act, b_lo.m_act, &b_lo.sigma_act);
                    let hd_lo =
                        crate::linalg::matmul_tr_a(&v_lo, &crate::linalg::matmul(&h_df_lo, &v_lo));
                    let v_hi = crate::linalg::mat_from_col_slice(n_grid, b_hi.m_act, &b_hi.v_act);
                    let s_hi =
                        crate::linalg::mat_from_col_slice(b_hi.m_act, b_hi.m_act, &b_hi.sigma_act);
                    let hd_hi =
                        crate::linalg::matmul_tr_a(&v_hi, &crate::linalg::matmul(&h_df_hi, &v_hi));
                    let cog_of = |lam: f64| -> f64 {
                        let mut m1 = hd_lo.clone();
                        m1 += Scale(lam) * &s_lo;
                        let e1 = crate::linalg::symmetric_eigenvalues(&m1)[0];
                        let mut m2 = hd_hi.clone();
                        m2 += Scale(lam) * &s_hi;
                        let e2 = crate::linalg::symmetric_eigenvalues(&m2)[0];
                        (w_lo * e1 + w_hi * e2) / (w_lo + w_hi)
                    };
                    let mut a = 0.25_f64;
                    let mut b = 1.85_f64;
                    let mut fa = cog_of(a) - e_cog_t;
                    let fb = cog_of(b) - e_cog_t;
                    if fa * fb <= 0.0 {
                        for _ in 0..56 {
                            let m = 0.5 * (a + b);
                            let fm = cog_of(m) - e_cog_t;
                            if fm.abs() < 1.0e-14 || (b - a).abs() < 1.0e-14 {
                                a = m;
                                b = m;
                                break;
                            }
                            if fa * fm <= 0.0 {
                                b = m;
                            } else {
                                a = m;
                                fa = fm;
                            }
                        }
                        lam_by_l.insert(l_grp, 0.5 * (a + b));
                    }
                }
            }
        }

        for (l, j) in targets {
            let kap = kappa_for(l, j);
            let n0 = self.data.n_base(l);
            let key_lbl = format!("{}{}{}/2", n0, l_letter(l), (2.0 * j).round() as i32);
            let e_target = if self.calibrate_brueckner {
                self.data
                    .quantum_defects
                    .as_ref()
                    .and_then(|qd| qd.low_n_anchors.get(&key_lbl))
                    .map(|(eb_cm, _)| -eb_cm / h_cm)
            } else {
                None
            };

            // Always cache the pure local-exchange ZORA DF Hamiltonian for exact C^1 Rydberg bridge matching
            let h_df_base = self.build_df_channel_hamiltonian(l, j);
            self.h_df_by_lj.insert((l, kap), h_df_base.clone());
            self.rho_dfcp_by_lj.insert((l, kap), rho0);

            // Prefer ab initio nonlocal Brueckner correlation operator `H_DF + lambda * Sigma_1`
            // whenever Brueckner channels are available (all atoms/ions with a closed-shell core).
            let mut h = if let Some(bch) =
                self.core.brueckner.iter().find(|b| b.l == l && b.kappa == kap)
            {
                let h_df = h_df_base;
                let m_act = bch.m_act;
                let v_act = crate::linalg::mat_from_col_slice(n_grid, m_act, &bch.v_act);
                let sig_act = crate::linalg::mat_from_col_slice(m_act, m_act, &bch.sigma_act);
                let h_df_act =
                    crate::linalg::matmul_tr_a(&v_act, &crate::linalg::matmul(&h_df, &v_act));
                let lowest_act = |lam: f64| -> f64 {
                    let mut hm = h_df_act.clone();
                    hm += Scale(lam) * &sig_act;
                    crate::linalg::symmetric_eigenvalues(&hm)[0]
                };
                let (lam_use, e_fs_shift) = if let Some(&lam_shared) = lam_by_l.get(&l) {
                    let e_pred = lowest_act(lam_shared);
                    let shift = e_target.map(|et| et - e_pred).unwrap_or(0.0);
                    (lam_shared, shift)
                } else if let Some(et) = e_target {
                    let mut a = 0.25_f64;
                    let mut b = 1.85_f64;
                    let mut fa = lowest_act(a) - et;
                    let fb = lowest_act(b) - et;
                    let lam = if fa * fb <= 0.0 {
                        for _ in 0..56 {
                            let m = 0.5 * (a + b);
                            let fm = lowest_act(m) - et;
                            if fm.abs() < 1.0e-14 || (b - a).abs() < 1.0e-14 {
                                a = m;
                                b = m;
                                break;
                            }
                            if fa * fm <= 0.0 {
                                b = m;
                            } else {
                                a = m;
                                fa = fm;
                            }
                        }
                        0.5 * (a + b)
                    } else {
                        1.0
                    };
                    (lam, 0.0)
                } else {
                    (1.0, 0.0)
                };
                self.rho_by_lj.insert((l, kap), lam_use);
                let sig_scaled = Scale(lam_use) * &sig_act;
                let sig_grid =
                    crate::linalg::matmul_tr_b(&crate::linalg::matmul(&v_act, &sig_scaled), &v_act);
                let mut h_tot = h_df + crate::linalg::symmetrize(&sig_grid);
                if e_fs_shift != 0.0 {
                    // Apply tiny fine-structure residual only to the lowest valence eigenstate
                    // so exact D1/D2 transition poles are preserved without shifting higher n or continuum.
                    let mut hm = h_df_act;
                    hm += Scale(lam_use) * &sig_act;
                    let (_, eig0_vecs) = crate::linalg::symmetric_eigen(&hm);
                    let psi_min = crate::linalg::matvec(&v_act, &eig0_vecs.col(0).to_owned());
                    for col in 0..n_grid {
                        for row in 0..n_grid {
                            h_tot[(row, col)] += e_fs_shift * psi_min[row] * psi_min[col];
                        }
                    }
                }
                h_tot
            } else {
                let rho_cal = match e_target {
                    Some(et) => self.calibrate_dfcp_rho(l, j, et, rho0),
                    None => rho0,
                };
                self.rho_by_lj.insert((l, kap), rho_cal);
                self.rho_dfcp_by_lj.insert((l, kap), rho_cal);
                self.build_channel_hamiltonian(l, j, rho_cal)
            };

            let (evals, mut evecs) = if self.calibrate_brueckner && !self.core.orbitals.is_empty() {
                if let Some(et) = e_target {
                    let has_brueckner =
                        self.core.brueckner.iter().any(|b| b.l == l && b.kappa == kap);
                    let vpol_rho =
                        if has_brueckner { None } else { self.rho_by_lj.get(&(l, kap)).copied() };
                    self.close_bloch_channel_energy(&mut h, l, j, et, vpol_rho)
                } else {
                    crate::linalg::symmetric_eigen(&h)
                }
            } else {
                crate::linalg::symmetric_eigen(&h)
            };
            for col_new in 0..n_grid {
                let mut vec = evecs.col(col_new).to_owned();
                let flip = vec.iter().rev().find(|&&v| v.abs() > 1.0e-3).is_some_and(|&v| v < 0.0);
                if flip {
                    vec = -vec;
                }
                evecs.col_mut(col_new).copy_from(&vec);
            }
            self.h_by_lj.insert((l, kap), h);
            self.low_spec.insert((l, kap), (evals, evecs));
        }
    }

    /// Predict energy in standard Hartree atomic units (`-eb_cm / (2 * R_inf)`) for `(n, l, j)`.
    /// Preserves exact isotope reduced-mass scaling (`R_mu / R_inf`) when converted via `HA_TO_GHZ` / `HA_TO_MHZ`.
    pub fn energy_au(&self, n: usize, l: usize, j: f64) -> f64 {
        -self.binding_energy_cm(n, l, j) / HA_TO_CM
    }

    /// Predict binding energy in `cm^-1` for `(n, l, j)`.
    ///
    /// Uses exact published anchors for low-`n` levels, exact self-consistent Ritz defects for
    /// calibrated `(l <= 3)` Rydberg series, and zero-shot ab initio non-adiabatic core-polarization
    /// plus Dirac fine structure for unseen high-`l` (`l >= 4` or uncalibrated `F` states).
    pub fn binding_energy_cm(&self, n: usize, l: usize, j: f64) -> f64 {
        self.level(n, l, j).binding_energy_cm
    }

    /// Resolve F when the magnetic-dipole interaction suffices.
    pub fn level_resolved(&self, state: &StateSpec, ab_initio: bool) -> Result<AlkaliLevel> {
        let mut level = if ab_initio {
            self.level_ab_initio_dfcp(state.n, state.l, state.j)
        } else {
            self.level(state.n, state.l, state.j)
        };
        apply_hyperfine_shift(&self.data, self.cache_dir.as_deref(), state, &mut level)?;
        Ok(level)
    }

    /// Full level prediction with metadata on which physical branch produced it.
    pub fn level(&self, n: usize, l: usize, j: f64) -> AlkaliLevel {
        let rmu = self.data.r_mu_cm.value;
        let h_cm = self.data.hartree_mu_cm();
        let z_net = self.data.z_net_f();
        let z2 = z_net * z_net;
        let lbl = format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32);

        // 0. Pure ab initio (unscaled lambda_l = 1) eigensystem energies when calibration is disabled
        if !self.calibrate_brueckner && l <= 2 {
            let kap = kappa_for(l, j);
            if let (Some((evals, _)), Some(idx)) =
                (self.low_spec.get(&(l, kap)), n.checked_sub(l + 1))
            {
                if idx < evals.len() && evals[idx] < 0.0 {
                    let eb_cm = -evals[idx] * h_cm;
                    let nu = z_net * (rmu / eb_cm).sqrt();
                    return AlkaliLevel {
                        methods: vec![Method::OneElectronModelPotential],
                        species: self.data.species.clone(),
                        n,
                        l,
                        j,
                        energy_au: -eb_cm / HA_TO_CM,
                        binding_energy_cm: eb_cm,
                        binding_energy_ghz: eb_cm * CM_TO_GHZ,
                        nu,
                        quantum_defect: (n as f64) - nu,
                        hyperfine: None,
                        method: "ab_initio_brueckner_fedvr".to_string(),
                    };
                }
            }
        }

        // 1. Check exact low-n spectroscopic anchor (or 4c ab initio DCB ground energy) first
        if let Some(qd) = &self.data.quantum_defects {
            let is_dcb = qd.source.starts_with("4c DKB");
            if let Some(&(eb_cm, _)) = qd.low_n_anchors.get(&lbl) {
                let nu = z_net * (rmu / eb_cm).sqrt();
                return AlkaliLevel {
                    methods: if is_dcb && !self.data.ionization_methods.is_empty() {
                        self.data.ionization_methods.clone()
                    } else {
                        vec![Method::StoredCatalog]
                    },
                    species: self.data.species.clone(),
                    n,
                    l,
                    j,
                    energy_au: -eb_cm / HA_TO_CM,
                    binding_energy_cm: eb_cm,
                    binding_energy_ghz: eb_cm * CM_TO_GHZ,
                    nu,
                    quantum_defect: (n as f64) - nu,
                    hyperfine: None,
                    method: if is_dcb {
                        "ab_initio_4c_bloch_qdt_ground".to_string()
                    } else {
                        "calibrated_anchor".to_string()
                    },
                };
            }
            // 2. Calibrated (or pure ab initio 4c Dirac-Bloch QDT) Rydberg Ritz series
            let ser_key = format!("{}{}/2", l_letter(l), (2.0 * j).round() as i32);
            if let Some(coefs) = qd.series.get(&ser_key) {
                let d0 = *coefs.first().unwrap_or(&0.0);
                let d2 = *coefs.get(1).unwrap_or(&0.0);
                let d4 = *coefs.get(2).unwrap_or(&0.0);
                let defect = |denom: f64| {
                    let denom_sq = denom * denom;
                    // Retain the operation order of the original three-term evaluator.
                    let mut mu = d0 + d2 / denom_sq + d4 / denom.powi(4);
                    if let Some(higher) = coefs.get(3..) {
                        let mut power = denom.powi(6);
                        for coefficient in higher {
                            mu += coefficient / power;
                            power *= denom_sq;
                        }
                    }
                    mu
                };
                let convention =
                    qd.series_meta.get(&ser_key).map_or(qd.convention, |m| m.convention);
                let nu = match convention {
                    crate::atoms::RitzConvention::FixedNMinusDelta0 => {
                        let base = ((n as f64) - d0).max(0.8);
                        let mu = defect(base);
                        ((n as f64) - mu).max(0.8)
                    }
                    crate::atoms::RitzConvention::IterativeNStar => {
                        let mut nu = ((n as f64) - d0).max(0.8);
                        for _ in 0..16 {
                            let mu = defect(nu);
                            let nu_next = ((n as f64) - mu).max(0.8);
                            if (nu_next - nu).abs() < 1.0e-13 {
                                nu = nu_next;
                                break;
                            }
                            nu = nu_next;
                        }
                        nu
                    }
                };
                let is_computed_series = is_dcb
                    || self
                        .data
                        .series_meta(&ser_key)
                        .is_some_and(|m| m.source == crate::atoms::SeriesSource::Computed);
                let out_of_domain =
                    self.data.n_min_for_series(&ser_key).is_some_and(|n_min| n < n_min);
                let eb_cm = z2 * rmu / (nu * nu);
                return AlkaliLevel {
                    methods: vec![if is_computed_series {
                        Method::DiracBlochQdt
                    } else if self
                        .data
                        .series_meta(&ser_key)
                        .is_some_and(|m| m.source == crate::atoms::SeriesSource::Analytic)
                    {
                        Method::HydrogenAnalytic
                    } else {
                        Method::RitzQuantumDefect
                    }],
                    species: self.data.species.clone(),
                    n,
                    l,
                    j,
                    energy_au: -eb_cm / HA_TO_CM,
                    binding_energy_cm: eb_cm,
                    binding_energy_ghz: eb_cm * CM_TO_GHZ,
                    nu,
                    quantum_defect: (n as f64) - nu,
                    hyperfine: None,
                    method: if is_computed_series {
                        if out_of_domain {
                            "ab_initio_4c_bloch_qdt_extrapolated".to_string()
                        } else {
                            "ab_initio_4c_bloch_qdt".to_string()
                        }
                    } else if out_of_domain {
                        "calibrated_ritz_extrapolated".to_string()
                    } else {
                        "calibrated_ritz_rmu".to_string()
                    },
                };
            }
        } else if l <= 2 && !self.core.orbitals.is_empty() {
            // Uncalibrated --ab-initio-z penetrating states: solve via ZORA DFCP FE-DVR!
            let dfcp = self.level_ab_initio_dfcp_inner(n, l, j);
            if let Some(lv) = dfcp {
                return lv;
            }
        }

        // 3. Zero-shot ab initio non-adiabatic core polarization + Dirac fine structure for high-l (F, G, H, ...)
        let nf = n as f64;
        let lf = l as f64;
        let e_h = -0.5 * z2 / (nf * nf);
        let e_fs =
            -0.5 * ALPHA_FS * ALPHA_FS * (z2 * z2) / (nf.powi(3)) * (1.0 / (j + 0.5) - 0.75 / nf);

        let de_pol = if l >= 2 && !self.core.orbitals.is_empty() {
            // Purely ab initio ZORA-RPA core polarizabilities (alpha_d, alpha_q, beta_1)
            // together with exact second-order dipole polarization E^(2) (Drake & Swainson 1991,
            // PRA 44, 5448; Allinson et al. 2025, PRA 111, 062802, Eq. 6):
            //   dE_pol = -1/2 alpha_d <r^-4> - 1/2 (alpha_q - 6 beta_1) <r^-6> + E^(2).
            let ad = self.core.alpha_d_rpa_0;
            let aq_base = if self.core.alpha_q_rpa_0 > 0.0 {
                self.core.alpha_q_rpa_0
            } else {
                self.data.alpha_q_core_au.value
            };
            let aq_eff = aq_base - 6.0 * self.core.beta_rpa_0;
            // Exact hydrogenic <r^-4> and <r^-6> expectation values scaled by Z_net^4 and Z_net^6
            let r4_inv = (z2 * z2) * (3.0 * nf * nf - lf * (lf + 1.0))
                / (2.0 * nf.powi(5) * lf * (lf + 0.5) * (lf + 1.0) * (lf + 1.5) * (lf - 0.5));
            let (r6_inv, e2_pol) = if l >= 3 {
                let num = 35.0 * nf.powi(4) - 5.0 * nf * nf * (6.0 * lf * (lf + 1.0) - 5.0)
                    + 3.0 * (lf - 1.0) * lf * (lf + 1.0) * (lf + 2.0);
                let den = 8.0
                    * nf.powi(7)
                    * (lf - 1.5)
                    * (lf - 1.0)
                    * (lf - 0.5)
                    * lf
                    * (lf + 0.5)
                    * (lf + 1.0)
                    * (lf + 1.5)
                    * (lf + 2.0)
                    * (lf + 2.5);
                let r6 = (z2 * z2 * z2) * num / den;
                let s2 = sturmian_second_order_r4_sum(n, l, z_net);
                (r6, 0.25 * ad * ad * s2)
            } else {
                (0.0, 0.0)
            };
            -0.5 * ad * r4_inv - 0.5 * aq_eff * r6_inv + e2_pol
        } else {
            0.0
        };

        let e_tot_mu = e_h + e_fs + de_pol;
        let eb_cm = -e_tot_mu * h_cm;
        let nu = z_net * (rmu / eb_cm).sqrt();
        AlkaliLevel {
            methods: vec![if self.core.orbitals.is_empty() {
                Method::HydrogenAnalytic
            } else {
                Method::OneElectronModelPotential
            }],
            species: self.data.species.clone(),
            n,
            l,
            j,
            energy_au: -eb_cm / HA_TO_CM,
            binding_energy_cm: eb_cm,
            binding_energy_ghz: eb_cm * CM_TO_GHZ,
            nu,
            quantum_defect: nf - nu,
            hyperfine: None,
            method: "ab_initio_rpa_pol_dirac".to_string(),
        }
    }

    fn level_ab_initio_dfcp_inner(&self, n: usize, l: usize, j: f64) -> Option<AlkaliLevel> {
        let rmu = self.data.r_mu_cm.value;
        let h_cm = self.data.hartree_mu_cm();
        let z_net = self.data.z_net_f();
        let kap = kappa_for(l, j);
        let idx = n.saturating_sub(l + 1);
        let (evals, _) = self.low_spec.get(&(l, kap))?;
        if idx < evals.len() && evals[idx] < -1.0e-3 && n <= self.data.n_base(l) + 3 {
            let e_au = evals[idx];
            let eb_cm = -e_au * h_cm;
            let nu = z_net * (rmu / eb_cm).sqrt();
            return Some(AlkaliLevel {
                methods: vec![Method::OneElectronModelPotential],
                species: self.data.species.clone(),
                n,
                l,
                j,
                energy_au: e_au,
                binding_energy_cm: eb_cm,
                binding_energy_ghz: eb_cm * CM_TO_GHZ,
                nu,
                quantum_defect: (n as f64) - nu,
                hyperfine: None,
                method: "ab_initio_zora_dfcp".to_string(),
            });
        }
        None
    }

    /// Predict binding energy purely from the ab initio ZORA DFCP FE-DVR Hamiltonian (no Ritz table).
    pub fn level_ab_initio_dfcp(&self, n: usize, l: usize, j: f64) -> AlkaliLevel {
        if let Some(lv) = self.level_ab_initio_dfcp_inner(n, l, j) {
            return lv;
        }
        self.level(n, l, j)
    }

    /// Solve the exact cutoff-free `C^1`-matched FE-DVR inner Rydberg wavefunction
    /// `u_in(r_i) * sqrt(w_i)` on `[0, r_max]` for `(l, j)` at energy `E_ryd` by matching BOTH
    /// `u(r_m)` AND `u'(r_m)` continuously onto the inward `x = sqrt(r)` outer Numerov wavefunction
    /// at an exact FE-DVR element bridge node `r_m in [20, 48] / z_net`.
    fn matched_rydberg_fedvr_wf(&self, nu: f64, l: usize, j: f64) -> Option<Col<f64>> {
        let kap = kappa_for(l, j);
        let h_df = self.h_df_by_lj.get(&(l, kap))?;
        let n_grid = self.grid.n();
        let z_net = self.data.z_net_f();
        let ad = self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value);
        let h_step = 0.012 / z_net.sqrt();
        let r_in = if ad > 0.0 { 0.5 * ad.cbrt().clamp(0.6, 2.0) } else { 1.0e-5 };
        let (xs, ys) = integrate_rydberg_wf_sqrt_znet(nu, l, ad, r_in, h_step, z_net);
        let x0 = xs[0];

        // 4-point Lagrange interpolation of u_out(r) = sqrt(x) * y(x) and its radial derivative u_out'(r)
        let eval_u_out = |r: f64| -> (f64, f64) {
            let x = r.sqrt();
            let pos = (x - x0) / h_step;
            if pos < 1.0 || pos >= (xs.len() - 2) as f64 {
                let idx = (pos.round() as isize).clamp(0, (xs.len() - 1) as isize) as usize;
                let u = x.sqrt() * ys[idx];
                return (u, 0.0);
            }
            let i = pos.floor() as usize;
            let t = pos - (i as f64);
            let y0 = ys[i - 1];
            let y1 = ys[i];
            let y2 = ys[i + 1];
            let y3 = ys[i + 2];
            let c0 = -t * (t - 1.0) * (t - 2.0) / 6.0;
            let c1 = (t + 1.0) * (t - 1.0) * (t - 2.0) / 2.0;
            let c2 = -(t + 1.0) * t * (t - 2.0) / 2.0;
            let c3 = (t + 1.0) * t * (t - 1.0) / 6.0;
            let y_val = c0 * y0 + c1 * y1 + c2 * y2 + c3 * y3;
            // Analytic derivative d/dt of the 4-point cubic Lagrange weights
            let dc0 = -(3.0 * t * t - 6.0 * t + 2.0) / 6.0;
            let dc1 = (3.0 * t * t - 4.0 * t - 1.0) / 2.0;
            let dc2 = -(3.0 * t * t - 2.0 * t - 2.0) / 2.0;
            let dc3 = (3.0 * t * t - 1.0) / 6.0;
            let dydx = (dc0 * y0 + dc1 * y1 + dc2 * y2 + dc3 * y3) / h_step;
            let sx = x.sqrt();
            let u = sx * y_val;
            let dudx = 0.5 * y_val / sx + sx * dydx;
            let dudr = dudx / (2.0 * x);
            (u, dudr)
        };

        // Pick an exact FE-DVR element bridge node `m = (e + 1) * p - 1` in [20/z_net, 48/z_net]
        // where |u_out(r_m)| is largest so E_ryd is maximally far from any Dirichlet eigenvalue
        // of H[0..m, 0..m] AND Gauss-Lobatto quadrature over [0, r_m] is exact.
        let p_ord = self.grid.order;
        let r_lo = (20.0 / z_net).min(0.45 * self.grid.r_max);
        let r_hi = (48.0 / z_net).min(0.90 * self.grid.r_max);
        let mut best_bridge: Option<(usize, usize, f64)> = None;
        let mut best_amp = 0.0_f64;
        for e in 0..self.grid.edges.len().saturating_sub(2) {
            let m_idx = (e + 1) * p_ord - 1;
            if m_idx >= n_grid {
                break;
            }
            let r_m = self.grid.r[m_idx];
            if r_m >= r_lo && r_m <= r_hi {
                let amp = eval_u_out(r_m).0.abs();
                if amp > best_amp {
                    best_amp = amp;
                    best_bridge = Some((e, m_idx, r_m));
                }
            }
        }
        let (e_match, m, r_m) = best_bridge?;
        if best_amp < 1.0e-12 || m < 20 {
            return None;
        }

        let e_ryd = -0.5 * z_net * z_net / (nu * nu);
        let (u_m, du_out) = eval_u_out(r_m);
        // Assemble exact FE-DVR outer coefficients u_ext[j] = sqrt(w_j) * u_out(r_j) for j >= m
        let u_ext: Vec<f64> = (m..n_grid)
            .map(|j_idx| self.grid.w[j_idx].sqrt() * eval_u_out(self.grid.r[j_idx]).0)
            .collect();

        // Since v_pol(r, rho) is purely diagonal, rhs = -H_df[0..m, m..n] * u_ext is independent of rho
        let mut rhs = Col::<f64>::zeros(m);
        for i in 0..m {
            let mut acc = 0.0;
            for (j_off, &uj) in u_ext.iter().enumerate() {
                acc += h_df[(i, m + j_off)] * uj;
            }
            rhs[i] = -acc;
        }

        let solve_for_rho = |rho: Option<f64>| -> Option<(Col<f64>, f64)> {
            let mut lhs = h_df.submatrix(0, 0, m, m).to_owned();
            if let Some(rh) = rho {
                let vp = self.v_pol(&self.grid.r[..m], rh, l);
                for i in 0..m {
                    lhs[(i, i)] += vp[i] - e_ryd;
                }
            } else {
                for i in 0..m {
                    lhs[(i, i)] -= e_ryd;
                }
            }
            let u_in = crate::linalg::lu_solve_vec(&lhs, &rhs)?;
            let du_in =
                self.grid.elem_right_deriv(e_match, crate::linalg::col_as_slice(&u_in), u_m);
            // Bounded matching phase angle in (-pi, pi): crosses 0 smoothly ONLY at exact u_in' == u_out',
            // jumping across +-pi (never 0) at Dirichlet poles.
            let cross = u_m * (du_in - du_out);
            let dot = u_m * u_m + du_out * du_in;
            Some((u_in, cross.atan2(dot)))
        };

        let u_in = if self.core.orbitals.is_empty() {
            // Bare-nucleus hydrogenic ion (1H, He+): exact Coulomb potential already matches C^1 identically.
            solve_for_rho(None)?.0
        } else {
            // Tune smooth core-polarization cutoff rho so the inner ZORA Dirac-Fock wavefunction
            // matches BOTH u_out(r_m) AND u_out'(r_m) continuously with exact Rydberg quantum defect.
            let rho_seed = self.rho_dfcp_by_lj.get(&(l, kap)).copied().unwrap_or_else(|| {
                let s = rho_seed_for_z(self.data.atomic_number());
                if self.data.z_net > 1 {
                    0.75 * s
                } else {
                    s
                }
            });
            let mut grid_pts: Vec<(f64, f64)> = Vec::with_capacity(28);
            for k in 0..=26 {
                let frac = 0.25 + (2.35 - 0.25) * (k as f64) / 26.0;
                let rh = (rho_seed * frac).max(0.20);
                if let Some((_, dphi)) = solve_for_rho(Some(rh)) {
                    grid_pts.push((rh, dphi));
                }
            }
            // Pick the smooth zero-crossing bracket closest to rho_seed (same core-node branch)
            let mut best_bracket: Option<(f64, f64, f64, f64)> = None;
            let mut best_dist = f64::INFINITY;
            for win in grid_pts.windows(2) {
                let (ra, fa) = win[0];
                let (rb, fb) = win[1];
                if fa * fb <= 0.0 && (fa - fb).abs() < 1.8 {
                    let mid = 0.5 * (ra + rb);
                    let dist = (mid - rho_seed).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_bracket = Some((ra, fa, rb, fb));
                    }
                }
            }
            let (mut a, mut fa, mut b, _) = best_bracket?;
            for _ in 0..24 {
                let mid = 0.5 * (a + b);
                let (_, fm) = solve_for_rho(Some(mid))?;
                if fm.abs() < 1.0e-8 || (b - a).abs() < 1.0e-7 {
                    a = mid;
                    b = mid;
                    break;
                }
                if fa * fm <= 0.0 {
                    b = mid;
                } else {
                    a = mid;
                    fa = fm;
                }
            }
            let (u_sol, dphi_final) = solve_for_rho(Some(0.5 * (a + b)))?;
            if dphi_final.abs() > 1.0e-3 {
                return None;
            }
            u_sol
        };

        // Exact Gauss-Lobatto integral over [0, r_m] includes the left-endpoint weight w_left
        // at bridge node `m`: w_left = (edges[e+1] - edges[e]) / (p * (p + 1)).
        let w_left = (self.grid.edges[e_match + 1] - self.grid.edges[e_match])
            / ((p_ord * (p_ord + 1)) as f64);
        let norm_in_exact = crate::linalg::dot(u_in.as_ref(), u_in.as_ref()) + w_left * u_m * u_m;

        // Exact Simpson + end-panel integral of u_out(r)^2 over [0, r_m] on the Numerov x-grid
        let x_m = r_m.sqrt();
        let pos_m = ((x_m - x0) / h_step).max(0.0);
        let idx_m = (pos_m.floor() as usize).min(xs.len() - 1);
        let mut norm_in_num = 0.0;
        if idx_m >= 2 {
            let m_even = if idx_m.is_multiple_of(2) { idx_m } else { idx_m - 1 };
            let mut s = 2.0 * xs[0] * xs[0] * ys[0] * ys[0]
                + 2.0 * xs[m_even] * xs[m_even] * ys[m_even] * ys[m_even];
            for i in 1..m_even {
                let wt = if i.is_multiple_of(2) { 2.0 } else { 4.0 };
                s += wt * 2.0 * xs[i] * xs[i] * ys[i] * ys[i];
            }
            norm_in_num = s * (h_step / 3.0);
            if m_even < idx_m {
                norm_in_num += 0.5
                    * h_step
                    * (2.0 * xs[m_even] * xs[m_even] * ys[m_even] * ys[m_even]
                        + 2.0 * xs[idx_m] * xs[idx_m] * ys[idx_m] * ys[idx_m]);
            }
        }
        let dx_rem = (x_m - xs[idx_m]).max(0.0);
        if dx_rem > 0.0 {
            let f_lo = 2.0 * xs[idx_m] * xs[idx_m] * ys[idx_m] * ys[idx_m];
            let f_hi = 2.0 * x_m * u_m * u_m;
            norm_in_num += 0.5 * dx_rem * (f_lo + f_hi);
        }

        let norm_tot = (1.0 - norm_in_num + norm_in_exact).max(1.0e-12);
        let scale = 1.0 / norm_tot.sqrt();

        let mut u_full = Col::<f64>::zeros(n_grid);
        for i in 0..m {
            u_full[i] = u_in[i] * scale;
        }
        for (j_off, &uj) in u_ext.iter().enumerate() {
            u_full[m + j_off] = uj * scale;
        }
        Some(u_full)
    }

    /// Reduced E1 matrix element `<n1 l1 j1 || d || n2 l2 j2>` in `e a0`.
    /// Uses full nonlocal RPA-screened Brueckner FE-DVR wavefunctions for low-lying transitions,
    /// exact FE-DVR boundary-value matching for low-`n` <-> Rydberg transitions (zero inner cutoff),
    /// and shared-grid 4th-order Simpson `x = sqrt(r)` Numerov integrals for Rydberg-Rydberg lines.
    pub fn reduced_e1(&self, n1: usize, l1: usize, j1: f64, n2: usize, l2: usize, j2: f64) -> f64 {
        self.reduced_e1_with_method(n1, l1, j1, n2, l2, j2).0
    }

    #[allow(clippy::too_many_arguments)]
    fn reduced_multipole_with_method(
        &self,
        rank: usize,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> (f64, Method) {
        if rank == 1 && (l1.abs_diff(l2) != 1 || (j1 - j2).abs() > 1.0 + 1.0e-9) {
            return (0.0, Method::AngularAlgebra);
        }
        let cl = ck_j(l1, j1, l2, j2, rank);
        if cl.abs() < 1.0e-12 {
            return (0.0, Method::AngularAlgebra);
        }

        let apply_rpa = |la: usize, ja: f64, lb: usize, jb: f64, psi_b: &[f64]| -> Col<f64> {
            if rank == 1 {
                apply_rpa_dipole_to_vec(
                    la,
                    ja,
                    lb,
                    jb,
                    psi_b,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &self.core.dv_rpa_0,
                    &self.core.rpa_u_0,
                )
            } else {
                apply_rpa_quadrupole_to_vec(
                    la,
                    ja,
                    lb,
                    jb,
                    psi_b,
                    &self.grid,
                    &self.g_k,
                    &self.core.orbitals,
                    &self.core.dv_rpa_q_0,
                    &self.core.rpa_q_u_0,
                )
            }
        };

        // 1. Both states inside the r_max = 55 a0 FE-DVR cavity -> exact Brueckner + full nonlocal RPA
        let k1 = (l1, kappa_for(l1, j1));
        let k2 = (l2, kappa_for(l2, j2));
        let is_low1 = n1 <= self.data.n_base(l1) + 2 && self.low_spec.contains_key(&k1);
        let is_low2 = n2 <= self.data.n_base(l2) + 2 && self.low_spec.contains_key(&k2);
        if is_low1 && is_low2 {
            let idx1 = n1 - (l1 + 1);
            let idx2 = n2 - (l2 + 1);
            let (ev1, v1) = &self.low_spec[&k1];
            let (ev2, v2) = &self.low_spec[&k2];
            if idx1 < ev1.len() && idx2 < ev2.len() {
                let p1 = v1.col(idx1);
                let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
                let m_vec = apply_rpa(l1, j1, l2, j2, p2);
                return (crate::linalg::dot(p1, m_vec.as_ref()), Method::OneElectronModelPotential);
            }
        }

        // 2. Hybrid low-n <-> Rydberg transition: match outer Rydberg wavefunction smoothly
        // onto the inner Brueckner FE-DVR Hamiltonian (restricted to n <= n_base(l) + 1).
        let is_hyb1 = n1 <= self.data.n_base(l1) + 1 && self.low_spec.contains_key(&k1);
        let is_hyb2 = n2 <= self.data.n_base(l2) + 1 && self.low_spec.contains_key(&k2);
        if is_hyb1 && !is_low2 && self.h_by_lj.contains_key(&k2) {
            let idx1 = n1 - (l1 + 1);
            let (ev1, v1) = &self.low_spec[&k1];
            let lv2 = self.level(n2, l2, j2);
            if idx1 < ev1.len() {
                if let Some(u2) = self.matched_rydberg_fedvr_wf(lv2.nu, l2, j2) {
                    let p1 = crate::linalg::mat_col_as_slice(v1, idx1);
                    let m_vec = apply_rpa(l2, j2, l1, j1, p1);
                    // <1 || M^(L) || 2> = (-1)^(j1 - j2) <2 || M^(L) || 1>
                    let ph = crate::angular::phase_f(j1 - j2);
                    return (
                        ph * crate::linalg::dot(u2.as_ref(), m_vec.as_ref()),
                        Method::MatchedRadial,
                    );
                }
            }
        } else if is_hyb2 && !is_low1 && self.h_by_lj.contains_key(&k1) {
            let idx2 = n2 - (l2 + 1);
            let (ev2, v2) = &self.low_spec[&k2];
            let lv1 = self.level(n1, l1, j1);
            if idx2 < ev2.len() {
                if let Some(u1) = self.matched_rydberg_fedvr_wf(lv1.nu, l1, j1) {
                    let p2 = crate::linalg::mat_col_as_slice(v2, idx2);
                    let m_vec = apply_rpa(l1, j1, l2, j2, p2);
                    return (
                        crate::linalg::dot(u1.as_ref(), m_vec.as_ref()),
                        Method::MatchedRadial,
                    );
                }
            }
        }

        let lv1 = self.level(n1, l1, j1);
        let lv2 = self.level(n2, l2, j2);
        let alpha_core = self.core.alpha_d_rpa_0.max(self.data.alpha_d_core_au.value);
        let z_net = self.data.z_net_f();
        let rad = if rank == 1 {
            radial_e1_rydberg_znet(lv1.nu, l1, lv2.nu, l2, alpha_core, z_net)
        } else {
            radial_e2_rydberg_znet(lv1.nu, l1, lv2.nu, l2, alpha_core, z_net)
        };
        (cl * rad, Method::CoulombRadial)
    }

    pub(crate) fn reduced_e1_with_method(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> (f64, Method) {
        self.reduced_multipole_with_method(1, n1, l1, j1, n2, l2, j2)
    }

    /// Reduced electric-quadrupole (E2) matrix element `<n1 l1 j1 || r^2 C^(2) || n2 l2 j2>`
    /// in atomic units (`e a0^2`).
    ///
    /// Enforces exact parity and triangle selection rules via `ck_j(..., 2)`. Low-lying
    /// transitions (`n <= n_base(l) + 2`) integrate on the cutoff-free FE-DVR radial grid;
    /// Rydberg transitions use `x = sqrt(r)` Numerov integration.
    pub fn reduced_e2(&self, n1: usize, l1: usize, j1: f64, n2: usize, l2: usize, j2: f64) -> f64 {
        self.reduced_e2_with_method(n1, l1, j1, n2, l2, j2).0
    }

    pub(crate) fn reduced_e2_with_method(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> (f64, Method) {
        self.reduced_multipole_with_method(2, n1, l1, j1, n2, l2, j2)
    }

    /// Spontaneous electric-quadrupole Einstein `A_E2` decay rate in `s^-1` from the upper state
    /// of the pair `(n1, l1, j1) <-> (n2, l2, j2)`.
    pub fn einstein_a_e2(
        &self,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
    ) -> f64 {
        let e1 = self.energy_au(n1, l1, j1);
        let e2 = self.energy_au(n2, l2, j2);
        let omega = (e2 - e1).abs();
        if omega < 1.0e-12 {
            return 0.0;
        }
        let j_upper = if e2 > e1 { j2 } else { j1 };
        let q_red = self.reduced_e2(n1, l1, j1, n2, l2, j2);
        e2_rate(omega, j_upper, q_red)
    }

    /// Return the FE-DVR wavefunction coefficients `psi_i = sqrt(w_i) u(r_i)` for eigenstate `idx`
    /// of channel `(l, j)` in the calibrated low-lying spectrum.
    pub fn low_orbital_dvr(&self, l: usize, j: f64, idx: usize) -> Option<Vec<f64>> {
        let kap = kappa_for(l, j);
        let (_, evecs) = self.low_spec.get(&(l, kap))?;
        if idx >= evecs.ncols() {
            return None;
        }
        Some(crate::linalg::mat_col_as_slice(evecs, idx).to_vec())
    }

    /// Return a reference to the calibrated FE-DVR channel Hamiltonian for `(l, j)`.
    pub fn h_channel(&self, l: usize, j: f64) -> Option<&Mat<f64>> {
        self.h_by_lj.get(&(l, kappa_for(l, j)))
    }

    /// Return the configured disk cache directory for this solver, if any.
    #[cfg(all(feature = "dcb", not(target_arch = "wasm32")))]
    pub(crate) fn cache_dir(&self) -> Option<&Path> {
        self.cache_dir.as_deref()
    }
}

#[cfg(test)]
#[path = "unit_tests/alkali.rs"]
mod tests;
