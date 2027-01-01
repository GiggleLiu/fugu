//! Magnetic dipole A and electric quadrupole B for a bound valence electron.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::atoms::{load_atom, AtomData, RitzConvention};
use crate::constants::{l_letter, StateSpec};
use crate::nuclear_data::{NuclearData, NuclearRecord};
use crate::Method;

#[cfg(feature = "dcb")]
mod dcb_solver;
#[cfg(feature = "dcb")]
use dcb_solver::hyperfine_a_inner;

/// Preferred outer turning point (Bohr) for automatic Ritz anchors. The explicit
/// benchmark prescription in tools/ground_truth_map.py uses the same ceiling.
const HYPERFINE_R_PLUS_LOCALIZED_MAX: f64 = 45.0;

#[derive(Debug, Clone, Serialize, Deserialize)]
enum DirectHyperfineError {
    OutsideRadialBox(String),
    Other(String),
}

impl From<String> for DirectHyperfineError {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

impl DirectHyperfineError {
    fn into_string(self) -> String {
        match self {
            Self::OutsideRadialBox(msg) | Self::Other(msg) => msg,
        }
    }
}

#[cfg(not(feature = "dcb"))]
fn hyperfine_a_inner(
    _species: &str,
    _state: &str,
    _cache_dir: Option<&Path>,
    _include_df_baseline: bool,
) -> Result<HyperfineAOutput, DirectHyperfineError> {
    Err(DirectHyperfineError::Other(
        "ab initio four-component hyperfine requires the `dcb` feature".into(),
    ))
}

/// Nuclear magnetization / finite-size model used for the primary hyperfine calculation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum HyperfineMagnetizationModel {
    /// A point magnetic dipole at the origin.
    Point,
    /// Uniform magnetization inside a sphere of radius `r_mag_bohr` (Dirac-Fock / CCSD).
    UniformBall { r_mag_bohr: f64 },
    /// Magnetization proportional to the DF nuclear charge density.
    FermiChargeLike,
    /// Uniform-density single-particle nuclear-shell Bohr-Weisskopf distribution
    /// (Bohr & Weisskopf 1950; Shabaev 1994).
    SingleParticleShell { r_mag_bohr: f64, l_nuc: usize, aligned: bool, g_s_eff: f64, c_ln: f64 },
    /// Dipole nuclear form factor with Zemach radius `r_Z = (35 / (8 sqrt(12))) r_rms`
    /// (analytic bound-state QED for one-electron S states).
    DipoleZemach { r_zemach_bohr: f64 },
    /// Independently evaluated Zemach radius (e.g. Bonn dispersive proton radius for `1H`).
    EvaluatedZemach { r_zemach_bohr: f64, source: &'static str },
}

#[derive(Debug, Clone, Serialize)]
pub struct NuclearInputs {
    pub spin: f64,
    pub spin_source: String,
    pub mu_n: f64,
    pub sigma: Option<f64>,
    pub source: String,
    pub locator: String,
    pub q_barn: Option<f64>,
    pub q_sigma: Option<f64>,
    pub q_source: Option<String>,
    pub magnetization_model: HyperfineMagnetizationModel,
}

#[derive(Debug, Clone, Serialize)]
pub struct StoredHyperfine {
    #[serde(rename = "method")]
    pub methods: [Method; 1],
    pub a_mhz: f64,
    pub source: String,
    pub kind: &'static str,
}

/// Explicit QDT effective quantum number and Seaton / Fermi–Segrè normalization
/// derivative `dν/dn` for a Rydberg channel state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QdtState {
    /// Effective principal quantum number `ν = n - μ(n)`.
    pub nu: f64,
    /// Density-of-states normalization derivative `dν/dn` (`1.0` for pure hydrogenic states).
    pub dnu_dn: f64,
}

/// Explicit-input QDT scaling metadata attached to a scaled hyperfine result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QdtHyperfineScaling {
    pub anchor_state: String,
    pub anchor_a_mhz: f64,
    pub anchor_b_mhz: Option<f64>,
    pub anchor_box_edge_weight: f64,
    pub anchor_qdt: QdtState,
    pub target_qdt: QdtState,
    pub scale_factor: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ritz_coefficients: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ritz_convention: Option<RitzConvention>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ritz_source: Option<String>,
}

#[derive(Debug, Clone)]
pub struct HyperfineAOutput {
    pub methods: Vec<Method>,
    pub species: String,
    pub state: String,
    pub a_mhz: f64,
    /// Uncorrelated Dirac-Fock baseline A (present for one-valence atoms/ions; `None` for two-valence DEA).
    pub a_df_mhz: Option<f64>,
    pub b_mhz: Option<f64>,
    /// Uncorrelated Dirac-Fock baseline B (present for one-valence atoms/ions with B; `None` for two-valence DEA).
    pub b_df_mhz: Option<f64>,
    /// Bare undressed two-particle CI baseline A (present for two-valence DEA; `None` for one-valence).
    pub a_2p_ci_mhz: Option<f64>,
    /// Bare undressed two-particle CI baseline B (present for two-valence DEA with B; `None` for one-valence).
    pub b_2p_ci_mhz: Option<f64>,
    pub b_reason: Option<String>,
    pub bohr_weisskopf_rel_shift: f64,
    pub box_edge_weight: f64,
    pub box_warning: Option<String>,
    /// Baseline-only DF finite-magnetization shift when primary `a_mhz` is analytic bound-state QED.
    pub df_bohr_weisskopf_rel_shift: Option<f64>,
    /// Baseline-only DF cavity outer-10% probability when primary `a_mhz` is analytic bound-state QED.
    pub df_box_edge_weight: Option<f64>,
    /// Baseline-only DF nuclear magnetization model when primary `a_mhz` is analytic bound-state QED.
    pub df_magnetization_model: Option<HyperfineMagnetizationModel>,
    pub ccsd_converged: bool,
    pub nuclear: NuclearInputs,
    pub stored_measurement: Option<StoredHyperfine>,
    pub qdt_scaling: Option<QdtHyperfineScaling>,
}

pub(crate) fn stored_hyperfine(
    atom: &AtomData,
    state: &StateSpec,
    nucleus: &NuclearRecord,
) -> Option<StoredHyperfine> {
    let spin = nucleus.spin.value;
    if state.l != 0 || state.j != 0.5 || state.n != atom.n_base(0) || spin <= 0.0 {
        return None;
    }
    let interval = atom.ground_hfs_ghz.as_ref()?;
    let moment = nucleus.mu_n.as_ref()?.value;
    // Atom data stores the magnitude of the ground-state interval. For
    // this S1/2 state, its length is (I + 1/2)|A|.
    let a_mhz = (interval.value * 1000.0 / (spin + 0.5)).copysign(moment);
    Some(StoredHyperfine {
        methods: [Method::StoredCatalog],
        a_mhz,
        source: interval.source.clone(),
        kind: "stored measurement",
    })
}

/// Maximum probability in the outer tenth of the cavity. An occupied tail
/// there is sensitive to the reflecting boundary and disqualifies the orbital.
#[cfg(feature = "dcb")]
const MAX_EDGE_WEIGHT: f64 = 1e-3;
/// Outer-10% threshold above which clamped DKB wall compression can exceed ~1% on hyperfine A.
pub(crate) const WARN_EDGE_WEIGHT: f64 = 1e-4;
/// Upper bound on automatic cavity expansion (`r_max`, Bohr) for excited states before callers
/// should switch to explicit QDT channel scaling (`hyperfine_a_qdt_scaled`).
#[cfg(feature = "dcb")]
const MAX_CAVITY_R_MAX: f64 = 230.0;

fn parse_fine_structure_state(state: &str) -> Result<StateSpec, String> {
    let parsed = StateSpec::parse(state).map_err(|err| err.to_string())?;
    if parsed.f.is_some()
        || parsed.s != 0.5
        || parsed.n <= parsed.l
        || 2.0 * (parsed.j - parsed.l as f64).abs() != 1.0
        || parsed.j < 0.0
    {
        return Err("hyperfine A requires a fine-structure state with J = L ± 1/2 and no F".into());
    }
    Ok(parsed)
}

/// Evaluate the effective quantum number `ν` and exact analytical derivative `dν/dn`
/// from an explicitly supplied Ritz series `μ = Σ_k c_k / denom^(2k)`.
pub fn ritz_qdt_state(
    n: usize,
    coefs: &[f64],
    convention: RitzConvention,
) -> Result<QdtState, String> {
    if n == 0 {
        return Err("principal quantum number n must be positive".into());
    }
    if coefs.is_empty() || !coefs.iter().all(|c| c.is_finite()) {
        return Err("Ritz quantum-defect coefficients must be non-empty and finite".into());
    }
    let nf = n as f64;
    let d0 = coefs[0];
    let x0 = nf - d0;
    if !x0.is_finite() || x0 <= 0.0 {
        return Err(format!("invalid Ritz state: n - δ₀ = {x0:.6} must be positive for n={n}"));
    }

    let eval_mu_and_deriv = |denom: f64| -> (f64, f64) {
        let inv2 = 1.0 / (denom * denom);
        let mut pow = 1.0;
        let mut mu = coefs[0];
        let mut dmu_ddenom = 0.0;
        for (k, &c) in coefs.iter().enumerate().skip(1) {
            pow *= inv2;
            mu += c * pow;
            dmu_ddenom += -((2 * k) as f64) * c * pow / denom;
        }
        (mu, dmu_ddenom)
    };

    let (nu, dnu_dn) = match convention {
        RitzConvention::FixedNMinusDelta0 => {
            let (mu, dmu_dn) = eval_mu_and_deriv(x0);
            (nf - mu, 1.0 - dmu_dn)
        }
        RitzConvention::IterativeNStar => {
            let mut nu = x0;
            let mut converged = false;
            let mut dmu_dnu = 0.0;
            for _ in 0..64 {
                if !nu.is_finite() || nu <= 0.0 {
                    break;
                }
                let (mu, deriv) = eval_mu_and_deriv(nu);
                dmu_dnu = deriv;
                let f = nu + mu - nf;
                if f.abs() <= 1e-14 * nu.max(1.0) {
                    converged = true;
                    break;
                }
                let fp = 1.0 + deriv;
                if !fp.is_finite() || fp <= 0.0 {
                    break;
                }
                let next = nu - f / fp;
                if (next - nu).abs() <= 1e-14 * nu.max(1.0) {
                    nu = next;
                    let (_, final_deriv) = eval_mu_and_deriv(nu);
                    dmu_dnu = final_deriv;
                    converged = true;
                    break;
                }
                nu = next;
            }
            if !converged {
                return Err(format!(
                    "iterative Ritz equation failed to converge for n={n} (δ₀={d0})"
                ));
            }
            (nu, 1.0 / (1.0 + dmu_dnu))
        }
    };

    if !nu.is_finite() || nu <= 0.0 || !dnu_dn.is_finite() || dnu_dn <= 0.0 {
        return Err(format!("nonphysical QDT state for n={n}: ν={nu:.6}, dν/dn={dnu_dn:.6}"));
    }
    Ok(QdtState { nu, dnu_dn })
}

/// Exact Seaton / Fermi–Segrè hyperfine channel-scaling factor
/// `(ν₀ / ν)³ · (dν/dn) / (dν/dn)₀` between two states of the same `(l, j)` series.
pub fn qdt_hyperfine_scale(anchor: QdtState, target: QdtState) -> Result<f64, String> {
    if ![anchor.nu, anchor.dnu_dn, target.nu, target.dnu_dn]
        .into_iter()
        .all(|v| v.is_finite() && v > 0.0)
    {
        return Err(format!(
            "QDT scaling requires positive finite ν and dν/dn (anchor={anchor:?}, target={target:?})"
        ));
    }
    let scale = (anchor.nu / target.nu).powi(3) * (target.dnu_dn / anchor.dnu_dn);
    if !scale.is_finite() || scale <= 0.0 {
        return Err(format!("nonphysical QDT scaling factor {scale}"));
    }
    Ok(scale)
}

/// Compute hyperfine constants for `target_state` by solving a localized ab initio
/// `anchor_state` in the same `(l, j)` channel and scaling with explicitly supplied
/// QDT states `(ν, dν/dn)`.
///
/// This function performs no hidden catalog lookup for quantum defects: the caller
/// must supply `anchor_qdt` and `target_qdt` (e.g. from [`ritz_qdt_state`]).
pub fn hyperfine_a_qdt_scaled(
    species: &str,
    target_state: &str,
    anchor_state: &str,
    anchor_qdt: QdtState,
    target_qdt: QdtState,
    qdt_method: Method,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
    hyperfine_a_qdt_scaled_inner(
        species,
        target_state,
        anchor_state,
        anchor_qdt,
        target_qdt,
        qdt_method,
        cache_dir,
        true,
        None,
        None,
        None,
    )
}

/// Like [`hyperfine_a_qdt_scaled`], additionally recording the Ritz series coefficients,
/// convention, and provenance source in `qdt_scaling`.
#[allow(clippy::too_many_arguments)]
pub fn hyperfine_a_qdt_scaled_with_ritz(
    species: &str,
    target_state: &str,
    anchor_state: &str,
    anchor_qdt: QdtState,
    target_qdt: QdtState,
    qdt_method: Method,
    cache_dir: Option<&Path>,
    ritz_coefficients: Option<Vec<f64>>,
    ritz_convention: Option<RitzConvention>,
    ritz_source: Option<String>,
) -> Result<HyperfineAOutput, String> {
    hyperfine_a_qdt_scaled_inner(
        species,
        target_state,
        anchor_state,
        anchor_qdt,
        target_qdt,
        qdt_method,
        cache_dir,
        true,
        ritz_coefficients,
        ritz_convention,
        ritz_source,
    )
}

// Solve -Z_net²/(2ν²) = -Z_net/r + l(l+1)/(2r²) for the larger radius.
fn ritz_outer_turning_point(nu: f64, l: usize, z_net: u32) -> f64 {
    let disc = (1.0 - ((l * (l + 1)) as f64) / (nu * nu)).max(0.0);
    nu * nu * (1.0 + disc.sqrt()) / f64::from(z_net)
}

/// Compute hyperfine constants using explicit automatic QDT scaling resolved from the
/// built-in atom catalog's `quantum_defects.series` and declared `series_meta` convention.
///
/// When `explicit_anchor` is `None`, attempts the direct radial-basis solver first and falls
/// through to the catalog series only if the state is outside the radial box basis or
/// wall-compressed (`box_edge_weight > WARN_EDGE_WEIGHT`). Returns a clear error when no
/// suitable Ritz series exists in the catalog rather than fabricating a value.
pub fn hyperfine_a_auto_qdt(
    species: &str,
    target_state: &str,
    explicit_anchor: Option<&str>,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
    let target = parse_fine_structure_state(target_state)?;
    let target_label = target.display_label();
    let (nucleus, charge) = NuclearData::for_species(species)
        .ok_or_else(|| format!("no evaluated nuclear data for {species:?}"))?;
    let suffix = if charge == 1 { "+" } else { "" };
    let species_name = format!("{}{suffix}", nucleus.isotope);

    if explicit_anchor.is_none() {
        match hyperfine_a_inner(species, &target_label, cache_dir, true) {
            Ok(direct) if direct.box_edge_weight <= WARN_EDGE_WEIGHT => return Ok(direct),
            Ok(_) | Err(DirectHyperfineError::OutsideRadialBox(_)) => {}
            Err(err) => return Err(err.into_string()),
        }
    }

    let atom = load_atom(&species_name).map_err(|err| {
        format!(
            "cannot auto-select QDT scaling for {species_name} {target_label}: \
             no built-in atom catalog entry ({err})"
        )
    })?;
    let qd = atom.quantum_defects.as_ref().ok_or_else(|| {
        format!("no Ritz quantum-defect table for {species_name} in built-in catalog")
    })?;
    let ch =
        format!("{}{}/2", l_letter(target.l).to_uppercase(), (2.0 * target.j).round() as usize);
    let coefs = qd
        .series
        .get(&ch)
        .filter(|c| !c.is_empty())
        .ok_or_else(|| {
            format!("no Ritz quantum-defect series for {species_name} {ch} in built-in catalog")
        })?
        .clone();
    let meta = atom.series_meta(&ch);
    let n_min = atom.n_min_for_series(&ch);
    let n_max = meta.and_then(|m| m.n_max);
    let conv = meta.map_or(qd.convention, |m| m.convention);
    let ritz_source = meta.map(|m| match m.source {
        crate::atoms::SeriesSource::Measured => "measured".to_owned(),
        crate::atoms::SeriesSource::Computed => "computed".to_owned(),
        crate::atoms::SeriesSource::Analytic => "analytic".to_owned(),
        crate::atoms::SeriesSource::Multichannel => "multichannel".to_owned(),
    });
    let check_domain = |n: usize, role: &str| -> Result<(), String> {
        if let Some(lo) = n_min {
            if n < lo {
                return Err(format!(
                    "{role} n={n} is below the validated Ritz domain for {species_name} {ch} (n_min={lo}); \
                     pass explicit --qdt-anchor with --ritz-mu or --anchor-nu to extrapolate manually"
                ));
            }
        }
        if let Some(hi) = n_max {
            if n > hi {
                return Err(format!(
                    "{role} n={n} is above the validated Ritz domain for {species_name} {ch} (n_max={hi}); \
                     pass explicit --qdt-anchor with --ritz-mu or --anchor-nu to extrapolate manually"
                ));
            }
        }
        Ok(())
    };
    check_domain(target.n, &format!("target {target_label}"))?;

    let anchor_spec = if let Some(anchor) = explicit_anchor {
        let parsed = parse_fine_structure_state(anchor)?;
        if parsed.l != target.l || (parsed.j - target.j).abs() > 1e-9 {
            return Err(format!(
                "QDT hyperfine scaling requires the same (l, j) channel: target {target_label} vs anchor {}",
                parsed.display_label()
            ));
        }
        check_domain(parsed.n, &format!("anchor {}", parsed.display_label()))?;
        parsed
    } else {
        if target.l > 3 {
            return Err(format!(
                "no direct radial-basis anchor for {species_name} {target_label} (maximum L = 3)"
            ));
        }
        let base = atom.n_base(target.l);
        let n_lo = n_min.unwrap_or(base).max(base);
        // The target is in-domain, so all lower n >= n_lo are in-domain too.
        // If even n_lo exceeds the preferred radius (e.g. Li 6S), the actual
        // orbital edge-weight check below still decides whether it is usable.
        let n_anchor = (n_lo..target.n)
            .take_while(|&n| {
                ritz_qdt_state(n, &coefs, conv).is_ok_and(|q| {
                    ritz_outer_turning_point(q.nu, target.l, atom.z_net)
                        <= HYPERFINE_R_PLUS_LOCALIZED_MAX
                })
            })
            .last()
            .unwrap_or(n_lo);
        if n_anchor >= target.n || n_max.is_some_and(|hi| n_anchor > hi) {
            return Err(format!(
                "cannot auto-select an in-domain lower-n anchor for {species_name} {target_label} \
                 (anchor n = {n_anchor}, domain = {:?}..={:?})",
                n_min, n_max
            ));
        }
        let anchor_label = format!("{n_anchor}{ch}");
        parse_fine_structure_state(&anchor_label)?
    };
    let anchor_label = anchor_spec.display_label();
    let anchor_qdt = ritz_qdt_state(anchor_spec.n, &coefs, conv)?;
    let target_qdt = ritz_qdt_state(target.n, &coefs, conv)?;
    hyperfine_a_qdt_scaled_with_ritz(
        species,
        &target_label,
        &anchor_label,
        anchor_qdt,
        target_qdt,
        Method::RitzQuantumDefect,
        cache_dir,
        Some(coefs),
        Some(conv),
        ritz_source,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn hyperfine_a_qdt_scaled_for_level(
    species: &str,
    target_state: &str,
    anchor_state: &str,
    anchor_qdt: QdtState,
    target_qdt: QdtState,
    qdt_method: Method,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
    hyperfine_a_qdt_scaled_inner(
        species,
        target_state,
        anchor_state,
        anchor_qdt,
        target_qdt,
        qdt_method,
        cache_dir,
        false,
        None,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn hyperfine_a_qdt_scaled_inner(
    species: &str,
    target_state: &str,
    anchor_state: &str,
    anchor_qdt: QdtState,
    target_qdt: QdtState,
    qdt_method: Method,
    cache_dir: Option<&Path>,
    include_df_baseline: bool,
    ritz_coefficients: Option<Vec<f64>>,
    ritz_convention: Option<RitzConvention>,
    ritz_source: Option<String>,
) -> Result<HyperfineAOutput, String> {
    let target = parse_fine_structure_state(target_state)?;
    let anchor = parse_fine_structure_state(anchor_state)?;
    if target.l != anchor.l || (target.j - anchor.j).abs() > 1e-9 {
        return Err(format!(
            "QDT hyperfine scaling requires the same (l, j) channel: target {} vs anchor {}",
            target.display_label(),
            anchor.display_label()
        ));
    }
    let scale = qdt_hyperfine_scale(anchor_qdt, target_qdt)?;
    let anchor_label = anchor.display_label();
    let target_label = target.display_label();
    let anchor_out = hyperfine_a_inner(species, &anchor_label, cache_dir, include_df_baseline)
        .map_err(DirectHyperfineError::into_string)?;
    if anchor_out.box_edge_weight > WARN_EDGE_WEIGHT {
        return Err(format!(
            "anchor {anchor_label} is not cleanly localized for QDT scaling \
             (outer-10% probability {:.3e} > {:.1e}); choose a lower-n anchor",
            anchor_out.box_edge_weight, WARN_EDGE_WEIGHT
        ));
    }
    let mut methods = anchor_out.methods.clone();
    Method::extend(&mut methods, [qdt_method]);
    let stored_measurement = load_atom(&anchor_out.species).ok().and_then(|atom| {
        let (nucleus, _) = NuclearData::for_species(species)?;
        stored_hyperfine(&atom, &target, nucleus)
    });
    Ok(HyperfineAOutput {
        methods,
        species: anchor_out.species,
        state: target_label,
        a_mhz: anchor_out.a_mhz * scale,
        a_df_mhz: anchor_out.a_df_mhz.map(|a| a * scale),
        b_mhz: anchor_out.b_mhz.map(|b| b * scale),
        b_df_mhz: anchor_out.b_df_mhz.map(|b| b * scale),
        a_2p_ci_mhz: anchor_out.a_2p_ci_mhz.map(|a| a * scale),
        b_2p_ci_mhz: anchor_out.b_2p_ci_mhz.map(|b| b * scale),
        b_reason: anchor_out.b_reason,
        bohr_weisskopf_rel_shift: anchor_out.bohr_weisskopf_rel_shift,
        box_edge_weight: anchor_out.box_edge_weight,
        box_warning: None,
        df_bohr_weisskopf_rel_shift: anchor_out.df_bohr_weisskopf_rel_shift,
        df_box_edge_weight: anchor_out.df_box_edge_weight,
        df_magnetization_model: anchor_out.df_magnetization_model,
        ccsd_converged: anchor_out.ccsd_converged,
        nuclear: anchor_out.nuclear,
        stored_measurement,
        qdt_scaling: Some(QdtHyperfineScaling {
            anchor_state: anchor_label,
            anchor_a_mhz: anchor_out.a_mhz,
            anchor_b_mhz: anchor_out.b_mhz,
            anchor_box_edge_weight: anchor_out.box_edge_weight,
            anchor_qdt,
            target_qdt,
            scale_factor: scale,
            ritz_coefficients,
            ritz_convention,
            ritz_source,
        }),
    })
}

/// Compute magnetic dipole A and, where defined, electric quadrupole B.
pub fn hyperfine_a(species: &str, state: &str) -> Result<HyperfineAOutput, String> {
    #[cfg(not(target_arch = "wasm32"))]
    let cache = crate::core_df::default_cache_dir();
    #[cfg(target_arch = "wasm32")]
    let cache: Option<std::path::PathBuf> = None;
    hyperfine_a_with_cache(species, state, cache.as_deref())
}

/// Compute hyperfine constants, optionally reusing a disk-cached EA-EOM-CCSD table.
pub fn hyperfine_a_with_cache(
    species: &str,
    state: &str,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
    hyperfine_a_inner(species, state, cache_dir, true).map_err(DirectHyperfineError::into_string)
}

/// Compute hyperfine constants for `level`/`transition` shifts, skipping the optional DF baseline
/// when an analytic bound-state QED value already supplies the primary constants.
pub(crate) fn hyperfine_a_for_level(
    species: &str,
    state: &str,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
    hyperfine_a_inner(species, state, cache_dir, false).map_err(DirectHyperfineError::into_string)
}
