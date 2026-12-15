//! Magnetic dipole A and electric quadrupole B for a bound valence electron.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::alkali::spectrum::{bound_qed_hyperfine_a_with_mu, bound_qed_hyperfine_b_mhz_with_mu};
use crate::atoms::{load_atom, AtomData, RitzConvention};
use crate::constants::{bare_nucleus_rydberg_cm, StateSpec, R_INF_CM};
use crate::dcb::all_order::{
    residual_converged, solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig,
};
use crate::dcb::bspline::{kappa_from_lj, l_from_kappa, DiracSpinor};
use crate::dcb::cc::dea::{
    bare_2p_reduced_expectation, coherent_2p_virtual_1rdm, DeaHamiltonian, DeaRoot, DeaTensor,
};
use crate::dcb::cc::driver::{outer_closed_nl_cutoff, EA_CHANNELS};
use crate::dcb::cc::ea::{EaHamiltonian, EaTensor};
use crate::dcb::dirac_fock::{
    validate_closed_core, DcbConfig, DiracFockAtom, VALID_CLOSED_CORE_ELECTRONS,
};
use crate::dcb::fno::{
    build_fno_coulomb_space_with_multipoles, compute_valence_2p_ci_virtual_rdm,
    operator_response_virtual_rdms, FnoConfig,
};
use crate::dcb::hyperfine::{
    a_mhz, b_mhz, orbital_box_edge_weight, reduced_e2_hfs, reduced_e2_hfs_matrix, reduced_m1,
    reduced_m1_matrix, NuclearMagnetizationModel, UniformBall,
};
use crate::dcb::multipole::{lande_g, reduced_magnetic_dipole_matrix_with_qed};
use crate::dcb::nucleus::{NuclearModel, DEFAULT_FERMI_SKIN_FM};
use crate::nuclear_data::{NuclearData, NuclearRecord};
use crate::Method;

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
    /// Dipole nuclear form factor with Zemach radius `r_Z = (35 / (8 sqrt(12))) r_rms`
    /// (analytic bound-state QED for one-electron S states).
    DipoleZemach { r_zemach_bohr: f64 },
}

impl From<NuclearMagnetizationModel> for HyperfineMagnetizationModel {
    fn from(model: NuclearMagnetizationModel) -> Self {
        match model {
            NuclearMagnetizationModel::Point => Self::Point,
            NuclearMagnetizationModel::UniformBall { r_mag_bohr } => {
                Self::UniformBall { r_mag_bohr }
            }
            NuclearMagnetizationModel::FermiChargeLike => Self::FermiChargeLike,
        }
    }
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
const MAX_EDGE_WEIGHT: f64 = 1e-3;
/// Outer-10% threshold above which clamped DKB wall compression can exceed ~1% on hyperfine A.
pub(crate) const WARN_EDGE_WEIGHT: f64 = 1e-4;
/// Upper bound on automatic cavity expansion (`r_max`, Bohr) for excited states before callers
/// should switch to explicit QDT channel scaling (`hyperfine_a_qdt_scaled`).
const MAX_CAVITY_R_MAX: f64 = 230.0;

/// Select an ab initio radial cavity `(r_max, n_spans)` that localizes `(l, ordinal)` without
/// clamped-wall compression or outer-span node under-resolution, leaving principal `ordinal == 0`
/// channels on the standard `45 a0` grid.
fn cavity_for_state(
    l: usize,
    ordinal: usize,
    z_net: u32,
    bare_core: bool,
    principal: bool,
) -> (f64, usize) {
    if principal {
        return (DcbConfig::COMMAND_R_MAX, DcbConfig::COMMAND_N_SPANS);
    }
    let nu_est = (l + 1 + ordinal) as f64 + if bare_core { 0.0 } else { 1.0 };
    let r_needed = (2.0 * nu_est * nu_est + 12.0 * nu_est) / f64::from(z_net);
    let r_rounded = (r_needed / 5.0).ceil() * 5.0;
    let r_max = r_rounded.clamp(DcbConfig::COMMAND_R_MAX, MAX_CAVITY_R_MAX);
    // Sinh knots widen exponentially toward `r_max`; scaling spans linearly with `r_max - 45`
    // (~1 span per 4.5 a0, calibrated against exact 1H nP1/2 through n=8 to <0.1%) keeps both
    // the core and outer radial nodes cleanly resolved.
    let extra_spans = if r_max > DcbConfig::COMMAND_R_MAX {
        ((r_max - DcbConfig::COMMAND_R_MAX) / 4.5).ceil() as usize
    } else {
        0
    };
    let n_spans = (DcbConfig::COMMAND_N_SPANS + extra_spans).min(76);
    (r_max, n_spans)
}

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
    let anchor_out = hyperfine_a_inner(species, &anchor_label, cache_dir, include_df_baseline)?;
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
        }),
    })
}

fn require_localized_orbital(
    label: &str,
    orbital: &str,
    energy: f64,
    edge: f64,
    r_max: f64,
) -> Result<(), String> {
    if energy < 0.0 && (0.0..=MAX_EDGE_WEIGHT).contains(&edge) {
        return Ok(());
    }
    Err(format!(
        "{label} outside the radial box range: the {orbital} orbital must be bound and have at most \
         {MAX_EDGE_WEIGHT} probability in the outer 10% of the {r_max} a0 cavity \
         (energy {energy:.5} Ha, probability {edge:.3e})"
    ))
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
    hyperfine_a_inner(species, state, cache_dir, true)
}

/// Compute hyperfine constants for `level`/`transition` shifts, skipping the optional DF baseline
/// when an analytic bound-state QED value already supplies the primary constants.
pub(crate) fn hyperfine_a_for_level(
    species: &str,
    state: &str,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
    hyperfine_a_inner(species, state, cache_dir, false)
}

fn hyperfine_a_inner(
    species: &str,
    state: &str,
    cache_dir: Option<&Path>,
    include_df_baseline: bool,
) -> Result<HyperfineAOutput, String> {
    let (nucleus, charge) = NuclearData::for_species(species)
        .ok_or_else(|| format!("no evaluated nuclear data for {species:?}"))?;
    let z = nucleus.z;
    let electrons = z.checked_sub(charge).ok_or_else(|| format!("invalid charge for {species}"))?;
    let closed_shell =
        VALID_CLOSED_CORE_ELECTRONS.iter().rfind(|&&count| count <= electrons).unwrap();
    let valence = electrons - closed_shell;
    if valence == 2 {
        return divalent_hyperfine_with_cache(species, state, nucleus, charge, cache_dir);
    }
    if valence != 1 {
        return Err(format!(
            "hyperfine A requires one or two valence electrons; {species} has {valence} valence electrons"
        ));
    }
    let z_net = charge + 1;
    let core = validate_closed_core(z, z_net)?;
    let spin = nucleus.spin.value;
    if spin == 0.0 {
        return Err(format!("hyperfine A is undefined for {species}: nuclear spin is zero"));
    }
    let mu = nucleus
        .mu_n
        .as_ref()
        .filter(|mu| mu.value != 0.0)
        .ok_or_else(|| format!("no nonzero nuclear magnetic moment for {species}"))?;
    let radius = nucleus
        .r_rms_fm
        .as_ref()
        .ok_or_else(|| format!("no evaluated nuclear charge radius for {species}"))?;
    let state = parse_fine_structure_state(state)?;
    let label = state.display_label();
    let kappa = kappa_from_lj(state.l, state.j);
    let occupied = core.iter().filter(|&&(_, _, _, k)| k == kappa).count();
    let ordinal = state
        .n
        .checked_sub(state.l + 1 + occupied)
        .ok_or_else(|| format!("{label} is occupied in the closed-shell core"))?;

    let principal = !core.is_empty() && ordinal == 0 && EA_CHANNELS.contains(&kappa);
    let (r_max, n_spans) = cavity_for_state(state.l, ordinal, z_net, core.is_empty(), principal);
    let mut cfg = DcbConfig::standard(z, Some(nucleus.a), z_net);
    cfg.r_max = r_max;
    cfg.n_spans = n_spans;
    cfg.l_max = 3;
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
        z,
        radius.value,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    let q = nucleus.q_barn.as_ref();
    let q_value = q.map(|q| q.value);
    let b_reason = if state.j < 1.0 {
        Some("J < 1 (no electric quadrupole interaction)")
    } else if spin < 1.0 {
        Some("I < 1 (no nuclear electric quadrupole moment)")
    } else if q.is_none() {
        Some("no evaluated nuclear quadrupole moment Q_barn")
    } else {
        None
    };
    let suffix = if charge == 1 { "+" } else { "" };
    let species_name = format!("{}{suffix}", nucleus.isotope);
    let stored_measurement =
        load_atom(&species_name).ok().and_then(|atom| stored_hyperfine(&atom, &state, nucleus));

    if core.is_empty() {
        return solve_one_electron_hyperfine(
            cfg,
            &state,
            (kappa, ordinal),
            charge,
            species_name,
            nucleus,
            spin,
            mu,
            q,
            b_reason,
            stored_measurement,
            include_df_baseline,
            cache_dir,
        );
    }

    if state.l > cfg.l_max || ordinal >= DcbConfig::COMMAND_N_VIRT {
        return Err(format!("{label} outside the radial box basis (maximum L = {}, {} virtual orbitals per channel)", cfg.l_max, DcbConfig::COMMAND_N_VIRT));
    }
    let magnetization_model: HyperfineMagnetizationModel =
        UniformBall::from_nuclear_model(&cfg.nuclear).into();
    let targets = if principal {
        if state.l <= 1 {
            vec![(-1, 0), (1, 0), (-2, 0)]
        } else {
            vec![(2, 0), (-3, 0)]
        }
    } else if state.l >= 1 {
        // Both fine-structure partners (j = l ± 1/2) share the exact same cavity `(r_max, n_spans)`
        // and closed-shell CCSD core; solve them together to halve excited-state wall time.
        vec![(state.l as i32, ordinal), (-((state.l as i32) + 1), ordinal)]
    } else {
        vec![(kappa, ordinal)]
    };
    #[cfg(not(target_arch = "wasm32"))]
    let box_cfg = (cfg.r_max, cfg.n_spans, cfg.l_max);
    let solve = || {
        solve_hyperfine_table(cfg, (kappa, ordinal), principal, &targets, spin, mu.value, q_value)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let table = if let Some(dir) = cache_dir {
        let key = (
            env!("CARGO_PKG_VERSION"),
            z,
            nucleus.a,
            nucleus.mass_u.value,
            charge,
            radius.value,
            spin,
            mu.value,
            q_value,
            box_cfg,
            &targets,
        );
        let inputs = serde_json::to_vec(&key).map_err(|err| err.to_string())?;
        let hash = crate::disk_cache::fnv1a(&inputs);
        let path =
            dir.join(format!("hyperfine_ccsd_v5_z{z}_a{}_q{charge}_{hash:016x}.json", nucleus.a));
        let cached = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<HyperfineTable>(&bytes).ok())
            .filter(|table| targets.iter().all(|(k, _)| table.contains_key(k)));
        if let Some(table) = cached {
            table
        } else {
            let table = solve()?;
            serde_json::to_vec(&table)
                .ok()
                .and_then(|bytes| {
                    let cached = serde_json::from_slice(&bytes).ok()?;
                    let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
                    Some(cached)
                })
                .unwrap_or(table)
        }
    } else {
        solve()?
    };
    #[cfg(target_arch = "wasm32")]
    let table = {
        let _ = cache_dir;
        solve()?
    };
    let constants = table[&kappa].as_ref().map_err(Clone::clone)?;
    let box_warning = (constants.box_edge_weight > WARN_EDGE_WEIGHT).then(|| {
        format!(
            "outer-10% probability {:.3e} in the {} a0 cavity exceeds {:.1e}; clamped-wall compression can bias hyperfine A by several percent",
            constants.box_edge_weight, r_max, WARN_EDGE_WEIGHT
        )
    });
    Ok(HyperfineAOutput {
        methods: vec![Method::EaEomCcsd],
        species: species_name,
        state: label,
        a_mhz: constants.a_mhz,
        a_df_mhz: Some(constants.a_df_mhz),
        b_mhz: constants.b_mhz,
        b_df_mhz: constants.b_df_mhz,
        a_2p_ci_mhz: None,
        b_2p_ci_mhz: None,
        b_reason: b_reason.map(str::to_owned),
        bohr_weisskopf_rel_shift: constants.bohr_weisskopf_rel_shift,
        box_edge_weight: constants.box_edge_weight,
        box_warning,
        df_bohr_weisskopf_rel_shift: None,
        df_box_edge_weight: None,
        df_magnetization_model: None,
        ccsd_converged: true,
        nuclear: NuclearInputs {
            spin,
            spin_source: nucleus.spin.source.clone(),
            mu_n: mu.value,
            sigma: mu.sigma,
            source: mu.source.clone(),
            locator: mu.locator.clone(),
            q_barn: q_value,
            q_sigma: q.and_then(|q| q.sigma),
            q_source: q.map(|q| q.source.clone()),
            magnetization_model,
        },
        stored_measurement,
        qdt_scaling: None,
    })
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
struct OneElectronDfBaseline {
    a_df: f64,
    b_df: Option<f64>,
    shift: f64,
    edge: f64,
}

#[allow(clippy::too_many_arguments)]
fn solve_one_electron_hyperfine(
    cfg: DcbConfig,
    state: &StateSpec,
    requested: (i32, usize),
    charge: u32,
    species: String,
    nucleus: &NuclearRecord,
    spin: f64,
    mu: &crate::nuclear_data::NuclearValue,
    q: Option<&crate::nuclear_data::NuclearValue>,
    b_reason: Option<&'static str>,
    stored_measurement: Option<StoredHyperfine>,
    include_df_baseline: bool,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
    let label = state.display_label();
    let (kappa, ordinal) = requested;
    let r_max = cfg.r_max;
    let ball = UniformBall::from_nuclear_model(&cfg.nuclear);
    let point = NuclearMagnetizationModel::Point;
    let quadrupole = UniformBall::quadrupole_from_nuclear_model(&cfg.nuclear);
    let q_value = q.map(|q| q.value);
    let q_active = q_value.filter(|_| spin >= 1.0);
    let mu_red = bare_nucleus_rydberg_cm(nucleus.mass_u.value, cfg.z) / R_INF_CM;
    let qed_a = bound_qed_hyperfine_a_with_mu(f64::from(cfg.z), mu_red, state, nucleus)
        .ok()
        .filter(|res| res.a_mhz.is_finite() && res.finite_size_rel_shift.is_finite());

    let compute_df_baseline = || -> Result<OneElectronDfBaseline, String> {
        if state.l > cfg.l_max || ordinal >= DcbConfig::COMMAND_N_VIRT {
            return Err(format!(
                "{label} outside the radial box basis (maximum L = {}, {} virtual orbitals per channel)",
                cfg.l_max,
                DcbConfig::COMMAND_N_VIRT
            ));
        }
        let solve_uncached = || -> Result<OneElectronDfBaseline, String> {
            let df = DiracFockAtom::solve(cfg.clone());
            if !df.scf_converged {
                return Err(format!(
                    "four-component Dirac-Fock failed to converge (residual {:.3e})",
                    df.scf_final_dv
                ));
            }
            let bare = localized_df_orbital(&df, kappa, ordinal)?;
            let j = bare.j;
            let edge = orbital_box_edge_weight(&df, bare);
            let a_df = a_mhz(reduced_m1(&df, bare, bare, ball), j, spin, mu.value);
            let a_point = a_mhz(reduced_m1(&df, bare, bare, point), j, spin, mu.value);
            let b_df = q_active
                .filter(|_| j >= 1.0)
                .map(|qv| b_mhz(j, qv, reduced_e2_hfs(&df, bare, bare, quadrupole)));
            let shift = if a_point != 0.0 { (a_df - a_point) / a_point } else { 0.0 };
            if ![a_df, a_point, shift, edge].into_iter().chain(b_df).all(f64::is_finite) {
                return Err("nonphysical one-electron Dirac-Fock hyperfine result".into());
            }
            Ok(OneElectronDfBaseline { a_df, b_df, shift, edge })
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(dir) = cache_dir {
            let radius_fm = nucleus.r_rms_fm.as_ref().map(|r| r.value);
            let key = (
                env!("CARGO_PKG_VERSION"),
                cfg.z,
                nucleus.a,
                charge,
                radius_fm,
                spin,
                mu.value,
                q_value,
                (cfg.r_max, cfg.n_spans, cfg.l_max),
                (kappa, ordinal),
            );
            let inputs = serde_json::to_vec(&key).map_err(|err| err.to_string())?;
            let hash = crate::disk_cache::fnv1a(&inputs);
            let path = dir.join(format!(
                "hyperfine_df1e_v1_z{}_a{}_q{charge}_{hash:016x}.json",
                cfg.z, nucleus.a
            ));
            if let Some(cached) = std::fs::read(&path)
                .ok()
                .and_then(|bytes| serde_json::from_slice::<OneElectronDfBaseline>(&bytes).ok())
            {
                return Ok(cached);
            }
            let computed = solve_uncached()?;
            if let Ok(bytes) = serde_json::to_vec(&computed) {
                let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
            }
            return Ok(computed);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = (cache_dir, charge);
        solve_uncached()
    };

    if let Some(qed) = qed_a {
        let b_final = if q_active.is_some() && state.j >= 1.0 {
            bound_qed_hyperfine_b_mhz_with_mu(f64::from(cfg.z), mu_red, state, nucleus)
                .ok()
                .flatten()
                .filter(|v| v.is_finite())
        } else {
            None
        };
        let df_base = if include_df_baseline { compute_df_baseline().ok() } else { None };
        let magnetization_model = match qed.r_zemach_bohr {
            Some(r_zemach_bohr) => HyperfineMagnetizationModel::DipoleZemach { r_zemach_bohr },
            None => HyperfineMagnetizationModel::Point,
        };
        return Ok(HyperfineAOutput {
            methods: vec![Method::HydrogenAnalytic, Method::BoundStateQed],
            species,
            state: label,
            a_mhz: qed.a_mhz,
            a_df_mhz: df_base.map(|b| b.a_df),
            b_mhz: b_final,
            b_df_mhz: df_base.and_then(|b| b.b_df),
            a_2p_ci_mhz: None,
            b_2p_ci_mhz: None,
            b_reason: b_reason.map(str::to_owned),
            bohr_weisskopf_rel_shift: qed.finite_size_rel_shift,
            box_edge_weight: 0.0,
            box_warning: None,
            df_bohr_weisskopf_rel_shift: df_base.map(|b| b.shift),
            df_box_edge_weight: df_base.map(|b| b.edge),
            df_magnetization_model: df_base.map(|_| ball.into()),
            ccsd_converged: true,
            nuclear: NuclearInputs {
                spin,
                spin_source: nucleus.spin.source.clone(),
                mu_n: mu.value,
                sigma: mu.sigma,
                source: mu.source.clone(),
                locator: mu.locator.clone(),
                q_barn: q_value,
                q_sigma: q.and_then(|q| q.sigma),
                q_source: q.map(|q| q.source.clone()),
                magnetization_model,
            },
            stored_measurement,
            qdt_scaling: None,
        });
    }

    let OneElectronDfBaseline { a_df, b_df, shift, edge } = compute_df_baseline()?;
    let box_warning = (edge > WARN_EDGE_WEIGHT).then(|| {
        format!(
            "outer-10% probability {:.3e} in the {} a0 cavity exceeds {:.1e}; clamped-wall compression can bias hyperfine A by several percent",
            edge, r_max, WARN_EDGE_WEIGHT
        )
    });
    Ok(HyperfineAOutput {
        methods: vec![Method::DiracFock],
        species,
        state: label,
        a_mhz: a_df,
        a_df_mhz: Some(a_df),
        b_mhz: b_df,
        b_df_mhz: b_df,
        a_2p_ci_mhz: None,
        b_2p_ci_mhz: None,
        b_reason: b_reason.map(str::to_owned),
        bohr_weisskopf_rel_shift: shift,
        box_edge_weight: edge,
        box_warning,
        df_bohr_weisskopf_rel_shift: None,
        df_box_edge_weight: None,
        df_magnetization_model: None,
        ccsd_converged: true,
        nuclear: NuclearInputs {
            spin,
            spin_source: nucleus.spin.source.clone(),
            mu_n: mu.value,
            sigma: mu.sigma,
            source: mu.source.clone(),
            locator: mu.locator.clone(),
            q_barn: q_value,
            q_sigma: q.and_then(|q| q.sigma),
            q_source: q.map(|q| q.source.clone()),
            magnetization_model: ball.into(),
        },
        stored_measurement,
        qdt_scaling: None,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct HyperfineConstants {
    a_mhz: f64,
    a_df_mhz: f64,
    b_mhz: Option<f64>,
    b_df_mhz: Option<f64>,
    bohr_weisskopf_rel_shift: f64,
    #[serde(default)]
    box_edge_weight: f64,
}

// An unbound or nonlocal orbital in one channel need not invalidate the others.
type HyperfineTable = BTreeMap<i32, Result<HyperfineConstants, String>>;

fn localized_df_orbital(
    df: &DiracFockAtom,
    kappa: i32,
    ordinal: usize,
) -> Result<&DiracSpinor, String> {
    let occupied = df.core_orbitals.iter().filter(|o| o.kappa == kappa).count();
    let r_max = df.cfg.r_max;
    let l = l_from_kappa(kappa);
    let n = l + 1 + occupied + ordinal;
    let label = format!("{n}{}{}/2", crate::constants::l_letter(l), 2 * kappa.abs() - 1);
    let bare = df
        .spectrum
        .get(&kappa)
        .and_then(|orbitals| orbitals.get(occupied + ordinal))
        .ok_or_else(|| format!("{label} is absent from the {r_max} a0 radial box spectrum"))?;
    require_localized_orbital(
        &label,
        "Dirac-Fock",
        bare.energy_au,
        orbital_box_edge_weight(df, bare),
        r_max,
    )?;
    Ok(bare)
}

#[allow(clippy::too_many_arguments)]
fn solve_hyperfine_table(
    cfg: DcbConfig,
    requested: (i32, usize),
    principal: bool,
    targets: &[(i32, usize)],
    spin: f64,
    mu: f64,
    q: Option<f64>,
) -> Result<HyperfineTable, String> {
    let df = DiracFockAtom::solve(cfg);
    if !df.scf_converged {
        return Err(format!(
            "four-component Dirac-Fock failed to converge (residual {:.3e})",
            df.scf_final_dv
        ));
    }
    let (kappa, ordinal) = requested;
    let _bare = localized_df_orbital(&df, kappa, ordinal)?;
    let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let point = NuclearMagnetizationModel::Point;
    let quadrupole = UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear);
    let q = q.filter(|_| spin >= 1.0);

    let l_max = df.cfg.l_max;
    let occupied_l = df.core_orbitals.iter().map(|o| o.l).max().unwrap_or(0);
    let n_fno = 8usize;
    let extra_spans = df.cfg.n_spans.saturating_sub(DcbConfig::COMMAND_N_SPANS);
    let mut solver_cfg = LccsdConfig {
        l_max,
        k_max: 2 * l_max.max(occupied_l),
        n_virt_per_kappa: (24 + extra_spans / 2).min(40).max(ordinal + 12),
        core_min_energy_au: None,
        kernel_rank_tol: 1e-12,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
    let full = CoulombSpace::build(&df, &solver_cfg);
    // Always freeze the lowest canonical valence orbitals across EA channels alongside the
    // requested excited state so core-valence relaxation is never degraded for ordinal >= 1,
    // while focusing the valence MP2 and M1-response natural-orbital density matrices on the
    // requested target states.
    let mut frozen_valence_by_kappa: BTreeMap<i32, usize> = BTreeMap::new();
    for k in EA_CHANNELS {
        if full.virt_by_kap.get(&k).is_some_and(|orbs| !orbs.is_empty()) {
            frozen_valence_by_kappa.insert(k, 1);
        }
    }
    let requested_in_space: Vec<_> = targets
        .iter()
        .copied()
        .filter(|&(k, ord)| full.virt_by_kap.get(&k).is_some_and(|orbs| ord < orbs.len()))
        .collect();
    for &(k, ord) in &requested_in_space {
        let entry = frozen_valence_by_kappa.entry(k).or_insert(0);
        if ord + 1 > *entry {
            *entry = ord + 1;
        }
    }
    let fno_valence_states: Vec<_> = if principal {
        EA_CHANNELS
            .into_iter()
            .filter(|k| full.virt_by_kap.get(k).is_some_and(|orbs| !orbs.is_empty()))
            .map(|k| (k, 0))
            .collect()
    } else {
        requested_in_space
    };
    let m1_full = reduced_m1_matrix(&df, &full, ball);
    let (d_m1_core, d_m1_val) = operator_response_virtual_rdms(
        &full,
        &m1_full,
        &fno_valence_states,
        &frozen_valence_by_kappa,
    );
    let fno = FnoConfig {
        l_max,
        n_virt_keep_per_kappa: n_fno,
        frozen_valence_by_kappa,
        valence_states: fno_valence_states,
        compute_fno_mp2_diagnostics: false,
        kernel_rank_tol: solver_cfg.kernel_rank_tol,
        min_secondary_per_kappa: 4,
        core_weight: 0.25,
        valence_weight: 0.50,
        extra_virtual_rdms: vec![(0.125, d_m1_core), (0.125, d_m1_val)],
        core_min_energy_au: None,
        ..FnoConfig::default()
    };
    let cs = build_fno_coulomb_space_with_multipoles(&df, &full, &fno, solver_cfg.k_max).cs_fno;
    drop(full);
    solver_cfg.n_virt_per_kappa = n_fno;
    let cc = solve_ccsd_core(&cs, &solver_cfg);
    if !cc.is_converged() {
        return Err(format!(
            "CCSD core failed to converge (residual {:.3e})",
            cc.core.final_residual
        ));
    }
    let base = EaHamiltonian::new(&cs, &cc, kappa).map_err(|err| err.to_string())?;
    let m1_ball = reduced_m1_matrix(&df, &cs, ball);
    let m1_point = reduced_m1_matrix(&df, &cs, point);
    let e2 = q.map(|q| (q, reduced_e2_hfs_matrix(&df, &cs, quadrupole)));

    let solve_channel = |k, ord| -> anyhow::Result<HyperfineConstants> {
        let bare = localized_df_orbital(&df, k, ord).map_err(anyhow::Error::msg)?;
        let v_idx =
            cs.virt_by_kap.get(&k).and_then(|orbs| orbs.get(ord)).copied().ok_or_else(|| {
                anyhow::anyhow!("EA orbital kappa={k}, ordinal={ord} is absent from the FNO basis")
            })?;
        let other_sector;
        let sector = if k == kappa {
            &base
        } else {
            other_sector = base.with_symmetry(k)?;
            &other_sector
        };
        let valence = solve_ccsd_valence(&cs, &cc, v_idx, &solver_cfg);
        anyhow::ensure!(
            residual_converged(valence.final_residual, solver_cfg.tol),
            "EA kappa={k}, ordinal={ord} failed to converge (residual {:.3e})",
            valence.final_residual
        );
        let root = sector.root(&valence)?;
        anyhow::ensure!(
            root.energy < 0.0,
            "EA root kappa={k}, ordinal={ord} is unbound (energy {:.5} Ha)",
            root.energy
        );
        let moment = |rank, matrix: &[f64]| {
            Ok::<_, anyhow::Error>(
                EaTensor::new(sector, sector, rank, matrix)?.moment(&root.left, &root.right),
            )
        };
        let j = bare.j;
        let a = a_mhz(moment(1, &m1_ball)?, j, spin, mu);
        let a_df = a_mhz(reduced_m1(&df, bare, bare, ball), j, spin, mu);
        let a_point = a_mhz(moment(1, &m1_point)?, j, spin, mu);
        let (b, b_df) = if let Some((q, matrix)) = e2.as_ref().filter(|_| j >= 1.0) {
            (
                Some(b_mhz(j, *q, moment(2, matrix)?)),
                Some(b_mhz(j, *q, reduced_e2_hfs(&df, bare, bare, quadrupole))),
            )
        } else {
            (None, None)
        };
        let edge = orbital_box_edge_weight(&df, bare);
        hyperfine_constants(a, a_df, a_point, b, b_df, edge).map_err(anyhow::Error::msg)
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        Ok(targets
            .par_iter()
            .map(|&(k, ord)| (k, solve_channel(k, ord).map_err(|err| err.to_string())))
            .collect())
    }
    #[cfg(target_arch = "wasm32")]
    Ok(targets
        .iter()
        .map(|&(k, ord)| (k, solve_channel(k, ord).map_err(|err| err.to_string())))
        .collect())
}

fn parse_divalent_state(state: &str) -> Result<StateSpec, String> {
    let parsed = StateSpec::parse(state).map_err(|err| err.to_string())?;
    let integer_spin = parsed.s == 0.0 || parsed.s == 1.0;
    let integer_j = parsed.j >= 0.0 && (parsed.j - parsed.j.round()).abs() < 1e-9;
    if parsed.f.is_some() || !integer_spin || !integer_j || parsed.n <= parsed.l {
        return Err(
            "divalent hyperfine requires an integer-J LSJ state (e.g. 5_3P1, 5_3P2, 4_3D2) with no F"
                .into(),
        );
    }
    if parsed.j < 1.0 {
        return Err(format!(
            "hyperfine A is undefined for {} (J = 0 has no diagonal hyperfine splitting)",
            parsed.display_label()
        ));
    }
    let lf = parsed.l as f64;
    if parsed.j < (lf - parsed.s).abs() - 1e-9 || parsed.j > lf + parsed.s + 1e-9 {
        return Err(format!(
            "invalid divalent LSJ term {}: J={} violates |L-S| <= J <= L+S",
            parsed.display_label(),
            parsed.j
        ));
    }
    if parsed.l > 2 {
        return Err(format!(
            "divalent hyperfine currently supports low-lying S, P, and D states (l <= 2); got {}",
            parsed.display_label()
        ));
    }
    Ok(parsed)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DivalentSectorEntry {
    l: usize,
    s: usize,
    constants: HyperfineConstants,
}

type DivalentHyperfineSectorTable = Vec<DivalentSectorEntry>;

fn find_divalent_entry(
    table: &[DivalentSectorEntry],
    l: usize,
    s: usize,
) -> Option<&HyperfineConstants> {
    table.iter().find(|entry| entry.l == l && entry.s == s).map(|entry| &entry.constants)
}

fn divalent_hyperfine_with_cache(
    species: &str,
    state: &str,
    nucleus: &NuclearRecord,
    charge: u32,
    cache_dir: Option<&Path>,
) -> Result<HyperfineAOutput, String> {
    let z = nucleus.z;
    let spin = nucleus.spin.value;
    if spin == 0.0 {
        return Err(format!("hyperfine A is undefined for {species}: nuclear spin is zero"));
    }
    let mu = nucleus
        .mu_n
        .as_ref()
        .filter(|mu| mu.value != 0.0)
        .ok_or_else(|| format!("no nonzero nuclear magnetic moment for {species}"))?;
    let radius = nucleus
        .r_rms_fm
        .as_ref()
        .ok_or_else(|| format!("no evaluated nuclear charge radius for {species}"))?;
    let z_net = charge + 2;
    let core = validate_closed_core(z, z_net)?;
    if core.is_empty() {
        return Err(format!(
            "DEA-EOM-CCSD hyperfine requires a nonempty closed-shell X^2+ core (Z >= 4); got {species}"
        ));
    }
    let parsed = parse_divalent_state(state)?;
    let label = parsed.display_label();
    let s_int = parsed.s.round() as usize;
    let j_tot = parsed.j.round() as usize;
    let parity = (parsed.l % 2) as u8;

    let n_s0 = 1 + core.iter().filter(|&&(_, l, _, _)| l == 0).count();
    let kap_l = -((parsed.l as i32) + 1);
    let n_l0 = parsed.l + 1 + core.iter().filter(|&&(_, _, _, k)| k == kap_l).count();
    let ord = if parsed.l == 0 {
        if parsed.n <= n_s0 {
            return Err(format!(
                "{label} is Pauli-forbidden or occupied in the ground ns^2 shell (lowest 3S1 is {}_3S1)",
                n_s0 + 1
            ));
        }
        parsed.n - (n_s0 + 1)
    } else {
        if parsed.n < n_l0 {
            return Err(format!("{label} is occupied in the closed-shell core"));
        }
        parsed.n - n_l0
    };
    if ord != 0 {
        return Err(format!(
            "divalent hyperfine currently supports principal valence states (ns np, ns (n-1)d/nd, ns (n+1)s); {label} is higher-lying (ordinal {ord})"
        ));
    }

    if expected_divalent_sector_terms(j_tot, parity).is_none() {
        return Err(format!(
            "unsupported divalent hyperfine sector (J={j_tot}, parity={parity}) for {label}"
        ));
    }

    const DEA_L_MAX: usize = 3;
    const DEA_N_FNO: usize = 4;
    const DEA_R_MAX: f64 = 40.0;
    const DEA_N_SPANS: usize = 32;
    const DEA_MAX_CORE_NL: usize = 3;
    const DEA_MAX_SECTOR_ROOTS: usize = 8;

    let occupied_l = core.iter().map(|&(_, l, _, _)| l).max().unwrap_or(0);
    let mut cfg = DcbConfig::standard(z, Some(nucleus.a), z_net);
    cfg.l_max = DEA_L_MAX.max(occupied_l);
    cfg.r_max = DEA_R_MAX;
    cfg.n_spans = DEA_N_SPANS;
    cfg.order_k = cfg.order_k.max(cfg.l_max + 3);
    cfg.n_gauss = cfg.order_k + 2;
    cfg.nuclear = NuclearModel::fermi_with_diffuseness(
        z,
        radius.value,
        DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln()),
    );
    let q = nucleus.q_barn.as_ref();
    let q_value = q.map(|q| q.value);
    let magnetization_model = UniformBall::from_nuclear_model(&cfg.nuclear);

    let solve = || {
        solve_divalent_hyperfine_sector(
            cfg,
            DEA_L_MAX,
            DEA_N_FNO,
            DEA_MAX_CORE_NL,
            j_tot,
            parity,
            DEA_MAX_SECTOR_ROOTS,
            spin,
            mu.value,
            q_value,
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    let table = if let Some(dir) = cache_dir {
        let key = (
            env!("CARGO_PKG_VERSION"),
            z,
            nucleus.a,
            charge,
            radius.value,
            spin,
            mu.value,
            q_value,
            DEA_L_MAX,
            DEA_N_FNO,
            DEA_R_MAX,
            DEA_N_SPANS,
            DEA_MAX_CORE_NL,
            j_tot,
            parity,
            DEA_MAX_SECTOR_ROOTS,
        );
        let inputs = serde_json::to_vec(&key).map_err(|err| err.to_string())?;
        let hash = crate::disk_cache::fnv1a(&inputs);
        let path = dir.join(format!(
            "hyperfine_dea_v3_z{z}_a{}_q{charge}_j{j_tot}_p{parity}_{hash:016x}.json",
            nucleus.a
        ));
        let cached = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<DivalentHyperfineSectorTable>(&bytes).ok());
        if let Some(table) = cached {
            table
        } else {
            let (table, complete) = solve()?;
            if complete {
                serde_json::to_vec(&table)
                    .ok()
                    .and_then(|bytes| {
                        let cached = serde_json::from_slice(&bytes).ok()?;
                        let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
                        Some(cached)
                    })
                    .unwrap_or(table)
            } else {
                table
            }
        }
    } else {
        solve()?.0
    };
    #[cfg(target_arch = "wasm32")]
    let table = {
        let _ = cache_dir;
        solve()?.0
    };

    let constants = find_divalent_entry(&table, parsed.l, s_int).ok_or_else(|| {
        format!(
            "DEA-EOM-CCSD sector (J={j_tot}, parity={parity}) did not resolve a dominant ns n{} state for {species} {label}",
            crate::constants::l_letter(parsed.l)
        )
    })?;
    if constants.box_edge_weight > MAX_EDGE_WEIGHT {
        return Err(format!(
            "{label} outside the radial box range: outer-10% probability {:.3e} exceeds {MAX_EDGE_WEIGHT} in the {DEA_R_MAX} a0 cavity",
            constants.box_edge_weight
        ));
    }
    let b_reason = if spin < 1.0 {
        Some("I < 1 (no nuclear electric quadrupole moment)")
    } else if q.is_none() {
        Some("no evaluated nuclear quadrupole moment Q_barn")
    } else {
        None
    };
    let suffix = if charge == 1 { "+" } else { "" };
    let species_name = format!("{}{suffix}", nucleus.isotope);
    let box_warning = (constants.box_edge_weight > WARN_EDGE_WEIGHT).then(|| {
        format!(
            "outer-10% probability {:.3e} in the {DEA_R_MAX} a0 cavity exceeds {:.1e}; clamped-wall compression can bias hyperfine A by several percent",
            constants.box_edge_weight, WARN_EDGE_WEIGHT
        )
    });
    Ok(HyperfineAOutput {
        methods: vec![Method::DeaEomCcsd],
        species: species_name,
        state: label,
        a_mhz: constants.a_mhz,
        a_df_mhz: None,
        b_mhz: constants.b_mhz,
        b_df_mhz: None,
        a_2p_ci_mhz: Some(constants.a_df_mhz),
        b_2p_ci_mhz: constants.b_df_mhz,
        b_reason: b_reason.map(str::to_owned),
        bohr_weisskopf_rel_shift: constants.bohr_weisskopf_rel_shift,
        box_edge_weight: constants.box_edge_weight,
        box_warning,
        df_bohr_weisskopf_rel_shift: None,
        df_box_edge_weight: None,
        df_magnetization_model: None,
        ccsd_converged: true,
        nuclear: NuclearInputs {
            spin,
            spin_source: nucleus.spin.source.clone(),
            mu_n: mu.value,
            sigma: mu.sigma,
            source: mu.source.clone(),
            locator: mu.locator.clone(),
            q_barn: q_value,
            q_sigma: q.and_then(|q| q.sigma),
            q_source: q.map(|q| q.source.clone()),
            magnetization_model: magnetization_model.into(),
        },
        stored_measurement: None,
        qdt_scaling: None,
    })
}

/// Per-`kappa` outer-10% radial overlap matrices `S_edge^(kappa)[i, j] = \int_{r >= 0.9 r_max} (P_i P_j + Q_i Q_j) dr`
/// so contracting with the coherent 2p 1-RDM includes all off-diagonal radial interference terms
/// and is strictly invariant under unitary FNO orbital rotations.
fn virtual_edge_overlap_matrices(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
) -> BTreeMap<i32, colmat::Mat<f64>> {
    let edge = 0.9 * df.cfg.r_max;
    let outer_idx: Vec<usize> =
        df.grid.r.iter().enumerate().filter_map(|(i, &r)| (r >= edge).then_some(i)).collect();
    let mut mats = BTreeMap::new();
    for (&kap, ids) in &cs.virt_by_kap {
        let n = ids.len();
        let mut s = colmat::Mat::zeros(n, n);
        for i in 0..n {
            let oi = &cs.orbs[ids[i]];
            for j in i..n {
                let oj = &cs.orbs[ids[j]];
                let mut acc = 0.0;
                for &q in &outer_idx {
                    acc += df.grid.w[q] * (oi.p[q] * oj.p[q] + oi.q[q] * oj.q[q]);
                }
                s[(i, j)] = acc;
                s[(j, i)] = acc;
            }
        }
        mats.insert(kap, s);
    }
    mats
}

fn coherent_2p_box_edge_weight(
    cs: &CoulombSpace,
    edge_overlaps: &BTreeMap<i32, colmat::Mat<f64>>,
    pairs: &[crate::dcb::cc::dea::DeaPair],
    j_tot: usize,
    amps_2p: &[f64],
) -> f64 {
    let rdm = coherent_2p_virtual_1rdm(cs, pairs, j_tot, amps_2p);
    let mut total = 0.0;
    for (&kap, rho) in &rdm {
        if let Some(s) = edge_overlaps.get(&kap) {
            for i in 0..rho.nrows() {
                for j in 0..rho.ncols() {
                    total += rho[(i, j)] * s[(i, j)];
                }
            }
        }
    }
    total.max(0.0)
}

/// Neutral-screened (`V^{N-1}` = `F(X^{2+}) + J_{ns}`) principal valence orbitals represented in
/// the active FNO basis `cs`, used to verify principal radial identity via coherent 1-RDM
/// occupations `<phi | rho^(kappa) | phi>`.
struct ScreenedPrincipalOrbitals {
    /// Principal `ns_{1/2}` and `(n+1)s_{1/2}` vectors in `cs.virt_by_kap[&-1]`.
    ns: Option<Vec<f64>>,
    n1s: Option<Vec<f64>>,
    /// Principal `np_{1/2,3/2}` and `(n-1)d/nd_{3/2,5/2}` vectors per `kappa`.
    outer: BTreeMap<i32, Vec<f64>>,
}

impl ScreenedPrincipalOrbitals {
    fn build(df: &DiracFockAtom, cs: &CoulombSpace) -> Self {
        let occ_s = df.n_core_by_kappa.get(&-1).copied().unwrap_or(0);
        let nq = df.grid.r.len();
        let mut wv_ns = vec![0.0_f64; nq];
        if let Some(orb_ns) = df.spectrum.get(&-1).and_then(|v| v.get(occ_s)) {
            let rho_ns: Vec<f64> =
                orb_ns.p.iter().zip(&orb_ns.q).map(|(p, q)| p * p + q * q).collect();
            let g0 = &df.g_w[0];
            for (ip, dst) in wv_ns.iter_mut().enumerate() {
                let mut acc = 0.0;
                for (iq, &r) in rho_ns.iter().enumerate() {
                    acc += g0[(ip, iq)] * r;
                }
                *dst = acc;
            }
        }
        let solve_kap = |kap: i32| -> Option<colmat::Mat<f64>> {
            let ids = cs.virt_by_kap.get(&kap)?;
            let n = ids.len();
            if n == 0 {
                return None;
            }
            let mut h = colmat::Mat::zeros(n, n);
            for i in 0..n {
                let oi = &cs.orbs[ids[i]];
                for j in i..n {
                    let oj = &cs.orbs[ids[j]];
                    let mut v_scr = 0.0;
                    for q in 0..nq {
                        v_scr += wv_ns[q] * (oi.p[q] * oj.p[q] + oi.q[q] * oj.q[q]);
                    }
                    let val = v_scr + if i == j { oi.energy_au } else { 0.0 };
                    h[(i, j)] = val;
                    h[(j, i)] = val;
                }
            }
            let (_, evecs) = crate::linalg::symmetric_eigen(&h);
            Some(evecs)
        };
        let col_vec = |m: &colmat::Mat<f64>, col: usize| -> Vec<f64> {
            (0..m.nrows()).map(|i| m[(i, col)]).collect()
        };
        let (ns, n1s) = match solve_kap(-1) {
            Some(ev) => (
                (ev.ncols() >= 1).then(|| col_vec(&ev, 0)),
                (ev.ncols() >= 2).then(|| col_vec(&ev, 1)),
            ),
            None => (None, None),
        };
        let mut outer = BTreeMap::new();
        for kap in [1, -2, 2, -3] {
            if let Some(ev) = solve_kap(kap) {
                if ev.ncols() >= 1 {
                    outer.insert(kap, col_vec(&ev, 0));
                }
            }
        }
        Self { ns, n1s, outer }
    }

    fn occ(rdm: &BTreeMap<i32, colmat::Mat<f64>>, kap: i32, phi: &[f64]) -> f64 {
        let Some(rho) = rdm.get(&kap) else { return 0.0 };
        let n = phi.len().min(rho.nrows());
        let mut total = 0.0;
        for i in 0..n {
            let pi = phi[i];
            if pi == 0.0 {
                continue;
            }
            for j in 0..n {
                total += pi * rho[(i, j)] * phi[j];
            }
        }
        total
    }

    /// Return `true` iff the correlated `2p` state has dominant (> 0.5) coherent occupation in both
    /// the inner `ns` orbital and the neutral-screened principal outer `l` manifold (`(n+1)s`,
    /// `np`, or `(n-1)d/nd`), preventing higher radial excitations from being substituted.
    fn matches_principal(
        &self,
        cs: &CoulombSpace,
        pairs: &[crate::dcb::cc::dea::DeaPair],
        j_tot: usize,
        amps_2p: &[f64],
        l: usize,
    ) -> bool {
        let rdm = coherent_2p_virtual_1rdm(cs, pairs, j_tot, amps_2p);
        let Some(ns) = &self.ns else { return false };
        if Self::occ(&rdm, -1, ns) <= 0.5 {
            return false;
        }
        if l == 0 {
            let Some(n1s) = &self.n1s else { return false };
            return Self::occ(&rdm, -1, n1s) > 0.5;
        }
        let kappas = [l as i32, -((l as i32) + 1)];
        let outer_occ: f64 = kappas
            .into_iter()
            .filter_map(|kap| self.outer.get(&kap).map(|phi| Self::occ(&rdm, kap, phi)))
            .sum();
        outer_occ > 0.5
    }
}

fn expected_divalent_sector_terms(j_tot: usize, parity: u8) -> Option<&'static [(usize, usize)]> {
    match (j_tot, parity) {
        (1, 1) => Some(&[(1, 1), (1, 0)]),
        (2, 1) => Some(&[(1, 1)]),
        (1, 0) => Some(&[(0, 1), (2, 1)]),
        (2, 0) => Some(&[(2, 1), (2, 0)]),
        (3, 0) => Some(&[(2, 1)]),
        _ => None,
    }
}

fn classify_divalent_root(
    j_tot: usize,
    parity: u8,
    gj: f64,
    lw: [f64; 3],
) -> Option<(usize, usize)> {
    match (j_tot, parity) {
        (1, 1) if lw[1] > 0.5 => {
            if (gj - 1.501).abs() < 0.25 {
                Some((1, 1))
            } else if (gj - 1.000).abs() < 0.25 {
                Some((1, 0))
            } else {
                None
            }
        }
        (2, 1) if lw[1] > 0.5 && (gj - 1.501).abs() < 0.25 => Some((1, 1)),
        (1, 0) => {
            if lw[0] > 0.5 && (gj - 2.002).abs() < 0.25 {
                Some((0, 1))
            } else if lw[2] > 0.5 && (gj - 0.500).abs() < 0.25 {
                Some((2, 1))
            } else {
                None
            }
        }
        (2, 0) if lw[2] > 0.5 => {
            if (gj - 7.0 / 6.0).abs() < 0.08 {
                Some((2, 1))
            } else if (gj - 1.000).abs() < 0.08 {
                Some((2, 0))
            } else {
                None
            }
        }
        (3, 0) if lw[2] > 0.5 && (gj - 4.0 / 3.0).abs() < 0.25 => Some((2, 1)),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_divalent_hyperfine_sector(
    cfg: DcbConfig,
    l_max: usize,
    n_fno: usize,
    max_core_nl: usize,
    j_tot: usize,
    parity: u8,
    max_sector_roots: usize,
    spin: f64,
    mu: f64,
    q: Option<f64>,
) -> Result<(DivalentHyperfineSectorTable, bool), String> {
    let df = DiracFockAtom::solve(cfg);
    if !df.scf_converged {
        return Err(format!(
            "four-component Dirac-Fock failed to converge (residual {:.3e})",
            df.scf_final_dv
        ));
    }
    let cutoff = outer_closed_nl_cutoff(&df.core_orbitals, max_core_nl);
    let active_l = df
        .core_orbitals
        .iter()
        .filter(|o| cutoff.is_none_or(|min| o.energy_au >= min))
        .map(|o| o.l)
        .max()
        .unwrap_or(0);
    let mut solver_cfg = LccsdConfig {
        l_max,
        k_max: 2 * l_max.max(active_l),
        n_virt_per_kappa: 24.max(n_fno + 2),
        core_min_energy_au: cutoff,
        kernel_rank_tol: 1e-11,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
    let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let point = NuclearMagnetizationModel::Point;
    let quadrupole = UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear);
    let q = q.filter(|_| spin >= 1.0);

    let full = CoulombSpace::build(&df, &solver_cfg);
    let d_2p = compute_valence_2p_ci_virtual_rdm(&full);
    let val_states: Vec<(i32, usize)> = EA_CHANNELS
        .into_iter()
        .filter(|k| full.lowest_valence_idx(*k).is_some())
        .map(|k| (k, 0))
        .collect();
    let m1_full = reduced_m1_matrix(&df, &full, ball);
    let empty_frz = BTreeMap::new();
    let (d_m1_core, d_m1_val) =
        operator_response_virtual_rdms(&full, &m1_full, &val_states, &empty_frz);
    let fno = FnoConfig {
        l_max,
        n_virt_keep_per_kappa: n_fno,
        frozen_valence_by_kappa: empty_frz,
        valence_states: val_states,
        core_weight: 0.25,
        valence_weight: 0.50,
        extra_virtual_rdms: vec![(4.0, d_2p), (0.25, d_m1_core), (0.25, d_m1_val)],
        core_min_energy_au: cutoff,
        kernel_rank_tol: solver_cfg.kernel_rank_tol,
        compute_fno_mp2_diagnostics: false,
        ..Default::default()
    };
    let cs = build_fno_coulomb_space_with_multipoles(&df, &full, &fno, solver_cfg.k_max).cs_fno;
    drop(full);
    solver_cfg.n_virt_per_kappa = n_fno;
    let cc = solve_ccsd_core(&cs, &solver_cfg);
    if !cc.is_converged() {
        return Err(format!(
            "CCSD core failed to converge (residual {:.3e})",
            cc.core.final_residual
        ));
    }

    let expected = expected_divalent_sector_terms(j_tot, parity).ok_or_else(|| {
        format!("unsupported divalent hyperfine sector (J={j_tot}, parity={parity})")
    })?;
    let mut sector = DeaHamiltonian::new(&cs, &cc, j_tot, parity).map_err(|e| e.to_string())?;
    let max_roots = max_sector_roots.min(sector.dimension());
    if max_roots == 0 {
        return Err(format!("empty DEA sector (J={j_tot}, parity={parity})"));
    }
    let e_ion_upper = sector.first_ionization_threshold().map_err(|e| e.to_string())?;
    let principal_orbs = ScreenedPrincipalOrbitals::build(&df, &cs);
    let m1_g = reduced_magnetic_dipole_matrix_with_qed(&df, &cs);
    let t_g = DeaTensor::new(&sector, &sector, 1, &m1_g).map_err(|e| e.to_string())?;

    let jf = j_tot as f64;
    let np = sector.pairs.len();

    let ns_nl_weights =
        |pairs: &[crate::dcb::cc::dea::DeaPair], root: &DeaRoot| -> (f64, [f64; 3]) {
            let mut l_weights = [0.0_f64; 3];
            let mut p2_sum = 0.0_f64;
            for (p_idx, pair) in pairs.iter().enumerate() {
                let w = root.right[p_idx] * root.right[p_idx];
                p2_sum += w;
                let (la, lb) = (cs.orbs[pair.a].l, cs.orbs[pair.b].l);
                let (lo, hi) = (la.min(lb), la.max(lb));
                if lo == 0 && hi <= 2 {
                    l_weights[hi] += w;
                }
            }
            (p2_sum, l_weights)
        };

    // Expand the Davidson search past doubly-excited intruders (e.g. 2p^2 below 2s3d in 9Be)
    // until every expected principal term in this sector is resolved, the ionization threshold
    // is reached, or `max_roots` is hit.
    let mut n_solve = expected.len().min(max_roots);
    let (roots, matched, complete) = loop {
        let roots = sector.solve(n_solve, 1e-7).map_err(|e| e.to_string())?;
        let mut matched: Vec<((usize, usize), usize)> = Vec::new();
        for (idx, root) in roots.iter().enumerate() {
            if root.energy >= e_ion_upper {
                continue;
            }
            let (p2_sum, lw) = ns_nl_weights(&sector.pairs, root);
            let gj = lande_g(jf, t_g.expectation(root));
            if let Some(term @ (l, _)) = classify_divalent_root(j_tot, parity, gj, lw) {
                let norm2 = p2_sum.sqrt();
                let amps_2p: Vec<f64> = if norm2 > 0.0 {
                    root.right[..np].iter().map(|&c| c / norm2).collect()
                } else {
                    continue;
                };
                if principal_orbs.matches_principal(&cs, &sector.pairs, j_tot, &amps_2p, l)
                    && !matched.iter().any(|(t, _)| *t == term)
                {
                    matched.push((term, idx));
                }
            }
        }
        let all_found = expected.iter().all(|term| matched.iter().any(|(t, _)| t == term));
        let reached_threshold = roots.last().is_some_and(|r| r.energy >= e_ion_upper);
        let exhausted_sector = n_solve >= sector.dimension();
        if all_found || reached_threshold || exhausted_sector || n_solve >= max_roots {
            let complete = all_found || reached_threshold || exhausted_sector;
            break (roots, matched, complete);
        }
        n_solve = (n_solve + 2).min(max_roots);
    };

    sector.release_action_plans();
    let m1_ball = reduced_m1_matrix(&df, &cs, ball);
    let m1_point = reduced_m1_matrix(&df, &cs, point);
    let e2_hfs = q.map(|qv| (qv, reduced_e2_hfs_matrix(&df, &cs, quadrupole)));

    let t_m1_ball = DeaTensor::new(&sector, &sector, 1, &m1_ball).map_err(|e| e.to_string())?;
    let t_m1_point = DeaTensor::new(&sector, &sector, 1, &m1_point).map_err(|e| e.to_string())?;
    let t_e2 = e2_hfs
        .as_ref()
        .map(|(qv, mat)| {
            Ok::<_, String>((
                *qv,
                mat.as_slice(),
                DeaTensor::new(&sector, &sector, 2, mat).map_err(|e| e.to_string())?,
            ))
        })
        .transpose()?;
    let edge_overlaps = virtual_edge_overlap_matrices(&df, &cs);
    let (_, bare_ci_evecs) = sector.bare_2p_ci_eigenstates();

    let eval_root = |root: &DeaRoot| -> Result<HyperfineConstants, String> {
        let (p2_sum, _) = ns_nl_weights(&sector.pairs, root);
        let norm2 = p2_sum.sqrt();
        let amps_2p: Vec<f64> = if norm2 > 0.0 {
            root.right[..np].iter().map(|&c| c / norm2).collect()
        } else {
            vec![0.0; np]
        };
        let edge = if norm2 > 0.0 {
            coherent_2p_box_edge_weight(&cs, &edge_overlaps, &sector.pairs, j_tot, &amps_2p)
        } else {
            1.0
        };
        // Match the correlated root to its corresponding eigenstate of the bare (undressed) 2p CI
        // Hamiltonian and evaluate the matching undressed M1/E2 hyperfine operators.
        let bare_ci_vec: Vec<f64> = if np > 0 && bare_ci_evecs.ncols() > 0 {
            let best_k = (0..bare_ci_evecs.ncols())
                .max_by(|&a, &b| {
                    let oa: f64 =
                        (0..np).map(|i| bare_ci_evecs[(i, a)] * amps_2p[i]).sum::<f64>().abs();
                    let ob: f64 =
                        (0..np).map(|i| bare_ci_evecs[(i, b)] * amps_2p[i]).sum::<f64>().abs();
                    oa.total_cmp(&ob)
                })
                .unwrap_or(0);
            (0..np).map(|i| bare_ci_evecs[(i, best_k)]).collect()
        } else {
            vec![0.0; np]
        };
        let a = a_mhz(t_m1_ball.expectation(root), jf, spin, mu);
        let a_bare = a_mhz(
            bare_2p_reduced_expectation(&cs, &sector.pairs, j_tot, &bare_ci_vec, 1, &m1_ball),
            jf,
            spin,
            mu,
        );
        let a_point = a_mhz(t_m1_point.expectation(root), jf, spin, mu);
        let (b, b_bare) = if let Some((qv, e2_mat, ref te2)) = t_e2 {
            (
                Some(b_mhz(jf, qv, te2.expectation(root))),
                Some(b_mhz(
                    jf,
                    qv,
                    bare_2p_reduced_expectation(&cs, &sector.pairs, j_tot, &bare_ci_vec, 2, e2_mat),
                )),
            )
        } else {
            (None, None)
        };
        hyperfine_constants(a, a_bare, a_point, b, b_bare, edge)
    };

    let mut table = Vec::with_capacity(matched.len());
    for ((l, s), idx) in matched {
        table.push(DivalentSectorEntry { l, s, constants: eval_root(&roots[idx])? });
    }
    Ok((table, complete))
}

fn hyperfine_constants(
    a: f64,
    a_df: f64,
    a_point: f64,
    b: Option<f64>,
    b_df: Option<f64>,
    box_edge_weight: f64,
) -> Result<HyperfineConstants, String> {
    let shift = if a_point != 0.0 { (a - a_point) / a_point } else { 0.0 };
    if ![a, a_df, a_point, shift, box_edge_weight]
        .into_iter()
        .chain(b)
        .chain(b_df)
        .all(f64::is_finite)
    {
        return Err("nonphysical four-component hyperfine result".into());
    }
    Ok(HyperfineConstants {
        a_mhz: a,
        a_df_mhz: a_df,
        b_mhz: b,
        b_df_mhz: b_df,
        bohr_weisskopf_rel_shift: shift,
        box_edge_weight,
    })
}

#[cfg(all(test, feature = "embedded-data"))]
#[path = "unit_tests/hyperfine_a.rs"]
mod tests;
