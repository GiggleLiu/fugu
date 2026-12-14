//! Magnetic dipole A and electric quadrupole B for a bound valence electron.

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::atoms::{load_atom, AtomData, RitzConvention};
use crate::constants::StateSpec;
use crate::dcb::all_order::{
    residual_converged, solve_ccsd_core, solve_ccsd_valence, CoulombSpace, LccsdConfig,
};
use crate::dcb::bspline::{kappa_from_lj, l_from_kappa, DiracSpinor};
use crate::dcb::cc::driver::EA_CHANNELS;
use crate::dcb::cc::ea::{EaHamiltonian, EaTensor};
use crate::dcb::dirac_fock::{
    validate_closed_core, DcbConfig, DiracFockAtom, VALID_CLOSED_CORE_ELECTRONS,
};
use crate::dcb::fno::{
    build_fno_coulomb_space_with_multipoles, operator_response_virtual_rdms, FnoConfig,
};
use crate::dcb::hyperfine::{
    a_mhz, b_mhz, orbital_box_edge_weight, reduced_e2_hfs, reduced_e2_hfs_matrix, reduced_m1,
    reduced_m1_matrix, NuclearMagnetizationModel, UniformBall,
};
use crate::dcb::nucleus::{NuclearModel, DEFAULT_FERMI_SKIN_FM};
use crate::nuclear_data::{NuclearData, NuclearRecord};
use crate::Method;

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
    pub magnetization_model: NuclearMagnetizationModel,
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
#[derive(Debug, Clone, Serialize)]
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
    pub a_df_mhz: f64,
    pub b_mhz: Option<f64>,
    pub b_df_mhz: Option<f64>,
    pub b_reason: Option<String>,
    pub bohr_weisskopf_rel_shift: f64,
    pub box_edge_weight: f64,
    pub box_warning: Option<String>,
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
    let anchor_out = hyperfine_a_with_cache(species, &anchor_label, cache_dir)?;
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
        a_df_mhz: anchor_out.a_df_mhz * scale,
        b_mhz: anchor_out.b_mhz.map(|b| b * scale),
        b_df_mhz: anchor_out.b_df_mhz.map(|b| b * scale),
        b_reason: anchor_out.b_reason,
        bohr_weisskopf_rel_shift: anchor_out.bohr_weisskopf_rel_shift,
        box_edge_weight: anchor_out.box_edge_weight,
        box_warning: None,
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
    let (nucleus, charge) = NuclearData::for_species(species)
        .ok_or_else(|| format!("no evaluated nuclear data for {species:?}"))?;
    let z = nucleus.z;
    let electrons = z.checked_sub(charge).ok_or_else(|| format!("invalid charge for {species}"))?;
    let closed_shell =
        VALID_CLOSED_CORE_ELECTRONS.iter().rfind(|&&count| count <= electrons).unwrap();
    let valence = electrons - closed_shell;
    if valence != 1 {
        return Err(format!(
            "hyperfine A requires one valence electron; {species} has {valence} valence electrons"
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
    if state.l > cfg.l_max || ordinal >= DcbConfig::COMMAND_N_VIRT {
        return Err(format!("{label} outside the radial box basis (maximum L = {}, {} virtual orbitals per channel)", cfg.l_max, DcbConfig::COMMAND_N_VIRT));
    }
    let q = nucleus.q_barn.as_ref();
    let q_value = q.map(|q| q.value);
    let magnetization_model = UniformBall::from_nuclear_model(&cfg.nuclear);
    let targets =
        if principal { EA_CHANNELS.map(|k| (k, 0)).to_vec() } else { vec![(kappa, ordinal)] };
    #[cfg(not(target_arch = "wasm32"))]
    let box_cfg = (cfg.r_max, cfg.n_spans, cfg.l_max);
    let solve = || solve_hyperfine_table(cfg, (kappa, ordinal), &targets, spin, mu.value, q_value);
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
            box_cfg,
            &targets,
        );
        let inputs = serde_json::to_vec(&key).map_err(|err| err.to_string())?;
        let hash = crate::disk_cache::fnv1a(&inputs);
        let path =
            dir.join(format!("hyperfine_ccsd_v4_z{z}_a{}_q{charge}_{hash:016x}.json", nucleus.a));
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
    let species = format!("{}{suffix}", nucleus.isotope);
    let stored_measurement =
        load_atom(&species).ok().and_then(|atom| stored_hyperfine(&atom, &state, nucleus));
    let box_warning = (constants.box_edge_weight > WARN_EDGE_WEIGHT).then(|| {
        format!(
            "outer-10% probability {:.3e} in the {} a0 cavity exceeds {:.1e}; clamped-wall compression can bias hyperfine A by several percent",
            constants.box_edge_weight, r_max, WARN_EDGE_WEIGHT
        )
    });
    Ok(HyperfineAOutput {
        methods: vec![if core.is_empty() { Method::DiracFock } else { Method::EaEomCcsd }],
        species,
        state: label,
        a_mhz: constants.a_mhz,
        a_df_mhz: constants.a_df_mhz,
        b_mhz: constants.b_mhz,
        b_df_mhz: constants.b_df_mhz,
        b_reason: b_reason.map(str::to_owned),
        bohr_weisskopf_rel_shift: constants.bohr_weisskopf_rel_shift,
        box_edge_weight: constants.box_edge_weight,
        box_warning,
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

#[derive(Debug, Serialize, Deserialize)]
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

fn solve_hyperfine_table(
    cfg: DcbConfig,
    requested: (i32, usize),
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
    let bare = localized_df_orbital(&df, kappa, ordinal)?;
    let ball = UniformBall::from_nuclear_model(&df.cfg.nuclear);
    let point = NuclearMagnetizationModel::Point;
    let quadrupole = UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear);
    let q = q.filter(|_| spin >= 1.0);
    if df.core_orbitals.is_empty() {
        let j = bare.j;
        let edge = orbital_box_edge_weight(&df, bare);
        let a = a_mhz(reduced_m1(&df, bare, bare, ball), j, spin, mu);
        let a_point = a_mhz(reduced_m1(&df, bare, bare, point), j, spin, mu);
        let b = q
            .filter(|_| j >= 1.0)
            .map(|q| b_mhz(j, q, reduced_e2_hfs(&df, bare, bare, quadrupole)));
        return Ok(BTreeMap::from([(kappa, hyperfine_constants(a, a, a_point, b, b, edge))]));
    }

    let l_max = df.cfg.l_max;
    let occupied_l = df.core_orbitals.iter().map(|o| o.l).max().unwrap_or(0);
    let n_fno = 8usize;
    let extra_spans = df.cfg.n_spans.saturating_sub(DcbConfig::COMMAND_N_SPANS);
    let mut solver_cfg = LccsdConfig {
        l_max,
        k_max: 2 * l_max.max(occupied_l),
        n_virt_per_kappa: (24 + extra_spans / 2).min(36).max(ordinal + 12),
        core_min_energy_au: None,
        kernel_rank_tol: 1e-12,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
    let full = CoulombSpace::build(&df, &solver_cfg);
    // Always freeze the lowest canonical valence orbitals across EA channels alongside the
    // requested excited state so core-valence relaxation is never degraded for ordinal >= 1.
    let mut fno_targets: Vec<(i32, usize)> = EA_CHANNELS.into_iter().map(|k| (k, 0)).collect();
    for &t in targets {
        if !fno_targets.contains(&t) {
            fno_targets.push(t);
        }
    }
    let targets_in_space: Vec<_> = fno_targets
        .into_iter()
        .filter(|&(k, ord)| full.virt_by_kap.get(&k).is_some_and(|orbs| ord < orbs.len()))
        .collect();
    let m1_full = reduced_m1_matrix(&df, &full, ball);
    let base_fno = FnoConfig::for_valence_states(&targets_in_space, l_max, n_fno, None);
    let (d_m1_core, d_m1_val) = operator_response_virtual_rdms(
        &full,
        &m1_full,
        &targets_in_space,
        &base_fno.frozen_valence_by_kappa,
    );
    let fno = FnoConfig {
        compute_fno_mp2_diagnostics: false,
        kernel_rank_tol: solver_cfg.kernel_rank_tol,
        min_secondary_per_kappa: 4,
        core_weight: 0.25,
        valence_weight: 0.50,
        extra_virtual_rdms: vec![(0.125, d_m1_core), (0.125, d_m1_val)],
        ..base_fno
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
    Ok(targets
        .iter()
        .map(|&(k, ord)| (k, solve_channel(k, ord).map_err(|err| err.to_string())))
        .collect())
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
