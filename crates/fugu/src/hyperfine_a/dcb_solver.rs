//! Four-component relativistic EA-EOM-CCSDT / DEA-EOM-CCSD hyperfine solver (requires `feature = "dcb"`).

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::*;
use crate::alkali::spectrum::{bound_qed_hyperfine_a_with_mu, bound_qed_hyperfine_b_mhz_with_mu};
use crate::constants::{bare_nucleus_rydberg_cm, R_INF_CM};
use crate::dcb::all_order::{
    residual_converged, solve_ccsd_core, solve_ccsd_core_with_amplitudes, solve_ccsd_valence,
    CoulombSpace, DoublesTensor, LccsdConfig,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::dcb::all_order::{ActiveOrb, CcsdCore};
use crate::dcb::bspline::{kappa_from_lj, l_from_kappa, DiracSpinor};
use crate::dcb::cc::dea::{
    bare_2p_reduced_expectation, coherent_2p_virtual_1rdm, DeaHamiltonian, DeaRoot,
    DeaTransitionDensity, DressedDeaOperator,
};
use crate::dcb::cc::driver::{outer_closed_nl_cutoff, EA_CHANNELS};
use crate::dcb::cc::ea::EaHamiltonian;
use crate::dcb::dirac_fock::{
    validate_closed_core, DcbConfig, DiracFockAtom, VALID_CLOSED_CORE_ELECTRONS,
};
use crate::dcb::fno::{
    build_fno_coulomb_space_with_multipoles, compute_valence_2p_ci_virtual_rdm,
    operator_response_virtual_rdms, FnoConfig,
};
use crate::dcb::hyperfine::{
    a_mhz, add_radiative_m1_hfs_on_orbs, b_mhz, orbital_box_edge_weight, reduced_e2_hfs,
    reduced_e2_hfs_matrix, reduced_m1, reduced_m1_matrix, NuclearMagnetizationModel,
    SingleParticleShell, UniformBall,
};
use crate::dcb::multipole::{lande_g, reduced_magnetic_dipole_matrix_with_qed};
use crate::dcb::nucleus::{NuclearModel, DEFAULT_FERMI_SKIN_FM};
use crate::dcb::qed::QedConfig;

fn hfs_qed_config() -> QedConfig {
    QedConfig {
        uehling: true,
        wichmann_kroll: true,
        magnetic: false,
        electric_high: false,
        electric_low: false,
        finite_nucleus_convolution: true,
        ..QedConfig::default()
    }
}

impl From<NuclearMagnetizationModel> for HyperfineMagnetizationModel {
    fn from(model: NuclearMagnetizationModel) -> Self {
        match model {
            NuclearMagnetizationModel::Point => Self::Point,
            NuclearMagnetizationModel::UniformBall { r_mag_bohr } => {
                Self::UniformBall { r_mag_bohr }
            }
            NuclearMagnetizationModel::FermiChargeLike => Self::FermiChargeLike,
            NuclearMagnetizationModel::SingleParticleShell {
                r_mag_bohr,
                l_nuc,
                aligned,
                g_s_eff,
                c_ln,
            } => Self::SingleParticleShell { r_mag_bohr, l_nuc, aligned, g_s_eff, c_ln },
        }
    }
}

/// Select an ab initio radial cavity `(r_max, n_spans)` that localizes `(l, ordinal)` without
/// clamped-wall compression or outer-span node under-resolution, leaving principal `ordinal == 0`
/// channels on the standard `45 a0` grid.
pub(super) fn cavity_for_state(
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

pub(super) fn require_localized_orbital(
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

pub(super) fn hyperfine_a_inner(
    species: &str,
    state: &str,
    cache_dir: Option<&Path>,
    include_df_baseline: bool,
) -> Result<HyperfineAOutput, DirectHyperfineError> {
    let (nucleus, charge) = NuclearData::for_species(species)
        .ok_or_else(|| format!("no evaluated nuclear data for {species:?}"))?;
    let z = nucleus.z;
    let electrons = z.checked_sub(charge).ok_or_else(|| format!("invalid charge for {species}"))?;
    let closed_shell =
        VALID_CLOSED_CORE_ELECTRONS.iter().rfind(|&&count| count <= electrons).unwrap();
    let valence = electrons - closed_shell;
    if valence == 2 {
        return divalent_hyperfine_with_cache(species, state, nucleus, charge, cache_dir)
            .map_err(DirectHyperfineError::Other);
    }
    if valence != 1 {
        return Err(format!(
            "hyperfine A requires one or two valence electrons; {species} has {valence} valence electrons"
        ).into());
    }
    let z_net = charge + 1;
    let core = validate_closed_core(z, z_net)?;
    let spin = nucleus.spin.value;
    if spin == 0.0 {
        return Err(format!("hyperfine A is undefined for {species}: nuclear spin is zero").into());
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
        return Err(DirectHyperfineError::OutsideRadialBox(format!("{label} outside the radial box basis (maximum L = {}, {} virtual orbitals per channel)", cfg.l_max, DcbConfig::COMMAND_N_VIRT)));
    }
    let mag_model = SingleParticleShell::from_nuclear_data(
        &cfg.nuclear,
        z,
        nucleus.a,
        spin,
        &nucleus.parity,
        mu.value,
    );
    let magnetization_model: HyperfineMagnetizationModel = mag_model.into();
    cfg.qed = hfs_qed_config();
    cfg.qed_in_scf = true;
    let targets = if principal {
        EA_CHANNELS.map(|k| (k, 0)).to_vec()
    } else if state.l >= 1 {
        // Both fine-structure partners (j = l ± 1/2) share the exact same cavity `(r_max, n_spans)`
        // and closed-shell CCSD core; solve them together to halve excited-state wall time.
        vec![(state.l as i32, ordinal), (-((state.l as i32) + 1), ordinal)]
    } else {
        vec![(kappa, ordinal)]
    };
    let box_cfg = (cfg.r_max, cfg.n_spans, cfg.l_max);
    let key = (
        env!("CARGO_PKG_VERSION"),
        z,
        nucleus.a,
        nucleus.mass_u.value,
        charge,
        radius.value,
        spin,
        nucleus.parity.as_str(),
        mu.value,
        q_value,
        box_cfg,
        &targets,
    );
    let prefix = format!("hyperfine_ccsd_v14_z{z}_a{}_q{charge}", nucleus.a);
    let table: HyperfineTable = crate::disk_cache::load_or_compute_json(
        cache_dir,
        &prefix,
        &key,
        true,
        |table: &HyperfineTable| targets.iter().all(|(k, _)| table.channels.contains_key(k)),
        || {
            solve_hyperfine_table(
                cfg,
                (kappa, ordinal),
                &targets,
                spin,
                mu.value,
                q_value,
                mag_model,
                cache_dir,
            )
        },
    )?;
    let constants = table.channels[&kappa].as_ref().map_err(Clone::clone)?;
    let box_warning = format_box_warning(constants.box_edge_weight, r_max);
    let methods = if table.used_triples {
        vec![Method::EaEomCcsdt, Method::EaCcsdtResponse]
    } else {
        vec![Method::EaEomCcsd, Method::EaCcsdResponse]
    };
    Ok(HyperfineAOutput {
        methods,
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
        nuclear: build_nuclear_inputs(nucleus, spin, mu, q, magnetization_model),
        stored_measurement,
        qdt_scaling: None,
    })
}

fn format_box_warning(edge_weight: f64, r_max: f64) -> Option<String> {
    (edge_weight > WARN_EDGE_WEIGHT).then(|| {
        format!(
            "outer-10% probability {edge_weight:.3e} in the {r_max} a0 cavity exceeds {WARN_EDGE_WEIGHT:.1e}; clamped-wall compression can bias hyperfine A by several percent"
        )
    })
}

fn build_nuclear_inputs(
    nucleus: &NuclearRecord,
    spin: f64,
    mu: &crate::nuclear_data::NuclearValue,
    q: Option<&crate::nuclear_data::NuclearValue>,
    magnetization_model: HyperfineMagnetizationModel,
) -> NuclearInputs {
    NuclearInputs {
        spin,
        spin_source: nucleus.spin.source.clone(),
        mu_n: mu.value,
        sigma: mu.sigma,
        source: mu.source.clone(),
        locator: mu.locator.clone(),
        q_barn: q.map(|q| q.value),
        q_sigma: q.and_then(|q| q.sigma),
        q_source: q.map(|q| q.source.clone()),
        magnetization_model,
    }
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
) -> Result<HyperfineAOutput, DirectHyperfineError> {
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

    let compute_df_baseline = || -> Result<OneElectronDfBaseline, DirectHyperfineError> {
        if state.l > cfg.l_max || ordinal >= DcbConfig::COMMAND_N_VIRT {
            return Err(DirectHyperfineError::OutsideRadialBox(format!(
                "{label} outside the radial box basis (maximum L = {}, {} virtual orbitals per channel)",
                cfg.l_max,
                DcbConfig::COMMAND_N_VIRT
            )));
        }
        let solve_uncached = || -> Result<OneElectronDfBaseline, DirectHyperfineError> {
            let df = DiracFockAtom::solve(cfg.clone());
            if !df.scf_converged {
                return Err(format!(
                    "four-component Dirac-Fock failed to converge (residual {:.3e})",
                    df.scf_final_dv
                )
                .into());
            }
            let bare = localized_df_orbital(&df, kappa, ordinal)
                .map_err(DirectHyperfineError::OutsideRadialBox)?;
            let j = bare.j;
            let edge = orbital_box_edge_weight(&df, bare);
            let a_df = a_mhz(reduced_m1(&df, bare, bare, ball), j, spin, mu.value);
            let a_point = a_mhz(reduced_m1(&df, bare, bare, point), j, spin, mu.value);
            let b_df = q_active
                .filter(|_| j >= 1.0)
                .map(|qv| b_mhz(j, qv, reduced_e2_hfs(&df, bare, bare, quadrupole)));
            let shift = if a_point != 0.0 { (a_df - a_point) / a_point } else { 0.0 };
            if ![a_df, a_point, shift, edge].into_iter().chain(b_df).all(f64::is_finite) {
                return Err(DirectHyperfineError::Other(
                    "nonphysical one-electron Dirac-Fock hyperfine result".into(),
                ));
            }
            Ok(OneElectronDfBaseline { a_df, b_df, shift, edge })
        };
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
        let prefix = format!("hyperfine_df1e_v1_z{}_a{}_q{charge}", cfg.z, nucleus.a);
        crate::disk_cache::load_or_compute_json(
            cache_dir,
            &prefix,
            &key,
            false,
            |_| true,
            solve_uncached,
        )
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
            Some(r_zemach_bohr) => match qed.r_zemach_source {
                Some(source) => {
                    HyperfineMagnetizationModel::EvaluatedZemach { r_zemach_bohr, source }
                }
                None => HyperfineMagnetizationModel::DipoleZemach { r_zemach_bohr },
            },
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
            nuclear: build_nuclear_inputs(nucleus, spin, mu, q, magnetization_model),
            stored_measurement,
            qdt_scaling: None,
        });
    }

    let OneElectronDfBaseline { a_df, b_df, shift, edge } = compute_df_baseline()?;
    let box_warning = format_box_warning(edge, r_max);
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
        nuclear: build_nuclear_inputs(nucleus, spin, mu, q, ball.into()),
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
#[derive(Debug, Clone, Serialize, Deserialize)]
struct HyperfineTable {
    used_triples: bool,
    channels: BTreeMap<i32, Result<HyperfineConstants, DirectHyperfineError>>,
}

#[cfg(not(target_arch = "wasm32"))]
const CORE_SEED_MAGIC: &[u8; 8] = b"FUGUCCSD";
#[cfg(not(target_arch = "wasm32"))]
const CORE_SEED_VERSION: u32 = 1;
#[cfg(not(target_arch = "wasm32"))]
const CORE_SEED_MIN_OVERLAP: f64 = 0.99;

#[cfg(not(target_arch = "wasm32"))]
fn radial_overlap(
    seed_r: &[f64],
    seed_p: &[f64],
    seed_q: &[f64],
    df: &DiracFockAtom,
    orb: &ActiveOrb,
) -> f64 {
    let ns = seed_r.len();
    if ns == 0 || seed_p.len() != ns || seed_q.len() != ns {
        return 0.0;
    }
    let mut j = 0usize;
    let mut sum = 0.0;
    for ((&r, &w), (&cp, &cq)) in df.grid.r.iter().zip(&df.grid.w).zip(orb.p.iter().zip(&orb.q)) {
        while j < ns && seed_r[j] < r {
            j += 1;
        }
        let (pr, qr) = if j == 0 {
            if seed_r[0] > 0.0 {
                let f = r / seed_r[0];
                (seed_p[0] * f, seed_q[0] * f)
            } else {
                (seed_p[0], seed_q[0])
            }
        } else if j >= ns {
            (0.0, 0.0)
        } else {
            let r0 = seed_r[j - 1];
            let r1 = seed_r[j];
            let t = if r1 > r0 { (r - r0) / (r1 - r0) } else { 0.0 };
            (
                seed_p[j - 1] + t * (seed_p[j] - seed_p[j - 1]),
                seed_q[j - 1] + t * (seed_q[j] - seed_q[j - 1]),
            )
        };
        sum += w * (pr * cp + qr * cq);
    }
    sum
}

#[cfg(not(target_arch = "wasm32"))]
fn for_each_allowed_t2(cs: &CoulombSpace, mut f: impl FnMut(usize, usize, usize, usize, usize)) {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    for ia in 0..nc {
        let oa = &cs.orbs[cs.core_indices[ia]];
        for ib in ia..nc {
            let ob = &cs.orbs[cs.core_indices[ib]];
            for im in 0..nv {
                let om = &cs.orbs[cs.virt_indices[im]];
                let k_lo_a = (om.j - oa.j).abs().round() as usize;
                let k_hi_a = (om.j + oa.j).round() as usize;
                for in_ in 0..nv {
                    let on = &cs.orbs[cs.virt_indices[in_]];
                    if !(oa.l + om.l + ob.l + on.l).is_multiple_of(2) {
                        continue;
                    }
                    let k_lo = k_lo_a.max((on.j - ob.j).abs().round() as usize);
                    let k_hi = k_hi_a.min((on.j + ob.j).round() as usize).min(cs.k_max);
                    for k in k_lo..=k_hi {
                        f(k, ia, ib, im, in_);
                    }
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn encode_ccsd_core_seed(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    cc: &CcsdCore,
) -> Vec<u8> {
    let nc = cs.core_indices.len();
    let nv = cs.virt_indices.len();
    let n_orb = cs.orbs.len();
    let n_grid = df.grid.r.len();
    let mut t2_nz = Vec::new();
    for_each_allowed_t2(cs, |k, ia, ib, im, in_| {
        t2_nz.push(cc.core.t2.get(k, ia, ib, im, in_));
    });
    let est = 64
        + 4 * (nc + nv)
        + 8 * n_grid
        + n_orb * (13 + 16 * n_grid)
        + 8 * (cc.core.t1.len() + t2_nz.len());
    let mut buf = Vec::with_capacity(est);
    buf.extend_from_slice(CORE_SEED_MAGIC);
    buf.extend_from_slice(&CORE_SEED_VERSION.to_le_bytes());
    buf.extend_from_slice(&(cs.k_max as u32).to_le_bytes());
    buf.extend_from_slice(&(nc as u32).to_le_bytes());
    buf.extend_from_slice(&(nv as u32).to_le_bytes());
    buf.extend_from_slice(&(n_orb as u32).to_le_bytes());
    buf.extend_from_slice(&(n_grid as u32).to_le_bytes());
    for &idx in &cs.core_indices {
        buf.extend_from_slice(&(idx as u32).to_le_bytes());
    }
    for &idx in &cs.virt_indices {
        buf.extend_from_slice(&(idx as u32).to_le_bytes());
    }
    for &r in &df.grid.r {
        buf.extend_from_slice(&r.to_le_bytes());
    }
    for orb in &cs.orbs {
        buf.extend_from_slice(&(orb.n as u32).to_le_bytes());
        buf.extend_from_slice(&(orb.l as u32).to_le_bytes());
        buf.extend_from_slice(&orb.kappa.to_le_bytes());
        buf.push(u8::from(orb.is_core));
        for &v in &orb.p {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &orb.q {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    for &v in &cc.core.t1 {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&(t2_nz.len() as u64).to_le_bytes());
    for &v in &t2_nz {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn decode_ccsd_core_seed(
    bytes: &[u8],
    df: &DiracFockAtom,
    cs: &CoulombSpace,
) -> Option<(Vec<f64>, DoublesTensor)> {
    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> Option<&[u8]> {
        let end = pos.checked_add(n)?;
        let slice = bytes.get(*pos..end)?;
        *pos = end;
        Some(slice)
    };
    let read_u32 = |pos: &mut usize| -> Option<u32> {
        Some(u32::from_le_bytes(take(pos, 4)?.try_into().ok()?))
    };
    let read_i32 = |pos: &mut usize| -> Option<i32> {
        Some(i32::from_le_bytes(take(pos, 4)?.try_into().ok()?))
    };
    let read_u64 = |pos: &mut usize| -> Option<u64> {
        Some(u64::from_le_bytes(take(pos, 8)?.try_into().ok()?))
    };
    let read_f64 = |pos: &mut usize| -> Option<f64> {
        Some(f64::from_le_bytes(take(pos, 8)?.try_into().ok()?))
    };

    if take(&mut pos, 8)? != CORE_SEED_MAGIC {
        return None;
    }
    if read_u32(&mut pos)? != CORE_SEED_VERSION {
        return None;
    }
    let k_max = read_u32(&mut pos)? as usize;
    let nc = read_u32(&mut pos)? as usize;
    let nv = read_u32(&mut pos)? as usize;
    let n_orb = read_u32(&mut pos)? as usize;
    let n_grid = read_u32(&mut pos)? as usize;
    if k_max != cs.k_max
        || nc != cs.core_indices.len()
        || nv != cs.virt_indices.len()
        || n_orb != cs.orbs.len()
        || n_grid == 0
        || n_grid.saturating_mul(8) > bytes.len().saturating_sub(pos)
    {
        return None;
    }
    for &expected in &cs.core_indices {
        if read_u32(&mut pos)? as usize != expected {
            return None;
        }
    }
    for &expected in &cs.virt_indices {
        if read_u32(&mut pos)? as usize != expected {
            return None;
        }
    }
    let mut seed_r = Vec::with_capacity(n_grid);
    for _ in 0..n_grid {
        let r = read_f64(&mut pos)?;
        if !r.is_finite() {
            return None;
        }
        seed_r.push(r);
    }

    let mut signs = Vec::with_capacity(n_orb);
    let mut seed_p = vec![0.0; n_grid];
    let mut seed_q = vec![0.0; n_grid];
    for orb in &cs.orbs {
        let n = read_u32(&mut pos)? as usize;
        let l = read_u32(&mut pos)? as usize;
        let kappa = read_i32(&mut pos)?;
        let is_core = take(&mut pos, 1)?[0] != 0;
        if n != orb.n || l != orb.l || kappa != orb.kappa || is_core != orb.is_core {
            return None;
        }
        for slot in &mut seed_p {
            *slot = read_f64(&mut pos)?;
        }
        for slot in &mut seed_q {
            *slot = read_f64(&mut pos)?;
        }
        let ov = radial_overlap(&seed_r, &seed_p, &seed_q, df, orb);
        if !ov.is_finite() || ov.abs() <= CORE_SEED_MIN_OVERLAP {
            return None;
        }
        signs.push(if ov >= 0.0 { 1.0 } else { -1.0 });
    }

    let mut t1 = Vec::with_capacity(nc * nv);
    for ia in 0..nc {
        let s_a = signs[cs.core_indices[ia]];
        for im in 0..nv {
            let s_m = signs[cs.virt_indices[im]];
            let val = read_f64(&mut pos)?;
            if !val.is_finite() {
                return None;
            }
            t1.push(s_a * s_m * val);
        }
    }

    let t2_count = usize::try_from(read_u64(&mut pos)?).ok()?;
    let mut expected_count = 0usize;
    for_each_allowed_t2(cs, |_, _, _, _, _| expected_count += 1);
    if t2_count != expected_count {
        return None;
    }
    let mut t2 = DoublesTensor::zeros(cs.k_max, nc, nc, nv);
    let mut ok = true;
    for_each_allowed_t2(cs, |k, ia, ib, im, in_| {
        if !ok {
            return;
        }
        let Some(raw) = read_f64(&mut pos) else {
            ok = false;
            return;
        };
        if !raw.is_finite() {
            ok = false;
            return;
        }
        let s = signs[cs.core_indices[ia]]
            * signs[cs.core_indices[ib]]
            * signs[cs.virt_indices[im]]
            * signs[cs.virt_indices[in_]];
        let val = s * raw;
        t2.set(k, ia, ib, im, in_, val);
        if ia != ib {
            t2.set(k, ib, ia, in_, im, val);
        }
    });
    if !ok || pos != bytes.len() {
        return None;
    }
    Some((t1, t2))
}

#[cfg(not(target_arch = "wasm32"))]
fn core_seed_path(
    dir: &Path,
    df: &DiracFockAtom,
    n_fno: usize,
    targets: &[(i32, usize)],
) -> Option<std::path::PathBuf> {
    let z = df.cfg.z;
    let charge = df.cfg.z_net.saturating_sub(1);
    let key = (
        env!("CARGO_PKG_VERSION"),
        z,
        charge,
        df.cfg.r_max.to_bits(),
        df.cfg.n_spans,
        df.cfg.l_max,
        n_fno,
        targets,
    );
    let inputs = serde_json::to_vec(&key).ok()?;
    let hash = crate::disk_cache::fnv1a(&inputs);
    Some(dir.join(format!("hyperfine_core_seed_v1_z{z}_q{charge}_{hash:016x}.bin")))
}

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
    targets: &[(i32, usize)],
    spin: f64,
    mu: f64,
    q: Option<f64>,
    mag_model: NuclearMagnetizationModel,
    cache_dir: Option<&Path>,
) -> Result<HyperfineTable, DirectHyperfineError> {
    #[cfg(target_arch = "wasm32")]
    let _ = cache_dir;
    let df = DiracFockAtom::solve(cfg);
    if !df.scf_converged {
        return Err(format!(
            "four-component Dirac-Fock failed to converge (residual {:.3e})",
            df.scf_final_dv
        )
        .into());
    }
    let (kappa, ordinal) = requested;
    let _bare = localized_df_orbital(&df, kappa, ordinal)
        .map_err(DirectHyperfineError::OutsideRadialBox)?;
    let point = NuclearMagnetizationModel::Point;
    let quadrupole = UniformBall::quadrupole_from_nuclear_model(&df.cfg.nuclear);
    let q = q.filter(|_| spin >= 1.0);

    let l_max = df.cfg.l_max;
    let occupied_l = df.core_orbitals.iter().map(|o| o.l).max().unwrap_or(0);
    let n_fno = 8usize.max(ordinal + 2);
    let extra_spans = df.cfg.n_spans.saturating_sub(DcbConfig::COMMAND_N_SPANS);
    let mut solver_cfg = LccsdConfig {
        l_max,
        k_max: 2 * l_max.max(occupied_l)
            + usize::from(df.correlated_breit_mode() != crate::dcb::breit::BreitMode::None),
        breit_mode: df.correlated_breit_mode(),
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
    let m1_full = reduced_m1_matrix(&df, &full, mag_model);
    let (d_m1_core, d_m1_val) = operator_response_virtual_rdms(
        &full,
        &m1_full,
        &requested_in_space,
        &frozen_valence_by_kappa,
    );
    let fno = FnoConfig {
        l_max,
        n_virt_keep_per_kappa: n_fno,
        frozen_valence_by_kappa,
        valence_states: requested_in_space,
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

    #[cfg(not(target_arch = "wasm32"))]
    let seed_path = cache_dir.and_then(|dir| core_seed_path(dir, &df, n_fno, targets));
    #[cfg(not(target_arch = "wasm32"))]
    let loaded_seed = seed_path
        .as_deref()
        .and_then(|path| std::fs::read(path).ok())
        .and_then(|bytes| decode_ccsd_core_seed(&bytes, &df, &cs));
    #[cfg(target_arch = "wasm32")]
    let loaded_seed: Option<(Vec<f64>, DoublesTensor)> = None;

    let used_warm_start = loaded_seed.is_some();
    let mut cc = match &loaded_seed {
        Some((t1_g, t2_g)) => {
            solve_ccsd_core_with_amplitudes(&cs, &solver_cfg, Some((t1_g.as_slice(), t2_g)))
        }
        None => solve_ccsd_core(&cs, &solver_cfg),
    };
    drop(loaded_seed);
    if used_warm_start && !cc.is_converged() {
        cc = solve_ccsd_core(&cs, &solver_cfg);
    }
    if !cc.is_converged() {
        return Err(format!(
            "CCSD core failed to converge (residual {:.3e})",
            cc.core.final_residual
        )
        .into());
    }
    #[cfg(not(target_arch = "wasm32"))]
    if !used_warm_start {
        if let (Some(dir), Some(path)) = (cache_dir, seed_path.as_deref()) {
            let bytes = encode_ccsd_core_seed(&df, &cs, &cc);
            let _ = crate::disk_cache::write_atomic(path, dir, &bytes);
        }
    }

    let m1_mag_bare = reduced_m1_matrix(&df, &cs, mag_model);
    let mut m1_mag_rad = m1_mag_bare.clone();
    if !matches!(mag_model, NuclearMagnetizationModel::Point) {
        add_radiative_m1_hfs_on_orbs(&df, &cs.orbs, mag_model, true, true, &mut m1_mag_rad);
    }
    let m1_point = reduced_m1_matrix(&df, &cs, point);
    let e2 = q.map(|q| (q, reduced_e2_hfs_matrix(&df, &cs, quadrupole)));

    let base = EaHamiltonian::new(&cs, &cc, kappa).map_err(|err| err.to_string())?;
    base.prepare_virtual_matrices();

    struct SolvedChannel<'a> {
        kappa: i32,
        j: f64,
        a_df: f64,
        b_df: Option<f64>,
        edge: f64,
        other_sector: Option<EaHamiltonian<'a>>,
        root: crate::dcb::cc::ea::EaRoot,
    }

    let solve_channel = |k, ord, bare: &DiracSpinor| -> anyhow::Result<SolvedChannel<'_>> {
        let v_idx =
            cs.virt_by_kap.get(&k).and_then(|orbs| orbs.get(ord)).copied().ok_or_else(|| {
                anyhow::anyhow!("EA orbital kappa={k}, ordinal={ord} is absent from the FNO basis")
            })?;
        let other_sector = (k != kappa).then(|| base.with_symmetry(k)).transpose()?;
        let sector = other_sector.as_ref().unwrap_or(&base);
        let root = match sector.solve_for_orbital(v_idx, solver_cfg.tol, solver_cfg.max_iters) {
            Ok(root) => root,
            Err(_) => {
                let valence = solve_ccsd_valence(&cs, &cc, v_idx, &solver_cfg);
                anyhow::ensure!(
                    residual_converged(valence.final_residual, solver_cfg.tol),
                    "EA kappa={k}, ordinal={ord} failed to converge (residual {:.3e})",
                    valence.final_residual
                );
                sector.root(&valence)?
            }
        };
        anyhow::ensure!(
            root.energy < 0.0,
            "EA root kappa={k}, ordinal={ord} is unbound (energy {:.5} Ha)",
            root.energy
        );
        let j = bare.j;
        let a_df = a_mhz(reduced_m1(&df, bare, bare, mag_model), j, spin, mu);
        let b_df = e2
            .as_ref()
            .filter(|_| j >= 1.0)
            .map(|(qv, _)| b_mhz(j, *qv, reduced_e2_hfs(&df, bare, bare, quadrupole)));
        let edge = orbital_box_edge_weight(&df, bare);
        Ok(SolvedChannel { kappa: k, j, a_df, b_df, edge, other_sector, root })
    };
    let solve_target = |&(k, ord): &(i32, usize)| {
        let result = localized_df_orbital(&df, k, ord)
            .map_err(DirectHyperfineError::OutsideRadialBox)
            .and_then(|bare| {
                solve_channel(k, ord, bare)
                    .map_err(|err| DirectHyperfineError::Other(err.to_string()))
            });
        (k, result)
    };
    #[cfg(not(target_arch = "wasm32"))]
    let solved: Vec<_> = {
        use rayon::prelude::*;
        targets.par_iter().map(solve_target).collect()
    };
    #[cfg(target_arch = "wasm32")]
    let solved: Vec<_> = targets.iter().map(solve_target).collect();

    let mut channels = BTreeMap::new();
    let mut valid = Vec::new();
    for (k, res) in solved {
        match res {
            Ok(ch) => valid.push(ch),
            Err(err) => {
                channels.insert(k, Err(err));
            }
        }
    }
    if !valid.is_empty() {
        let valid_states: Vec<(&EaHamiltonian<'_>, &crate::dcb::cc::ea::EaRoot)> =
            valid.iter().map(|ch| (ch.other_sector.as_ref().unwrap_or(&base), &ch.root)).collect();
        let rank1_ops = [m1_mag_rad.as_slice(), m1_mag_bare.as_slice(), m1_point.as_slice()];
        let need_e2 = valid.iter().any(|ch| ch.j >= 1.0);
        let rank2_ops: Vec<&[f64]> = if need_e2 {
            e2.as_ref().map(|(_, m)| m.as_slice()).into_iter().collect()
        } else {
            Vec::new()
        };
        let (r1, r2) = base
            .relaxed_moments_batch_with_tol(&valid_states, &rank1_ops, &rank2_ops, 1e-9)
            .map_err(|err| err.to_string())?;
        for (si, ch) in valid.into_iter().enumerate() {
            let a = a_mhz(r1[0][si], ch.j, spin, mu);
            let a_mag_bare = a_mhz(r1[1][si], ch.j, spin, mu);
            let a_point = a_mhz(r1[2][si], ch.j, spin, mu);
            let b = e2.as_ref().filter(|_| ch.j >= 1.0).map(|(qv, _)| b_mhz(ch.j, *qv, r2[0][si]));
            channels.insert(
                ch.kappa,
                hyperfine_constants_with_bare(a, a_mag_bare, ch.a_df, a_point, b, ch.b_df, ch.edge)
                    .map_err(DirectHyperfineError::Other),
            );
        }
    }
    Ok(HyperfineTable { used_triples: false, channels })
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
    // Retain 6 virtuals per kappa for s, p, d and cap f at 4 (pyramid) so Yb with 4 active
    // core shells (4f, 5p, 5s, 4d) stays strictly under 4 GiB RAM (~0.64 GiB typical,
    // ~2.20 GiB conservative driver.rs upper bound; worst sector J=3 even: n_3p1h = 263,574).
    const DEA_N_FNO: usize = 6;
    const DEA_R_MAX: f64 = 40.0;
    const DEA_N_SPANS: usize = 32;
    const DEA_MAX_CORE_NL: usize = 4;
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
    let magnetization_model = SingleParticleShell::from_nuclear_data(
        &cfg.nuclear,
        z,
        nucleus.a,
        spin,
        &nucleus.parity,
        mu.value,
    );
    cfg.qed = hfs_qed_config();
    cfg.qed_in_scf = true;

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
            magnetization_model,
        )
    };
    #[cfg(not(target_arch = "wasm32"))]
    let table = if let Some(dir) = cache_dir {
        let key = (
            (env!("CARGO_PKG_VERSION"), z, nucleus.a, charge),
            (radius.value, spin, nucleus.parity.as_str(), mu.value, q_value),
            (DEA_L_MAX, DEA_N_FNO, DEA_R_MAX, DEA_N_SPANS, DEA_MAX_CORE_NL),
            (j_tot, parity, DEA_MAX_SECTOR_ROOTS),
        );
        let prefix = format!("hyperfine_dea_v10_z{z}_a{}_q{charge}_j{j_tot}_p{parity}", nucleus.a);
        let path = crate::disk_cache::json_cache_path(dir, &prefix, &key)
            .map_err(|err| err.to_string())?;
        if let Some(table) =
            crate::disk_cache::read_json::<DivalentHyperfineSectorTable>(&path, |_| true)
        {
            table
        } else {
            let (table, complete) = solve()?;
            if complete {
                crate::disk_cache::write_json(&path, dir, table, true)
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
    let box_warning = format_box_warning(constants.box_edge_weight, DEA_R_MAX);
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
        nuclear: build_nuclear_inputs(nucleus, spin, mu, q, magnetization_model.into()),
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

pub(super) fn coherent_2p_box_edge_weight(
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
pub(super) struct ScreenedPrincipalOrbitals {
    /// Principal `ns_{1/2}` and `(n+1)s_{1/2}` vectors in `cs.virt_by_kap[&-1]`.
    ns: Option<Vec<f64>>,
    n1s: Option<Vec<f64>>,
    /// Principal `np_{1/2,3/2}` and `(n-1)d/nd_{3/2,5/2}` vectors per `kappa`.
    outer: BTreeMap<i32, Vec<f64>>,
}

impl ScreenedPrincipalOrbitals {
    pub(super) fn build(df: &DiracFockAtom, cs: &CoulombSpace) -> Self {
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
    pub(super) fn matches_principal(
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
    mag_model: NuclearMagnetizationModel,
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
        k_max: 2 * l_max.max(active_l)
            + usize::from(df.correlated_breit_mode() != crate::dcb::breit::BreitMode::None),
        breit_mode: df.correlated_breit_mode(),
        n_virt_per_kappa: 24.max(n_fno + 2),
        core_min_energy_au: cutoff,
        kernel_rank_tol: 1e-11,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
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
    let m1_full = reduced_m1_matrix(&df, &full, mag_model);
    let empty_frz = BTreeMap::new();
    let (d_m1_core, d_m1_val) =
        operator_response_virtual_rdms(&full, &m1_full, &val_states, &empty_frz);
    // Match `fugu_dcb::dcb::fno::partial_wave_pyramid_caps` to keep `f`-wave (and higher) virtual
    // counts bounded while giving s, p, d channels the full `n_fno` budget.
    let mut max_virt_keep_by_l = BTreeMap::new();
    if l_max >= 3 {
        max_virt_keep_by_l.insert(3, n_fno.min(4));
    }
    for l in 4..=l_max {
        max_virt_keep_by_l.insert(l, n_fno.min(2));
    }
    let fno = FnoConfig {
        l_max,
        n_virt_keep_per_kappa: n_fno,
        max_virt_keep_by_l,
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
    let mut sector =
        DeaHamiltonian::new_for_max_j(&cs, &cc, j_tot, parity, j_tot).map_err(|e| e.to_string())?;
    let max_roots = max_sector_roots.min(sector.dimension());
    if max_roots == 0 {
        return Err(format!("empty DEA sector (J={j_tot}, parity={parity})"));
    }
    let e_ion_upper = sector.first_ionization_threshold().map_err(|e| e.to_string())?;
    let principal_orbs = ScreenedPrincipalOrbitals::build(&df, &cs);
    let m1_g = reduced_magnetic_dipole_matrix_with_qed(&df, &cs);
    let op_g = DressedDeaOperator::for_sector(&sector, 1, 0, &m1_g).map_err(|e| e.to_string())?;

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
            let g_red = DeaTransitionDensity::between(&sector, &sector, 1, root, root)
                .and_then(|rho| rho.expect(&op_g))
                .map_err(|e| e.to_string())?;
            let gj = lande_g(jf, g_red);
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
    let m1_mag_bare = reduced_m1_matrix(&df, &cs, mag_model);
    let mut m1_mag_rad = m1_mag_bare.clone();
    if !matches!(mag_model, NuclearMagnetizationModel::Point) {
        add_radiative_m1_hfs_on_orbs(&df, &cs.orbs, mag_model, true, true, &mut m1_mag_rad);
    }
    let m1_point = reduced_m1_matrix(&df, &cs, point);
    let e2_hfs = q.map(|qv| (qv, reduced_e2_hfs_matrix(&df, &cs, quadrupole)));

    let op_m1_mag_rad =
        DressedDeaOperator::for_sector(&sector, 1, 0, &m1_mag_rad).map_err(|e| e.to_string())?;
    let op_m1_mag_bare =
        DressedDeaOperator::for_sector(&sector, 1, 0, &m1_mag_bare).map_err(|e| e.to_string())?;
    let op_m1_point =
        DressedDeaOperator::for_sector(&sector, 1, 0, &m1_point).map_err(|e| e.to_string())?;
    let op_e2 = e2_hfs
        .as_ref()
        .map(|(qv, mat)| {
            Ok::<_, String>((
                *qv,
                mat.as_slice(),
                DressedDeaOperator::for_sector(&sector, 2, 0, mat).map_err(|e| e.to_string())?,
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
        let rho1 = DeaTransitionDensity::between(&sector, &sector, 1, root, root)
            .map_err(|e| e.to_string())?;
        let a = a_mhz(rho1.expect(&op_m1_mag_rad).map_err(|e| e.to_string())?, jf, spin, mu);
        let a_mag_bare =
            a_mhz(rho1.expect(&op_m1_mag_bare).map_err(|e| e.to_string())?, jf, spin, mu);
        let a_bare = a_mhz(
            bare_2p_reduced_expectation(&cs, &sector.pairs, j_tot, &bare_ci_vec, 1, &m1_mag_bare),
            jf,
            spin,
            mu,
        );
        let a_point = a_mhz(rho1.expect(&op_m1_point).map_err(|e| e.to_string())?, jf, spin, mu);
        let (b, b_bare) = if let Some((qv, e2_mat, ref dressed_e2)) = op_e2 {
            let rho2 = DeaTransitionDensity::between(&sector, &sector, 2, root, root)
                .map_err(|e| e.to_string())?;
            (
                Some(b_mhz(jf, qv, rho2.expect(dressed_e2).map_err(|e| e.to_string())?)),
                Some(b_mhz(
                    jf,
                    qv,
                    bare_2p_reduced_expectation(&cs, &sector.pairs, j_tot, &bare_ci_vec, 2, e2_mat),
                )),
            )
        } else {
            (None, None)
        };
        hyperfine_constants_with_bare(a, a_mag_bare, a_bare, a_point, b, b_bare, edge)
    };

    let mut table = Vec::with_capacity(matched.len());
    for ((l, s), idx) in matched {
        table.push(DivalentSectorEntry { l, s, constants: eval_root(&roots[idx])? });
    }
    Ok((table, complete))
}

fn hyperfine_constants_with_bare(
    a: f64,
    a_mag_bare: f64,
    a_df: f64,
    a_point: f64,
    b: Option<f64>,
    b_df: Option<f64>,
    box_edge_weight: f64,
) -> Result<HyperfineConstants, String> {
    let shift = if a_point != 0.0 { (a_mag_bare - a_point) / a_point } else { 0.0 };
    if ![a, a_mag_bare, a_df, a_point, shift, box_edge_weight]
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
#[path = "../unit_tests/hyperfine_a.rs"]
mod tests;
