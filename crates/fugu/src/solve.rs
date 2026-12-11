//! Native problem-file solver (`fugu solve --problem <json> --output <json>`) supporting
//! both spectroscopy-assisted (`measured_assisted`) and strictly spectrum-free (`spectrum_free`)
//! workflows with explicit input/provenance boundaries and zero embedded-catalog lookups.

use std::collections::BTreeMap;

use crate::Method;
use anyhow::{bail, ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::alkali::AlkaliAtom;
use crate::atoms::{AtomData, Quantity, QuantumDefectTable, RitzConvention, HAS_EMBEDDED_DATA};
use crate::constants::{l_letter, HA_TO_CM};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::nucleus::{default_r_rms_fm, default_r_rms_unc_fm, NuclearModel};
use crate::dcb::rpa4c::Rpa4cSolution;
use crate::dcb::sigma_inf::{
    compute_nuclear_radius_sensitivity, try_run_tier1_monovalent_ccsdpt_with_rpa, Tier1CcsdptConfig,
};
use crate::fields::compute_single_photon_drive;
use crate::provenance::{CalculationProvenance, ElectronicDataSource};

fn default_schema_version() -> u32 {
    1
}

fn default_valence_electrons() -> u32 {
    1
}

/// Evaluation mode enforced by `fugu solve`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SolveMode {
    /// Strictly spectrum-free: only `(Z, A, charge, nuclear_radius, optional nuclear moments)`
    /// may enter. Rejects supplied `ip_cm` or `training_levels`.
    #[default]
    SpectrumFree,
    /// Spectroscopy-assisted: permits externally supplied `ip_cm` and `training_levels`
    /// while computing all matrix elements and responses from the solver.
    MeasuredAssisted,
}

/// Policy governing hyperfine outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HyperfinePolicy {
    /// Report purely electronic hyperfine factors (`A / g_I`, `B / Q`); no nuclear moments needed.
    #[default]
    ElectronicFactorsOnly,
    /// Report absolute `A` / `B` constants; requires declared `nuclear_spin_i` and `nuclear_mu_n`.
    AbsoluteWithNuclearMoments,
}

/// Representation choice for projected/energy-dependent correlation self-energy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelfEnergyModel {
    /// Fast 4c `Sigma_1^(inf)` + Bloch-QDT.
    #[default]
    BlochQdt,
    /// Nonlinear `CBS-EA-CCSD(T)` + 4c TDHF-RPA.
    Ccsdpt4c,
    /// One-valence ZORA DFCP + Brueckner `Sigma_1` + RPA (used for fast measured-assisted sweeps).
    ZoraBrueckner,
}

/// One externally supplied empirical training level in `measured_assisted` mode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingLevel {
    pub n: usize,
    pub l: usize,
    #[serde(default)]
    pub s: Option<usize>,
    pub j: f64,
    pub binding_energy_cm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_cm: Option<f64>,
}

/// Input specification for one (possibly anonymized) atomic species in a problem file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProblemSpecies {
    pub z: u32,
    pub mass_amu: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass_number: Option<u32>,
    #[serde(default)]
    pub charge: u32,
    #[serde(default = "default_valence_electrons")]
    pub valence_electrons: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclear_radius_fm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclear_radius_unc_fm: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclear_spin_i: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclear_mu_n: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nuclear_q_barn: Option<f64>,
    /// Supplied ionization potential (`cm^-1`); forbidden in `spectrum_free` mode.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ip_cm: Option<f64>,
    /// Supplied empirical training levels; forbidden in `spectrum_free` mode.
    #[serde(default)]
    pub training_levels: Vec<TrainingLevel>,
    #[serde(default)]
    pub self_energy_model: SelfEnergyModel,
}

/// One typed prediction query inside a `SolveProblem`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SolveTask {
    Level {
        id: String,
        species: String,
        n: usize,
        l: usize,
        #[serde(default)]
        s: Option<usize>,
        j: f64,
    },
    Transition {
        id: String,
        species: String,
        n1: usize,
        l1: usize,
        j1: f64,
        n2: usize,
        l2: usize,
        j2: f64,
        #[serde(default = "default_multipole")]
        multipole: String,
    },
    Polarizability {
        id: String,
        species: String,
        n: usize,
        l: usize,
        j: f64,
        #[serde(default)]
        wavelength_nm: f64,
    },
    TuneOut {
        id: String,
        species: String,
        #[serde(default)]
        f: Option<f64>,
    },
    Ionization4c {
        id: String,
        species: String,
    },
}

fn default_multipole() -> String {
    "e1".to_string()
}

/// Top-level native problem file accepted by `fugu solve --problem <json>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveProblem {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    #[serde(default)]
    pub mode: SolveMode,
    #[serde(default)]
    pub hyperfine_policy: HyperfinePolicy,
    pub species: BTreeMap<String, ProblemSpecies>,
    pub tasks: Vec<SolveTask>,
}

/// Result record for one solved task.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveTaskResult {
    pub id: String,
    pub kind: String,
    pub species: String,
    pub values: Value,
    pub sigma: Value,
    pub provenance: CalculationProvenance,
}

/// Machine-readable response emitted by `fugu solve`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolveOutput {
    pub schema_version: u32,
    pub fugu_version: String,
    pub has_embedded_data: bool,
    pub mode: SolveMode,
    pub hyperfine_policy: HyperfinePolicy,
    pub results: Vec<SolveTaskResult>,
}

fn series_key(l: usize, j: f64) -> String {
    format!("{}{}/2", l_letter(l), (2.0 * j).round() as i32)
}

fn state_key(n: usize, l: usize, j: f64) -> String {
    format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32)
}

/// Fit `[d0, d2]` Ritz coefficients (`delta(n) = d0 + d2 / (n - d0)^2`) from externally supplied
/// training levels for one `(l, j)` series, returning `(coeffs, n_min, rms_mu)`.
fn fit_external_ritz_series(
    levels: &[&TrainingLevel],
    z_net: f64,
    r_mu_cm: f64,
) -> Option<(Vec<f64>, usize, f64)> {
    if levels.is_empty() {
        return None;
    }
    let mut pts: Vec<(usize, f64)> = Vec::new();
    for lv in levels {
        if lv.binding_energy_cm <= 0.0 || !lv.binding_energy_cm.is_finite() {
            continue;
        }
        let nu = z_net * (r_mu_cm / lv.binding_energy_cm).sqrt();
        let mu = (lv.n as f64) - nu;
        pts.push((lv.n, mu));
    }
    if pts.is_empty() {
        return None;
    }
    pts.sort_by_key(|&(n, _)| n);
    let n_min = pts[0].0;
    if pts.len() == 1 {
        return Some((vec![pts[0].1, 0.0, 0.0], n_min, 1.0e-3));
    }
    // Use high-n points (if >= 2) to solve linear least squares for [d0, d2] in x = 1 / nu^2
    let mut s00 = 0.0;
    let mut s01 = 0.0;
    let mut s11 = 0.0;
    let mut b0 = 0.0;
    let mut b1 = 0.0;
    for &(n, mu) in &pts {
        let nu = ((n as f64) - mu).max(0.5);
        let x = 1.0 / (nu * nu);
        s00 += 1.0;
        s01 += x;
        s11 += x * x;
        b0 += mu;
        b1 += x * mu;
    }
    let det = s00 * s11 - s01 * s01;
    let (d0, d2) = if det.abs() > 1.0e-18 {
        ((s11 * b0 - s01 * b1) / det, (-s01 * b0 + s00 * b1) / det)
    } else {
        (b0 / s00, 0.0)
    };
    let mut rss = 0.0;
    for &(n, mu) in &pts {
        let nu = ((n as f64) - mu).max(0.5);
        let pred = d0 + d2 / (nu * nu);
        rss += (pred - mu).powi(2);
    }
    let rms = (rss / (pts.len() as f64)).sqrt().max(1.0e-6);
    Some((vec![d0, d2, 0.0], n_min, rms))
}

fn nuclear_summary(sp: &ProblemSpecies) -> String {
    let a_tag = sp.mass_number.map(|a| format!(", A={a}")).unwrap_or_default();
    let r_rms =
        sp.nuclear_radius_fm.or_else(|| sp.mass_number.map(|a| default_r_rms_fm(sp.z, Some(a))));
    let r_tag = r_rms.map(|r| format!(", r_rms={r:.4} fm")).unwrap_or_default();
    format!("Z={}, mass={:.6} u{a_tag}, charge=+{}{r_tag}", sp.z, sp.mass_amu, sp.charge)
}

/// Build an isolated `AtomData` strictly from a `ProblemSpecies` record (never reading
/// embedded catalog files).
fn build_atom_data_from_problem(
    token: &str,
    sp: &ProblemSpecies,
    mode: SolveMode,
    hyperfine_policy: HyperfinePolicy,
) -> Result<(AtomData, BTreeMap<String, f64>)> {
    ensure!(sp.valence_electrons == 1, "species '{token}': only one-valence tasks are supported by `fugu solve` currently (got valence_electrons={})", sp.valence_electrons);
    if mode == SolveMode::SpectrumFree {
        ensure!(
            sp.ip_cm.is_none() && sp.training_levels.is_empty(),
            "species '{token}': `spectrum_free` mode forbids empirical `ip_cm` and `training_levels`"
        );
    }
    if hyperfine_policy == HyperfinePolicy::AbsoluteWithNuclearMoments {
        ensure!(
            sp.nuclear_spin_i.is_some() && sp.nuclear_mu_n.is_some(),
            "species '{token}': `absolute_with_nuclear_moments` hyperfine policy requires declared `nuclear_spin_i` and `nuclear_mu_n`"
        );
    }

    let mut fit_rms_by_series = BTreeMap::new();
    match mode {
        SolveMode::SpectrumFree => {
            let atom = match sp.self_energy_model {
                SelfEnergyModel::ZoraBrueckner => {
                    AtomData::ab_initio(sp.z, sp.mass_amu, sp.charge)?
                }
                SelfEnergyModel::BlochQdt => {
                    AtomData::ab_initio_dcb(sp.z, sp.mass_number, sp.mass_amu, sp.charge, false)?
                }
                SelfEnergyModel::Ccsdpt4c => {
                    AtomData::ab_initio_dcb(sp.z, sp.mass_number, sp.mass_amu, sp.charge, true)?
                }
            };
            let mut atom = atom;
            atom.species = token.to_string();
            if let Some(i_nuc) = sp.nuclear_spin_i {
                atom.nuclear_spin_i.value = i_nuc;
                atom.nuclear_spin_i.source = "problem_file".to_string();
            }
            Ok((atom, fit_rms_by_series))
        }
        SolveMode::MeasuredAssisted => {
            let mut atom = AtomData::ab_initio(sp.z, sp.mass_amu, sp.charge)?;
            atom.species = token.to_string();
            if let Some(i_nuc) = sp.nuclear_spin_i {
                atom.nuclear_spin_i.value = i_nuc;
                atom.nuclear_spin_i.source = "problem_file".to_string();
            }
            if let Some(ip) = sp.ip_cm {
                atom.ip_cm = Quantity {
                    value: ip,
                    unit: "cm^-1".to_string(),
                    source: "problem_file".to_string(),
                    uncertainty: None,
                };
            }
            if !sp.training_levels.is_empty() {
                let mut grouped: BTreeMap<String, Vec<&TrainingLevel>> = BTreeMap::new();
                let mut anchors: BTreeMap<String, (f64, String)> = BTreeMap::new();
                for lv in &sp.training_levels {
                    grouped.entry(series_key(lv.l, lv.j)).or_default().push(lv);
                    anchors.insert(
                        state_key(lv.n, lv.l, lv.j),
                        (lv.binding_energy_cm, "problem_file training_level".to_string()),
                    );
                }
                let mut series = BTreeMap::new();
                let mut n_min_by_series = BTreeMap::new();
                let mut series_meta = BTreeMap::new();
                for (sk, lvs) in &grouped {
                    if let Some((coeffs, n_min, rms_mu)) =
                        fit_external_ritz_series(lvs, atom.z_net_f(), atom.r_mu_cm.value)
                    {
                        series.insert(sk.clone(), coeffs);
                        n_min_by_series.insert(sk.clone(), n_min);
                        series_meta.insert(
                            sk.clone(),
                            crate::atoms::SeriesMeta {
                                source: crate::atoms::SeriesSource::Measured,
                                convention: RitzConvention::IterativeNStar,
                                sigma_mu: Some(rms_mu),
                                n_min: Some(n_min),
                                n_max: None,
                                threshold_cm: Some(atom.ip_cm.value),
                                threshold_unc_cm: atom.ip_cm.uncertainty,
                                citation: Some(
                                    "fitted from problem_file training_levels".to_string(),
                                ),
                            },
                        );
                        fit_rms_by_series.insert(sk.clone(), rms_mu);
                    }
                }
                atom.quantum_defects = Some(QuantumDefectTable {
                    source: "fitted from problem_file training_levels".to_string(),
                    convention: RitzConvention::IterativeNStar,
                    n_min_by_series,
                    series_meta,
                    series,
                    low_n_anchors: anchors,
                });
            }
            Ok((atom, fit_rms_by_series))
        }
    }
}

fn get_alkali<'a>(
    problem: &'a SolveProblem,
    token: &str,
    cache: &'a mut BTreeMap<String, (AlkaliAtom, BTreeMap<String, f64>)>,
) -> Result<(&'a ProblemSpecies, &'a AlkaliAtom, &'a BTreeMap<String, f64>)> {
    let sp = problem
        .species
        .get(token)
        .ok_or_else(|| anyhow::anyhow!("unknown species token '{token}' in problem file"))?;
    if !cache.contains_key(token) {
        let (data, rms_map) =
            build_atom_data_from_problem(token, sp, problem.mode, problem.hyperfine_policy)?;
        let atom = AlkaliAtom::new_with_cache(data, None)?;
        cache.insert(token.to_string(), (atom, rms_map));
    }
    let (atom, rms_map) = &cache[token];
    Ok((sp, atom, rms_map))
}

/// Execute all tasks in a [`SolveProblem`] with strict mode and provenance enforcement.
pub fn execute_solve_problem(problem: &SolveProblem) -> Result<SolveOutput> {
    ensure!(
        problem.schema_version == 1,
        "unsupported solve problem schema_version {} (expected 1)",
        problem.schema_version
    );

    let mut alkali_cache: BTreeMap<String, (AlkaliAtom, BTreeMap<String, f64>)> = BTreeMap::new();
    let mut results = Vec::with_capacity(problem.tasks.len());

    for task in &problem.tasks {
        match task {
            SolveTask::Level { id, species, n, l, s: _, j } => {
                let (sp, atom, rms_map) = get_alkali(problem, species, &mut alkali_cache)?;
                let lv = atom.level(*n, *l, *j);
                let sk = series_key(*l, *j);
                let sigma_cm = if let Some(&rms_mu) = rms_map.get(&sk) {
                    2.0 * atom.data.z_net_f().powi(2) * atom.data.r_mu_cm.value * rms_mu
                        / lv.nu.max(1.0).powi(3)
                } else {
                    crate::uncertainty::alkali_level_unc(&atom.data, &lv).binding_energy_cm_unc
                };
                let prov = match problem.mode {
                    SolveMode::SpectrumFree => CalculationProvenance::pure_ab_initio(
                        nuclear_summary(sp),
                        Some(format!("method={}", lv.method)),
                    ),
                    SolveMode::MeasuredAssisted => CalculationProvenance::measured_assisted(
                        ElectronicDataSource::SuppliedExternal,
                        nuclear_summary(sp),
                        Some(format!("method={}", lv.method)),
                    ),
                };
                results.push(SolveTaskResult {
                    id: id.clone(),
                    kind: "level".to_string(),
                    species: species.clone(),
                    values: json!({
                        "state": state_key(lv.n, lv.l, lv.j),
                        "binding_energy_cm": lv.binding_energy_cm,
                        "binding_energy_ghz": lv.binding_energy_ghz,
                        "nu": lv.nu,
                        "quantum_defect": lv.quantum_defect,
                        "method": lv.methods,
                        "method_detail": lv.method,
                    }),
                    sigma: json!({
                        "binding_energy_cm_unc": sigma_cm,
                        "model_discrepancy_status": if problem.mode == SolveMode::SpectrumFree { "unquantified" } else { "fit_residual_propagated" },
                    }),
                    provenance: prov,
                });
            }
            SolveTask::Transition { id, species, n1, l1, j1, n2, l2, j2, multipole } => {
                let (sp, atom, _) = get_alkali(problem, species, &mut alkali_cache)?;
                let tr = compute_single_photon_drive(
                    atom,
                    (*n1, *l1, *j1),
                    (*n2, *l2, *j2),
                    multipole,
                    None,
                );
                let unc = crate::uncertainty::single_photon_drive_unc(
                    atom,
                    (*n1, *l1, *j1),
                    (*n2, *l2, *j2),
                    &tr,
                );
                let prov = match problem.mode {
                    SolveMode::SpectrumFree => CalculationProvenance::pure_ab_initio(
                        nuclear_summary(sp),
                        Some("single-photon transition matrix element".to_string()),
                    ),
                    SolveMode::MeasuredAssisted => CalculationProvenance::measured_assisted(
                        ElectronicDataSource::SuppliedExternal,
                        nuclear_summary(sp),
                        Some("single-photon transition matrix element".to_string()),
                    ),
                };
                results.push(SolveTaskResult {
                    id: id.clone(),
                    kind: "transition".to_string(),
                    species: species.clone(),
                    values: json!({
                        "multipole": tr.multipole,
                        "method": Method::combine(&tr.energy_methods, &tr.matrix_methods),
                        "field_methods": {
                            "wavelength_nm": tr.energy_methods,
                            "frequency_ghz": tr.energy_methods,
                            "reduced_me_au": tr.matrix_methods,
                        },
                        "wavelength_nm": tr.wavelength_nm,
                        "frequency_ghz": tr.frequency_ghz,
                        "reduced_me_au": tr.reduced_me_au,
                        "einstein_a_s_inv": tr.einstein_a_s_inv,
                    }),
                    sigma: json!({
                        "wavelength_nm_unc": unc.wavelength_nm_unc,
                        "reduced_e1_ea0_unc": unc.reduced_e1_ea0_unc,
                        "reduced_e2_ea02_unc": unc.reduced_e2_ea02_unc,
                    }),
                    provenance: prov,
                });
            }
            SolveTask::Polarizability { id, species, n, l, j, wavelength_nm } => {
                let (sp, atom, _) = get_alkali(problem, species, &mut alkali_cache)?;
                let pol = atom.polarizability(*n, *l, *j, None, *wavelength_nm);
                let unc = crate::uncertainty::polarizability_unc(*n, &pol);
                let prov = match problem.mode {
                    SolveMode::SpectrumFree => CalculationProvenance::pure_ab_initio(
                        nuclear_summary(sp),
                        Some(format!("method={}", pol.method)),
                    ),
                    SolveMode::MeasuredAssisted => CalculationProvenance::measured_assisted(
                        ElectronicDataSource::SuppliedExternal,
                        nuclear_summary(sp),
                        Some(format!("method={}", pol.method)),
                    ),
                };
                results.push(SolveTaskResult {
                    id: id.clone(),
                    kind: "polarizability".to_string(),
                    species: species.clone(),
                    values: json!({
                        "wavelength_nm": pol.wavelength_nm,
                        "alpha_scalar_au": pol.alpha_scalar_au,
                        "alpha_vector_au": pol.alpha_vector_au,
                        "alpha_tensor_au": pol.alpha_tensor_au,
                        "alpha_core_au": pol.alpha_core_au,
                        "method": pol.methods,
                        "method_detail": pol.method,
                    }),
                    sigma: json!({
                        "alpha_scalar_au_unc": unc.alpha_scalar_au_unc,
                        "alpha_core_au_unc": unc.alpha_core_au_unc,
                    }),
                    provenance: prov,
                });
            }
            SolveTask::TuneOut { id, species, f } => {
                let (sp, atom, _) = get_alkali(problem, species, &mut alkali_cache)?;
                let to = atom.find_tune_out_nm(*f)?;
                let unc = crate::uncertainty::alkali_tuneout_unc(&atom.data, &to);
                let prov = match problem.mode {
                    SolveMode::SpectrumFree => CalculationProvenance::pure_ab_initio(
                        nuclear_summary(sp),
                        Some("continuum Sternheimer + RPA tune-out".to_string()),
                    ),
                    SolveMode::MeasuredAssisted => CalculationProvenance::measured_assisted(
                        ElectronicDataSource::SuppliedExternal,
                        nuclear_summary(sp),
                        Some("continuum Sternheimer + RPA tune-out".to_string()),
                    ),
                };
                results.push(SolveTaskResult {
                    id: id.clone(),
                    kind: "tune_out".to_string(),
                    species: species.clone(),
                    values: json!({
                        "wavelength_nm": to.wavelength_nm,
                        "method": to.methods,
                        "d1_wavelength_nm": to.d1_wavelength_nm,
                        "d2_wavelength_nm": to.d2_wavelength_nm,
                        "alpha_core_at_tuneout_au": to.alpha_core_at_tuneout_au,
                    }),
                    sigma: json!({
                        "wavelength_nm_unc": unc.wavelength_nm_unc,
                    }),
                    provenance: prov,
                });
            }
            SolveTask::Ionization4c { id, species } => {
                let sp = problem.species.get(species).ok_or_else(|| {
                    anyhow::anyhow!("unknown species token '{species}' in problem file")
                })?;
                if problem.mode == SolveMode::SpectrumFree {
                    ensure!(
                        sp.ip_cm.is_none() && sp.training_levels.is_empty(),
                        "species '{species}': `spectrum_free` mode forbids empirical `ip_cm` and `training_levels`"
                    );
                }
                let z_net = sp.charge + 1;
                if sp.z == z_net {
                    bail!("species '{species}': bare-nucleus hydrogenic atom uses exact Dirac-Coulomb, not closed-core 4c CCSD(T)");
                }
                let mut dcb_cfg = DcbConfig::standard(sp.z, sp.mass_number, z_net);
                if let Some(r_fm) = sp.nuclear_radius_fm {
                    let a_fm = crate::dcb::nucleus::DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln());
                    dcb_cfg.nuclear = NuclearModel::fermi_with_diffuseness(sp.z, r_fm, a_fm);
                }
                let df = DiracFockAtom::solve(dcb_cfg);
                let rpa0 = Rpa4cSolution::solve(&df, 1, 0.0);
                let cfg = Tier1CcsdptConfig::default();
                let out = try_run_tier1_monovalent_ccsdpt_with_rpa(&df, &rpa0, &cfg)?;
                let nuc_sens = compute_nuclear_radius_sensitivity(&df, sp.mass_number);
                let r_unc_cm = nuc_sens.as_ref().map(|s| s.sigma_i_s_cm);
                let r_unc_fm =
                    sp.nuclear_radius_unc_fm.or_else(|| default_r_rms_unc_fm(sp.z, sp.mass_number));
                let i_s_cm = -out.s_state.e_final_au * HA_TO_CM;
                let fs_p_cm = (out.p3_state.e_final_au - out.p1_state.e_final_au) * HA_TO_CM;
                results.push(SolveTaskResult {
                    id: id.clone(),
                    kind: "ionization_4c".to_string(),
                    species: species.clone(),
                    values: json!({
                        "i_s_ccsdpt_cm": i_s_cm,
                        "method": [Method::CcsdPerturbativeTriples],
                        "fs_p_ccsdpt_cm": fs_p_cm,
                        "d1_au": out.d1.d_ccsdpt_au,
                        "d2_au": out.d2.d_ccsdpt_au,
                        "alpha0_ccsdpt_au": out.alpha0_ccsdpt_au,
                        "ccsd_converged": out.ccsd_converged,
                    }),
                    sigma: json!({
                        "nuclear_radius_unc_fm": r_unc_fm,
                        "nuclear_radius_e_s_cm_unc": r_unc_cm,
                        "model_discrepancy_status": "unquantified",
                    }),
                    provenance: CalculationProvenance::pure_ab_initio(
                        nuclear_summary(sp),
                        Some("4c DKB DCB+QED+CBS-EA-CCSD(T)+4c RPA".to_string()),
                    ),
                });
            }
        }
    }

    Ok(SolveOutput {
        schema_version: 1,
        fugu_version: env!("CARGO_PKG_VERSION").to_string(),
        has_embedded_data: HAS_EMBEDDED_DATA,
        mode: problem.mode,
        hyperfine_policy: problem.hyperfine_policy,
        results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::InputMode;

    #[test]
    fn solve_rejects_empirical_inputs_in_spectrum_free_mode() {
        let mut species = BTreeMap::new();
        species.insert(
            "anon_0".to_string(),
            ProblemSpecies {
                z: 3,
                mass_amu: 7.016003,
                mass_number: Some(7),
                charge: 0,
                valence_electrons: 1,
                nuclear_radius_fm: None,
                nuclear_radius_unc_fm: None,
                nuclear_spin_i: None,
                nuclear_mu_n: None,
                nuclear_q_barn: None,
                ip_cm: Some(43487.15),
                training_levels: vec![],
                self_energy_model: SelfEnergyModel::BlochQdt,
            },
        );
        let prob = SolveProblem {
            schema_version: 1,
            mode: SolveMode::SpectrumFree,
            hyperfine_policy: HyperfinePolicy::ElectronicFactorsOnly,
            species,
            tasks: vec![SolveTask::Level {
                id: "t0".to_string(),
                species: "anon_0".to_string(),
                n: 20,
                l: 0,
                s: None,
                j: 0.5,
            }],
        };
        let err = execute_solve_problem(&prob).unwrap_err().to_string();
        assert!(err.contains("spectrum_free"), "unexpected err: {err}");
    }

    #[test]
    fn solve_spectrum_free_li7_and_measured_assisted_external_levels() {
        // 1. Spectrum-free 7Li under anonymized token "anon_li"
        let mut sp_sf = BTreeMap::new();
        sp_sf.insert(
            "anon_li".to_string(),
            ProblemSpecies {
                z: 3,
                mass_amu: 7.016003437,
                mass_number: Some(7),
                charge: 0,
                valence_electrons: 1,
                nuclear_radius_fm: None,
                nuclear_radius_unc_fm: None,
                nuclear_spin_i: None,
                nuclear_mu_n: None,
                nuclear_q_barn: None,
                ip_cm: None,
                training_levels: vec![],
                self_energy_model: SelfEnergyModel::BlochQdt,
            },
        );
        let prob_sf = SolveProblem {
            schema_version: 1,
            mode: SolveMode::SpectrumFree,
            hyperfine_policy: HyperfinePolicy::ElectronicFactorsOnly,
            species: sp_sf,
            tasks: vec![
                SolveTask::Level {
                    id: "li_30s".to_string(),
                    species: "anon_li".to_string(),
                    n: 30,
                    l: 0,
                    s: None,
                    j: 0.5,
                },
                SolveTask::Ionization4c { id: "li_ip".to_string(), species: "anon_li".to_string() },
            ],
        };
        let out_sf = execute_solve_problem(&prob_sf).unwrap();
        assert_eq!(out_sf.results.len(), 2);
        assert_eq!(out_sf.results[0].provenance.input_mode, InputMode::SpectrumFree);
        assert!(!out_sf.results[0].provenance.uses_measured_energies);
        let qd = out_sf.results[0].values["quantum_defect"].as_f64().unwrap();
        assert!((qd - 0.3995).abs() < 0.015, "7Li 30S qd={qd}");
        let ip = out_sf.results[1].values["i_s_ccsdpt_cm"].as_f64().unwrap();
        assert!((ip - 43487.15).abs() < 50.0, "7Li 4c Ip={ip}");

        // 2. Measured-assisted anonymized species with externally supplied levels only
        let mut sp_ma = BTreeMap::new();
        sp_ma.insert(
            "anon_rb".to_string(),
            ProblemSpecies {
                z: 37,
                mass_amu: 86.909180531,
                mass_number: Some(87),
                charge: 0,
                valence_electrons: 1,
                nuclear_radius_fm: None,
                nuclear_radius_unc_fm: None,
                nuclear_spin_i: Some(1.5),
                nuclear_mu_n: None,
                nuclear_q_barn: None,
                ip_cm: Some(33690.80484),
                training_levels: vec![
                    TrainingLevel {
                        n: 25,
                        l: 0,
                        s: None,
                        j: 0.5,
                        binding_energy_cm: 229.6694,
                        uncertainty_cm: Some(1e-4),
                    },
                    TrainingLevel {
                        n: 40,
                        l: 0,
                        s: None,
                        j: 0.5,
                        binding_energy_cm: 80.7357,
                        uncertainty_cm: Some(1e-4),
                    },
                    TrainingLevel {
                        n: 60,
                        l: 0,
                        s: None,
                        j: 0.5,
                        binding_energy_cm: 33.9410,
                        uncertainty_cm: Some(1e-4),
                    },
                ],
                self_energy_model: SelfEnergyModel::ZoraBrueckner,
            },
        );
        let prob_ma = SolveProblem {
            schema_version: 1,
            mode: SolveMode::MeasuredAssisted,
            hyperfine_policy: HyperfinePolicy::ElectronicFactorsOnly,
            species: sp_ma,
            tasks: vec![SolveTask::Level {
                id: "rb_70s".to_string(),
                species: "anon_rb".to_string(),
                n: 70,
                l: 0,
                s: None,
                j: 0.5,
            }],
        };
        let out_ma = execute_solve_problem(&prob_ma).unwrap();
        assert_eq!(out_ma.results[0].provenance.input_mode, InputMode::MeasuredAssisted);
        assert_eq!(
            out_ma.results[0].provenance.electronic_data,
            ElectronicDataSource::SuppliedExternal
        );
        let eb70 = out_ma.results[0].values["binding_energy_cm"].as_f64().unwrap();
        assert!((eb70 - 24.5425).abs() < 0.01, "extrapolated 70S Eb={eb70}");
    }
}
