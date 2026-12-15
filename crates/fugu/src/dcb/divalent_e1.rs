//! Reduced electric dipole matrix elements between two-valence CI states.

use super::ci_mbpt::{
    build_brueckner_z_norm, phase_f, CiSectorSolution, CiValenceOrbital, DivalentCiSpace,
    DivalentClock4cConfig, Rpa4cValenceDipoleCache,
};
use super::dirac_fock::{DcbConfig, DiracFockAtom};
use super::rpa4c::Rpa4cSolution;
use super::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
use crate::angular::wigner6j;
use crate::constants::{StateSpec, HA_TO_CM};
use colmat::Mat;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::path::Path;

/// `<Psi_f(J_f), root_f || D^(1) || Psi_i(J_i), root_i>` in e a0, in the
/// convention of `build_two_elec_dipole_vec_4c`. The sign follows the two
/// supplied CI eigenvector columns. `d1[(a, c)]` is the reduced one-body
/// matrix element with orbital `a` in the bra.
pub(crate) fn reduced_e1_between(
    orbs: &[CiValenceOrbital],
    sol_f: &CiSectorSolution,
    root_f: usize,
    sol_i: &CiSectorSolution,
    root_i: usize,
    d1: &Mat<f64>,
) -> f64 {
    let (jf, ji) = (sol_f.j_tot, sol_i.j_tot);
    if sol_f.parity == sol_i.parity || jf.abs_diff(ji) > 1 || (jf == 0 && ji == 0) {
        return 0.0;
    }
    let multiplicity = (((2 * jf + 1) * (2 * ji + 1)) as f64).sqrt();
    let (jf, ji) = (jf as f64, ji as f64);

    // Each ket contributes both orderings (active, spectator). For c == d
    // the two insertions combine to give the equivalent-electron factor.
    let eta = |a, b| if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
    let mut by_spectator = vec![Vec::new(); orbs.len()];
    for (row, &(c, d)) in sol_i.csfs.iter().enumerate() {
        let weight = sol_i.eigvecs[(row, root_i)] * eta(c, d);
        if weight != 0.0 {
            by_spectator[d].push((c, weight));
            by_spectator[c].push((d, -phase_f(orbs[c].j + orbs[d].j - ji) * weight));
        }
    }

    let contract = |active: usize, spectator: usize| {
        let (ja, jb) = (orbs[active].j, orbs[spectator].j);
        let mut sum = 0.0;
        for &(c, weight) in &by_spectator[spectator] {
            let d_ac = d1[(active, c)];
            if d_ac != 0.0 {
                sum += weight * wigner6j(ja, jf, jb, ji, orbs[c].j, 1.0) * d_ac;
            }
        }
        phase_f(ja + jb + ji + 1.0) * sum
    };

    let mut amplitude = 0.0;
    for (row, &(a, b)) in sol_f.csfs.iter().enumerate() {
        let weight = sol_f.eigvecs[(row, root_f)] * eta(a, b);
        if weight != 0.0 {
            let exchange = -phase_f(orbs[a].j + orbs[b].j - jf);
            amplitude += weight * (contract(a, b) + exchange * contract(b, a));
        }
    }
    multiplicity * amplitude
}

/// Basis, dipole operator and state-identification settings for the low-n CI table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowNE1Config {
    pub r_max: f64,
    pub n_spans: usize,
    /// Partial-wave cutoff for DF and Sigma. The valence CI uses the clock solver's cutoff.
    pub l_max: usize,
    /// Number of valence orbitals per kappa for l <= 2.
    pub n_orb_per_kappa: usize,
    pub n_roots_per_sector: usize,
    pub dress_rpa: bool,
    /// Dress at the CI transition frequency of each pair instead of at zero frequency.
    #[serde(default)]
    pub rpa_at_transition: bool,
    pub brueckner_z_norm: bool,
    pub id_tolerance_cm: f64,
    pub estimate_spread: bool,
}

impl Default for LowNE1Config {
    fn default() -> Self {
        Self {
            r_max: 26.0,
            n_spans: 36,
            l_max: 6,
            n_orb_per_kappa: 12,
            n_roots_per_sector: 6,
            dress_rpa: true,
            rpa_at_transition: false,
            brueckner_z_norm: true,
            id_tolerance_cm: 800.0,
            estimate_spread: false,
        }
    }
}

/// A retained sector eigenstate. Both excitation energies are relative to the ground state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowNState {
    pub label: Option<String>,
    pub j: usize,
    /// 0 for even, 1 for odd.
    pub parity: usize,
    pub root: usize,
    pub e_ci_cm: f64,
    pub e_ref_cm: Option<f64>,
    /// Sorted orbital angular momenta of the CSF with the largest squared coefficient.
    pub dominant_l: (usize, usize),
    pub dominant_weight: f64,
}

/// Signed low-lying reduced E1 amplitudes. The largest-magnitude CSF coefficient
/// of each CI eigenvector is positive (first CSF in case of a tie).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowNE1Table {
    pub z: u32,
    pub mass_number: u32,
    pub config: LowNE1Config,
    /// In ascending CI excitation energy.
    pub states: Vec<LowNState>,
    /// (lower state index, upper state index, `<lower || D || upper>` in e a0).
    pub amplitudes: Vec<(usize, usize, f64)>,
    /// Maximum change in a labelled |d| relative to its magnitude in the comparison basis.
    /// None if the estimate was not requested or there are no labelled lines.
    pub basis_spread_rel: Option<f64>,
}

/// Spontaneous E1 decay between two catalog-labelled states.
#[derive(Debug, Serialize)]
pub struct CatalogE1Rate<'a> {
    pub upper: &'a str,
    pub lower: &'a str,
    pub a_s_inv: f64,
    pub omega_source: &'static str,
}

impl LowNE1Table {
    /// All allowed downward rates, with direction and frequency set by measured energies.
    pub fn catalog_rates(&self) -> Vec<CatalogE1Rate<'_>> {
        self.amplitudes
            .iter()
            .filter_map(|&(a, b, d)| {
                let (a, b) = (&self.states[a], &self.states[b]);
                let delta_cm = a.e_ref_cm? - b.e_ref_cm?;
                if delta_cm == 0.0 {
                    return None;
                }
                let (upper, lower) = if delta_cm > 0.0 { (a, b) } else { (b, a) };
                let omega = delta_cm.abs() / HA_TO_CM;
                Some(CatalogE1Rate {
                    upper: upper.label.as_deref()?,
                    lower: lower.label.as_deref()?,
                    a_s_inv: crate::divalent::e1_rate_prefactor(upper.j as f64)
                        * omega.powi(3)
                        * d
                        * d,
                    omega_source: "catalog",
                })
            })
            .collect()
    }

    /// Signed `<a || D || b>` in e a0, or None for an unknown label or E1-forbidden pair.
    pub fn amplitude(&self, label_a: &str, label_b: &str) -> Option<f64> {
        let index = |label| self.states.iter().position(|s| s.label.as_deref() == Some(label));
        let (a, b) = (index(label_a)?, index(label_b)?);
        let pair = (a.min(b), a.max(b));
        let &(_, _, d) = self.amplitudes.iter().find(|&&(i, j, _)| (i, j) == pair)?;
        Some(if a > b && self.states[a].j != self.states[b].j { -d } else { d })
    }

    pub fn state(&self, label: &str) -> Option<&LowNState> {
        self.states.iter().find(|s| s.label.as_deref() == Some(label))
    }
}

fn fix_root_phase(sector: &mut CiSectorSolution, root: usize) -> (usize, usize, f64) {
    let (a, b, weight) = sector.dominant_config(root).expect("nonempty CI eigenstate");
    let row = sector.csfs.binary_search(&(a, b)).expect("ordered CI configurations");
    if sector.eigvecs[(row, root)] < 0.0 {
        for i in 0..sector.csfs.len() {
            sector.eigvecs[(i, root)] = -sector.eigvecs[(i, root)];
        }
    }
    (a, b, weight)
}

fn identify(
    states: &mut [LowNState],
    levels: &BTreeMap<String, f64>,
    tolerance: f64,
) -> Result<(), String> {
    for (label, &energy) in levels {
        let error = |reason: &str| format!("state identification failed for {label}: {reason}");
        let term = StateSpec::parse(label).map_err(|e| error(&e.to_string()))?;
        if !energy.is_finite()
            || term.f.is_some()
            || !matches!(term.s, 0.0 | 1.0)
            || !(0.0..=3.0).contains(&term.j)
            || term.j.fract() != 0.0
        {
            return Err(error(
                "expected a finite reference energy and a divalent term with J = 0..3",
            ));
        }
        let mut candidates: Vec<_> = states
            .iter()
            .enumerate()
            .filter(|(_, s)| s.j == term.j as usize && s.parity == term.l % 2)
            .map(|(i, s)| (i, (s.e_ci_cm - energy).abs()))
            .collect();
        candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
        let &(i, distance) = candidates.first().ok_or_else(|| error("no roots in sector"))?;
        if distance > tolerance {
            return Err(error(&format!(
                "nearest CI root at {:.3} differs by {distance:.3} cm^-1 (limit {tolerance})",
                states[i].e_ci_cm
            )));
        }
        if let Some(&(other, next)) = candidates.get(1) {
            if next == distance || next < 2.0 * distance {
                return Err(error(&format!(
                    "ambiguous CI roots at {:.3} and {:.3} cm^-1",
                    states[i].e_ci_cm, states[other].e_ci_cm
                )));
            }
        }
        if let Some(previous) = &states[i].label {
            return Err(error(&format!("root {} already assigned to {previous}", states[i].root)));
        }
        states[i].label = Some(label.clone());
        states[i].e_ref_cm = Some(energy);
    }
    Ok(())
}

/// Whether the low-n E1 solver supports this nuclear charge.
pub fn low_n_e1_supported(z: u32) -> bool {
    matches!(z, 2 | 12 | 20 | 38 | 56)
}

fn basis_spread_rel(table: &LowNE1Table, comparison: &LowNE1Table) -> Result<f64, String> {
    let mut spread = 0.0_f64;
    for &(i, j, d) in &table.amplitudes {
        let a = table.states[i].label.as_deref().unwrap();
        let b = table.states[j].label.as_deref().unwrap();
        let other = comparison
            .amplitude(a, b)
            .ok_or_else(|| format!("missing comparison line {a} to {b}"))?;
        if other.abs() != d.abs() {
            if other == 0.0 {
                return Err(format!(
                    "undefined relative basis spread for zero comparison amplitude {a} to {b}"
                ));
            }
            spread = spread.max((d.abs() / other.abs() - 1.0).abs());
        }
    }
    Ok(spread)
}

fn comparison_config(cfg: &LowNE1Config) -> LowNE1Config {
    LowNE1Config {
        r_max: 34.0,
        n_spans: 44,
        n_orb_per_kappa: 14,
        estimate_spread: false,
        ..cfg.clone()
    }
}

/// Solve the eight J = 0..3 sectors of the frozen-core (or coreless) two-electron CI.
/// A supplied catalog selects uniquely identified roots. Without it, keep every
/// requested root and use only CI excitation energies.
pub fn solve_low_n_e1(
    z: u32,
    mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
) -> Result<LowNE1Table, String> {
    if !low_n_e1_supported(z) {
        if !DivalentClock4cConfig::recommended_open_core_shells(z).is_empty() {
            return Err(
                "open-core species are outside the validated domain of the low-n E1 table".into()
            );
        }
        return Err(format!("Z={z} is outside the validated domain of the low-n E1 table"));
    }
    if mass_number == 0
        || !cfg.r_max.is_finite()
        || cfg.r_max <= 0.0
        || cfg.n_spans < 4
        || cfg.n_orb_per_kappa == 0
        || cfg.n_roots_per_sector == 0
        || !cfg.id_tolerance_cm.is_finite()
        || cfg.id_tolerance_cm < 0.0
    {
        return Err("invalid isotope, basis size, root count or identification tolerance".into());
    }
    let mut table = solve_table(z, mass_number, low_n_levels_cm, cfg)?;
    if cfg.estimate_spread && low_n_levels_cm.is_some() && !table.amplitudes.is_empty() {
        let larger = comparison_config(cfg);
        let comparison = solve_table(z, mass_number, low_n_levels_cm, &larger)?;
        table.basis_spread_rel = Some(basis_spread_rel(&table, &comparison)?);
    }
    Ok(table)
}

/// Load the low-n E1 table for these inputs, or solve and cache it on a miss.
#[cfg(not(target_arch = "wasm32"))]
pub fn solve_low_n_e1_cached(
    z: u32,
    mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
    cache_dir: Option<&Path>,
) -> Result<LowNE1Table, String> {
    let solve = || solve_low_n_e1(z, mass_number, low_n_levels_cm, cfg);
    let Some(dir) = cache_dir.filter(|_| low_n_e1_supported(z)) else { return solve() };
    let inputs = serde_json::to_vec(&(cfg, low_n_levels_cm)).map_err(|err| err.to_string())?;
    let hash = crate::disk_cache::fnv1a(&inputs);
    let path = dir.join(format!("divalent_low_n_e1_v1_z{z}_a{mass_number}_{hash:016x}.json"));
    if let Ok(bytes) = fs::read(&path) {
        if let Ok(table) = serde_json::from_slice::<LowNE1Table>(&bytes) {
            if table.z == z
                && table.mass_number == mass_number
                && table.amplitudes.iter().all(|&(a, b, _)| a < b && b < table.states.len())
            {
                return Ok(table);
            }
        }
    }

    let table = if cfg.estimate_spread && low_n_levels_cm.is_some() {
        let base_cfg = LowNE1Config { estimate_spread: false, ..cfg.clone() };
        let mut table =
            solve_low_n_e1_cached(z, mass_number, low_n_levels_cm, &base_cfg, cache_dir)?;
        table.config = cfg.clone();
        if !table.amplitudes.is_empty() {
            let larger = comparison_config(cfg);
            let comparison =
                solve_low_n_e1_cached(z, mass_number, low_n_levels_cm, &larger, cache_dir)?;
            table.basis_spread_rel = Some(basis_spread_rel(&table, &comparison)?);
        }
        table
    } else {
        solve()?
    };
    if let Ok(bytes) = serde_json::to_vec(&table) {
        if let Ok(cached) = serde_json::from_slice(&bytes) {
            let _ = crate::disk_cache::write_atomic(&path, dir, &bytes);
            // Return the same floating-point representation on a cache hit and miss.
            return Ok(cached);
        }
    }
    Ok(table)
}

#[cfg(target_arch = "wasm32")]
pub fn solve_low_n_e1_cached(
    z: u32,
    mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
    _cache_dir: Option<&Path>,
) -> Result<LowNE1Table, String> {
    solve_low_n_e1(z, mass_number, low_n_levels_cm, cfg)
}

fn solve_table(
    z: u32,
    mass_number: u32,
    levels: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
) -> Result<LowNE1Table, String> {
    let mut df_cfg = DcbConfig::standard(z, Some(mass_number), 2);
    df_cfg.r_max = cfg.r_max;
    df_cfg.n_spans = cfg.n_spans;
    df_cfg.order_k = 8;
    df_cfg.n_gauss = 9;
    df_cfg.l_max = cfg.l_max;
    let df = DiracFockAtom::solve(df_cfg);
    let eng = SigmaInfEngine::build(
        &df,
        SigmaInfConfig {
            l_max: cfg.l_max,
            n_virt_per_kappa: 30,
            n_omega: 14,
            core_min_energy_au: Some(-80.0),
            kernel_rank_tol: 1.0e-10,
            n_brueckner_orbs: 16,
            extrapolate_l_max: true,
            ..Default::default()
        },
    );
    let mut ci_cfg = DivalentClock4cConfig::default().ci_cfg;
    ci_cfg.n_orb_per_kappa = cfg.n_orb_per_kappa;
    let ci = DivalentCiSpace::build(&df, &eng, None, ci_cfg);

    let mut sectors = BTreeMap::new();
    let mut states = Vec::new();
    let mut ground = 0.0;
    for j in 0..=3 {
        for parity in 0..=1 {
            let mut sector = ci.solve_sector_lowest(j, parity, cfg.n_roots_per_sector);
            if (j, parity) == (0, 0) {
                ground = *sector.energies_au.first().ok_or("empty CI ground sector")?;
            }
            sector.energies_au.truncate(cfg.n_roots_per_sector);
            sector.eigvecs = sector.eigvecs.subcols(0, sector.energies_au.len()).to_owned();
            for root in 0..sector.energies_au.len() {
                let (a, b, weight) = fix_root_phase(&mut sector, root);
                let (la, lb) = (ci.orbs[a].l, ci.orbs[b].l);
                states.push(LowNState {
                    label: None,
                    j,
                    parity,
                    root,
                    e_ci_cm: (sector.energies_au[root] - ground) * HA_TO_CM,
                    e_ref_cm: None,
                    dominant_l: (la.min(lb), la.max(lb)),
                    dominant_weight: weight,
                });
            }
            sectors.insert((j, parity), sector);
        }
    }
    if let Some(levels) = levels {
        identify(&mut states, levels, cfg.id_tolerance_cm)?;
        states.retain(|s| s.label.is_some());
    }
    states.sort_by(|a, b| a.e_ci_cm.total_cmp(&b.e_ci_cm));

    let spinors = ci.brueckner_spinors(&df);
    let z_norm = cfg.brueckner_z_norm.then(|| build_brueckner_z_norm(&df, &eng, &ci));
    enum Dipole {
        Fixed(Mat<f64>),
        AtTransition(Rpa4cValenceDipoleCache),
    }
    let dressed = |cache: &Rpa4cValenceDipoleCache, omega| {
        let rpa = Rpa4cSolution::solve(&df, 1, omega);
        cache.build_dipole_matrix(&df, &rpa, &spinors, z_norm.as_ref())
    };
    let dipole = if cfg.dress_rpa {
        let cache = Rpa4cValenceDipoleCache::build(&df, &spinors);
        if cfg.rpa_at_transition {
            Dipole::AtTransition(cache)
        } else {
            Dipole::Fixed(dressed(&cache, 0.0))
        }
    } else {
        let bare = Mat::from_fn(spinors.len(), spinors.len(), |a, b| {
            df.reduced_e1_df(&spinors[a], &spinors[b])
        });
        Dipole::Fixed(if let Some(z) = &z_norm {
            crate::linalg::matmul(&crate::linalg::matmul(z, &bare), z)
        } else {
            bare
        })
    };

    let mut amplitudes = Vec::new();
    for (i, a) in states.iter().enumerate() {
        for (j, b) in states.iter().enumerate().skip(i + 1) {
            if a.parity != b.parity && a.j.abs_diff(b.j) <= 1 && a.j + b.j != 0 {
                let sector_a = &sectors[&(a.j, a.parity)];
                let sector_b = &sectors[&(b.j, b.parity)];
                let at_transition;
                let d1 = match &dipole {
                    Dipole::Fixed(matrix) => matrix,
                    Dipole::AtTransition(cache) => {
                        let omega =
                            (sector_a.energies_au[a.root] - sector_b.energies_au[b.root]).abs();
                        at_transition = dressed(cache, omega);
                        &at_transition
                    }
                };
                let d = reduced_e1_between(&ci.orbs, sector_a, a.root, sector_b, b.root, d1);
                amplitudes.push((i, j, d));
            }
        }
    }
    Ok(LowNE1Table {
        z,
        mass_number,
        config: cfg.clone(),
        states,
        amplitudes,
        basis_spread_rel: None,
    })
}

#[cfg(test)]
#[path = "../unit_tests/dcb/divalent_e1.rs"]
mod tests;
