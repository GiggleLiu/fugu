//! Unified four-component relativistic `DEA-EOM-CCSD` (`2p + 3p1h` on the `X^{2+}` CCSD core,
//! augmented with the `(4p2h)` IP-EOM-CCSD core-hole self-energy and bare Goldstone MP2 CBS
//! remainder) low-lying E1 transition amplitude and Landé `g_J` table for divalent atoms
//! (`He, Be, Mg, Ca, Sr, Ba, Yb`).
//!
//! For coreless two-electron systems (`Z = 2`, `He`), the same two-particle relativistic basis
//! reduces identically to exact four-component two-electron full CI (`nc = 0`).

use super::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
use super::breit::BreitMode;
use super::cc::dea::{
    bare_2p_ci_eigenstates_with, DeaHamiltonian, DeaHoleContext, DeaPair, DeaRoot,
    DeaTransitionDensity, DressedDeaOperator,
};
use super::cc::driver::{core_cutoff, EA_CHANNELS};
use super::cc::tensor::triangle;
use super::dirac_fock::{validate_closed_core, DcbConfig, DiracFockAtom};
use super::fno::{
    build_fno_coulomb_space_with_multipoles, compute_valence_2p_ci_virtual_rdm,
    operator_response_virtual_rdms, CoreHoleMp2CbsRemainder, FnoConfig,
};
use super::ip_ccsd::{IpHoleSelfEnergy, Recoupling};
use super::multipole::{
    lande_g, reduced_magnetic_dipole_matrix_with_qed, reduced_magnetic_dipole_with_qed_on_orbs,
};
use super::qed::QedConfig;
use crate::constants::{StateSpec, HA_TO_CM};
use crate::par::*;
use colmat::Mat;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;

fn default_occ_threshold() -> Option<f64> {
    Some(3.0e-5)
}

fn default_core_min_energy_au() -> f64 {
    -5.0
}

fn default_true() -> bool {
    true
}

/// Basis, active-space, and state-identification settings for the unified `DEA-EOM-CCSD`
/// low-lying divalent E1 and Landé `g_J` table.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowNE1Config {
    pub r_max: f64,
    pub n_spans: usize,
    /// Partial-wave cutoff for the active `DEA-EOM-CCSD` FNO space (default `4`, `g`-waves).
    pub l_max: usize,
    /// Maximum virtual natural orbitals retained per `kappa` for valence waves `l <= 2`
    /// (`l = 3` is capped at `min(n, 4)` and `l >= 4` at `min(n, 2)`).
    pub n_orb_per_kappa: usize,
    /// Maximum eigenstates requested per `(J, parity)` sector.
    pub n_roots_per_sector: usize,
    /// Occupation-number cutoff `tau` for spin-orbit-symmetric FNO truncation.
    #[serde(default = "default_occ_threshold")]
    pub occ_threshold: Option<f64>,
    /// Active core orbital energy cutoff in Hartree (`0.0` correlates all core shells).
    #[serde(default = "default_core_min_energy_au")]
    pub core_min_energy_au: f64,
    /// Include the `(4p2h)_IP + ΔMP2_CBS(1h)` core-hole self-energy on `3p1h` states.
    #[serde(default = "default_true")]
    pub include_hole_self_energy: bool,
    pub id_tolerance_cm: f64,
    pub estimate_spread: bool,
}

impl Default for LowNE1Config {
    fn default() -> Self {
        Self {
            r_max: 45.0,
            n_spans: 36,
            l_max: 4,
            n_orb_per_kappa: 6,
            n_roots_per_sector: 7,
            occ_threshold: default_occ_threshold(),
            core_min_energy_au: default_core_min_energy_au(),
            include_hole_self_energy: true,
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
    /// Sorted orbital angular momenta of the dominant two-particle configuration.
    pub dominant_l: (usize, usize),
    pub dominant_weight: f64,
    /// Correlated Landé `g_J` factor from the relativistic M1 (+ QED) expectation value.
    #[serde(default)]
    pub g_j: Option<f64>,
}

fn default_legacy_method() -> crate::Method {
    crate::Method::DcbCi
}

/// Directional biorthogonal couplings for hyperfine-induced clock quenching
/// (`J=0^- -> J=0^+` via intermediate `J=1^-` states), symmetrically normalized by
/// `1 / sqrt(N_a * N_b)`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ClockQuenchCoupling {
    pub clock_idx: usize,
    pub ground_idx: usize,
    pub k_idx: usize,
    /// `<L_ground || D^(1) || R_k>` in `e a0`.
    pub d_gk: f64,
    /// `<L_k || D^(1) || R_ground>` in `e a0`.
    pub d_kg: f64,
    /// `<L_k || T_M1^(1) || R_clock>` in `a0^-2` per unit `g_I mu_N`.
    pub t_kc: f64,
    /// `<L_clock || T_M1^(1) || R_k>` in `a0^-2` per unit `g_I mu_N`.
    pub t_ck: f64,
}

/// Signed low-lying reduced E1 amplitudes and correlated Landé `g_J` factors. The largest-magnitude
/// `2p` coefficient of each eigenvector is positive (first configuration in case of a tie).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LowNE1Table {
    pub z: u32,
    pub mass_number: u32,
    /// Physical solver method that produced this table. Serialized under `solver_method` so
    /// flattened CLI JSON output (which attaches `"method": [...]` via `with_methods`) still
    /// deserializes cleanly into `LowNE1Table`. Legacy serialized tables and CLI outputs that
    /// predate this field were produced by the four-component CI+RPA solver (`DcbCi`).
    #[serde(rename = "solver_method", default = "default_legacy_method")]
    pub method: crate::Method,
    pub config: LowNE1Config,
    /// In ascending excitation energy.
    pub states: Vec<LowNState>,
    /// (lower state index, upper state index, `<lower || D || upper>` in e a0).
    pub amplitudes: Vec<(usize, usize, f64)>,
    /// (lower state index, upper state index, `<lower || Q || upper>` in e a0^2).
    #[serde(default)]
    pub e2_amplitudes: Vec<(usize, usize, f64)>,
    /// (lower state index, upper state index, `<lower || M1 || upper>` in mu_B).
    #[serde(default)]
    pub m1_amplitudes: Vec<(usize, usize, f64)>,
    /// Directional biorthogonal couplings for hyperfine-induced clock quenching (`^3P_0 -> ^1S_0`).
    #[serde(default)]
    pub clock_quench_couplings: Vec<ClockQuenchCoupling>,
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
                    a_s_inv: crate::constants::e1_rate_prefactor(upper.j as f64)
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

    /// Signed `<a || Q || b>` in e a0^2, or None for an unknown label or E2-forbidden pair.
    pub fn e2_amplitude(&self, label_a: &str, label_b: &str) -> Option<f64> {
        let index = |label| self.states.iter().position(|s| s.label.as_deref() == Some(label));
        let (a, b) = (index(label_a)?, index(label_b)?);
        let pair = (a.min(b), a.max(b));
        let &(_, _, q) = self.e2_amplitudes.iter().find(|&&(i, j, _)| (i, j) == pair)?;
        let dj = self.states[a].j.abs_diff(self.states[b].j);
        Some(if a > b && !dj.is_multiple_of(2) { -q } else { q })
    }

    /// Signed `<a || M1 || b>` in mu_B, or None for an unknown label or M1-forbidden pair.
    pub fn m1_amplitude(&self, label_a: &str, label_b: &str) -> Option<f64> {
        let index = |label| self.states.iter().position(|s| s.label.as_deref() == Some(label));
        let (a, b) = (index(label_a)?, index(label_b)?);
        let pair = (a.min(b), a.max(b));
        let &(_, _, m) = self.m1_amplitudes.iter().find(|&&(i, j, _)| (i, j) == pair)?;
        Some(if a > b && self.states[a].j != self.states[b].j { -m } else { m })
    }

    pub fn state(&self, label: &str) -> Option<&LowNState> {
        self.states.iter().find(|s| s.label.as_deref() == Some(label))
    }

    /// Hyperfine-induced spontaneous E1 decay rate `A_HFS` (in `s^-1`) from a `J=0^-` clock state
    /// (e.g. `5_3P0` or `6_3P0`) to `ground_label` (e.g. `5_1S0` or `6_1S0`) for a nucleus with spin
    /// `nuclear_spin_i > 0` and magnetic moment `nuclear_mu_nm` (in nuclear magnetons), using the
    /// coherent biorthogonal second-order sum over all `J=1^-` states in this table
    /// (Boyd et al., PRA 76, 022510).
    pub fn hyperfine_induced_clock_rate_s_inv(
        &self,
        clock_label: &str,
        ground_label: &str,
        nuclear_spin_i: f64,
        nuclear_mu_nm: f64,
    ) -> Option<f64> {
        if nuclear_spin_i <= 0.0 || nuclear_mu_nm == 0.0 || self.clock_quench_couplings.is_empty() {
            return None;
        }
        let i_clock = self.states.iter().position(|s| s.label.as_deref() == Some(clock_label))?;
        let i_ground = self.states.iter().position(|s| s.label.as_deref() == Some(ground_label))?;
        let s_clock = &self.states[i_clock];
        let s_ground = &self.states[i_ground];
        if s_clock.j != 0 || s_clock.parity != 1 || s_ground.j != 0 || s_ground.parity != 0 {
            return None;
        }
        let e_clock_cm = s_clock.e_ref_cm.unwrap_or(s_clock.e_ci_cm);
        let e_ground_cm = s_ground.e_ref_cm.unwrap_or(s_ground.e_ci_cm);
        let omega_clock_au = (e_clock_cm - e_ground_cm) / HA_TO_CM;
        if omega_clock_au <= 0.0 {
            return None;
        }
        let g_i = nuclear_mu_nm / nuclear_spin_i;
        let h_pref = (nuclear_spin_i * (nuclear_spin_i + 1.0) / 3.0).sqrt()
            * (0.5 * crate::constants::ALPHA_FS * crate::constants::M_E_OVER_M_P)
            * g_i;
        let mut d_right = 0.0_f64;
        let mut d_left = 0.0_f64;
        let mut used = 0usize;
        for c in &self.clock_quench_couplings {
            if c.clock_idx != i_clock || c.ground_idx != i_ground {
                continue;
            }
            let Some(s_k) = self.states.get(c.k_idx) else {
                continue;
            };
            if !c.d_gk.is_finite()
                || !c.d_kg.is_finite()
                || !c.t_kc.is_finite()
                || !c.t_ck.is_finite()
            {
                return None;
            }
            let e_k_cm = s_k.e_ref_cm.unwrap_or(s_k.e_ci_cm);
            let denom_au = (e_clock_cm - e_k_cm) / HA_TO_CM;
            if denom_au.abs() < 1.0e-10 {
                continue;
            }
            d_right += c.d_gk * (h_pref * c.t_kc) / denom_au;
            d_left += (h_pref * c.t_ck) * c.d_kg / denom_au;
            used += 1;
        }
        if used == 0 {
            return None;
        }
        let strength = d_right * d_left;
        if !strength.is_finite() || strength <= 0.0 {
            return None;
        }
        let rate = crate::constants::e1_rate_prefactor(1.0) * omega_clock_au.powi(3) * strength;
        (rate.is_finite() && rate > 0.0).then_some(rate)
    }

    /// Correlated Landé `g_J` factor for a catalog-labelled state, if available.
    pub fn lande_gj(&self, label: &str) -> Option<f64> {
        self.state(label)?.g_j
    }

    /// Physical solver method that produced this table: four-component relativistic CI (`DcbCi`)
    /// for coreless two-electron `He` (and legacy serialized tables), or `DEA-EOM-CCSD`
    /// (`DeaEomCcsd`) for correlated-core divalent species.
    pub fn method(&self) -> crate::Method {
        self.method
    }
}

fn parse_catalog_levels(
    levels: &BTreeMap<String, f64>,
) -> Result<Vec<(String, StateSpec, f64)>, String> {
    let mut parsed = Vec::with_capacity(levels.len());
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
        parsed.push((label.clone(), term, energy));
    }
    Ok(parsed)
}

#[cfg(test)]
fn identify(
    states: &mut [LowNState],
    levels: &BTreeMap<String, f64>,
    tolerance: f64,
) -> Result<(), String> {
    identify_with_gj(states, levels, tolerance, |s| s.g_j)
}

fn identify_with_gj(
    states: &mut [LowNState],
    levels: &BTreeMap<String, f64>,
    tolerance: f64,
    mut g_j_of: impl FnMut(&LowNState) -> Option<f64>,
) -> Result<(), String> {
    for (label, term, energy) in parse_catalog_levels(levels)? {
        let error = |reason: &str| format!("state identification failed for {label}: {reason}");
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
                "nearest DEA root at {:.3} differs by {distance:.3} cm^-1 (limit {tolerance})",
                states[i].e_ci_cm
            )));
        }
        if let Some(&(other, next)) = candidates.get(1) {
            if next <= tolerance && (next == distance || next < 2.0 * distance) {
                let disambiguated = if term.j > 0.0 {
                    let g_target = crate::angular::lande_gj_ls(term.l, term.s, term.j);
                    match (g_j_of(&states[i]), g_j_of(&states[other])) {
                        (Some(gi), Some(go)) => {
                            (gi - g_target).abs() <= 0.15 && (go - g_target).abs() >= 0.30
                        }
                        _ => false,
                    }
                } else {
                    false
                };
                if !disambiguated {
                    return Err(error(&format!(
                        "ambiguous DEA roots at {:.3} and {:.3} cm^-1",
                        states[i].e_ci_cm, states[other].e_ci_cm
                    )));
                }
            }
        }
        if let Some(previous) = &states[i].label {
            return Err(error(&format!("root {} already assigned to {previous}", states[i].root)));
        }
        states[i].label = Some(label);
        states[i].e_ref_cm = Some(energy);
    }
    Ok(())
}

/// Whether solving an additional ascending DEA root in a sector can still affect `identify`'s
/// nearest-root assignment or ambiguity verdict for any catalog reference energy in `refs_cm`.
fn needs_higher_root(roots_cm: &[f64], refs_cm: &[f64], tolerance: f64) -> bool {
    let Some(&last_cm) = roots_cm.last() else {
        return !refs_cm.is_empty();
    };
    refs_cm.iter().any(|&e_ref| {
        let best = roots_cm.iter().map(|&e| (e - e_ref).abs()).fold(f64::INFINITY, f64::min);
        if best > tolerance {
            last_cm <= e_ref + tolerance
        } else {
            // An unsolved higher root `e_next >= last_cm` can only be closer than `best` or trigger
            // `identify`'s `next <= tolerance && (next == best || next < 2 * best)` ambiguity check
            // while `last_cm <= e_ref + min(2 * best, tolerance)`.
            last_cm <= e_ref + (2.0 * best).min(tolerance)
        }
    })
}

/// Whether the unified low-`n` `DEA-EOM-CCSD` E1/`g_J` solver supports this nuclear charge.
pub use crate::constants::low_n_e1_supported;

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
        r_max: (cfg.r_max + 4.0).max(44.0),
        n_spans: cfg.n_spans + 6,
        n_orb_per_kappa: cfg.n_orb_per_kappa + 1,
        estimate_spread: false,
        ..cfg.clone()
    }
}

fn validate_low_n_e1_inputs(
    z: u32,
    mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
) -> Result<(), String> {
    if !low_n_e1_supported(z) {
        return Err(format!("Z={z} is outside the validated domain of the low-n E1 table"));
    }
    if mass_number == 0
        || !cfg.r_max.is_finite()
        || cfg.r_max <= 0.0
        || cfg.n_spans < 4
        || cfg.l_max < 1
        || cfg.n_orb_per_kappa == 0
        || cfg.n_roots_per_sector == 0
        || cfg.occ_threshold.is_some_and(|t| !t.is_finite() || t < 0.0)
        || !cfg.core_min_energy_au.is_finite()
        || !cfg.id_tolerance_cm.is_finite()
        || cfg.id_tolerance_cm < 0.0
    {
        return Err(
            "invalid isotope, basis size, FNO threshold, root count or identification tolerance"
                .into(),
        );
    }
    if let Some(levels) = low_n_levels_cm {
        parse_catalog_levels(levels)?;
    }
    Ok(())
}

/// Solve the `J = 0..3` sectors of the unified four-component `DEA-EOM-CCSD(4p2h)/CBS` solver
/// (or exact two-electron relativistic FCI for coreless `He`). A supplied catalog selects uniquely
/// identified roots; without it, every requested bound root is retained.
pub fn solve_low_n_e1(
    z: u32,
    mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
) -> Result<LowNE1Table, String> {
    validate_low_n_e1_inputs(z, mass_number, low_n_levels_cm, cfg)?;
    let mut table = solve_table(z, mass_number, low_n_levels_cm, cfg)?;
    if cfg.estimate_spread && low_n_levels_cm.is_some() && !table.amplitudes.is_empty() {
        let larger = comparison_config(cfg);
        let comparison = solve_table(z, mass_number, low_n_levels_cm, &larger)?;
        table.basis_spread_rel = Some(basis_spread_rel(&table, &comparison)?);
    }
    Ok(table)
}

fn expected_low_n_e1_method(z: u32) -> crate::Method {
    if z == 2 {
        crate::Method::DcbCi
    } else {
        crate::Method::DeaEomCcsd
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub fn low_n_e1_cache_path(
    dir: &Path,
    z: u32,
    mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
) -> Result<PathBuf, String> {
    let prefix = format!("divalent_low_n_e1_v14_z{z}_a{mass_number}");
    crate::disk_cache::json_cache_path(dir, &prefix, &(cfg, low_n_levels_cm))
        .map_err(|err| err.to_string())
}

fn low_n_e1_table_is_valid(table: &LowNE1Table, z: u32, mass_number: u32) -> bool {
    let n = table.states.len();
    table.z == z
        && table.mass_number == mass_number
        && table.method == expected_low_n_e1_method(z)
        && table.amplitudes.iter().all(|&(a, b, v)| a < b && b < n && v.is_finite())
        && table.e2_amplitudes.iter().all(|&(a, b, v)| a < b && b < n && v.is_finite())
        && table.m1_amplitudes.iter().all(|&(a, b, v)| a < b && b < n && v.is_finite())
        && table.clock_quench_couplings.iter().all(|c| {
            c.clock_idx < n
                && c.ground_idx < n
                && c.k_idx < n
                && c.d_gk.is_finite()
                && c.d_kg.is_finite()
                && c.t_kc.is_finite()
                && c.t_ck.is_finite()
        })
}

/// Load the low-`n` E1/`g_J` table for these inputs, or solve and cache it on a miss.
pub fn solve_low_n_e1_cached(
    z: u32,
    mass_number: u32,
    low_n_levels_cm: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
    cache_dir: Option<&Path>,
) -> Result<LowNE1Table, String> {
    validate_low_n_e1_inputs(z, mass_number, low_n_levels_cm, cfg)?;
    let prefix = format!("divalent_low_n_e1_v14_z{z}_a{mass_number}");
    crate::disk_cache::load_or_compute_json(
        cache_dir,
        &prefix,
        &(cfg, low_n_levels_cm),
        true,
        |table: &LowNE1Table| low_n_e1_table_is_valid(table, z, mass_number),
        || {
            if cfg.estimate_spread && low_n_levels_cm.is_some() {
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
                Ok(table)
            } else {
                solve_low_n_e1(z, mass_number, low_n_levels_cm, cfg)
            }
        },
    )
}

struct SectorRequest {
    j: usize,
    parity: usize,
    min_roots: usize,
    max_roots: usize,
    ref_energies_cm: Vec<f64>,
}

fn requested_sectors(
    levels: Option<&BTreeMap<String, f64>>,
    n_roots_per_sector: usize,
) -> Result<Vec<SectorRequest>, String> {
    if let Some(map) = levels {
        let mut refs: [[Vec<f64>; 2]; 4] = Default::default();
        for (_, term, energy) in parse_catalog_levels(map)? {
            refs[term.j as usize][term.l % 2].push(energy);
        }
        let mut sectors = Vec::new();
        for (j, row) in refs.into_iter().enumerate() {
            for (parity, mut energies) in row.into_iter().enumerate() {
                let count = energies.len();
                if count > n_roots_per_sector {
                    return Err(format!(
                        "catalog requests {count} states in sector J={j} parity={parity}, exceeding n_roots_per_sector={n_roots_per_sector}"
                    ));
                }
                if count > 0 || (j, parity) == (0, 0) {
                    energies.sort_by(f64::total_cmp);
                    sectors.push(SectorRequest {
                        j,
                        parity,
                        min_roots: count.max(1),
                        max_roots: n_roots_per_sector,
                        ref_energies_cm: energies,
                    });
                }
            }
        }
        Ok(sectors)
    } else {
        let mut sectors = Vec::with_capacity(8);
        for j in 0..=3 {
            for parity in 0..=1 {
                sectors.push(SectorRequest {
                    j,
                    parity,
                    min_roots: n_roots_per_sector,
                    max_roots: n_roots_per_sector,
                    ref_energies_cm: Vec::new(),
                });
            }
        }
        Ok(sectors)
    }
}

/// Borrowed bare two-particle state `(pairs, J, coeffs)` for reduced operator evaluation.
#[derive(Clone, Copy)]
pub(crate) struct Bare2pState<'a> {
    pub(crate) pairs: &'a [DeaPair],
    pub(crate) j: usize,
    pub(crate) coeffs: &'a [f64],
}

/// Exact reduced one-body rank-`k` matrix element between two bare `2p` eigenvectors in `cs`.
pub(crate) fn reduced_2p_operator(
    cs: &CoulombSpace,
    bra: Bare2pState<'_>,
    ket: Bare2pState<'_>,
    rank: usize,
    reduced: &[f64],
) -> f64 {
    super::cc::dea::bare_2p_reduced_transition(
        cs, bra.pairs, bra.j, bra.coeffs, ket.pairs, ket.j, ket.coeffs, rank, reduced,
    )
}

/// Exact four-component two-electron relativistic FCI (`nc = 0` limit of `DEA-EOM-CCSD`) for `He`.
fn solve_coreless_table(
    z: u32,
    mass_number: u32,
    levels: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
    df: &DiracFockAtom,
    sectors_req: &[SectorRequest],
) -> Result<LowNE1Table, String> {
    let lcc_cfg = LccsdConfig {
        l_max: cfg.l_max,
        k_max: 2 * cfg.l_max
            + usize::from(df.correlated_breit_mode() != crate::dcb::breit::BreitMode::None),
        breit_mode: df.correlated_breit_mode(),
        n_virt_per_kappa: cfg.n_orb_per_kappa,
        core_min_energy_au: None,
        kernel_rank_tol: 1e-12,
        ..Default::default()
    };
    let cs = CoulombSpace::build(df, &lcc_cfg);
    let racah = Recoupling::new(&cs);
    let m1_g = reduced_magnetic_dipole_matrix_with_qed(df, &cs);

    struct CorelessSector {
        pairs: Vec<DeaPair>,
        evecs: Mat<f64>,
    }

    // Exact one-electron He+ first ionization threshold in this basis (lowest 1s_{1/2} energy).
    let e_ion = cs.virt_indices.iter().map(|&i| cs.orbs[i].energy_au).fold(f64::INFINITY, f64::min);

    let mut solved: BTreeMap<(usize, usize), CorelessSector> = BTreeMap::new();
    let mut states = Vec::new();
    let mut ground = 0.0_f64;

    for req in sectors_req {
        let (j, parity, nr) = (req.j, req.parity, req.max_roots);
        let jf = j as f64;
        let mut pairs = Vec::new();
        for (ia, &a) in cs.virt_indices.iter().enumerate() {
            for &b in &cs.virt_indices[ia..] {
                let (oa, ob) = (&cs.orbs[a], &cs.orbs[b]);
                if (oa.l + ob.l) % 2 != parity || !triangle(oa.j, ob.j, jf) {
                    continue;
                }
                if a == b && !j.is_multiple_of(2) {
                    continue;
                }
                pairs.push(DeaPair { a, b });
            }
        }
        if pairs.is_empty() {
            continue;
        }
        let (evals, mut evecs) = bare_2p_ci_eigenstates_with(&cs, &racah, &pairs, j);
        if (j, parity) == (0, 0) {
            ground = *evals.first().ok_or("empty coreless 2p ground sector")?;
        }
        let mut k_keep = nr.min(evals.len());
        if levels.is_some() {
            let evals_cm: Vec<f64> = evals.iter().map(|&e| (e - ground) * HA_TO_CM).collect();
            let guard_cap = req.max_roots.saturating_add(1).min(evals.len());
            while k_keep < guard_cap
                && needs_higher_root(&evals_cm[..k_keep], &req.ref_energies_cm, cfg.id_tolerance_cm)
            {
                k_keep += 1;
            }
            if k_keep < evals.len()
                && needs_higher_root(&evals_cm[..k_keep], &req.ref_energies_cm, cfg.id_tolerance_cm)
            {
                return Err(format!(
                    "state identification failed in sector (J={j}, parity={parity}): identification window remains open after {k_keep} CI roots (increase n_roots_per_sector)"
                ));
            }
        }
        for root in 0..k_keep {
            if levels.is_none() && evals[root] >= e_ion {
                continue;
            }
            let vec_col: Vec<f64> = (0..pairs.len()).map(|r| evecs[(r, root)]).collect();
            let (dom_idx, dom_w) = dominant_2p_index_and_weight(&vec_col);
            let mut vec_col = vec_col;
            if !pairs.is_empty() && vec_col[dom_idx] < 0.0 {
                for r in 0..pairs.len() {
                    evecs[(r, root)] = -evecs[(r, root)];
                    vec_col[r] = -vec_col[r];
                }
            }
            let gj = if j == 0 {
                0.0
            } else {
                let st = Bare2pState { pairs: &pairs, j, coeffs: &vec_col };
                lande_g(jf, reduced_2p_operator(&cs, st, st, 1, &m1_g))
            };
            let pair = pairs[dom_idx];
            let (la, lb) = (cs.orbs[pair.a].l, cs.orbs[pair.b].l);
            states.push(LowNState {
                label: None,
                j,
                parity,
                root,
                e_ci_cm: (evals[root] - ground) * HA_TO_CM,
                e_ref_cm: None,
                dominant_l: (la.min(lb), la.max(lb)),
                dominant_weight: dom_w,
                g_j: Some(gj),
            });
        }
        solved.insert((j, parity), CorelessSector { pairs, evecs });
    }

    if let Some(levels) = levels {
        identify_with_gj(&mut states, levels, cfg.id_tolerance_cm, |s| s.g_j)?;
        states.retain(|s| s.label.is_some());
    }
    states.sort_by(|a, b| a.e_ci_cm.total_cmp(&b.e_ci_cm));

    let mut amplitudes = Vec::new();
    let mut e2_amplitudes = Vec::new();
    let mut m1_amplitudes = Vec::new();
    let e2_mat = crate::dcb::multipole::reduced_e2_on_orbs(df, &cs.orbs);
    for (i, a) in states.iter().enumerate() {
        for (k, b) in states.iter().enumerate().skip(i + 1) {
            if a.parity != b.parity && a.j.abs_diff(b.j) <= 1 && a.j + b.j != 0 {
                let sa = &solved[&(a.j, a.parity)];
                let sb = &solved[&(b.j, b.parity)];
                let va: Vec<f64> = (0..sa.pairs.len()).map(|r| sa.evecs[(r, a.root)]).collect();
                let vb: Vec<f64> = (0..sb.pairs.len()).map(|r| sb.evecs[(r, b.root)]).collect();
                let d = reduced_2p_operator(
                    &cs,
                    Bare2pState { pairs: &sa.pairs, j: a.j, coeffs: &va },
                    Bare2pState { pairs: &sb.pairs, j: b.j, coeffs: &vb },
                    1,
                    &cs.z_e1,
                );
                amplitudes.push((i, k, d));
            } else if a.label.is_some()
                && b.label.is_some()
                && a.parity == b.parity
                && a.j.abs_diff(b.j) <= 2
                && a.j + b.j >= 2
            {
                let sa = &solved[&(a.j, a.parity)];
                let sb = &solved[&(b.j, b.parity)];
                let va: Vec<f64> = (0..sa.pairs.len()).map(|r| sa.evecs[(r, a.root)]).collect();
                let vb: Vec<f64> = (0..sb.pairs.len()).map(|r| sb.evecs[(r, b.root)]).collect();
                let q = reduced_2p_operator(
                    &cs,
                    Bare2pState { pairs: &sa.pairs, j: a.j, coeffs: &va },
                    Bare2pState { pairs: &sb.pairs, j: b.j, coeffs: &vb },
                    2,
                    &e2_mat,
                );
                e2_amplitudes.push((i, k, q));
            }
            if a.label.is_some()
                && b.label.is_some()
                && a.parity == b.parity
                && a.j.abs_diff(b.j) <= 1
                && a.j + b.j >= 1
            {
                let sa = &solved[&(a.j, a.parity)];
                let sb = &solved[&(b.j, b.parity)];
                let va: Vec<f64> = (0..sa.pairs.len()).map(|r| sa.evecs[(r, a.root)]).collect();
                let vb: Vec<f64> = (0..sb.pairs.len()).map(|r| sb.evecs[(r, b.root)]).collect();
                let m = reduced_2p_operator(
                    &cs,
                    Bare2pState { pairs: &sa.pairs, j: a.j, coeffs: &va },
                    Bare2pState { pairs: &sb.pairs, j: b.j, coeffs: &vb },
                    1,
                    &m1_g,
                );
                m1_amplitudes.push((i, k, m));
            }
        }
    }

    Ok(LowNE1Table {
        z,
        mass_number,
        method: crate::Method::DcbCi,
        config: cfg.clone(),
        states,
        amplitudes,
        e2_amplitudes,
        m1_amplitudes,
        clock_quench_couplings: Vec::new(),
        basis_spread_rel: None,
    })
}

/// Index and squared weight of the largest-magnitude `2p` coefficient, breaking exact ties in
/// favor of the first configuration to match `LowNE1Table`'s documented sign convention.
fn dominant_2p_index_and_weight(coeffs: &[f64]) -> (usize, f64) {
    coeffs
        .iter()
        .enumerate()
        .map(|(r, &c)| (r, c * c))
        .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
        .unwrap_or((0, 0.0))
}

fn fix_dea_root_phase(
    cs: &CoulombSpace,
    pairs: &[DeaPair],
    right: &mut [f64],
    left: &mut [f64],
) -> ((usize, usize), f64) {
    let (dom_idx, dom_w) = dominant_2p_index_and_weight(&right[..pairs.len()]);
    if !pairs.is_empty() && right[dom_idx] < 0.0 {
        for v in right.iter_mut() {
            *v = -*v;
        }
        for v in left.iter_mut() {
            *v = -*v;
        }
    }
    let dom_l = if let Some(pair) = pairs.get(dom_idx) {
        let (la, lb) = (cs.orbs[pair.a].l, cs.orbs[pair.b].l);
        (la.min(lb), la.max(lb))
    } else {
        (0, 0)
    };
    (dom_l, dom_w)
}

fn solve_table(
    z: u32,
    mass_number: u32,
    levels: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
) -> Result<LowNE1Table, String> {
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    let timing = std::env::var_os("FUGU_DEA_TIMING").is_some().then(std::time::Instant::now);
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    let mut t_stage = timing;
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    let mut mark = |label: &str| {
        if let (Some(t0), Some(tp)) = (timing, t_stage.as_mut()) {
            let now = std::time::Instant::now();
            eprintln!(
                "[DEA_TIMING] {label}: {:.3} s (total {:.3} s)",
                now.duration_since(*tp).as_secs_f64(),
                now.duration_since(t0).as_secs_f64()
            );
            *tp = now;
        }
    };
    let occupied = validate_closed_core(z, 2)?;
    let occupied_l = occupied.iter().map(|&(_, l, _, _)| l).max().unwrap_or(0);
    let sectors_req = requested_sectors(levels, cfg.n_roots_per_sector)?;

    let mut df_cfg = DcbConfig::standard(z, Some(mass_number), 2);
    df_cfg.l_max = if !occupied.is_empty() && cfg.include_hole_self_energy && cfg.l_max >= 3 {
        cfg.l_max.max(occupied_l).max(6)
    } else {
        cfg.l_max.max(occupied_l)
    };
    df_cfg.r_max = cfg.r_max;
    df_cfg.n_spans = cfg.n_spans;
    df_cfg.order_k = df_cfg.order_k.max(df_cfg.l_max + 3);
    df_cfg.n_gauss = df_cfg.order_k + 2;
    df_cfg.breit_mode = BreitMode::FullStaticBreit;
    df_cfg.breit_in_scf = true;
    df_cfg.qed = QedConfig::default();
    df_cfg.qed_in_scf = true;
    let df = DiracFockAtom::solve(df_cfg);
    if !df.scf_converged {
        return Err(format!(
            "four-component Dirac-Fock failed to converge ({:e})",
            df.scf_final_dv
        ));
    }
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark("df");

    if df.core_orbitals.is_empty() {
        return solve_coreless_table(z, mass_number, levels, cfg, &df, &sectors_req);
    }

    let cutoff = core_cutoff(&df.core_orbitals, cfg.core_min_energy_au);
    let active_l = df
        .core_orbitals
        .iter()
        .filter(|o| cutoff.is_none_or(|min| o.energy_au >= min))
        .map(|o| o.l)
        .max()
        .unwrap_or(0);
    let mut solver_cfg = LccsdConfig {
        l_max: cfg.l_max,
        k_max: 2 * cfg.l_max.max(active_l)
            + usize::from(df.correlated_breit_mode() != crate::dcb::breit::BreitMode::None),
        breit_mode: df.correlated_breit_mode(),
        n_virt_per_kappa: 24.max(cfg.n_orb_per_kappa + 2),
        core_min_energy_au: cutoff,
        kernel_rank_tol: 1e-12,
        max_iters: 160,
        tol: 1e-10,
        ..Default::default()
    };
    let full = CoulombSpace::build(&df, &solver_cfg);
    let targets: Vec<_> = EA_CHANNELS
        .into_iter()
        .filter(|k| full.lowest_valence_idx(*k).is_some())
        .map(|k| (k, 0))
        .collect();
    let d_2p = compute_valence_2p_ci_virtual_rdm(&full);
    let empty_frz = BTreeMap::new();
    let (d_e1_core, d_e1_val) =
        operator_response_virtual_rdms(&full, &full.z_e1, &targets, &empty_frz);

    let max_virt_keep_by_l =
        crate::dcb::fno::partial_wave_pyramid_caps(cfg.l_max, cfg.n_orb_per_kappa);
    let mut fno = FnoConfig {
        compute_fno_mp2_diagnostics: false,
        kernel_rank_tol: solver_cfg.kernel_rank_tol,
        occ_threshold: cfg.occ_threshold,
        min_fno_per_kappa: 2.min(cfg.n_orb_per_kappa),
        max_virt_keep_by_l,
        ..FnoConfig::for_valence_states(&targets, cfg.l_max, cfg.n_orb_per_kappa, cutoff)
    };
    fno.frozen_valence_by_kappa.clear();
    fno.core_weight = 0.25;
    fno.valence_weight = 0.50;
    fno.extra_virtual_rdms.push((4.0, d_2p));
    fno.extra_virtual_rdms.push((0.25, d_e1_core));
    fno.extra_virtual_rdms.push((0.25, d_e1_val));
    let cs = build_fno_coulomb_space_with_multipoles(&df, &full, &fno, solver_cfg.k_max).cs_fno;
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark(&format!("full_cs_and_fno (nc={}, nv={})", cs.core_indices.len(), cs.virt_indices.len()));

    let cbs_rem = if cfg.include_hole_self_energy {
        Some(CoreHoleMp2CbsRemainder::compute_for_dea(
            &df,
            full,
            &cs,
            cfg.l_max,
            24.max(cfg.n_orb_per_kappa + 2),
            cutoff,
        ))
    } else {
        drop(full);
        None
    };
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark("cbs_rem");

    solver_cfg.n_virt_per_kappa = cfg.n_orb_per_kappa;
    let cc = solve_ccsd_core(&cs, &solver_cfg);
    if !cc.is_converged() {
        return Err(format!("CCSD core failed to converge ({:e})", cc.core.final_residual));
    }
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark("ccsd_core");

    let ip_tables: BTreeMap<i32, IpHoleSelfEnergy> = if cfg.include_hole_self_energy {
        IpHoleSelfEnergy::build_all_with_triples_checked(&cs, &cc, &|| Ok(()))
            .map_err(|e| e.to_string())?
    } else {
        BTreeMap::new()
    };
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark("ip_tables");

    let ip_tables = std::sync::Arc::new(ip_tables);
    let cbs_rem = cbs_rem.map(std::sync::Arc::new);

    let m1_g = reduced_magnetic_dipole_matrix_with_qed(&df, &cs);
    let m1_g_cbs =
        cbs_rem.as_deref().map(|r| reduced_magnetic_dipole_with_qed_on_orbs(&df, &r.cbs_2h1p.orbs));
    let max_j = sectors_req.iter().map(|r| r.j).max().unwrap_or(0);
    let mut s0 = DeaHamiltonian::new_for_max_j(&cs, &cc, 0, 0, max_j).map_err(|e| e.to_string())?;
    let e_ion = s0.first_ionization_threshold().map_err(|e| e.to_string())?;
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark(&format!(
        "s0_build_and_e_ion (dim={}, np={}, nt={})",
        s0.dimension(),
        s0.n_pairs(),
        s0.n_triples()
    ));
    let (op_g, op_e1) = if cfg.include_hole_self_energy {
        let build_g = || {
            DressedDeaOperator::for_sector_with_hole_response(
                &s0,
                1,
                0,
                &m1_g,
                &ip_tables,
                cbs_rem.as_deref().zip(m1_g_cbs.as_deref()),
            )
            .map_err(|e| e.to_string())
        };
        let build_e1 = || {
            DressedDeaOperator::for_sector_with_hole_response(
                &s0,
                1,
                1,
                &cs.z_e1,
                &ip_tables,
                cbs_rem.as_deref().map(|r| (r, r.cbs_2h1p.z_e1.as_slice())),
            )
            .map_err(|e| e.to_string())
        };
        let (rg, re) = crate::par::join(build_g, build_e1);
        (rg?, re?)
    } else {
        (
            DressedDeaOperator::for_sector(&s0, 1, 0, &m1_g).map_err(|e| e.to_string())?,
            DressedDeaOperator::for_sector(&s0, 1, 1, &cs.z_e1).map_err(|e| e.to_string())?,
        )
    };
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark("dressed_ops");

    let ground_2p = s0.pair_eigenvalues().first().copied().unwrap_or(0.0);
    let initial_roots_for = |sec: &DeaHamiltonian<'_>, req: &SectorRequest| -> usize {
        let cap = req.max_roots.min(sec.dimension());
        if req.ref_energies_cm.is_empty() {
            return req.min_roots.min(cap);
        }
        let max_ref = req.ref_energies_cm.last().copied().unwrap_or(0.0);
        // Estimate how many bare 2p states lie below the highest catalog state in this sector
        // plus one guard root so a single Davidson pass normally certifies both nearest-root and
        // ambiguity checks without re-solving from scratch.
        let n_2p = sec
            .pair_eigenvalues()
            .iter()
            .filter(|&&e| (e - ground_2p) * HA_TO_CM <= max_ref + 1200.0)
            .count();
        req.min_roots.max(n_2p).saturating_add(1).min(cap).max(req.min_roots.min(cap))
    };
    let hole_ctx = cfg.include_hole_self_energy.then(|| {
        std::sync::Arc::new(DeaHoleContext::with_triples_ref_omega(
            ip_tables.clone(),
            cbs_rem.clone(),
            e_ion,
        ))
    });
    // Discovery pass at each sector's midpoint energy locates candidate roots and guard boundaries;
    // every retained root and potential identification competitor is then converged to `1e-7` at
    // its own self-consistent energy `omega = E_a`.
    let discovery_tol = if cfg.include_hole_self_energy { 1e-4 } else { 1e-7 };
    let guard_horizon_for = |ground_ha: f64, refs: &[f64]| -> Option<(f64, f64)> {
        let max_ref = refs.last().copied()?;
        // Any root > 600 cm^-1 above the identification horizon `max_ref + tolerance` only serves
        // as an upper guard; certifying it to `2e-4 Ha` (~44 cm^-1 residual, <1 cm^-1 energy)
        // avoids spending dozens of Davidson iterations on distant intruder/continuum guard roots.
        Some((ground_ha + (max_ref + cfg.id_tolerance_cm + 600.0) / HA_TO_CM, 2e-4))
    };
    let needed_left_count =
        |energies: &[f64], ground: f64, refs: &[f64], min_left: usize| -> usize {
            let mut n_left = if levels.is_some() {
                let mut max_idx = 0usize;
                for &e_ref in refs {
                    if let Some((best_idx, best_e)) = energies.iter().enumerate().min_by(|a, b| {
                        let da = ((*a.1 - ground) * HA_TO_CM - e_ref).abs();
                        let db = ((*b.1 - ground) * HA_TO_CM - e_ref).abs();
                        da.total_cmp(&db)
                    }) {
                        let best_dist = ((best_e - ground) * HA_TO_CM - e_ref).abs();
                        // Converge the nearest root plus any competitor within (or within a
                        // 600 cm^-1 self-consistency margin of) `identify`'s ambiguity window so
                        // identification never hinges on an unconverged discovery-pass energy.
                        let window = if best_dist > cfg.id_tolerance_cm {
                            cfg.id_tolerance_cm + 600.0
                        } else {
                            (2.0 * best_dist).min(cfg.id_tolerance_cm) + 600.0
                        };
                        for (idx, &e) in energies.iter().enumerate() {
                            if idx == best_idx || ((e - ground) * HA_TO_CM - e_ref).abs() <= window
                            {
                                max_idx = max_idx.max(idx + 1);
                            }
                        }
                    }
                }
                max_idx.max(min_left).min(energies.len())
            } else {
                // Refine all bound roots plus near-threshold candidates within 0.02 Ha (~4400 cm^-1)
                // of `e_ion` at their own self-consistent `omega = E_a` before classifying bound
                // states against `e_ion`.
                energies
                    .iter()
                    .enumerate()
                    .filter(|&(_, &e)| e < e_ion + 0.02)
                    .map(|(idx, _)| idx + 1)
                    .max()
                    .unwrap_or(0)
                    .max(min_left)
                    .min(energies.len())
            };
            // Never split a near-degenerate multiplet across the left-eigenvector prefix boundary.
            while n_left > 0
                && n_left < energies.len()
                && (energies[n_left] - energies[n_left - 1]).abs() < 1e-4
            {
                n_left += 1;
            }
            n_left
        };
    struct RootMeta {
        energy: f64,
        dom_l: (usize, usize),
        dom_w: f64,
    }
    let finish_sector = |sec: &mut DeaHamiltonian<'_>,
                         mut right: Vec<crate::dcb::cc::dea::DeaRightRoot>,
                         ground_opt: Option<f64>,
                         refs: &[f64],
                         cap: usize,
                         min_left: usize|
     -> Result<(Vec<DeaRoot>, Vec<RootMeta>), String> {
        let disc_omega = sec.hole_omega();
        let mut energies: Vec<f64> = right.iter().map(|r| r.energy).collect();
        let mut roots: Vec<DeaRoot> = Vec::new();
        loop {
            let cur_ground = ground_opt.unwrap_or_else(|| energies.first().copied().unwrap_or(0.0));
            let window_open = if levels.is_some() {
                let roots_cm: Vec<f64> =
                    energies.iter().map(|&e| (e - cur_ground) * HA_TO_CM).collect();
                needs_higher_root(&roots_cm, refs, cfg.id_tolerance_cm)
            } else {
                false
            };
            if window_open && right.len() < cap {
                if !roots.is_empty() {
                    if let Some(w_disc) = disc_omega {
                        sec.set_hole_energy(w_disc).map_err(|e| e.to_string())?;
                    }
                }
                let next_nr = (right.len() + 2).min(cap);
                let horizon = guard_horizon_for(cur_ground, refs);
                let expanded = sec
                    .solve_right_with_horizon(next_nr, discovery_tol, horizon, &right)
                    .map_err(|e| e.to_string())?;
                let old_len = right.len();
                if expanded.len() <= old_len {
                    break;
                }
                let prefix_stable = (0..roots.len()).all(|i| {
                    let old = &right[i];
                    let new = &expanded[i];
                    let ov: f64 =
                        old.right.iter().zip(&new.right).map(|(a, b)| a * b).sum::<f64>().abs();
                    (old.energy - new.energy).abs() < 1e-3 && ov >= 0.9
                });
                if !prefix_stable {
                    roots.clear();
                }
                energies.truncate(roots.len());
                energies.extend(expanded[roots.len()..].iter().map(|r| r.energy));
                right = expanded;
                continue;
            }
            let mut want = needed_left_count(&energies, cur_ground, refs, min_left);
            // If the window still looks open at the root cap, refine all candidates including the
            // cap guard root to their self-consistent energies before rejecting the assignment.
            if window_open && right.len() < sec.dimension() {
                want = right.len();
            }
            if want <= roots.len() {
                if window_open && right.len() < sec.dimension() {
                    return Err(format!(
                        "state identification failed in sector (J={}, parity={}): identification window remains open after {} DEA roots (increase n_roots_per_sector)",
                        sec.j_tot,
                        sec.parity,
                        right.len()
                    ));
                }
                break;
            }
            if !roots.is_empty() {
                if let Some(w_disc) = disc_omega {
                    sec.set_hole_energy(w_disc).map_err(|e| e.to_string())?;
                }
            }
            let start = roots.len();
            let targets: Vec<usize> = (start..want).collect();
            let batch =
                sec.solve_roots_consistent(&targets, &right, 1e-7).map_err(|e| e.to_string())?;
            for (offset, root) in batch.into_iter().enumerate() {
                energies[start + offset] = root.energy;
                roots.push(root);
            }
        }
        let extra = right.split_off(roots.len());
        sec.release_action_plans();
        let mut meta = Vec::with_capacity(roots.len() + extra.len());
        for root in &mut roots {
            let (dom_l, dom_w) =
                fix_dea_root_phase(&cs, &sec.pairs, &mut root.state.right, &mut root.left);
            meta.push(RootMeta { energy: root.energy, dom_l, dom_w });
        }
        for r in extra {
            let (dom_idx, dom_w) = dominant_2p_index_and_weight(&r.right[..sec.pairs.len()]);
            let dom_l = if let Some(pair) = sec.pairs.get(dom_idx) {
                let (la, lb) = (cs.orbs[pair.a].l, cs.orbs[pair.b].l);
                (la.min(lb), la.max(lb))
            } else {
                (0, 0)
            };
            meta.push(RootMeta { energy: r.energy, dom_l, dom_w });
        }
        Ok((roots, meta))
    };

    // Solve the existing (0, 0) ground sector directly (with room for doubly-excited 0e intruders
    // like Ba 5d^2) so its exact correlated ground energy is known for the remaining sectors and
    // its action plans are released before building the higher-J sectors from `&s0`.
    let (ground_req, rest_reqs) = sectors_req
        .split_first()
        .filter(|(first, _)| (first.j, first.parity) == (0, 0))
        .ok_or("missing DEA (0, 0) ground sector request")?;
    let omega_disc0 = ground_2p.min(e_ion);
    if let Some(ctx) = &hole_ctx {
        s0.set_hole_context(ctx.clone(), omega_disc0).map_err(|e| e.to_string())?;
    }
    // When matching a catalog, allow one guard root above `n_roots_per_sector` so the highest
    // requested root in a sector can still be certified free of competing higher roots.
    let guard_cap_for = |req: &SectorRequest, dim: usize| -> usize {
        if levels.is_some() {
            req.max_roots.saturating_add(1).min(dim)
        } else {
            req.max_roots.min(dim)
        }
    };
    let cap0 = guard_cap_for(ground_req, s0.dimension());
    let nr0 = if ground_req.ref_energies_cm.len() > 1 {
        (ground_req.min_roots + 2).min(cap0)
    } else {
        initial_roots_for(&s0, ground_req).min(cap0)
    };
    if nr0 == 0 {
        return Err("empty DEA ground sector".into());
    }
    let right0 = s0.solve_right(nr0, discovery_tol).map_err(|e| e.to_string())?;
    if right0.is_empty() {
        return Err("empty DEA ground sector".into());
    }
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    let t_g0 = std::time::Instant::now();
    let (roots0, meta0) =
        finish_sector(&mut s0, right0, None, &ground_req.ref_energies_cm, cap0, 1)?;
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    if let Some(t0) = timing {
        eprintln!(
            "[DEA_TIMING] ground_sector consistent: {:.3} s (total {:.3} s)",
            t_g0.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64()
        );
    }
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark("ground_sector");
    let ground = roots0.first().ok_or("missing converged DEA ground root")?.energy;

    let solve_other = |req: &SectorRequest| -> Result<_, String> {
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let t_sec = std::time::Instant::now();
        let mut sec = s0.with_symmetry(req.j, req.parity as u8).map_err(|e| e.to_string())?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let dt_build = t_sec.elapsed().as_secs_f64();
        let omega_disc = if !req.ref_energies_cm.is_empty() {
            let mid_cm =
                0.5 * (req.ref_energies_cm[0] + req.ref_energies_cm[req.ref_energies_cm.len() - 1]);
            (ground + mid_cm / HA_TO_CM).min(e_ion)
        } else {
            (0.5 * (ground + e_ion)).min(e_ion)
        };
        if let Some(ctx) = &hole_ctx {
            sec.set_hole_context(ctx.clone(), omega_disc).map_err(|e| e.to_string())?;
        }
        let cap = guard_cap_for(req, sec.dimension());
        let nr = initial_roots_for(&sec, req).min(cap);
        if nr == 0 {
            return Ok(None);
        }
        let horizon = guard_horizon_for(ground, &req.ref_energies_cm);
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let (dim, np, nt) = (sec.dimension(), sec.n_pairs(), sec.n_triples());
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let t_disc = std::time::Instant::now();
        let right = sec
            .solve_right_with_horizon(nr, discovery_tol, horizon, &[])
            .map_err(|e| e.to_string())?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let dt_disc = t_disc.elapsed().as_secs_f64();
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let t_cons = std::time::Instant::now();
        let (roots, meta) =
            finish_sector(&mut sec, right, Some(ground), &req.ref_energies_cm, cap, 0)?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        if let Some(t0) = timing {
            eprintln!(
                "[DEA_TIMING] sector (J={}, p={}): dim={dim} (np={np}, nt={nt}) build={dt_build:.3} s discovery={dt_disc:.3} s consistent={:.3} s (total {:.3} s)",
                req.j,
                req.parity,
                t_cons.elapsed().as_secs_f64(),
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(Some((req.j, req.parity, sec, roots, meta)))
    };

    // Solve two independent angular sectors concurrently only when >= 4 worker threads are
    // available; on 2-core machines `DeaHamiltonian::action` already saturates both cores and
    // sequential sector solves halve peak Davidson/action-plan RAM and L3 cache pressure.
    let mut sector_results = Vec::with_capacity(sectors_req.len());
    #[cfg(not(target_arch = "wasm32"))]
    if rayon::current_num_threads() >= 4 {
        for pair in rest_reqs.chunks(2) {
            if let [a, b] = pair {
                let (ra, rb) = rayon::join(|| solve_other(a), || solve_other(b));
                sector_results.push(ra?);
                sector_results.push(rb?);
            } else {
                sector_results.push(solve_other(&pair[0])?);
            }
        }
    } else {
        for req in rest_reqs {
            sector_results.push(solve_other(req)?);
        }
    }
    #[cfg(target_arch = "wasm32")]
    for req in rest_reqs {
        sector_results.push(solve_other(req)?);
    }
    sector_results.push(Some((0usize, 0usize, s0, roots0, meta0)));
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark("all_sectors");

    let mut solved: BTreeMap<(usize, usize), (DeaHamiltonian<'_>, Vec<DeaRoot>)> = BTreeMap::new();
    let mut states = Vec::new();
    for (j, parity, sec, roots, meta) in sector_results.into_iter().flatten() {
        for (root_idx, rm) in meta.into_iter().enumerate() {
            if levels.is_none() && rm.energy >= e_ion {
                continue;
            }
            states.push(LowNState {
                label: None,
                j,
                parity,
                root: root_idx,
                e_ci_cm: (rm.energy - ground) * HA_TO_CM,
                e_ref_cm: None,
                dominant_l: rm.dom_l,
                dominant_weight: rm.dom_w,
                g_j: None,
            });
        }
        solved.insert((j, parity), (sec, roots));
    }

    if let Some(levels) = levels {
        let mut gj_cache: std::collections::HashMap<(usize, usize, usize), Option<f64>> =
            std::collections::HashMap::new();
        identify_with_gj(&mut states, levels, cfg.id_tolerance_cm, |s| {
            if s.j == 0 {
                return Some(0.0);
            }
            if let Some(g) = s.g_j {
                return Some(g);
            }
            *gj_cache.entry((s.j, s.parity, s.root)).or_insert_with(|| {
                let (sec, roots) = solved.get(&(s.j, s.parity))?;
                let root = roots.get(s.root)?;
                let m1_val = DeaTransitionDensity::between(sec, sec, 1, root, root)
                    .and_then(|rho| rho.expect(&op_g))
                    .ok()?;
                Some(lande_g(s.j as f64, m1_val))
            })
        })?;
        states.retain(|s| s.label.is_some());
    }
    states.sort_by(|a, b| a.e_ci_cm.total_cmp(&b.e_ci_cm));

    // Pre-build spectator indices concurrently across sectors with retained states so `gj`/`e1`
    // threads do not stall on lazy `OnceLock` initialization.
    let active_sectors: std::collections::BTreeSet<(usize, usize)> =
        states.iter().map(|s| (s.j, s.parity)).collect();
    let sector_refs: Vec<&DeaHamiltonian<'_>> =
        active_sectors.iter().filter_map(|key| solved.get(key).map(|(sec, _)| sec)).collect();
    sector_refs.par_iter().for_each(|sec| {
        sec.warm_triple_indices();
    });
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark("triple_indices");

    let mut e1_pairs = Vec::new();
    let mut outgoing: Vec<Vec<usize>> = vec![Vec::new(); states.len()];
    let mut e2_pairs = Vec::new();
    let mut outgoing_e2: Vec<Vec<usize>> = vec![Vec::new(); states.len()];
    let mut m1_pairs = Vec::new();
    let mut outgoing_m1: Vec<Vec<usize>> = vec![Vec::new(); states.len()];
    let mut hfs_pairs = Vec::new();
    let mut outgoing_hfs: Vec<Vec<usize>> = vec![Vec::new(); states.len()];
    for (i, a) in states.iter().enumerate() {
        for (k, b) in states.iter().enumerate().skip(i + 1) {
            if a.parity != b.parity && a.j.abs_diff(b.j) <= 1 && a.j + b.j != 0 {
                e1_pairs.push((i, k));
                outgoing[i].push(k);
                outgoing[k].push(i);
            } else if a.label.is_some()
                && b.label.is_some()
                && a.parity == b.parity
                && a.j.abs_diff(b.j) <= 2
                && a.j + b.j >= 2
            {
                e2_pairs.push((i, k));
                outgoing_e2[i].push(k);
                outgoing_e2[k].push(i);
            }
            if a.label.is_some()
                && b.label.is_some()
                && a.parity == b.parity
                && a.j.abs_diff(b.j) <= 1
                && a.j + b.j >= 1
            {
                m1_pairs.push((i, k));
                outgoing_m1[i].push(k);
                outgoing_m1[k].push(i);
            }
            if a.label.is_some()
                && b.label.is_some()
                && a.parity == 1
                && b.parity == 1
                && ((a.j == 0 && b.j == 1) || (a.j == 1 && b.j == 0))
            {
                let (i0, i1) = if a.j == 0 { (i, k) } else { (k, i) };
                hfs_pairs.push((i0, i1));
                outgoing_hfs[i].push(k);
                outgoing_hfs[k].push(i);
            }
        }
    }

    let op_e2: Option<DressedDeaOperator> = if !e2_pairs.is_empty() {
        let e2_mat = crate::dcb::multipole::reduced_e2_on_orbs(&df, &cs.orbs);
        let first_sec = &solved.values().next().expect("nonempty solved sectors").0;
        let res = if cfg.include_hole_self_energy {
            let e2_cbs = cbs_rem
                .as_deref()
                .map(|r| crate::dcb::multipole::reduced_e2_on_orbs(&df, &r.cbs_2h1p.orbs));
            DressedDeaOperator::for_sector_with_hole_response(
                first_sec,
                2,
                0,
                &e2_mat,
                &ip_tables,
                cbs_rem.as_deref().zip(e2_cbs.as_deref()),
            )
        } else {
            DressedDeaOperator::for_sector(first_sec, 2, 0, &e2_mat)
        };
        Some(res.map_err(|e| format!("failed to build dressed E2 operator: {e}"))?)
    } else {
        None
    };

    let op_m1_hfs: Option<DressedDeaOperator> = if !hfs_pairs.is_empty() {
        let (sec_j1, _) = solved
            .get(&(1, 1))
            .ok_or_else(|| "missing (J=1, parity=1) sector for HFS M1 operator".to_string())?;
        let ball = crate::dcb::hyperfine::UniformBall::from_nuclear_model(&df.cfg.nuclear);
        let m1_ball = crate::dcb::hyperfine::reduced_m1_matrix(&df, &cs, ball);
        let res = if cfg.include_hole_self_energy {
            let m1_ball_cbs = cbs_rem
                .as_deref()
                .map(|r| crate::dcb::hyperfine::reduced_m1_on_orbs(&df, &r.cbs_2h1p.orbs, ball));
            DressedDeaOperator::for_sector_with_hole_response(
                sec_j1,
                1,
                0,
                &m1_ball,
                &ip_tables,
                cbs_rem.as_deref().zip(m1_ball_cbs.as_deref()),
            )
        } else {
            DressedDeaOperator::for_sector(sec_j1, 1, 0, &m1_ball)
        };
        Some(res.map_err(|e| format!("failed to build dressed HFS M1 operator: {e}"))?)
    } else {
        None
    };

    // Process one bra state at a time so `BraFoldedCache` is built ONCE per state (reused across
    // `folded_norm_sq`, diagonal `g_J`, and all outgoing E1, E2, M1, and HFS-M1 matrix elements)
    // and dropped immediately afterwards.
    let mut state_norms = vec![1.0_f64; states.len()];
    let mut g_values = vec![0.0_f64; states.len()];
    let mut raw_e1: std::collections::HashMap<(usize, usize), f64> =
        std::collections::HashMap::with_capacity(e1_pairs.len() * 2);
    let mut raw_e2: std::collections::HashMap<(usize, usize), f64> =
        std::collections::HashMap::with_capacity(e2_pairs.len() * 2);
    let mut raw_m1: std::collections::HashMap<(usize, usize), f64> =
        std::collections::HashMap::with_capacity(m1_pairs.len() * 2);
    let mut raw_hfs: std::collections::HashMap<(usize, usize), f64> =
        std::collections::HashMap::with_capacity(hfs_pairs.len() * 2);
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    let (mut dt_cache, mut dt_norm, mut dt_gj, mut dt_e1) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for (i, s) in states.iter().enumerate() {
        let (sec_i, roots_i) = &solved[&(s.j, s.parity)];
        let root_i = roots_i.get(s.root).ok_or_else(|| {
            format!(
                "missing converged DEA root #{} in sector (J={}, parity={})",
                s.root, s.j, s.parity
            )
        })?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let t_c = std::time::Instant::now();
        let bra_cache = crate::dcb::cc::dea::BraFoldedCache::build_for_root(sec_i, root_i)
            .map_err(|e| e.to_string())?;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        {
            dt_cache += t_c.elapsed().as_secs_f64();
        }

        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let t_n = std::time::Instant::now();
        let nsq = sec_i
            .folded_norm_sq_with_bra_cache(root_i, bra_cache.as_ref())
            .map_err(|e| e.to_string())?;
        state_norms[i] = nsq;
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        {
            dt_norm += t_n.elapsed().as_secs_f64();
        }

        if s.j > 0 {
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            let t_g = std::time::Instant::now();
            let m1_val = DeaTransitionDensity::between_with_bra_cache(
                sec_i,
                sec_i,
                1,
                root_i,
                root_i,
                nsq,
                nsq,
                bra_cache.as_ref(),
            )
            .and_then(|rho| rho.expect(&op_g))
            .map_err(|e| e.to_string())?;
            g_values[i] = lande_g(s.j as f64, m1_val);
            #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
            {
                dt_gj += t_g.elapsed().as_secs_f64();
            }
        }

        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        let t_e = std::time::Instant::now();
        let cache_ref = bra_cache.as_ref();
        let row_res: Vec<(usize, f64)> = outgoing[i]
            .par_iter()
            .map(|&k| -> Result<(usize, f64), String> {
                let b = &states[k];
                let (sec_k, roots_k) = &solved[&(b.j, b.parity)];
                let root_k = roots_k.get(b.root).ok_or_else(|| {
                    format!(
                        "missing converged DEA root #{} in sector (J={}, parity={})",
                        b.root, b.j, b.parity
                    )
                })?;
                let val = DeaTransitionDensity::between_unnormalized_with_bra_cache(
                    sec_i, sec_k, 1, root_i, root_k, cache_ref,
                )
                .and_then(|rho| rho.expect(&op_e1))
                .map_err(|e| e.to_string())?;
                Ok((k, val))
            })
            .collect::<Result<Vec<_>, String>>()?;
        for (k, val) in row_res {
            raw_e1.insert((i, k), val);
        }
        if let Some(ref op2) = op_e2 {
            let e2_row: Vec<(usize, f64)> = outgoing_e2[i]
                .par_iter()
                .map(|&k| -> Result<(usize, f64), String> {
                    let b = &states[k];
                    let (sec_k, roots_k) = &solved[&(b.j, b.parity)];
                    let root_k = roots_k.get(b.root).ok_or_else(|| {
                        format!(
                            "missing converged DEA root #{} in sector (J={}, parity={})",
                            b.root, b.j, b.parity
                        )
                    })?;
                    let val = DeaTransitionDensity::between_unnormalized_with_bra_cache(
                        sec_i, sec_k, 2, root_i, root_k, cache_ref,
                    )
                    .and_then(|rho| rho.expect(op2))
                    .map_err(|e| format!("failed to evaluate E2 ({i}->{k}): {e}"))?;
                    Ok((k, val))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for (k, val) in e2_row {
                raw_e2.insert((i, k), val);
            }
        }
        if !outgoing_m1[i].is_empty() {
            let m1_row: Vec<(usize, f64)> = outgoing_m1[i]
                .par_iter()
                .map(|&k| -> Result<(usize, f64), String> {
                    let b = &states[k];
                    let (sec_k, roots_k) = &solved[&(b.j, b.parity)];
                    let root_k = roots_k.get(b.root).ok_or_else(|| {
                        format!(
                            "missing converged DEA root #{} in sector (J={}, parity={})",
                            b.root, b.j, b.parity
                        )
                    })?;
                    let val = DeaTransitionDensity::between_unnormalized_with_bra_cache(
                        sec_i, sec_k, 1, root_i, root_k, cache_ref,
                    )
                    .and_then(|rho| rho.expect(&op_g))
                    .map_err(|e| format!("failed to evaluate M1 ({i}->{k}): {e}"))?;
                    Ok((k, val))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for (k, val) in m1_row {
                raw_m1.insert((i, k), val);
            }
        }
        if let Some(ref opm) = op_m1_hfs {
            let hfs_row: Vec<(usize, f64)> = outgoing_hfs[i]
                .par_iter()
                .map(|&k| -> Result<(usize, f64), String> {
                    let b = &states[k];
                    let (sec_k, roots_k) = &solved[&(b.j, b.parity)];
                    let root_k = roots_k.get(b.root).ok_or_else(|| {
                        format!(
                            "missing converged DEA root #{} in sector (J={}, parity={})",
                            b.root, b.j, b.parity
                        )
                    })?;
                    let val = DeaTransitionDensity::between_unnormalized_with_bra_cache(
                        sec_i, sec_k, 1, root_i, root_k, cache_ref,
                    )
                    .and_then(|rho| rho.expect(opm))
                    .map_err(|e| format!("failed to evaluate HFS M1 ({i}->{k}): {e}"))?;
                    Ok((k, val))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for (k, val) in hfs_row {
                raw_hfs.insert((i, k), val);
            }
        }
        #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
        {
            dt_e1 += t_e.elapsed().as_secs_f64();
        }
    }

    for (s, gj) in states.iter_mut().zip(g_values) {
        s.g_j = Some(gj);
    }
    let amplitudes: Vec<(usize, usize, f64)> = e1_pairs
        .into_iter()
        .map(|(i, k)| {
            let inv_norm = 1.0 / (state_norms[i] * state_norms[k]).sqrt();
            let ab = raw_e1[&(i, k)] * inv_norm;
            let ba = raw_e1[&(k, i)] * inv_norm;
            let mag = crate::dcb::cc::dea::biorthogonal_reduced_magnitude(
                states[i].j,
                states[k].j,
                ab,
                ba,
            )
            .map_err(|e| e.to_string())?;
            let d = if mag == 0.0 {
                0.0
            } else if ab < 0.0 {
                -mag
            } else {
                mag
            };
            Ok((i, k, d))
        })
        .collect::<Result<Vec<_>, String>>()?;
    #[cfg(all(not(target_arch = "wasm32"), any(test, feature = "benchmark-timing")))]
    mark(&format!(
        "norms_gj_e1 (cache={dt_cache:.3}s norm={dt_norm:.3}s gj={dt_gj:.3}s e1={dt_e1:.3}s)"
    ));

    // Directional biorthogonal couplings for hyperfine-induced clock-state quenching
    // (`^3P_0 -> ^1S_0`, Boyd et al., PRA 76, 022510). Keeping forward and reverse amplitudes
    // separate guarantees exact `(sum_k L_k)(sum_k R_k)` combination rather than `(sum sqrt|L_k R_k|)^2`.
    let ground_indices: Vec<usize> = states
        .iter()
        .enumerate()
        .filter_map(|(idx, st)| (st.j == 0 && st.parity == 0).then_some(idx))
        .collect();
    let mut clock_quench_couplings: Vec<ClockQuenchCoupling> = Vec::new();
    for (i0, i1) in hfs_pairs {
        let t_kc_raw = *raw_hfs
            .get(&(i1, i0))
            .ok_or_else(|| format!("missing HFS M1 amplitude ({i1}->{i0})"))?;
        let t_ck_raw = *raw_hfs
            .get(&(i0, i1))
            .ok_or_else(|| format!("missing HFS M1 amplitude ({i0}->{i1})"))?;
        let inv_hfs = 1.0 / (state_norms[i1] * state_norms[i0]).sqrt();
        let (t_kc, t_ck) = (t_kc_raw * inv_hfs, t_ck_raw * inv_hfs);
        if !t_kc.is_finite() || !t_ck.is_finite() {
            return Err(format!(
                "non-finite HFS M1 coupling between states ({i0}, {i1}): t_kc={t_kc}, t_ck={t_ck}"
            ));
        }
        for &g_idx in &ground_indices {
            let d_gk_raw = *raw_e1
                .get(&(g_idx, i1))
                .ok_or_else(|| format!("missing E1 amplitude ({g_idx}->{i1}) for clock quench"))?;
            let d_kg_raw = *raw_e1
                .get(&(i1, g_idx))
                .ok_or_else(|| format!("missing E1 amplitude ({i1}->{g_idx}) for clock quench"))?;
            let inv_e1 = 1.0 / (state_norms[g_idx] * state_norms[i1]).sqrt();
            let (d_gk, d_kg) = (d_gk_raw * inv_e1, d_kg_raw * inv_e1);
            if !d_gk.is_finite() || !d_kg.is_finite() {
                return Err(format!(
                    "non-finite E1 coupling between states ({g_idx}, {i1}) for clock quench"
                ));
            }
            clock_quench_couplings.push(ClockQuenchCoupling {
                clock_idx: i0,
                ground_idx: g_idx,
                k_idx: i1,
                d_gk,
                d_kg,
                t_kc,
                t_ck,
            });
        }
    }

    let e2_amplitudes: Vec<(usize, usize, f64)> = e2_pairs
        .into_iter()
        .map(|(i, k)| {
            let ab_raw =
                *raw_e2.get(&(i, k)).ok_or_else(|| format!("missing E2 amplitude ({i}->{k})"))?;
            let ba_raw =
                *raw_e2.get(&(k, i)).ok_or_else(|| format!("missing E2 amplitude ({k}->{i})"))?;
            let inv_norm = 1.0 / (state_norms[i] * state_norms[k]).sqrt();
            let (ab, ba) = (ab_raw * inv_norm, ba_raw * inv_norm);
            let mag = crate::dcb::cc::dea::biorthogonal_reduced_magnitude(
                states[i].j,
                states[k].j,
                ab,
                ba,
            )
            .map_err(|e| format!("invalid E2 amplitude ({i}->{k}): {e}"))?;
            let q = if mag == 0.0 {
                0.0
            } else if ab < 0.0 {
                -mag
            } else {
                mag
            };
            Ok((i, k, q))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let m1_amplitudes: Vec<(usize, usize, f64)> = m1_pairs
        .into_iter()
        .map(|(i, k)| {
            let ab_raw =
                *raw_m1.get(&(i, k)).ok_or_else(|| format!("missing M1 amplitude ({i}->{k})"))?;
            let ba_raw =
                *raw_m1.get(&(k, i)).ok_or_else(|| format!("missing M1 amplitude ({k}->{i})"))?;
            let inv_norm = 1.0 / (state_norms[i] * state_norms[k]).sqrt();
            let (ab, ba) = (ab_raw * inv_norm, ba_raw * inv_norm);
            let mag = crate::dcb::cc::dea::biorthogonal_reduced_magnitude(
                states[i].j,
                states[k].j,
                ab,
                ba,
            )
            .map_err(|e| format!("invalid M1 amplitude ({i}->{k}): {e}"))?;
            let m = if mag == 0.0 {
                0.0
            } else if ab < 0.0 {
                -mag
            } else {
                mag
            };
            Ok((i, k, m))
        })
        .collect::<Result<Vec<_>, String>>()?;

    Ok(LowNE1Table {
        z,
        mass_number,
        method: crate::Method::DeaEomCcsd,
        config: cfg.clone(),
        states,
        amplitudes,
        e2_amplitudes,
        m1_amplitudes,
        clock_quench_couplings,
        basis_spread_rel: None,
    })
}

#[cfg(test)]
#[path = "../unit_tests/dcb/divalent_e1.rs"]
mod tests;
