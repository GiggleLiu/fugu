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
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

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
        let larger = LowNE1Config {
            r_max: 34.0,
            n_spans: 44,
            n_orb_per_kappa: 14,
            estimate_spread: false,
            ..cfg.clone()
        };
        let comparison = solve_table(z, mass_number, low_n_levels_cm, &larger)?;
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
        table.basis_spread_rel = Some(spread);
    }
    Ok(table)
}

/// Load the low-n E1 table for these inputs, or solve and cache it on a miss.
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
    let hash = inputs.iter().fold(0xcbf29ce484222325_u64, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    });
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

    let table = solve()?;
    if let Ok(bytes) = serde_json::to_vec(&table) {
        if let Ok(cached) = serde_json::from_slice(&bytes) {
            let _ = write_cache(&path, dir, &bytes);
            // Return the same floating-point representation on a cache hit and miss.
            return Ok(cached);
        }
    }
    Ok(table)
}

fn write_cache(path: &Path, dir: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static NEXT_TEMP: AtomicUsize = AtomicUsize::new(0);
    fs::create_dir_all(dir)?;
    let temp = path.with_extension(format!(
        "{}-{}.tmp",
        std::process::id(),
        NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
    ));
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
    let written = file.write_all(bytes);
    drop(file);
    let result = written.and_then(|()| fs::rename(&temp, path));
    if result.is_err() {
        let _ = fs::remove_file(temp);
    }
    result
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
            let mut sector = ci.solve_sector(j, parity);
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
mod tests {
    use super::reduced_e1_between;
    use crate::angular::{clebsch_gordan, wigner3j};
    use crate::dcb::ci_mbpt::{
        build_two_elec_dipole_vec_4c, CiSectorSolution, CiValenceOrbital, DivalentCiConfig,
        DivalentCiSpace,
    };
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
    use crate::dcb::rpa4c::Rpa4cSolution;
    use crate::dcb::sigma_inf::{SigmaInfConfig, SigmaInfEngine};
    use colmat::Mat;
    use std::sync::OnceLock;

    struct Helium {
        ci: DivalentCiSpace,
        d1: Mat<f64>,
        even0: CiSectorSolution,
        odd1: CiSectorSolution,
    }

    fn helium() -> &'static Helium {
        static HE: OnceLock<Helium> = OnceLock::new();
        HE.get_or_init(|| {
            let mut cfg = DcbConfig::standard(2, Some(4), 2);
            cfg.r_max = 26.0;
            cfg.n_spans = 32;
            cfg.order_k = 8;
            cfg.n_gauss = 9;
            cfg.l_max = 4;
            let df = DiracFockAtom::solve(cfg);
            let eng = SigmaInfEngine::build(
                &df,
                SigmaInfConfig {
                    l_max: 4,
                    n_virt_per_kappa: 16,
                    n_omega: 8,
                    include_screening: false,
                    include_hole_particle: false,
                    include_exchange_screening: false,
                    extrapolate_l_max: false,
                    ..Default::default()
                },
            );
            let ci = DivalentCiSpace::build(
                &df,
                &eng,
                None,
                DivalentCiConfig {
                    l_ci: 4,
                    n_orb_per_kappa: 12,
                    include_sigma1: false,
                    include_sigma2: false,
                    include_l_extrap_sigma1: false,
                    ..Default::default()
                },
            );
            let spinors = ci.brueckner_spinors(&df);
            let bare = Rpa4cSolution::solve(&df, 1, 0.0);
            assert!(df.core_orbitals.is_empty() && bare.channels.is_empty());
            let d1 = Mat::from_fn(spinors.len(), spinors.len(), |a, b| {
                bare.reduced_matrix_element(&df, &spinors[a], &spinors[b])
            });
            let even0 = ci.solve_sector(0, 0);
            let odd1 = ci.solve_sector(1, 1);
            Helium { ci, d1, even0, odd1 }
        })
    }

    #[test]
    fn dominant_csf_fixes_arbitrary_column_sign() {
        for sign in [1.0, -1.0] {
            let mut sector = CiSectorSolution {
                j_tot: 0,
                parity: 0,
                csfs: vec![(0, 0), (1, 1)],
                energies_au: vec![0.0],
                eigvecs: Mat::from_fn(2, 1, |i, _| sign * [0.6, -0.8][i]),
            };
            let (a, b, w) = super::fix_root_phase(&mut sector, 0);
            assert_eq!((a, b), (1, 1));
            assert_eq!(w, 0.8_f64.powi(2));
            assert_eq!(sector.eigvecs[(0, 0)], -0.6);
            assert_eq!(sector.eigvecs[(1, 0)], 0.8);
        }
    }

    #[test]
    fn identification_rejects_ambiguous_and_duplicate_roots() {
        use super::LowNState;
        // Synthetic sector energies isolate the distance and collision rules.
        let roots: Vec<_> = [100.0, 130.0]
            .into_iter()
            .enumerate()
            .map(|(root, e_ci_cm)| LowNState {
                label: None,
                j: 1,
                parity: 0,
                root,
                e_ci_cm,
                e_ref_cm: None,
                dominant_l: (0, 0),
                dominant_weight: 1.0,
            })
            .collect();
        let levels = [("6_3S1".to_owned(), 112.0)].into();
        let err = super::identify(&mut roots.clone(), &levels, 800.0).unwrap_err();
        assert!(err.contains("ambiguous"), "{err}");
        let levels = [("6_3S1".to_owned(), 100.0), ("7_3S1".to_owned(), 102.0)].into();
        let err = super::identify(&mut roots.clone(), &levels, 800.0).unwrap_err();
        assert!(err.contains("7_3S1") && err.contains("6_3S1"), "{err}");
    }

    #[test]
    fn matches_existing_j0_to_j1_routine() {
        let Helium { ci, d1, even0, odd1 } = helium();
        let mut max_error = 0.0_f64;
        for i in 0..3 {
            let dipoles = build_two_elec_dipole_vec_4c(
                &ci.orbs,
                &odd1.csfs,
                &even0.csfs,
                &even0.eigvecs.col(i).to_owned(),
                d1,
            );
            for f in 0..5 {
                let reference = crate::linalg::dot(odd1.eigvecs.col(f), dipoles.as_ref());
                let actual = reduced_e1_between(&ci.orbs, odd1, f, even0, i, d1);
                let err = (actual - reference).abs();
                assert!(err < 1e-12, "roots {f} <- {i}: {actual} vs {reference}");
                max_error = max_error.max(err);
            }
        }
        eprintln!("He 0+ -> 1-, 15 signed root amplitudes: max error {max_error:.3e}");
    }

    fn pure_csf(j_tot: usize, parity: usize, pair: (usize, usize)) -> CiSectorSolution {
        CiSectorSolution {
            j_tot,
            parity,
            csfs: vec![pair],
            eigvecs: Mat::identity(1, 1),
            energies_au: vec![0.0],
        }
    }

    // A normalized determinant has its spin-orbitals in ascending order.
    type Expansion = Vec<([usize; 2], f64)>;

    fn expand_csf(
        orbs: &[CiValenceOrbital],
        starts: &[usize],
        (a, b): (usize, usize),
        j: usize,
        m: f64,
    ) -> Expansion {
        let (ja, jb) = (orbs[a].j, orbs[b].j);
        let eta = if a == b { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
        let mut dets = std::collections::BTreeMap::new();
        for step in 0..=(2.0 * ja) as usize {
            let ma = step as f64 - ja;
            let mb = m - ma;
            if mb.abs() > jb {
                continue;
            }
            let p = starts[a] + step;
            let q = starts[b] + (mb + jb) as usize;
            let cg = clebsch_gordan(ja, ma, jb, mb, j as f64, m);
            // a†(p) a†(q) |vac>: inserting p after q in canonical order gives a minus sign.
            if p < q {
                *dets.entry([p, q]).or_default() += eta * cg;
            } else if q < p {
                *dets.entry([q, p]).or_default() -= eta * cg;
            }
        }
        let norm: f64 = dets.values().map(|x: &f64| x * x).sum();
        assert!((norm - 1.0).abs() < 1e-12);
        dets.into_iter().collect()
    }

    fn we_q0(jf: f64, ji: f64, m: f64) -> f64 {
        (-1.0_f64).powi((jf - m) as i32) * wigner3j(jf, 1.0, ji, -m, 0.0, m)
    }

    fn determinant_dipole(bra: &Expansion, ket: &Expansion, d0: &Mat<f64>) -> f64 {
        let mut total = 0.0;
        for &([a, b], cf) in bra {
            for &([c, d], ci) in ket {
                // Slater-Condon one-body rule: removing different slots in the
                // two ordered determinants contributes a relative minus sign.
                let mut element = 0.0;
                if b == d {
                    element += d0[(a, c)];
                }
                if a == c {
                    element += d0[(b, d)];
                }
                if b == c {
                    element -= d0[(a, d)];
                }
                if a == d {
                    element -= d0[(b, c)];
                }
                total += cf * ci * element;
            }
        }
        total
    }

    #[test]
    fn matches_m_scheme_oracle_for_all_sector_pairs() {
        let Helium { ci, d1, .. } = helium();
        let mut starts = Vec::new();
        let mut spin = Vec::new();
        for (a, o) in ci.orbs.iter().enumerate() {
            starts.push(spin.len());
            spin.extend((0..=(2.0 * o.j) as usize).map(|t| (a, t as f64 - o.j)));
        }
        let d0 = Mat::from_fn(spin.len(), spin.len(), |p, q| {
            let ((a, ma), (b, mb)) = (spin[p], spin[q]);
            if ma == mb {
                we_q0(ci.orbs[a].j, ci.orbs[b].j, ma) * d1[(a, b)]
            } else {
                0.0
            }
        });
        let mut checked = 0;
        let mut max_error = 0.0_f64;
        for (je, jo) in [(1, 0), (1, 1), (1, 2), (2, 1), (2, 2)] {
            let m = je.min(jo) as f64;
            let states = |j, parity| {
                ci.enumerate_csfs(j, parity)
                    .into_iter()
                    .map(|pair| {
                        (pure_csf(j, parity, pair), expand_csf(&ci.orbs, &starts, pair, j, m))
                    })
                    .collect::<Vec<_>>()
            };
            let even = states(je, 0);
            let odd = states(jo, 1);
            let we = we_q0(je as f64, jo as f64, m);
            let we_rev = we_q0(jo as f64, je as f64, m);
            assert!(we != 0.0 && we_rev != 0.0);
            let mut nonzero = 0;
            for (se, bra) in &even {
                let (a, b) = se.csfs[0];
                for (so, ket) in &odd {
                    let (c, d) = so.csfs[0];
                    // Disjoint radial pairs have no common spin-orbital spectator.
                    let component = if [c, d].contains(&a) || [c, d].contains(&b) {
                        determinant_dipole(bra, ket, &d0)
                    } else {
                        0.0
                    };
                    let forward = reduced_e1_between(&ci.orbs, se, 0, so, 0, d1);
                    let reverse = reduced_e1_between(&ci.orbs, so, 0, se, 0, d1);
                    // d_0 is real and Hermitian, so the same component reduces
                    // with a different total-J coefficient in the reverse direction.
                    let err = (forward - component / we).abs();
                    let rev_err = (reverse - component / we_rev).abs();
                    assert!(
                        err < 1e-11 && rev_err < 1e-11,
                        "J={je}+ ({a},{b}) <-> J={jo}- ({c},{d}): errors {err:e}, {rev_err:e}"
                    );
                    max_error = max_error.max(err).max(rev_err);
                    checked += 2;
                    if component.abs() > 1e-11 {
                        nonzero += 1;
                    }
                }
            }
            assert!(nonzero > 0, "no connected CSFs for {je}+ <-> {jo}-");
        }
        eprintln!("He m-scheme, {checked} signed CSF elements: max error {max_error:.3e}");
    }

    #[test]
    fn hermitian_conjugate_relation_holds() {
        let Helium { ci, d1, even0, odd1 } = helium();
        let mut max_error = 0.0_f64;
        let mut largest = 0.0_f64;
        for i in 0..3 {
            for f in 0..5 {
                let forward = reduced_e1_between(&ci.orbs, odd1, f, even0, i, d1);
                let reverse = reduced_e1_between(&ci.orbs, even0, i, odd1, f, d1);
                let err = (forward + reverse).abs(); // (-1)^(1 - 0)
                assert!(err < 1e-12, "roots {f} <-> {i}: {forward}, {reverse}");
                largest = largest.max(forward.abs());
                max_error = max_error.max(err);
            }
        }
        assert!(largest > 1e-12);
        eprintln!("He Hermitian conjugation, 15 root pairs: max error {max_error:.3e}");
    }

    #[test]
    fn forbidden_pairs_vanish() {
        let Helium { ci, d1, even0, odd1 } = helium();
        let odd = |j| pure_csf(j, 1, ci.enumerate_csfs(j, 1)[0]);
        let forbidden = |op: &Mat<f64>| {
            [
                reduced_e1_between(&ci.orbs, odd1, 0, odd1, 1, op), // equal parity only
                reduced_e1_between(&ci.orbs, &odd(2), 0, even0, 0, op), // |Jf - Ji| > 1 only
                reduced_e1_between(&ci.orbs, &odd(0), 0, even0, 0, op), // 0 <-> 0 only
            ]
        };
        assert_eq!(forbidden(d1), [0.0; 3]);
        // Angular selection alone fixes all three zeros, even if no usable
        // radial integrals are available. A leaked contraction propagates NaN.
        let poison = Mat::from_fn(d1.nrows(), d1.ncols(), |_, _| f64::NAN);
        assert_eq!(forbidden(&poison), [0.0; 3]);
    }
}
