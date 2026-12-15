//! Level and transition data-sheet rows for one-valence species (alkalis and alkali-like ions).
//!
//! Every primary value is computed by fugu. The `cmd` / `json_path` of a cell name the CLI
//! invocation that prints the same number, or `json_path == ""` when no command prints it.

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;
use std::path::Path;

use fugu::constants::{l_letter, CM_TO_GHZ, HA_TO_CM};
use fugu::uncertainty::{
    alkali_level_unc, lifetime_unc, single_photon_drive_unc, TransitionUncertainty,
};
use fugu::{
    compute_cc_properties_cached, compute_lifetime, compute_single_photon_drive, AlkaliAtom,
    AlkaliLevel, CcConfig, LifetimeResult, StateSpec,
};

use super::cell::{classify_method, Cell, Method};
use super::refs::{citation_problem, RefTable};

/// One state of the level table with all its cells.
#[derive(Debug, Clone)]
pub struct LevelRow {
    pub state: String,
    pub cells: Vec<Cell>,
    /// `(quantity, reason)` for quantities fugu could not compute for this state.
    pub omitted: Vec<(String, String)>,
}

/// One transition of the transition table with all its cells.
#[derive(Debug, Clone)]
pub struct TransitionRow {
    pub lower: String,
    pub upper: String,
    /// `"e1"` or `"e2"`.
    pub multipole: String,
    /// Row label (vacuum wavelength), not a [`Cell`].
    pub wavelength_nm: f64,
    pub cells: Vec<Cell>,
}

#[derive(Debug, Clone)]
pub(super) struct State {
    pub(super) n: usize,
    pub(super) l: usize,
    pub(super) j: f64,
    pub(super) label: String,
    /// Calibrated binding energy (cm^-1), used only for ordering.
    pub(super) eb_cm: f64,
}

impl State {
    fn tuple(&self) -> (usize, usize, f64) {
        (self.n, self.l, self.j)
    }
}

fn label(n: usize, l: usize, j: f64) -> String {
    format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32)
}

/// All anchored states with `l <= 2`, ordered by `(l, n, j)`.
pub(super) fn level_set(atom: &AlkaliAtom) -> Vec<State> {
    let Some(qd) = atom.data.quantum_defects.as_ref() else {
        return Vec::new();
    };
    let mut out: Vec<State> = qd
        .low_n_anchors
        .keys()
        .filter_map(|k| StateSpec::parse(k).ok())
        .filter(|s| s.l <= 2)
        .map(|s| State {
            n: s.n,
            l: s.l,
            j: s.j,
            label: label(s.n, s.l, s.j),
            eb_cm: atom.level(s.n, s.l, s.j).binding_energy_cm,
        })
        .collect();
    out.sort_by_key(|a| (a.l, a.n, (2.0 * a.j) as i32));
    out
}

/// The anchor's source tag, if it passes the same citation checks as `RefTable` entries.
fn anchor_source(atom: &AlkaliAtom, state: &State) -> Option<String> {
    atom.data
        .quantum_defects
        .as_ref()
        .and_then(|qd| qd.low_n_anchors.get(&state.label))
        .map(|(_, tag)| tag.clone())
        .filter(|tag| citation_problem(tag).is_none())
}

/// Level rows (binding energy, T = 0 radiative lifetime) for every anchored `l <= 2` state.
///
/// Principal low-`n` binding energies of multi-electron one-valence species use correlated 4c
/// `EA-EOM-CCSD` (`fugu dcb --cc --no-pol --no-relaxed`), removing the uncalibrated ZORA-DFCP
/// bias while retaining honest model uncertainty and cited bracket references. Higher excited
/// anchored states (`n > n_base(l)`) and bare-nucleus one-electron systems fall back to the
/// uncalibrated `fugu level --ab-initio` solver. Calibrated values are attached only as cited
/// bracket references and never echoed as primary cells.
pub fn one_valence_levels(
    atom: &AlkaliAtom,
    _refs: &RefTable,
    cache: Option<&Path>,
) -> Vec<LevelRow> {
    let species = atom.data.species.clone();
    let unscaled = AlkaliAtom::new_with_options(atom.data.clone(), cache, false);

    // Solve correlated 4c EA-EOM-CCSD once per multi-electron one-valence species (disk-cached).
    let z = atom.data.atomic_number();
    let ion_charge = atom.data.z_net.saturating_sub(1);
    let (cc_cmd, cc_states): (String, HashMap<String, (usize, f64)>) = if z > atom.data.z_net {
        let mass_a = atom
            .data
            .nuclear_record()
            .map(|n| n.a)
            .unwrap_or_else(|| atom.data.mass_amu.value.round() as u32);
        let cc_cfg = CcConfig {
            z,
            mass_number: Some(mass_a),
            ion_charge,
            include_polarizability: false,
            include_relaxed_moments: false,
            ..Default::default()
        };
        let cmd = if ion_charge > 0 {
            format!(
                "fugu dcb --z {z} --mass-number {mass_a} --ion-charge {ion_charge} --cc --no-pol --no-relaxed --json"
            )
        } else {
            format!("fugu dcb --z {z} --mass-number {mass_a} --cc --no-pol --no-relaxed --json")
        };
        let map = compute_cc_properties_cached(&cc_cfg, cache)
            .map(|rep| {
                rep.states
                    .into_iter()
                    .enumerate()
                    .filter(|(_, s)| s.energy_cm.is_finite() && s.energy_cm > 0.0)
                    .map(|(idx, s)| (s.label, (idx, s.energy_cm)))
                    .collect()
            })
            .unwrap_or_default();
        (cmd, map)
    } else {
        (String::new(), HashMap::new())
    };

    let mut rows = Vec::new();
    for st in level_set(atom) {
        let mut cells = Vec::new();
        let mut omitted = Vec::new();

        // Binding energy: correlated EA-EOM-CCSD primary for principal valence levels, otherwise
        // uncalibrated ZORA-DFCP; calibrated NIST/anchor value attached as cited bracket reference.
        if let Some(&(idx, eb_cm)) = cc_states.get(&st.label) {
            let rmu = atom.data.r_mu_cm.value;
            let nu = atom.data.z_net_f() * (rmu / eb_cm).sqrt();
            let cc_lv = AlkaliLevel {
                methods: vec![fugu::Method::EaEomCcsd],
                species: species.clone(),
                n: st.n,
                l: st.l,
                j: st.j,
                energy_au: -eb_cm / HA_TO_CM,
                binding_energy_cm: eb_cm,
                binding_energy_ghz: eb_cm * CM_TO_GHZ,
                nu,
                quantum_defect: st.n as f64 - nu,
                method: "ab_initio_ea_eom_ccsd".to_string(),
                hyperfine: None,
            };
            let unc = alkali_level_unc(&atom.data, &cc_lv).binding_energy_cm_unc;
            let cal = atom.level(st.n, st.l, st.j);
            let ref_unc = alkali_level_unc(&atom.data, &cal).binding_energy_cm_unc;
            let reference = anchor_source(atom, &st).map(|citation| super::cell::Reference {
                value: cal.binding_energy_cm,
                unc: Some(ref_unc),
                citation,
            });
            cells.push(
                Cell {
                    key: format!("levels.{}.binding_energy_cm", st.label),
                    value: eb_cm,
                    unc: Some(unc),
                    unit: "cm-1".into(),
                    method: Method::AbInitio,
                    cmd: cc_cmd.clone(),
                    json_path: format!("states.{idx}.energy_cm"),
                    reference: None,
                    bracket: false,
                }
                .with_reference(reference),
            );
        } else {
            let ab = unscaled.as_ref().map(|u| u.level_ab_initio_dfcp(st.n, st.l, st.j));
            match ab {
                Ok(lv) if lv.binding_energy_cm.is_finite() && lv.binding_energy_cm > 0.0 => {
                    // `classify_method` covers `ab_initio_*`; anything else (e.g. a fallback to a
                    // calibrated branch) is not a pure ab initio value and is omitted.
                    match classify_method(&lv.method) {
                        Some(Method::AbInitio) => {
                            let unc = alkali_level_unc(&atom.data, &lv).binding_energy_cm_unc;
                            let cal = atom.level(st.n, st.l, st.j);
                            let ref_unc = alkali_level_unc(&atom.data, &cal).binding_energy_cm_unc;
                            let reference =
                                anchor_source(atom, &st).map(|citation| super::cell::Reference {
                                    value: cal.binding_energy_cm,
                                    unc: Some(ref_unc),
                                    citation,
                                });
                            cells.push(
                                Cell {
                                    key: format!("levels.{}.binding_energy_cm", st.label),
                                    value: lv.binding_energy_cm,
                                    unc: Some(unc),
                                    unit: "cm-1".into(),
                                    method: Method::AbInitio,
                                    cmd: format!(
                                        "fugu level {species} {} --ab-initio --json",
                                        st.label
                                    ),
                                    json_path: "binding_energy_cm".into(),
                                    reference: None,
                                    bracket: false,
                                }
                                .with_reference(reference),
                            );
                        }
                        _ => omitted.push((
                            "binding_energy_cm".to_string(),
                            format!("ab initio solver: no bound state (method {})", lv.method),
                        )),
                    }
                }
                Ok(_) => omitted.push((
                    "binding_energy_cm".to_string(),
                    "ab initio solver: no bound state".to_string(),
                )),
                Err(e) => omitted.push((
                    "binding_energy_cm".to_string(),
                    format!("ab initio solver unavailable: {e}"),
                )),
            }
        }

        // Radiative lifetime at T = 0 (calibrated Brueckner dipoles + calibrated energies).
        let res = compute_lifetime(atom, st.n, st.l, st.j, 0.0);
        if res.tau_radiative_us.is_finite() && res.tau_radiative_us > 0.0 {
            let unc = lifetime_unc(atom, st.n, st.l, &res).tau_radiative_us_unc;
            cells.push(Cell {
                key: format!("levels.{}.lifetime_us", st.label),
                value: res.tau_radiative_us,
                unc: Some(unc),
                unit: "us".into(),
                method: Method::SemiEmpirical,
                cmd: format!("fugu lifetime {species} {} --temp 0 --json", st.label),
                json_path: "tau_radiative_us".into(),
                reference: None,
                bracket: false,
            });
        } else {
            omitted.push((
                "lifetime_us".to_string(),
                "no E1 radiative decay channel to a lower state".to_string(),
            ));
        }
        rows.push(LevelRow { state: st.label, cells, omitted });
    }
    rows
}

/// The pairs `(lower, upper, multipole)` the transition table covers.
pub(super) fn transition_pairs(states: &[State]) -> Vec<(State, State, &'static str)> {
    // Lower-state candidates: the most bound S (ground) and, per j, the most bound P and D.
    let most_bound = |pred: &dyn Fn(&State) -> bool| -> Option<State> {
        states.iter().filter(|s| pred(s)).max_by(|a, b| a.eb_cm.total_cmp(&b.eb_cm)).cloned()
    };
    let mut lowers: Vec<State> = Vec::new();
    lowers.extend(most_bound(&|s| s.l == 0));
    for l in [1usize, 2] {
        for jj in [l as f64 - 0.5, l as f64 + 0.5] {
            lowers.extend(most_bound(&|s| s.l == l && (s.j - jj).abs() < 1e-9));
        }
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for lo in &lowers {
        for up in states {
            // Upper state must lie higher in energy (less bound).
            if up.eb_cm >= lo.eb_cm {
                continue;
            }
            let dl = up.l as i32 - lo.l as i32;
            if dl.abs() == 1
                && (up.j - lo.j).abs() <= 1.0 + 1e-9
                && seen.insert((lo.label.clone(), up.label.clone(), "e1"))
            {
                out.push((lo.clone(), up.clone(), "e1"));
            }
        }
    }
    // E2: ground to the lowest D levels.
    if let Some(ground) = most_bound(&|s| s.l == 0) {
        for jj in [1.5, 2.5] {
            if let Some(d) = most_bound(&|s| s.l == 2 && (s.j - jj).abs() < 1e-9) {
                if d.eb_cm < ground.eb_cm
                    && seen.insert((ground.label.clone(), d.label.clone(), "e2"))
                {
                    out.push((ground.clone(), d, "e2"));
                }
            }
        }
    }
    out
}

/// Transition rows (matrix element, Einstein A, linewidth, branching ratio).
pub fn one_valence_transitions(atom: &AlkaliAtom, refs: &RefTable) -> Vec<TransitionRow> {
    let species = atom.data.species.clone();
    let states = level_set(atom);
    let mut lifetimes: HashMap<String, LifetimeResult> = HashMap::new();
    let mut rows = Vec::new();
    for (lo, up, mp) in transition_pairs(&states) {
        let is_e2 = mp == "e2";
        let drv = compute_single_photon_drive(atom, lo.tuple(), up.tuple(), mp, None);
        let unc: TransitionUncertainty =
            single_photon_drive_unc(atom, lo.tuple(), up.tuple(), &drv);
        let cmd =
            format!("fugu transition {species} {} {} --multipole {mp} --json", lo.label, up.label);
        let base = format!("transitions.{}-{}", lo.label, up.label);
        let mk = |q: &str, value: f64, unc: Option<f64>, unit: &str, path: &str| -> Cell {
            let key = format!("{base}.{q}");
            let reference = refs.get(&species, &key);
            Cell {
                key,
                value,
                unc,
                unit: unit.into(),
                method: Method::SemiEmpirical,
                cmd: cmd.clone(),
                json_path: path.into(),
                reference: None,
                bracket: false,
            }
            .with_reference(reference)
        };
        let mut cells = Vec::new();
        // Report unsigned reduced matrix element magnitudes |<a||T||b>| so catalog comparisons
        // against experimental magnitudes (which do not fix orbital phases) are sign-consistent.
        // Leave `json_path` empty because `fugu transition --json` prints the signed amplitude.
        let d = drv.reduced_me_au.abs();
        let d_unc = if is_e2 { unc.reduced_e2_ea02_unc } else { unc.reduced_e1_ea0_unc };
        if is_e2 {
            cells.push(mk("reduced_e2_ea02", d, d_unc, "e a0^2", ""));
        } else {
            cells.push(mk("reduced_e1_ea0", d, d_unc, "e a0", ""));
        }
        // A is proportional to d^2 (frequency uncertainty is negligible next to the matrix element).
        let a = drv.einstein_a_s_inv;
        let a_unc = d_unc.filter(|_| d != 0.0).map(|u| 2.0 * a * u / d.abs());
        cells.push(mk("einstein_a_s_inv", a, a_unc, "s-1", "einstein_a_s_inv"));
        let to_mhz = 1.0e-6 / (2.0 * PI);
        cells.push(mk("linewidth_mhz", a * to_mhz, a_unc.map(|u| u * to_mhz), "MHz", ""));

        // Branching ratio of the upper state's spontaneous decay into the lower state.
        if !is_e2 {
            let res = lifetimes
                .entry(up.label.clone())
                .or_insert_with(|| compute_lifetime(atom, up.n, up.l, up.j, 0.0));
            let total = res.rate_radiative_s_inv;
            let rate = res
                .top_channels
                .iter()
                .find(|c| c.kind == "spontaneous" && c.final_state == lo.label)
                .map(|c| c.rate_s_inv);
            if let (Some(r), true) = (rate, total > 0.0) {
                cells.push(mk("branching_ratio", r / total, None, "1", ""));
            }
        }
        rows.push(TransitionRow {
            lower: lo.label.clone(),
            upper: up.label.clone(),
            multipole: mp.to_string(),
            wavelength_nm: drv.wavelength_nm,
            cells,
        });
    }
    rows
}

#[cfg(test)]
#[path = "../unit_tests/datasheet/one_valence.rs"]
mod tests;
