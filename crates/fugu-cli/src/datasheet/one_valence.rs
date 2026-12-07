//! Level and transition data-sheet rows for one-valence species (alkalis and alkali-like ions).
//!
//! Every primary value is computed by fugu. The `cmd` / `json_path` of a cell name the CLI
//! invocation that prints the same number, or `json_path == ""` when no command prints it.

use std::collections::{BTreeSet, HashMap};
use std::f64::consts::PI;
use std::path::Path;

use fugu::constants::l_letter;
use fugu::uncertainty::{
    alkali_level_unc, lifetime_unc, single_photon_drive_unc, TransitionUncertainty,
};
use fugu::{compute_lifetime, compute_single_photon_drive, AlkaliAtom, LifetimeResult, StateSpec};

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
/// The binding energy primary is the pure ab initio ZORA-DFCP eigenvalue from an uncalibrated
/// solver. The calibrated solver is not used for it because its low-n eigenvalues are fitted to
/// the measured anchors (an input echo); `fugu level --ab-initio` uses the same unscaled solver. The calibrated value
/// is attached as the cited bracket reference.
pub fn one_valence_levels(
    atom: &AlkaliAtom,
    _refs: &RefTable,
    cache: Option<&Path>,
) -> Vec<LevelRow> {
    let species = atom.data.species.clone();
    let unscaled = AlkaliAtom::new_with_options(atom.data.clone(), cache, false);
    let mut rows = Vec::new();
    for st in level_set(atom) {
        let mut cells = Vec::new();
        let mut omitted = Vec::new();

        // Binding energy: ab initio primary, calibrated NIST/anchor value as bracket reference.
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
                        let reference = anchor_source(atom, &st).map(|citation| {
                            super::cell::Reference {
                                value: cal.binding_energy_cm,
                                unc: Some(ref_unc),
                                citation,
                            }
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
        let d = drv.reduced_me_au;
        let d_unc = if is_e2 { unc.reduced_e2_ea02_unc } else { unc.reduced_e1_ea0_unc };
        if is_e2 {
            cells.push(mk("reduced_e2_ea02", d, d_unc, "e a0^2", "reduced_e2_ea02"));
        } else {
            cells.push(mk("reduced_e1_ea0", d, d_unc, "e a0", "reduced_e1_ea0"));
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
mod tests {
    use super::*;
    use fugu::core_df::default_cache_dir;
    use std::path::Path;
    use std::sync::OnceLock;

    struct Fixture {
        levels: Vec<LevelRow>,
        transitions: Vec<TransitionRow>,
        anchors: Vec<(String, f64)>,
        p32_calibrated: f64,
    }

    fn build(species: &str) -> Fixture {
        let data = fugu::load_atom(species).unwrap();
        let cache = default_cache_dir();
        let atom = AlkaliAtom::new_with_cache(data, cache.as_deref()).unwrap();
        let refs = RefTable::load(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../atoms/refs/catalog_refs.json")
                .as_path(),
        )
        .unwrap();
        let anchors = atom
            .data
            .quantum_defects
            .as_ref()
            .unwrap()
            .low_n_anchors
            .iter()
            .map(|(k, (v, _))| (k.clone(), *v))
            .collect();
        Fixture {
            levels: one_valence_levels(&atom, &refs, cache.as_deref()),
            transitions: one_valence_transitions(&atom, &refs),
            anchors,
            p32_calibrated: atom.level(5, 1, 1.5).binding_energy_cm,
        }
    }

    fn rb() -> &'static Fixture {
        static F: OnceLock<Fixture> = OnceLock::new();
        F.get_or_init(|| build("87Rb"))
    }

    fn ca() -> &'static Fixture {
        static F: OnceLock<Fixture> = OnceLock::new();
        F.get_or_init(|| build("40Ca+"))
    }

    #[test]
    fn rb_levels_have_ab_initio_primary_and_nist_bracket() {
        let rows = &rb().levels;
        let p32 = rows.iter().find(|r| r.state == "5P3/2").unwrap();
        let e = p32.cells.iter().find(|c| c.key.ends_with("binding_energy_cm")).unwrap();
        assert_eq!(e.method, Method::AbInitio);
        assert!(e.bracket);
        let r = e.reference.as_ref().unwrap();
        assert!((r.value - rb().p32_calibrated).abs() < 0.01);
        assert!(!r.citation.is_empty());
        assert!(e.cmd.contains("--ab-initio"));
        assert_eq!(e.key, "levels.5P3/2.binding_energy_cm");
    }

    #[test]
    fn anchor_source_rejects_empty_and_circular_tags() {
        let mut data = fugu::load_atom("87Rb").unwrap();
        let qd = data.quantum_defects.as_mut().unwrap();
        qd.low_n_anchors.get_mut("5P3/2").unwrap().1 = "ARC 3.10".into();
        qd.low_n_anchors.get_mut("5S1/2").unwrap().1 = " ".into();
        let atom = AlkaliAtom::new_with_cache(data, default_cache_dir().as_deref()).unwrap();
        let st = |n, l, j: f64| State { n, l, j, label: label(n, l, j), eb_cm: 0.0 };
        assert_eq!(anchor_source(&atom, &st(5, 1, 1.5)), None);
        assert_eq!(anchor_source(&atom, &st(5, 0, 0.5)), None);
        assert!(anchor_source(&atom, &st(5, 1, 0.5)).is_some());
    }

    #[test]
    fn rb_levels_cover_ground_and_have_lifetimes() {
        let rows = &rb().levels;
        let s = rows.iter().find(|r| r.state == "5S1/2").unwrap();
        assert!(s.omitted.iter().any(|(q, _)| q == "lifetime_us"));
        let p = rows.iter().find(|r| r.state == "5P3/2").unwrap();
        let t = p.cells.iter().find(|c| c.key.ends_with("lifetime_us")).unwrap();
        assert_eq!(t.method, Method::SemiEmpirical);
        assert_eq!(t.json_path, "tau_radiative_us");
        assert!((t.value - 0.0262).abs() < 0.001, "tau {}", t.value);
        assert!(t.cmd.contains("--temp 0"));
    }

    #[test]
    fn rb_d2_transition_present() {
        let t = rb()
            .transitions
            .iter()
            .find(|t| t.lower == "5S1/2" && t.upper == "5P3/2" && t.multipole == "e1")
            .unwrap();
        assert!((t.wavelength_nm - 780.24).abs() < 0.01, "{}", t.wavelength_nm);
        let d = t.cells.iter().find(|c| c.key.ends_with("reduced_e1_ea0")).unwrap();
        assert_eq!(d.key, "transitions.5S1/2-5P3/2.reduced_e1_ea0");
        assert!((d.value.abs() - 5.97).abs() < 0.05, "{}", d.value); // CLI prints the signed reduced element
        assert_eq!(d.method, Method::SemiEmpirical);
        assert!(d.reference.is_some(), "Steck reference attached");
        let a = t.cells.iter().find(|c| c.key.ends_with("einstein_a_s_inv")).unwrap();
        let w = t.cells.iter().find(|c| c.key.ends_with("linewidth_mhz")).unwrap();
        assert!((w.value - a.value / (2.0 * PI) * 1e-6).abs() < 1e-12);
        assert_eq!(w.json_path, "");
        let b = t.cells.iter().find(|c| c.key.ends_with("branching_ratio")).unwrap();
        assert!(b.unc.is_none() && !b.bracket && b.value > 0.0 && b.value <= 1.0);
    }

    #[test]
    fn ca_ion_has_e2_ground_to_3d() {
        let t = ca()
            .transitions
            .iter()
            .find(|t| t.lower == "4S1/2" && t.upper == "3D5/2" && t.multipole == "e2")
            .unwrap();
        assert!(t.cells.iter().any(|c| c.key == "transitions.4S1/2-3D5/2.reduced_e2_ea02"));
        assert!((t.wavelength_nm - 729.35).abs() < 0.2, "{}", t.wavelength_nm);
    }

    #[test]
    fn no_cell_is_input_echo() {
        for f in [rb(), ca()] {
            for r in &f.levels {
                for c in &r.cells {
                    for (_, anchor) in &f.anchors {
                        assert!(
                            (c.value - anchor).abs() > 1e-6,
                            "{} echoes an anchor ({anchor})",
                            c.key
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn keys_are_canonical_and_cells_carry_commands() {
        for f in [rb(), ca()] {
            for r in &f.levels {
                for c in &r.cells {
                    assert!(c.key.starts_with(&format!("levels.{}.", r.state)));
                    assert!(c.cmd.starts_with("fugu "));
                }
            }
            for t in &f.transitions {
                for c in &t.cells {
                    assert!(c.key.starts_with(&format!("transitions.{}-{}.", t.lower, t.upper)));
                    assert!(c.cmd.starts_with("fugu transition "));
                }
            }
        }
    }
}
