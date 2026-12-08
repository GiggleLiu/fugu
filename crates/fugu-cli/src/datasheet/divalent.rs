//! Level, transition and clock-polarizability rows for divalent species.
//!
//! The ab initio primaries come from the zero-shot two-electron CI+MBPT+RPA solve (`None` levels:
//! no measured energy enters), through the same calls `fugu tuneout --ab-initio-ci --zero-shot`
//! and `fugu pol` make. Lifetimes and Lande g_J come from the MQDT `DivalentAtom` (measured
//! energies in, so `semi_empirical`). NIST energies are only ever attached as references.

use std::path::Path;

use anyhow::Result;
use fugu::uncertainty::{ci_rpa_magic_unc, ci_rpa_pol_unc, divalent_lifetime_unc};
use fugu::{solve_divalent_ci_rpa_cached, AtomData, DivalentAtom, StateSpec};

use super::cell::{Cell, Method, Reference};
use super::one_valence::{LevelRow, TransitionRow};
use super::polarizability::{Marker, PolSection};
use super::refs::RefTable;

/// Laser wavelengths (nm) at which the clock-state polarizabilities are tabulated.
const LASER_NM: [u32; 2] = [813, 1064];
/// Sigma (cm^-1) of the NIST ASD level energies used as bracket references.
const NIST_SIGMA_CM: f64 = 0.01;

/// Zero-shot CI+RPA solve plus a check that the quantities the sheet needs are finite.
fn zero_shot_ci(data: &AtomData, cache: Option<&Path>) -> Result<fugu::CiRpaResult> {
    let ci = solve_divalent_ci_rpa_cached(data.z.value, true, None, cache)?;
    let a3 = ci.alpha0_3p0_au.unwrap_or(f64::NAN);
    let e3 = ci.e_3p0_cm.unwrap_or(f64::NAN);
    let unc = ci_rpa_pol_unc(&ci, ci.alpha0_1s0_au, false).alpha_scalar_au_unc;
    anyhow::ensure!(
        [ci.alpha0_1s0_au, a3, ci.e_1p1_cm, e3, ci.d_1s0_1p1_au, unc].iter().all(|x| x.is_finite()),
        "CI+RPA returned non-finite clock quantities"
    );
    // `fugu tuneout --ab-initio-ci --zero-shot` (the cmd of every CI cell) errors without a magic
    // crossing, so a species lacking one (138Ba) gets no CI cells rather than unreproducible ones.
    anyhow::ensure!(
        ci.magic_wavelength_zero_shot_nm.is_some_and(f64::is_finite),
        "no clock magic crossing bracketed"
    );
    Ok(ci)
}

#[allow(clippy::too_many_arguments)]
fn cell(
    key: String,
    value: f64,
    unc: Option<f64>,
    unit: &str,
    method: Method,
    cmd: &str,
    path: &str,
    reference: Option<Reference>,
) -> Cell {
    Cell {
        key,
        value,
        unc,
        unit: unit.into(),
        method,
        cmd: cmd.into(),
        json_path: path.into(),
        reference: None,
        bracket: false,
    }
    .with_reference(reference)
}

pub fn divalent_sections(
    data: &AtomData,
    cache: Option<&Path>,
    refs: &RefTable,
) -> Result<(Vec<LevelRow>, Vec<TransitionRow>, PolSection)> {
    let species = data.species.clone();
    let atom = DivalentAtom::new(data.clone())?;
    let n0 = atom.ground_n();
    let ground = format!("{n0}_1S0");
    let p1 = format!("{n0}_1P1");
    let p0 = format!("{n0}_3P0");
    let levels_in = data.mqdt.as_ref().map(|m| m.low_n_levels_cm.clone()).unwrap_or_default();
    let nist = |label: &str| {
        levels_in.get(label).map(|&v| Reference {
            value: v,
            unc: Some(NIST_SIGMA_CM),
            citation: "NIST ASD".into(),
        })
    };

    let mut pol = PolSection {
        cells: Vec::new(),
        curve: Vec::new(),
        markers: Vec::new(),
        omitted: Vec::new(),
    };
    let ci = match zero_shot_ci(data, cache) {
        Ok(ci) => Some(ci),
        Err(e) => {
            let why = format!("zero-shot CI+RPA unavailable: {e}");
            pol.omitted.push(("clock".into(), why));
            None
        }
    };

    // Levels: one row per state of the measured low-n table.
    let tune_cmd = format!("fugu tuneout {species} --ab-initio-ci --zero-shot --json");
    let mut level_rows = Vec::new();
    let mut labels: Vec<&String> = levels_in.keys().collect();
    labels.sort_by(|a, b| levels_in[*a].total_cmp(&levels_in[*b]));
    for label in labels {
        let mut cells = Vec::new();
        let mut omitted = Vec::new();
        let spec = StateSpec::parse(label).ok();

        // Energy above the ground state: ab initio only for the two clock-relevant states.
        let ci_energy = match (&ci, label.as_str()) {
            (Some(c), l) if l == p1 => Some((c.e_1p1_cm, "e_1p1_cm")),
            (Some(c), l) if l == p0 => c.e_3p0_cm.map(|e| (e, "e_3p0_cm")),
            _ => None,
        };
        match ci_energy {
            // Zero-shot CI is ab initio by construction; `classify_method` only recognises
            // `ab_initio*` method strings and the CI result carries none, so tag it explicitly.
            Some((e, path)) => cells.push(cell(
                format!("levels.{label}.energy_cm"),
                e,
                None,
                "cm-1",
                Method::AbInitio,
                &tune_cmd,
                path,
                nist(label),
            )),
            None => omitted.push((
                "energy_cm".to_string(),
                // Only the two clock-relevant states ever get a CI energy.
                if ci.is_none() && (label == &p1 || label == &p0) {
                    "zero-shot CI+RPA unavailable".to_string()
                } else {
                    "input value (NIST); no ab initio mode".to_string()
                },
            )),
        }

        match spec {
            Some(sp) => {
                let s = sp.s.round() as usize;
                match atom.compute_lifetime(sp.n, sp.l, s, sp.j, 0.0) {
                    Ok(res) if res.tau_radiative_us.is_finite() && res.tau_radiative_us > 0.0 => {
                        let unc = divalent_lifetime_unc(&res).tau_radiative_us_unc;
                        cells.push(cell(
                            format!("levels.{label}.lifetime_us"),
                            res.tau_radiative_us,
                            Some(unc),
                            "us",
                            Method::SemiEmpirical,
                            &format!("fugu lifetime {species} {label} --temp 0 --json"),
                            "tau_radiative_us",
                            None,
                        ));
                    }
                    _ => omitted.push((
                        "lifetime_us".to_string(),
                        "no E1 radiative decay channel to a lower state".to_string(),
                    )),
                }
                match atom.level(sp.n, sp.l, s, sp.j) {
                    Ok(lv) if lv.lande_gj.is_finite() && lv.lande_gj != 0.0 => cells.push(cell(
                        format!("levels.{label}.lande_gj"),
                        lv.lande_gj,
                        None,
                        "1",
                        Method::SemiEmpirical,
                        &format!("fugu level {species} {label} --json"),
                        "lande_gj",
                        None,
                    )),
                    _ => omitted.push(("lande_gj".to_string(), "no Lande g_J for state".into())),
                }
            }
            None => omitted.push(("lifetime_us".to_string(), "unparsable state label".into())),
        }
        level_rows.push(LevelRow { state: label.clone(), cells, omitted });
    }

    let Some(ci) = ci else {
        return Ok((level_rows, Vec::new(), pol));
    };

    // Transitions: 1S0 -> 1P1 and the dominant 3P0 -> J=1 CI channels.
    let mut transitions = Vec::new();
    transitions.push(TransitionRow {
        lower: ground.clone(),
        upper: p1.clone(),
        multipole: "e1".into(),
        wavelength_nm: 1.0e7 / ci.e_1p1_cm,
        cells: vec![cell(
            format!("transitions.{ground}-{p1}.reduced_e1_ea0"),
            ci.d_1s0_1p1_au,
            None,
            "e a0",
            Method::AbInitio,
            &tune_cmd,
            "d_1s0_1p1_au",
            refs.get(&species, &format!("transitions.{ground}-{p1}.reduced_e1_ea0")),
        )],
    });
    for t in &ci.top_3p0_transitions {
        if !(t.de_cm.abs() > 0.0 && t.d_au.is_finite()) {
            continue;
        }
        let upper = format!("CI_J1_{}", t.idx);
        transitions.push(TransitionRow {
            lower: p0.clone(),
            upper: upper.clone(),
            multipole: "e1".into(),
            wavelength_nm: 1.0e7 / t.de_cm.abs(),
            // No command prints the per-channel CI spectrum.
            cells: vec![cell(
                format!("transitions.{p0}-{upper}.reduced_e1_ea0"),
                t.d_au.abs(),
                None,
                "e a0",
                Method::AbInitio,
                &tune_cmd,
                "",
                None,
            )],
        });
    }

    // Polarizabilities of the two clock states.
    let pol_cmd =
        |state: &str, wl: u32| format!("fugu pol {species} {state} --wavelength {wl} --json");
    // `fugu pol` solves the ground state with `compute_magic = false` and the clock state with
    // `true`; use the same solve for each so the cell reproduces the printed number.
    let ci_ground = match solve_divalent_ci_rpa_cached(data.z.value, false, None, cache) {
        Ok(c) => Some(c),
        Err(e) => {
            pol.omitted.push((format!("pol.{ground}"), format!("ground-state CI+RPA failed: {e}")));
            None
        }
    };
    for (state, is_3p0) in [(&ground, false), (&p0, true)] {
        let solve = match (is_3p0, ci_ground.as_ref()) {
            (true, _) => &ci,
            (false, Some(g)) => g,
            (false, None) => continue,
        };
        let mut wls: Vec<Option<u32>> = vec![None];
        wls.extend(LASER_NM.map(Some));
        for w in wls {
            let wl = w.unwrap_or(0);
            let tag = w.map_or("static".to_string(), |v| v.to_string());
            let a = solve.dynamic_pol_au(is_3p0, wl as f64);
            let key = format!("pol.{state}.alpha_scalar_au@{tag}");
            if !a.is_finite() {
                pol.omitted.push((key, "non-finite result".into()));
                continue;
            }
            let unc = ci_rpa_pol_unc(solve, a, is_3p0).alpha_scalar_au_unc;
            pol.cells.push(cell(
                key.clone(),
                a,
                Some(unc),
                "a0^3",
                Method::AbInitio,
                &pol_cmd(state, wl),
                "alpha_scalar_au",
                refs.get(&species, &key),
            ));
        }
    }

    // Clock magic wavelength.
    let key = "clock.1S0-3P0.magic_wavelength_nm".to_string();
    if let Some(m) = ci.magic_wavelength_zero_shot_nm {
        let unc = ci_rpa_magic_unc(&ci, false).wavelength_nm_unc;
        pol.markers.push(Marker { kind: "magic", wavelength_nm: m });
        pol.cells.push(cell(
            key.clone(),
            m,
            Some(unc),
            "nm",
            Method::AbInitio,
            &tune_cmd,
            "magic_wavelength_nm",
            refs.get(&species, &key),
        ));
    }

    // alpha(lambda) of the ground state on the shared 500-1600 nm grid.
    for wl in (500..=1600).step_by(100) {
        let Some(g) = ci_ground.as_ref() else { break };
        let a = g.dynamic_pol_au(false, wl as f64);
        if a.is_finite() && a.abs() < 2.0e4 {
            pol.curve.push((wl as f64, a, Some(ci_rpa_pol_unc(g, a, false).alpha_scalar_au_unc)));
        }
    }
    Ok((level_rows, transitions, pol))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fugu::core_df::default_cache_dir;

    type Out = (Vec<LevelRow>, Vec<TransitionRow>, PolSection);

    fn build(species: &str) -> Out {
        let data = fugu::load_atom(species).unwrap();
        let cache = default_cache_dir();
        let refs = RefTable::load(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../atoms/refs/catalog_refs.json")
                .as_path(),
        )
        .unwrap();
        divalent_sections(&data, cache.as_deref(), &refs).unwrap()
    }

    fn sr() -> &'static Out {
        static F: std::sync::OnceLock<Out> = std::sync::OnceLock::new();
        F.get_or_init(|| build("88Sr"))
    }
    fn yb() -> &'static Out {
        static F: std::sync::OnceLock<Out> = std::sync::OnceLock::new();
        F.get_or_init(|| build("174Yb"))
    }
    fn ba() -> &'static Out {
        static F: std::sync::OnceLock<Out> = std::sync::OnceLock::new();
        F.get_or_init(|| build("138Ba"))
    }

    fn pol_cell<'a>(o: &'a Out, key: &str) -> Option<&'a Cell> {
        o.2.cells.iter().find(|c| c.key == key)
    }

    #[test]
    fn ground_state_cells_use_the_ground_state_solve_like_fugu_pol() {
        let cache = default_cache_dir();
        let g = solve_divalent_ci_rpa_cached(38.0, false, None, cache.as_deref()).unwrap();
        let c = pol_cell(sr(), "pol.5_1S0.alpha_scalar_au@1064").unwrap();
        let expected = g.dynamic_pol_au(false, 1064.0);
        assert!(
            (c.value - expected).abs() < 1.0e-12,
            "cold/warm JSON cache round-trip mismatch: {} vs {expected}",
            c.value
        );
    }

    #[test]
    fn sr_magic_is_ab_initio_and_bracketed() {
        let c = pol_cell(sr(), "clock.1S0-3P0.magic_wavelength_nm").unwrap();
        assert_eq!(c.method, Method::AbInitio);
        assert!((c.value - 817.22).abs() < 5.0, "{}", c.value);
        let r = c.reference.as_ref().unwrap();
        assert!((r.value - 813.428).abs() < 1e-9);
        assert!(r.citation.contains("Ludlow"));
        assert!(c.unc.is_some() && c.bracket == r.unc.is_some_and(|u| u < c.unc.unwrap()));
        assert_eq!(c.cmd, "fugu tuneout 88Sr --ab-initio-ci --zero-shot --json");
    }

    #[test]
    fn sr_energy_is_nist_reference_not_primary_for_3p1() {
        let row = sr().0.iter().find(|r| r.state == "5_3P1").unwrap();
        assert!(row.omitted.iter().any(|(q, _)| q == "energy_cm"));
        assert!(row.cells.iter().all(|c| !c.key.ends_with("energy_cm")));
        assert!(row.cells.iter().any(|c| c.key == "levels.5_3P1.lifetime_us"));
        assert!(row.cells.iter().any(|c| c.key == "levels.5_3P1.lande_gj"));
        let p1 = sr().0.iter().find(|r| r.state == "5_1P1").unwrap();
        let e = p1.cells.iter().find(|c| c.key == "levels.5_1P1.energy_cm").unwrap();
        assert_eq!(e.method, Method::AbInitio);
        let r = e.reference.as_ref().unwrap();
        assert!((r.value - 21698.452).abs() < 1e-9 && r.citation == "NIST ASD");
        assert!((e.value - r.value).abs() / r.value < 0.2, "{}", e.value);
    }

    #[test]
    fn yb_ground_static_pol_has_sigma() {
        let c = pol_cell(yb(), "pol.6_1S0.alpha_scalar_au@static").unwrap();
        assert!(c.unc.is_some_and(f64::is_finite) && c.value.is_finite());
        assert!(pol_cell(yb(), "pol.6_3P0.alpha_scalar_au@813").is_some());
        assert!(yb().1.iter().any(|t| t.lower == "6_1S0" && t.upper == "6_1P1"));
    }

    #[test]
    fn ba_energy_reasons_blame_ci_only_for_clock_states() {
        let o = ba();
        if o.2.cells.is_empty() {
            let reason = |state: &str| {
                let row = o.0.iter().find(|r| r.state == state).unwrap();
                row.omitted.iter().find(|(q, _)| q == "energy_cm").unwrap().1.clone()
            };
            assert!(reason("6_1P1").contains("CI+RPA unavailable"));
            assert!(reason("6_3P0").contains("CI+RPA unavailable"));
            let other = o.0.iter().find(|r| r.state != "6_1P1" && r.state != "6_3P0").unwrap();
            assert_eq!(reason(&other.state), "input value (NIST); no ab initio mode");
        }
    }

    #[test]
    fn ba_is_all_ci_or_no_ci_cells() {
        let o = ba();
        let has_pol = !o.2.cells.is_empty();
        let has_tr = !o.1.is_empty();
        let has_en = o.0.iter().any(|r| r.cells.iter().any(|c| c.key.ends_with("energy_cm")));
        assert!(has_pol == has_tr && has_tr == has_en, "mixed: {has_pol} {has_tr} {has_en}");
        if !has_pol {
            assert!(o.2.omitted.iter().any(|(q, r)| q == "clock" && r.contains("magic")));
        }
    }
}
