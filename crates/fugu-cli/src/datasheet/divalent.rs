//! Level, transition and clock-polarizability rows for divalent species.
//!
//! The ab initio primaries come from the zero-shot two-electron CI+MBPT+RPA solve (`None` levels:
//! no measured energy enters), through the same calls `fugu tuneout --ab-initio-ci --zero-shot`
//! and `fugu pol` make. Lifetimes and Lande g_J come from the MQDT `DivalentAtom` (measured
//! energies in, so `semi_empirical`). NIST energies are only ever attached as references.

use std::path::Path;

use anyhow::Result;
use fugu::uncertainty::{ci_rpa_magic_unc, ci_rpa_pol_unc, divalent_e1_lifetime_unc};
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
    let atom = DivalentAtom::new(data.clone())?.with_cache_dir(cache.map(Path::to_path_buf));
    let n0 = atom.ground_n();
    let ground = format!("{n0}_1S0");
    let p1 = format!("{n0}_1P1");
    let p0 = format!("{n0}_3P0");
    let mqdt = data.mqdt.as_ref();
    let levels_in = mqdt.map(|m| m.low_n_levels_cm.clone()).unwrap_or_default();
    let nist = |label: &str| {
        levels_in.get(label).map(|&v| Reference {
            value: v,
            unc: Some(
                mqdt.and_then(|m| m.low_n_level_unc_cm.get(label).copied())
                    .unwrap_or(NIST_SIGMA_CM),
            ),
            citation: mqdt
                .and_then(|m| m.low_n_level_sources.get(label))
                .cloned()
                .unwrap_or_else(|| "NIST ASD".into()),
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
                        let unc = divalent_e1_lifetime_unc(&res).map(|u| u.tau_radiative_us_unc);
                        cells.push(cell(
                            format!("levels.{label}.lifetime_us"),
                            res.tau_radiative_us,
                            unc,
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
                match atom.level(sp.n, sp.l, s, sp.j).and_then(|mut lv| {
                    atom.resolve_correlated_gj(&mut lv)?;
                    Ok(lv)
                }) {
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
                    Err(err) => omitted.push(("lande_gj".to_string(), err.to_string())),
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
#[path = "../unit_tests/datasheet/divalent.rs"]
mod tests;
