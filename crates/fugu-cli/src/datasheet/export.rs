//! `fugu catalog-export`: writes the `datasheet-v1` bundle (JSON and CSV per species).

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use fugu::{load_atom, AlkaliAtom, AtomData};
use rayon::prelude::*;
use serde_json::{json, Value};

use super::cell::Cell;
use super::divalent::divalent_sections;
use super::one_valence::{one_valence_levels, one_valence_transitions, LevelRow, TransitionRow};
use super::polarizability::{one_valence_pol, PolSection};
use super::refs::RefTable;
use super::rydberg::{representative_pair_curve, rydberg_series, SeriesTable};

/// `json_path` is empty for values derived from a command's output rather than printed by it;
/// `omitted_reason` is set (and the value fields empty) for quantities fugu did not compute.
const CSV_HEADER: &str = "key,label,value,unc,unit,method,reference_value,reference_unc,\
                          citation,bracket,cmd,json_path,omitted_reason";

/// One CSV line: a computed cell, or an omitted quantity with its reason.
struct Flat<'a> {
    label: String,
    key: String,
    cell: Option<&'a Cell>,
    reason: &'a str,
}

impl<'a> Flat<'a> {
    fn cell(label: String, cell: &'a Cell) -> Flat<'a> {
        Flat { label, key: cell.key.clone(), cell: Some(cell), reason: "" }
    }

    fn omitted(label: String, key: String, reason: &'a str) -> Flat<'a> {
        Flat { label, key, cell: None, reason }
    }
}

/// Everything one species contributes to the bundle.
struct Sheet {
    data: AtomData,
    levels: Vec<LevelRow>,
    transitions: Vec<TransitionRow>,
    pol: PolSection,
    rydberg: Vec<SeriesTable>,
    pair_curve: Vec<(f64, f64)>,
    /// `(section, reason)` for every section that came out empty (ions have no Rydberg section).
    section_omitted: Vec<(&'static str, String)>,
    /// File name (under `cores/`) of the relativistic core, for the WASM calculator.
    core_file: Option<String>,
}

fn omitted_json(o: &[(String, String)]) -> Value {
    Value::Array(o.iter().map(|(q, why)| json!({"quantity": q, "reason": why})).collect())
}

fn cells_json(cells: &[Cell]) -> Result<Value> {
    Ok(serde_json::to_value(cells)?)
}

impl Sheet {
    fn json(&self) -> Result<Value> {
        let d = &self.data;
        let levels = self
            .levels
            .iter()
            .map(|r| {
                Ok(json!({"state": r.state, "cells": cells_json(&r.cells)?,
                          "omitted": omitted_json(&r.omitted)}))
            })
            .collect::<Result<Vec<_>>>()?;
        let transitions = self
            .transitions
            .iter()
            .map(|t| {
                Ok(json!({"lower": t.lower, "upper": t.upper, "multipole": t.multipole,
                          "wavelength_nm": t.wavelength_nm, "cells": cells_json(&t.cells)?}))
            })
            .collect::<Result<Vec<_>>>()?;
        let rydberg = self
            .rydberg
            .iter()
            .map(|t| {
                let rows = t
                    .rows
                    .iter()
                    .map(|r| {
                        Ok(json!({"n": r.n, "cells": cells_json(&r.cells)?,
                                  "omitted": omitted_json(&r.omitted)}))
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(json!({"series": t.series, "intermediate": t.intermediate, "rows": rows}))
            })
            .collect::<Result<Vec<_>>>()?;
        let curve: Vec<Value> = self
            .pol
            .curve
            .iter()
            .map(|(w, a, s)| json!({"wavelength_nm": w, "alpha_scalar_au": a, "sigma": s}))
            .collect();
        let markers: Vec<Value> = self
            .pol
            .markers
            .iter()
            .map(|m| json!({"kind": m.kind, "wavelength_nm": m.wavelength_nm}))
            .collect();
        let pair: Vec<Value> = self
            .pair_curve
            .iter()
            .map(|(r, v)| json!({"r_um": r, "energy_shift_mhz": v}))
            .collect();
        Ok(json!({
            "species": d.species,
            "class": d.atom_class,
            "header": {
                "Z": d.atomic_number(), "mass": d.mass_amu.value,
                "I": d.nuclear_spin_i.value, "z_net": d.z_net,
                "core_file": self.core_file.as_ref().map(|f| format!("cores/{f}")),
            },
            "levels": levels,
            "transitions": transitions,
            "polarizability": {
                "cells": cells_json(&self.pol.cells)?,
                "curve": curve,
                "markers": markers,
                "omitted": omitted_json(&self.pol.omitted),
            },
            "rydberg": rydberg,
            "pair_curve": pair,
            "section_omitted": self.section_omitted.iter()
                .map(|(sec, why)| (sec.to_string(), json!(why)))
                .collect::<serde_json::Map<_, _>>(),
        }))
    }

    fn level_cells(&self) -> Vec<Flat<'_>> {
        let mut v = Vec::new();
        for r in &self.levels {
            v.extend(r.cells.iter().map(|c| Flat::cell(r.state.clone(), c)));
            v.extend(r.omitted.iter().map(|(q, why)| {
                Flat::omitted(r.state.clone(), format!("levels.{}.{q}", r.state), why)
            }));
        }
        v
    }

    fn transition_cells(&self) -> Vec<Flat<'_>> {
        let mut v = Vec::new();
        for t in &self.transitions {
            let label = format!("{} -> {} ({})", t.lower, t.upper, t.multipole);
            v.extend(t.cells.iter().map(|c| Flat::cell(label.clone(), c)));
        }
        v
    }

    fn pol_cells(&self) -> Vec<Flat<'_>> {
        let mut v: Vec<Flat<'_>> =
            self.pol.cells.iter().map(|c| Flat::cell(c.key.clone(), c)).collect();
        v.extend(self.pol.omitted.iter().map(|(q, why)| Flat::omitted(q.clone(), q.clone(), why)));
        v
    }

    fn rydberg_cells(&self) -> Vec<Flat<'_>> {
        let mut v = Vec::new();
        for t in &self.rydberg {
            for r in &t.rows {
                let label = format!("{} n={}", t.series, r.n);
                v.extend(r.cells.iter().map(|c| Flat::cell(label.clone(), c)));
                v.extend(r.omitted.iter().map(|(q, why)| {
                    Flat::omitted(label.clone(), format!("rydberg.{}.{}.{q}", t.series, r.n), why)
                }));
            }
        }
        v
    }

    fn summary(&self, file: &str) -> Value {
        let all: Vec<&Cell> = self
            .level_cells()
            .into_iter()
            .chain(self.transition_cells())
            .chain(self.pol_cells())
            .chain(self.rydberg_cells())
            .filter_map(|f| f.cell)
            .collect();
        let pick = |pred: &dyn Fn(&Cell) -> bool| -> Value {
            all.iter().find(|c| pred(c)).map_or(Value::Null, |c| {
                json!({"key": c.key, "value": c.value, "unc": c.unc, "unit": c.unit,
                       "method": c.method})
            })
        };
        let alkali = self.data.is_one_valence();
        let (c6_series, c6_n) = if alkali { ("S1/2", 70) } else { ("1S0", 60) };
        let is_p = |key: &str| key.split('.').nth(1).is_some_and(|state| state.contains('P'));
        json!({
            "species": self.data.species,
            "class": self.data.atom_class,
            "file": file,
            "atomic_number": self.data.atomic_number(),
            "mass_amu": self.data.mass_amu.value,
            "nuclear_spin_i": self.data.nuclear_spin_i.value,
            "z_net": self.data.z_net,
            "core_file": self.core_file.as_ref().map(|f| format!("cores/{f}")),
            "ground_alpha0": pick(&|c| c.key.starts_with("pol.")
                && c.key.ends_with(".alpha_scalar_au@static")
                && (c.key.contains("S1/2") || c.key.contains("1S0"))),
            "tuneout_or_magic": pick(&|c| (c.key.starts_with("tuneout.") || c.key.starts_with("clock."))
                && c.key.ends_with("wavelength_nm")),
            "principal_dipole": pick(&|c| c.key.starts_with("transitions.")
                && c.key.ends_with(".reduced_e1_ea0")
                && (c.key.contains("P3/2") || c.key.contains("_1P1"))),
            "lowest_p_lifetime": pick(&|c| c.key.starts_with("levels.")
                && c.key.ends_with(".lifetime_us") && is_p(&c.key)),
            "c6_rydberg": pick(&|c| c.key == format!("rydberg.{c6_series}.{c6_n}.c6_ghz_um6")),
        })
    }
}

/// RFC 4180 field.
fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn num(x: Option<f64>) -> String {
    x.map(|v| format!("{v}")).unwrap_or_default()
}

fn csv(rows: &[Flat<'_>]) -> String {
    let mut out = String::from(CSV_HEADER);
    out.push_str("\r\n");
    for Flat { label, key, cell, reason } in rows {
        let fields: Vec<String> = match cell {
            Some(c) => {
                let method = serde_json::to_value(c.method)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_string))
                    .unwrap_or_default();
                let (rv, ru, cit) = match &c.reference {
                    Some(r) => (num(Some(r.value)), num(r.unc), r.citation.clone()),
                    None => Default::default(),
                };
                vec![
                    csv_field(key),
                    csv_field(label),
                    num(Some(c.value)),
                    num(c.unc),
                    csv_field(&c.unit),
                    method,
                    rv,
                    ru,
                    csv_field(&cit),
                    c.bracket.to_string(),
                    csv_field(&c.cmd),
                    csv_field(&c.json_path),
                    String::new(),
                ]
            }
            None => {
                let mut f = vec![String::new(); 13];
                f[0] = csv_field(key);
                f[1] = csv_field(label);
                f[12] = csv_field(reason);
                f
            }
        };
        let _ = write!(out, "{}\r\n", fields.join(","));
    }
    out
}

/// Why each empty section is empty, so the page never shows a bare empty table.
fn empty_section_reasons(
    data: &AtomData,
    levels: &[LevelRow],
    transitions: &[TransitionRow],
    rydberg: &[SeriesTable],
) -> Vec<(&'static str, String)> {
    let cause = if data.is_one_valence() {
        data.quantum_defects
            .as_ref()
            .is_none_or(|q| q.low_n_anchors.is_empty())
            .then_some("species has no quantum-defect data")
    } else {
        data.mqdt
            .as_ref()
            .is_none_or(|m| m.low_n_levels_cm.is_empty())
            .then_some("species has no MQDT level table")
    };
    let mut out = Vec::new();
    if levels.is_empty() {
        out.push((
            "levels",
            match cause {
                Some(c) => format!("no low-lying level set: {c}"),
                None => "no levels could be computed".to_string(),
            },
        ));
    }
    if transitions.is_empty() {
        let why = match (levels.is_empty(), data.is_one_valence()) {
            (true, _) => "no transitions: the low-lying level set is empty",
            (false, true) => "no transitions: no allowed E1/E2 pair among the level set",
            (false, false) => "no transitions: they come from zero-shot CI+RPA, which is unavailable for this species",
        };
        out.push(("transitions", why.to_string()));
    }
    if rydberg.is_empty() && data.z_net <= 1 {
        let why = if levels.is_empty() {
            "no Rydberg series: they are built on the low-lying level set, which is empty"
        } else {
            "no Rydberg series could be computed"
        };
        out.push(("rydberg", why.to_string()));
    }
    out
}

fn build(
    name: &str,
    refs: &RefTable,
    n_step: usize,
    cache: Option<&Path>,
    cores_dir: &Path,
) -> Result<Sheet> {
    let data = load_atom(name)?;
    let (levels, transitions, pol, core_file) = if data.is_one_valence() {
        let atom = AlkaliAtom::new_with_cache(data.clone(), cache)?;
        let core_file = write_core(&atom, cores_dir, name)?;
        (
            one_valence_levels(&atom, refs, cache),
            one_valence_transitions(&atom, refs),
            one_valence_pol(&atom, refs),
            Some(core_file),
        )
    } else {
        let (l, t, p) = divalent_sections(&data, cache, refs)?;
        (l, t, p, None)
    };
    let rydberg = rydberg_series(&data, cache, n_step)?;
    let pair_curve = representative_pair_curve(&data, cache);
    let section_omitted = empty_section_reasons(&data, &levels, &transitions, &rydberg);
    Ok(Sheet { data, levels, transitions, pol, rydberg, pair_curve, section_omitted, core_file })
}

/// Write the solved core once per (Z, charge, grid) for the WASM calculator; returns its file name.
fn write_core(atom: &AlkaliAtom, cores_dir: &Path, species: &str) -> Result<String> {
    let z_net = atom.data.z_net.max(1);
    let (z, n, r) = (atom.data.atomic_number(), atom.grid.n(), atom.grid.r_max);
    let fname = if z_net == 1 {
        format!("core_v2_z{z}_n{n}_r{r:.0}.json")
    } else {
        format!("core_v2_z{z}_zn{z_net}_n{n}_r{r:.0}.json")
    };
    let out = cores_dir.join(&fname);
    if !out.exists() {
        let tmp = cores_dir.join(format!("{fname}.{}.tmp", species.replace('+', "p")));
        std::fs::write(&tmp, serde_json::to_string(&atom.core)?)?;
        let _ = std::fs::rename(&tmp, &out);
    }
    Ok(fname)
}

fn commit_hash() -> String {
    if let Ok(c) = std::env::var("FUGU_COMMIT") {
        if !c.trim().is_empty() {
            return c.trim().to_string();
        }
    }
    std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

/// Current UTC time as `YYYY-MM-DDTHH:MM:SSZ`.
fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Civil-from-days (Howard Hinnant).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// Write `catalog.json` and the per-species JSON/CSV files; returns `(catalog.json path, count)`.
pub fn export(
    out_dir: &Path,
    species: &[String],
    n_step: usize,
    cache: Option<&Path>,
) -> Result<(PathBuf, usize)> {
    let cores_dir = out_dir.join("cores");
    std::fs::create_dir_all(&cores_dir)?;
    let refs = RefTable::embedded()?;
    let summaries: Vec<Value> = species
        .par_iter()
        .map(|name| -> Result<Value> {
            let sheet = build(name, &refs, n_step, cache, &cores_dir)
                .with_context(|| format!("building data sheet for {name}"))?;
            let stem = name.replace('+', "p");
            let write = |suffix: &str, text: String| -> Result<()> {
                std::fs::write(out_dir.join(format!("{stem}{suffix}")), text)?;
                Ok(())
            };
            write(".json", serde_json::to_string_pretty(&sheet.json()?)?)?;
            write("-levels.csv", csv(&sheet.level_cells()))?;
            write("-transitions.csv", csv(&sheet.transition_cells()))?;
            write("-polarizability.csv", csv(&sheet.pol_cells()))?;
            write("-rydberg.csv", csv(&sheet.rydberg_cells()))?;
            Ok(sheet.summary(&format!("{stem}.json")))
        })
        .collect::<Result<Vec<_>>>()?;
    let count = summaries.len();
    let bundle = json!({
        "schema": "datasheet-v1",
        "fugu_version": env!("CARGO_PKG_VERSION"),
        "commit": commit_hash(),
        "generated": utc_now(),
        "species": summaries,
    });
    let index = out_dir.join("catalog.json");
    std::fs::write(&index, serde_json::to_string_pretty(&bundle)?)?;
    Ok((index, count))
}

/// Write only deduplicated relativistic one-valence cores under `<out_dir>/cores/` for WASM.
pub fn export_cores_only(
    out_dir: &Path,
    species: &[String],
    cache: Option<&Path>,
) -> Result<(PathBuf, usize)> {
    let cores_dir = out_dir.join("cores");
    std::fs::create_dir_all(&cores_dir)?;
    let mut seen = std::collections::BTreeSet::new();
    let mut unique_atoms = Vec::new();
    for name in species {
        let data = load_atom(name).with_context(|| format!("loading {name} for core export"))?;
        if !data.is_one_valence() {
            continue;
        }
        let key = (data.atomic_number(), data.z_net.max(1));
        if seen.insert(key) {
            unique_atoms.push((name.clone(), data));
        }
    }
    unique_atoms.par_iter().try_for_each(|(name, data)| -> Result<()> {
        let atom = AlkaliAtom::new_with_cache(data.clone(), cache)
            .with_context(|| format!("solving core for {name}"))?;
        let _ = write_core(&atom, &cores_dir, name)?;
        Ok(())
    })?;
    Ok((cores_dir, unique_atoms.len()))
}

#[cfg(test)]
#[path = "../unit_tests/datasheet/export.rs"]
mod tests;
