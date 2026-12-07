//! Rydberg series tables: binding energy, quantum defect, lifetimes, dipole to the intermediate
//! state, homonuclear C6 and static polarizability for n = 30..=100.
//!
//! Every cell is computed with the same library calls as the CLI command named in its `cmd`
//! (`level`, `lifetime --temp 0/300`, `transition`, `pair`, `pol`). All values use measured
//! quantum defects, MQDT fits or calibrated scaling, so they are `semi_empirical`.

use std::path::Path;

use anyhow::{anyhow, bail, ensure, Result};
use fugu::constants::l_letter;
use fugu::uncertainty::{
    alkali_level_unc, alkali_pair_unc, divalent_level_unc, divalent_lifetime_unc,
    divalent_pair_ext_unc, divalent_single_photon_drive_unc, hyperfine_level_unc, lifetime_unc,
    polarizability_unc, single_photon_drive_unc,
};
use fugu::{
    compute_lifetime, compute_pair_interaction, compute_pair_interaction_ext,
    compute_single_photon_drive, AlkaliAtom, AtomData, DivalentAtom, DivalentPairConfig,
    HyperfineMqdtAtom, HyperfinePairConfig, PairConfig,
};
use rayon::prelude::*;

use super::cell::{Cell, Method};
use super::one_valence::level_set;

const N_MIN: usize = 30;
const N_MAX: usize = 100;
/// Pair geometry used for C6: a single point at 8 um, basis window dn = 3 (C6 is R-independent).
const PAIR_FLAGS: &str = "--r-min 8 --r-max 8 --steps 1 --dn 3";
const PAIR_R_UM: f64 = 8.0;
const PAIR_DN: usize = 3;

/// One n row of a series table.
#[derive(Debug, Clone)]
pub struct SeriesRow {
    pub n: usize,
    pub cells: Vec<Cell>,
    /// `(quantity, reason)` for quantities fugu could not compute for this n.
    pub omitted: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
pub struct SeriesTable {
    /// `S1/2`, `1S0`, `S_F=1/2`, ...
    pub series: String,
    /// Intermediate state of the dipole column, `n/a` for hyperfine F-series.
    pub intermediate: String,
    pub rows: Vec<SeriesRow>,
}

/// One series to tabulate.
enum Kind {
    Alkali { l: usize, j: f64, inter: String, inter_t: (usize, usize, f64) },
    Even { l: usize, s: usize, j: f64, inter: String, inter_t: (usize, usize, usize, f64) },
    Hyperfine { f: f64 },
}

struct Spec {
    label: String,
    kind: Kind,
}

fn half(x: f64) -> String {
    let t = (2.0 * x).round() as i32;
    if t % 2 == 0 {
        format!("{}", t / 2)
    } else {
        format!("{t}/2")
    }
}

struct Row {
    n: usize,
    cells: Vec<Cell>,
    omitted: Vec<(String, String)>,
    series: String,
}

impl Row {
    fn new(series: &str, n: usize) -> Row {
        Row { n, cells: Vec::new(), omitted: Vec::new(), series: series.into() }
    }

    fn put(&mut self, q: &str, unit: &str, cmd: String, path: &str, r: Result<(f64, Option<f64>)>) {
        match r {
            Ok((v, u)) if v.is_finite() => self.cells.push(Cell {
                key: format!("rydberg.{}.{}.{q}", self.series, self.n),
                value: v,
                unc: u.filter(|x| x.is_finite()),
                unit: unit.into(),
                method: Method::SemiEmpirical,
                cmd,
                json_path: path.into(),
                reference: None,
                bracket: false,
            }),
            Ok(_) => self.omitted.push((q.into(), "non-finite result".into())),
            Err(e) => self.omitted.push((q.into(), e.to_string())),
        }
    }

    fn skip(&mut self, q: &str, why: &str) {
        self.omitted.push((q.into(), why.into()));
    }

    fn finish(self) -> SeriesRow {
        SeriesRow { n: self.n, cells: self.cells, omitted: self.omitted }
    }
}

fn alkali_label(n: usize, l: usize, j: f64) -> String {
    format!("{}{}{}/2", n, l_letter(l), (2.0 * j).round() as i32)
}

fn even_label(n: usize, l: usize, s: usize, j: f64) -> String {
    format!("{n}_{}{}{}", 2 * s + 1, l_letter(l), j.round() as i32)
}

fn alkali_row(
    atom: &AlkaliAtom,
    series: &str,
    l: usize,
    j: f64,
    inter: &str,
    inter_t: (usize, usize, f64),
    n: usize,
) -> SeriesRow {
    let sp = atom.data.species.clone();
    let lab = alkali_label(n, l, j);
    let mut row = Row::new(series, n);
    let lv = atom.level(n, l, j);
    let lu = alkali_level_unc(&atom.data, &lv);
    let lcmd = format!("fugu level {sp} {lab} --json");
    row.put(
        "binding_energy_cm",
        "cm-1",
        lcmd.clone(),
        "binding_energy_cm",
        Ok((lv.binding_energy_cm, Some(lu.binding_energy_cm_unc))),
    );
    row.put("quantum_defect", "", lcmd, "quantum_defect", Ok((lv.quantum_defect, None)));
    for (q, t) in [("tau_0k_us", 0.0), ("tau_300k_us", 300.0)] {
        let r = compute_lifetime(atom, n, l, j, t);
        let u = lifetime_unc(atom, n, l, &r);
        row.put(
            q,
            "us",
            format!("fugu lifetime {sp} {lab} --temp {t:.0} --json"),
            "tau_total_us",
            Ok((r.tau_total_us, Some(u.tau_total_us_unc))),
        );
    }
    let drv = compute_single_photon_drive(atom, inter_t, (n, l, j), "e1", None);
    let du = single_photon_drive_unc(atom, inter_t, (n, l, j), &drv);
    row.put(
        "reduced_e1_ea0",
        "e a0",
        format!("fugu transition {sp} {inter} {lab} --json"),
        "reduced_e1_ea0",
        Ok((drv.reduced_me_au, du.reduced_e1_ea0_unc)),
    );
    let pair = compute_pair_interaction_ext(&PairConfig {
        atom1: atom,
        state1: (n, l, j, j),
        atom2: atom,
        state2: (n, l, j, j),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: PAIR_R_UM,
        r_max_um: PAIR_R_UM,
        steps: 1,
        omega_mhz: 2.0,
        dn_cut: PAIR_DN,
    });
    let pu = alkali_pair_unc(l, &pair);
    row.put(
        "c6_ghz_um6",
        "GHz um6",
        format!("fugu pair {sp} {lab} {PAIR_FLAGS} --json"),
        "c6_ghz_um6",
        Ok((pair.c6_ghz_um6, Some(pu.c6_ghz_um6_unc))),
    );
    let pol = atom.polarizability(n, l, j, None, 0.0);
    let pol_u = polarizability_unc(n, &pol);
    row.put(
        "alpha_static_au",
        "a0^3",
        format!("fugu pol {sp} {lab} --wavelength 0 --json"),
        "alpha_scalar_au",
        Ok((pol.alpha_scalar_au, Some(pol_u.alpha_scalar_au_unc))),
    );
    row.finish()
}

#[allow(clippy::too_many_arguments)]
fn even_row(
    atom: &DivalentAtom,
    series: &str,
    l: usize,
    s: usize,
    j: f64,
    inter: &str,
    inter_t: (usize, usize, usize, f64),
    n: usize,
) -> SeriesRow {
    let sp = atom.data.species.clone();
    let lab = even_label(n, l, s, j);
    let mut row = Row::new(series, n);
    let lv = match atom.level(n, l, s, j) {
        Ok(lv) => lv,
        Err(e) => {
            for q in ["binding_energy_cm", "quantum_defect", "tau_0k_us", "tau_300k_us"] {
                row.skip(q, &format!("level unavailable: {e}"));
            }
            row.skip("reduced_e1_ea0", &format!("level unavailable: {e}"));
            row.skip("c6_ghz_um6", &format!("level unavailable: {e}"));
            row.skip("alpha_static_au", "divalent Rydberg polarizability unsupported");
            return row.finish();
        }
    };
    let lu = divalent_level_unc(&atom.data, &lv);
    let lcmd = format!("fugu level {sp} {lab} --json");
    row.put(
        "binding_energy_cm",
        "cm-1",
        lcmd.clone(),
        "binding_energy_cm",
        Ok((lv.binding_energy_cm, Some(lu.binding_energy_cm_unc))),
    );
    row.put("quantum_defect", "", lcmd, "quantum_defect", Ok((lv.quantum_defect, None)));
    for (q, t) in [("tau_0k_us", 0.0), ("tau_300k_us", 300.0)] {
        row.put(
            q,
            "us",
            format!("fugu lifetime {sp} {lab} --temp {t:.0} --json"),
            "tau_total_us",
            atom.compute_lifetime(n, l, s, j, t).map(|r| {
                let u = divalent_lifetime_unc(&r);
                (r.tau_total_us, Some(u.tau_total_us_unc))
            }),
        );
    }
    let dip = atom.level(inter_t.0, inter_t.1, inter_t.2, inter_t.3).map(|li| {
        let drv = atom.compute_single_photon_drive(&li, &lv, "e1", None);
        let u = divalent_single_photon_drive_unc(&atom.data, &li, &lv, &drv);
        (drv.reduced_me_au, u.reduced_e1_ea0_unc)
    });
    row.put(
        "reduced_e1_ea0",
        "e a0",
        format!("fugu transition {sp} {inter} {lab} --json"),
        "reduced_e1_ea0",
        dip,
    );
    let mut cfg =
        DivalentPairConfig::homonuclear((n, l, s, j, j), 0.0, 0.0, PAIR_R_UM, PAIR_R_UM, 1, 2.0);
    cfg.dn = PAIR_DN;
    row.put(
        "c6_ghz_um6",
        "GHz um6",
        format!("fugu pair {sp} {lab} {PAIR_FLAGS} --json"),
        "c6_ghz_um6",
        atom.compute_pair_interaction_ext(&cfg).map(|r| {
            let u = divalent_pair_ext_unc(&r, false);
            (r.c6_ghz_um6, Some(u.c6_ghz_um6_unc))
        }),
    );
    row.skip(
        "alpha_static_au",
        "fugu pol supports two-electron CI+RPA only for 1S0 and 3P0, not Rydberg states",
    );
    row.finish()
}

fn hyperfine_row(hf: &HyperfineMqdtAtom, series: &str, f: f64, n: usize) -> SeriesRow {
    let sp = hf.data.species.clone();
    let lab = format!("{n}_F{}", half(f));
    let mut row = Row::new(series, n);
    let lv = match hf.find_level(0, f, None, n) {
        Ok(lv) => lv,
        Err(e) => {
            for q in ["binding_energy_cm", "nu", "c6_ghz_um6"] {
                row.skip(q, &format!("level unavailable: {e}"));
            }
            return row.finish();
        }
    };
    let lu = hyperfine_level_unc(&lv);
    row.put(
        "binding_energy_cm",
        "cm-1",
        format!("fugu level {sp} {lab} --json"),
        "binding_energy_cm",
        Ok((lv.binding_energy_cm, Some(lu.binding_energy_cm_unc))),
    );
    // `n` is a root index of the F series, not a principal quantum number, so the row carries
    // the effective principal quantum number nu that `fugu level` prints, not a defect n - nu.
    row.put("nu", "", format!("fugu level {sp} {lab} --json"), "nu", Ok((lv.nu, None)));
    let mut cfg =
        HyperfinePairConfig::homonuclear(&lv, -lv.f, 0.0, 0.0, PAIR_R_UM, PAIR_R_UM, 1, 2.0);
    cfg.dn = PAIR_DN;
    row.put(
        "c6_ghz_um6",
        "GHz um6",
        format!("fugu pair {sp} {lab} {PAIR_FLAGS} --json"),
        "c6_ghz_um6",
        hf.compute_pair_interaction_ext(&cfg).map(|r| {
            let u = divalent_pair_ext_unc(&r, true);
            (r.c6_ghz_um6, Some(u.c6_ghz_um6_unc))
        }),
    );
    let why = "no hyperfine-resolved FJ lifetime, dipole or polarizability path in fugu";
    for q in ["tau_0k_us", "tau_300k_us", "reduced_e1_ea0", "alpha_static_au"] {
        row.skip(q, why);
    }
    row.finish()
}

fn alkali_specs(atom: &AlkaliAtom) -> Vec<Spec> {
    let states = level_set(atom);
    let lowest = |l: usize, j: f64| {
        states.iter().filter(|s| s.l == l && (s.j - j).abs() < 1e-9).min_by_key(|s| s.n)
    };
    let p32 = lowest(1, 1.5);
    let ground = lowest(0, 0.5);
    let mut out = Vec::new();
    for (l, j) in [(0usize, 0.5f64), (1, 1.5), (2, 2.5)] {
        let Some(i) = (if l == 1 { ground } else { p32 }) else { continue };
        out.push(Spec {
            label: format!("{}{}/2", l_letter(l), (2.0 * j).round() as i32),
            kind: Kind::Alkali { l, j, inter: i.label.clone(), inter_t: (i.n, i.l, i.j) },
        });
    }
    out
}

fn even_specs(atom: &DivalentAtom) -> Vec<Spec> {
    let n0 = atom.ground_n();
    [(0usize, 0usize, 0.0f64, 0usize), (0, 1, 1.0, 1), (2, 0, 2.0, 0)]
        .into_iter()
        .map(|(l, s, j, s_int)| Spec {
            label: format!("{}{}{}", 2 * s + 1, l_letter(l), j.round() as i32),
            kind: Kind::Even {
                l,
                s,
                j,
                inter: format!("{n0}_{}P1", 2 * s_int + 1),
                inter_t: (n0, 1, s_int, 1.0),
            },
        })
        .collect()
}

fn hyperfine_specs(data: &AtomData) -> Vec<Spec> {
    let i = data.nuclear_spin_i.value;
    let mut f = (i - 1.0).abs();
    let mut out = Vec::new();
    while f <= i + 1.0 + 1e-9 {
        out.push(Spec { label: format!("S_F={}", half(f)), kind: Kind::Hyperfine { f } });
        f += 1.0;
    }
    out
}

/// Rydberg series tables for one species, n = 30..=100 in steps of `n_step`.
///
/// Ions return an empty list. Per-n failures are recorded in the row's `omitted` list.
pub fn rydberg_series(
    data: &AtomData,
    cache: Option<&Path>,
    n_step: usize,
) -> Result<Vec<SeriesTable>> {
    ensure!(n_step >= 1, "n_step must be at least 1");
    if data.z_net > 1 {
        return Ok(Vec::new());
    }
    let ns: Vec<usize> = (N_MIN..=N_MAX).step_by(n_step).collect();

    #[allow(clippy::large_enum_variant)]
    enum Engine {
        Alkali(AlkaliAtom),
        Even(DivalentAtom),
        Hf(HyperfineMqdtAtom),
    }
    let (engine, specs) = if data.is_one_valence() {
        let atom = AlkaliAtom::new_with_cache(data.clone(), cache)?;
        let specs = alkali_specs(&atom);
        (Engine::Alkali(atom), specs)
    } else if data.nuclear_spin_i.value > 0.0 {
        (Engine::Hf(HyperfineMqdtAtom::new(data.clone())?), hyperfine_specs(data))
    } else {
        let atom = DivalentAtom::new(data.clone())?;
        let specs = even_specs(&atom);
        (Engine::Even(atom), specs)
    };

    let jobs: Vec<(usize, usize)> =
        (0..specs.len()).flat_map(|k| ns.iter().map(move |&n| (k, n))).collect();
    let rows: Vec<SeriesRow> = jobs
        .par_iter()
        .map(|&(k, n)| {
            let sp = &specs[k];
            match (&engine, &sp.kind) {
                (Engine::Alkali(a), Kind::Alkali { l, j, inter, inter_t }) => {
                    alkali_row(a, &sp.label, *l, *j, inter, *inter_t, n)
                }
                (Engine::Even(a), Kind::Even { l, s, j, inter, inter_t }) => {
                    even_row(a, &sp.label, *l, *s, *j, inter, *inter_t, n)
                }
                (Engine::Hf(h), Kind::Hyperfine { f }) => hyperfine_row(h, &sp.label, *f, n),
                _ => unreachable!("engine and series kind are built together"),
            }
        })
        .collect();

    let mut tables: Vec<SeriesTable> = specs
        .iter()
        .map(|sp| SeriesTable {
            series: sp.label.clone(),
            intermediate: match &sp.kind {
                Kind::Alkali { inter, .. } | Kind::Even { inter, .. } => inter.clone(),
                Kind::Hyperfine { .. } => "n/a".into(),
            },
            rows: Vec::new(),
        })
        .collect();
    for ((k, _), row) in jobs.iter().zip(rows) {
        tables[*k].rows.push(row);
    }
    tables.retain(|t| t.rows.iter().any(|r| !r.cells.is_empty()));
    Ok(tables)
}

/// The representative pair-interaction curve `(R [um], V [MHz])` of the existing catalog export:
/// 70S1/2 for alkalis, 60 1S0 for divalents. Empty when the species has none (ions, failures).
pub fn representative_pair_curve(data: &AtomData, cache: Option<&Path>) -> Vec<(f64, f64)> {
    let curve = || -> Result<Vec<(f64, f64)>> {
        if data.is_one_valence() {
            if data.z_net > 1 {
                bail!("ion");
            }
            let atom = AlkaliAtom::new_with_cache(data.clone(), cache)?;
            let r = compute_pair_interaction(&atom, 70, 0, 0.5, 0.5, 0.0, 3.5, 11.5, 13, 2.0, 5);
            Ok(r.curve.iter().map(|p| (p.r_um, p.energy_shift_mhz)).collect())
        } else {
            let atom = DivalentAtom::new(data.clone())?;
            let r = atom
                .compute_pair_interaction((60, 0, 0, 0.0, 0.0), 0.0, 0.0, 3.5, 11.5, 11, 2.0, 4)
                .map_err(|e| anyhow!("{e}"))?;
            Ok(r.curve.iter().map(|p| (p.r_um, p.energy_shift_mhz)).collect())
        }
    };
    curve()
        .unwrap_or_default()
        .into_iter()
        .filter(|(r, v)| r.is_finite() && v.is_finite())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fugu::core_df::default_cache_dir;

    fn run(species: &str, step: usize) -> Vec<SeriesTable> {
        let data = fugu::load_atom(species).unwrap();
        rydberg_series(&data, default_cache_dir().as_deref(), step).unwrap()
    }

    fn cell<'a>(t: &'a [SeriesTable], series: &str, n: usize, q: &str) -> &'a Cell {
        let tab = t.iter().find(|t| t.series == series).unwrap();
        let row = tab.rows.iter().find(|r| r.n == n).unwrap();
        row.cells
            .iter()
            .find(|c| c.key.ends_with(&format!(".{q}")))
            .unwrap_or_else(|| panic!("{q} missing for {series} {n}: omitted {:?}", row.omitted))
    }

    #[test]
    fn rb_70s_c6_matches_reference() {
        let t = run("87Rb", 10);
        let c = cell(&t, "S1/2", 70, "c6_ghz_um6");
        assert_eq!(c.key, "rydberg.S1/2.70.c6_ghz_um6");
        assert!((c.value / 862.6 - 1.0).abs() < 0.02, "{}", c.value);
        assert_eq!(c.method, Method::SemiEmpirical);
        assert!(c.unc.unwrap() > 0.0 && c.cmd.starts_with("fugu pair 87Rb 70S1/2"));
        assert_eq!(t.iter().find(|t| t.series == "S1/2").unwrap().intermediate, "5P3/2");
        assert_eq!(t.iter().find(|t| t.series == "P3/2").unwrap().intermediate, "5S1/2");
    }

    #[test]
    fn rb_step_5_yields_15_rows() {
        // Restricted to the cheap path: row count is independent of cell cost.
        let t = run("87Rb", 5);
        assert!(t.iter().all(|t| t.rows.len() == 15));
        assert_eq!(t[0].rows[0].n, 30);
        assert_eq!(t[0].rows[14].n, 100);
    }

    #[test]
    fn sr_1s0_60_binding_energy() {
        let t = run("88Sr", 10);
        let c = cell(&t, "1S0", 60, "binding_energy_cm");
        assert!((c.value - 34.0966).abs() < 0.01, "{}", c.value);
        let tab = t.iter().find(|t| t.series == "1S0").unwrap();
        assert_eq!(tab.intermediate, "5_1P1");
        let row = tab.rows.iter().find(|r| r.n == 60).unwrap();
        assert!(row.omitted.iter().any(|(q, _)| q == "alpha_static_au"));
        assert!(row.cells.iter().all(|c| c.method == Method::SemiEmpirical));
    }

    #[test]
    fn yb171_uses_f_series() {
        let t = run("171Yb", 35);
        assert!(!t.is_empty());
        assert!(t.iter().all(|t| t.series.contains("F=") && t.intermediate == "n/a"));
        let c = cell(&t, "S_F=1/2", 65, "c6_ghz_um6");
        assert!(c.cmd.contains("65_F1/2"));
        // The F-series `n` is a root index, so the row carries nu (printed by `fugu level`), not
        // a meaningless n - nu defect.
        let nu = cell(&t, "S_F=1/2", 65, "nu");
        assert_eq!(nu.json_path, "nu");
        assert!(nu.cmd.starts_with("fugu level 171Yb 65_F1/2"));
        assert!(nu.value > 20.0 && nu.value < 100.0);
        for tab in &t {
            for row in &tab.rows {
                assert!(row.cells.iter().all(|c| !c.key.ends_with(".quantum_defect")));
                assert!(row.omitted.iter().all(|(q, _)| q != "quantum_defect"));
            }
        }
    }

    #[test]
    fn ions_return_empty() {
        assert!(run("40Ca+", 10).is_empty());
    }

    #[test]
    fn pair_curve_is_nonempty_for_rb() {
        let data = fugu::load_atom("87Rb").unwrap();
        let c = representative_pair_curve(&data, default_cache_dir().as_deref());
        assert!(c.len() >= 10);
    }

    /// Wall-time probe: `cargo test --release -p fugu-cli --bin fugu rydberg_step1_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn rydberg_step1_timing() {
        for sp in ["87Rb", "88Sr", "171Yb", "138Ba"] {
            let t0 = std::time::Instant::now();
            let t = run(sp, 1);
            for tb in &t {
                let bad: Vec<_> = tb
                    .rows
                    .iter()
                    .filter(|r| {
                        r.omitted
                            .iter()
                            .any(|o| o.0 != "alpha_static_au" && !o.1.contains("hyperfine"))
                    })
                    .map(|r| (r.n, r.omitted[0].clone()))
                    .take(2)
                    .collect();
                eprintln!("  {sp} {} rows={} bad={bad:?}", tb.series, tb.rows.len());
            }
            let cells: usize = t.iter().flat_map(|t| &t.rows).map(|r| r.cells.len()).sum();
            let omit: Vec<_> = t
                .iter()
                .flat_map(|t| t.rows.iter().flat_map(|r| r.omitted.iter().map(|o| o.0.clone())))
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            eprintln!(
                "{sp}: {:.1}s tables={} cells={cells} omitted_kinds={omit:?}",
                t0.elapsed().as_secs_f64(),
                t.len()
            );
        }
    }
}
