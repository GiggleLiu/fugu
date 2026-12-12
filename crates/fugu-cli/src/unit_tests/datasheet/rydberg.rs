use super::*;
use fugu::core_df::default_cache_dir;

fn run(species: &str, step: usize) -> Vec<SeriesTable> {
    let data = fugu::load_atom(species).unwrap();
    rydberg_series(&data, default_cache_dir().as_deref(), step).unwrap()
}

fn cell<'a>(row: &'a SeriesRow, q: &str) -> &'a Cell {
    row.cells
        .iter()
        .find(|c| c.key.ends_with(&format!(".{q}")))
        .unwrap_or_else(|| panic!("{q} missing at n={}: omitted {:?}", row.n, row.omitted))
}

#[test]
fn test_alkali_c6_cell_reports_method_and_command() {
    let mut data = fugu::load_atom("1H").unwrap();
    let rmu = data.r_mu_cm.value;
    data.quantum_defects.as_mut().unwrap().low_n_anchors = [
        ("1S1/2".into(), (rmu, "Coulomb test anchor".into())),
        ("2P3/2".into(), (rmu / 4.0, "Coulomb test anchor".into())),
    ]
    .into();
    let tables = rydberg_series(&data, None, 71).unwrap();
    let series = |label| tables.iter().find(|table| table.series == label).unwrap();
    let s = series("S1/2");
    assert_eq!(s.intermediate, "2P3/2");
    assert_eq!(series("P3/2").intermediate, "1S1/2");
    let row = &s.rows[0];
    let c = cell(row, "c6_ghz_um6");
    assert_eq!(c.key, "rydberg.S1/2.30.c6_ghz_um6");
    assert_eq!(c.method, Method::SemiEmpirical);
    assert!(c.unc.unwrap() > 0.0);
    assert_eq!(c.cmd, "fugu pair 1H 30S1/2 --r-min 8 --r-max 8 --steps 1 --dn 3 --json");
    assert_eq!(c.json_path, "c6_ghz_um6");
}

fn sr_with_one_rydberg_level(n: usize) -> AtomData {
    let mut data = fugu::load_atom("88Sr").unwrap();
    let mqdt = data.mqdt.as_mut().unwrap();
    mqdt.single_series.clear();
    mqdt.coupled_d2 = None;
    mqdt.low_n_levels_cm = [(format!("{n}_1S0"), data.ip_cm.value - 100.0)].into();
    data
}

#[test]
fn test_step_5_yields_15_rows_with_incomplete_levels() {
    // Only one bound S state has values. All other rows exercise level omissions.
    let data = sr_with_one_rydberg_level(30);
    let tables = rydberg_series(&data, None, 5).unwrap();
    assert_eq!(tables.len(), 1);
    let rows = &tables[0].rows;
    assert_eq!(
        rows.iter().map(|row| row.n).collect::<Vec<_>>(),
        (30..=100).step_by(5).collect::<Vec<_>>()
    );
    assert!(rows[0].cells.iter().any(|cell| cell.key.ends_with(".binding_energy_cm")));
    assert!(rows[1..].iter().all(|row| row.cells.is_empty() && !row.omitted.is_empty()));
}

#[test]
fn test_sr_1s0_60_row_reports_method_and_omits_polarizability() {
    let tables = rydberg_series(&sr_with_one_rydberg_level(60), None, 30).unwrap();
    let table = tables.iter().find(|table| table.series == "1S0").unwrap();
    assert_eq!(table.intermediate, "5_1P1");
    let row = table.rows.iter().find(|row| row.n == 60).unwrap();
    assert_eq!(cell(row, "binding_energy_cm").json_path, "binding_energy_cm");
    assert!(row.omitted.iter().any(|(q, _)| q == "alpha_static_au"));
    assert!(row.cells.iter().all(|c| c.method == Method::SemiEmpirical));
}

#[test]
fn test_yb171_uses_f_series() {
    let t = run("171Yb", 71);
    assert!(!t.is_empty());
    assert!(t.iter().all(|t| t.series.contains("F=") && t.intermediate == "n/a"));
    let s = t.iter().find(|table| table.series == "S_F=1/2").unwrap();
    let row = &s.rows[0];
    let c = cell(row, "c6_ghz_um6");
    assert!(c.cmd.contains("30_F1/2"));
    // The F-series `n` is a root index, so the row carries nu (printed by `fugu level`), not
    // a meaningless n - nu defect.
    let nu = cell(row, "nu");
    assert_eq!(nu.json_path, "nu");
    assert!(nu.cmd.starts_with("fugu level 171Yb 30_F1/2"));
    assert!(nu.value > 20.0 && nu.value < 100.0);
    for row in t.iter().flat_map(|tab| &tab.rows) {
        assert!(row.cells.iter().all(|c| !c.key.ends_with(".quantum_defect")));
        assert!(row.omitted.iter().all(|(q, _)| q != "quantum_defect"));
    }
}

#[test]
fn test_ions_return_empty() {
    assert!(run("40Ca+", 10).is_empty());
}

#[test]
fn test_representative_pair_curve_is_nonempty() {
    let data = fugu::load_atom("1H").unwrap();
    let c = representative_pair_curve(&data, None);
    assert!(c.len() >= 10);
}
