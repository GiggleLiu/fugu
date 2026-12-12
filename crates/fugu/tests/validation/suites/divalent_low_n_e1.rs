use fugu::{
    load_atom_file, solve_divalent_clock_4c, solve_low_n_e1, DcbConfig, DiracFockAtom,
    DivalentClock4cConfig, LowNE1Config, LowNE1Table, SigmaInfConfig, SigmaInfEngine,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

static HEAVY: Mutex<()> = Mutex::new(());

fn guarded_solve(
    z: u32,
    mass: u32,
    levels: Option<&BTreeMap<String, f64>>,
    cfg: &LowNE1Config,
) -> Result<LowNE1Table, String> {
    let _guard = HEAVY.lock().unwrap();
    solve_low_n_e1(z, mass, levels, cfg)
}

fn species_table(species: &str) -> Result<&'static LowNE1Table, String> {
    type Slot = OnceLock<Result<LowNE1Table, String>>;
    static MG: Slot = Slot::new();
    static CA: Slot = Slot::new();
    static SR: Slot = Slot::new();
    static BA: Slot = Slot::new();
    let (slot, z, mass) = match species {
        "24Mg" => (&MG, 12, 24),
        "40Ca" => (&CA, 20, 40),
        "88Sr" => (&SR, 38, 88),
        "138Ba" => (&BA, 56, 138),
        _ => panic!("unexpected referee species {species}"),
    };
    slot.get_or_init(|| {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("../../atoms/{species}.json"));
        let levels = load_atom_file(&path).unwrap().mqdt.unwrap().low_n_levels_cm;
        guarded_solve(z, mass, Some(&levels), &LowNE1Config::default())
    })
    .as_ref()
    .map_err(Clone::clone)
}

#[derive(serde::Deserialize)]
struct RefereeRow {
    id: String,
    species: String,
    reference: serde_json::Value,
    gate_rel: Option<f64>,
}

fn referee_rows() -> Vec<RefereeRow> {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/divalent_low_n_e1_referee.json"
    )))
    .unwrap()
}

fn referee_values(row: &RefereeRow, t: &LowNE1Table) -> Vec<f64> {
    if row.id.contains("_1s0_") {
        let ground =
            t.states.iter().find(|s| s.e_ref_cm == Some(0.0)).unwrap().label.as_ref().unwrap();
        let n = ground.split_once('_').unwrap().0;
        let term = match row.id.rsplit('_').next().unwrap() {
            "1p1" => "1P1",
            "3p1" => "3P1",
            _ => panic!("unknown referee line {}", row.id),
        };
        return vec![t.amplitude(ground, &format!("{n}_{term}")).unwrap().abs()];
    }
    let rates = t.catalog_rates();
    let total = |upper| rates.iter().filter(|r| r.upper == upper).map(|r| r.a_s_inv).sum::<f64>();
    let rate =
        |upper, lower| rates.iter().find(|r| r.upper == upper && r.lower == lower).unwrap().a_s_inv;
    match row.id.as_str() {
        "sr_3s1_tau" => vec![1e9 / total("6_3S1")],
        "sr_3s1_beta" => {
            ["5_3P0", "5_3P1", "5_3P2"].map(|p| rate("6_3S1", p) / total("6_3S1")).to_vec()
        }
        "sr_1d2_tau" => vec![1e6 / total("4_1D2")],
        "sr_1p1_1d2" => vec![rate("5_1P1", "4_1D2")],
        "sr_1d2_beta" => vec![rate("4_1D2", "5_3P2") / total("4_1D2")],
        _ => panic!("unknown referee row {}", row.id),
    }
}

fn check_referee(rows: &[RefereeRow], ids: &[&str]) {
    let mut failures = Vec::new();
    for &id in ids {
        let row = rows.iter().find(|r| r.id == id).unwrap();
        match species_table(&row.species) {
            Ok(t) => {
                let values = referee_values(row, t);
                eprintln!("{id} = {values:?}");
                for v in values {
                    if !(v.is_finite() && v > 0.0) {
                        failures.push(format!("{id}: invalid value {v}"));
                    }
                    if let Some(gate) = row.gate_rel {
                        let reference = row.reference.as_f64().unwrap();
                        let dev = v / reference - 1.0;
                        eprintln!("{id} relative deviation {dev:+.9} gate {gate}");
                        if dev.abs() > gate {
                            failures.push(format!("{id}: {v}, deviation {dev:+.9}, gate {gate}"));
                        }
                    }
                }
            }
            Err(error) => failures.push(format!("{id}: {error}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn test_resonance_lines_mg_ca_sr_ba() {
    check_referee(&referee_rows(), &["mg_1s0_1p1", "ca_1s0_1p1", "sr_1s0_1p1", "ba_1s0_1p1"]);
}

#[test]
fn test_sr_intercombination_line() {
    check_referee(&referee_rows(), &["sr_1s0_3p1"]);
}

#[test]
fn test_report_only_rows_are_finite() {
    let rows = referee_rows();
    let ids =
        rows.iter().filter(|r| r.gate_rel.is_none()).map(|r| r.id.as_str()).collect::<Vec<_>>();
    assert_eq!(ids.len(), 7);
    check_referee(&rows, &ids);
}

#[test]
#[ignore = "recomputes the full Sr spectrum with the separate clock solver"]
fn test_sr_resonance_line_matches_clock_solver() {
    let d = species_table("88Sr").unwrap().amplitude("5_1S0", "5_1P1").unwrap().abs();
    // Independent oracle: reproduce the --divalent-clock DF, Sigma and CI inputs.
    let _guard = HEAVY.lock().unwrap();
    let mut cfg = DcbConfig::standard(38, Some(88), 2);
    cfg.r_max = 26.0;
    cfg.n_spans = 36;
    cfg.order_k = 8;
    cfg.n_gauss = 9;
    cfg.l_max = 6;
    let df = DiracFockAtom::solve(cfg);
    let sigma = SigmaInfConfig {
        l_max: 6,
        n_virt_per_kappa: 30,
        n_omega: 14,
        core_min_energy_au: Some(-80.0),
        kernel_rank_tol: 1.0e-10,
        n_brueckner_orbs: 16,
        extrapolate_l_max: true,
        ..Default::default()
    };
    let eng = SigmaInfEngine::build(&df, sigma);
    let r = solve_divalent_clock_4c(
        &df,
        &eng,
        &DivalentClock4cConfig { compute_magic: false, ..Default::default() },
    );
    eprintln!("Sr resonance |d| {d:.12}, clock {:.12}", r.d_1s0_1p1_au);
    assert!((d - r.d_1s0_1p1_au).abs() < 1e-6);
}

#[test]
#[ignore = "recomputes the full Sr CI table with frequency-dependent RPA"]
fn test_transition_rpa_changes_sr_resonance_by_less_than_two_percent() {
    let cfg = LowNE1Config::default();
    assert!(!cfg.rpa_at_transition);
    let static_table = species_table("88Sr").unwrap();
    let d0 = static_table.amplitude("5_1S0", "5_1P1").unwrap();
    let cfg = LowNE1Config { rpa_at_transition: true, ..cfg };
    let levels =
        static_table.states.iter().filter_map(|s| Some((s.label.clone()?, s.e_ref_cm?))).collect();
    let table = guarded_solve(38, 88, Some(&levels), &cfg).unwrap();
    let dw = table.amplitude("5_1S0", "5_1P1").unwrap();
    let change = (dw.abs() / d0.abs() - 1.0).abs();
    eprintln!("Sr static {d0:.16} transition {dw:.16} relative change {change:.12}");
    assert!(change > 0.0 && change < 0.02, "relative change {change}");
}
