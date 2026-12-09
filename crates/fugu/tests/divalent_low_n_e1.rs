//! Low-lying four-component CI amplitudes and their state assignments.
use fugu::{
    load_atom_file, solve_divalent_clock_4c, solve_low_n_e1, DcbConfig, DiracFockAtom,
    DivalentClock4cConfig, LowNE1Config, LowNE1Table, SigmaInfConfig, SigmaInfEngine,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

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

fn sr_levels() -> BTreeMap<String, f64> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../atoms/88Sr.json");
    load_atom_file(&path).unwrap().mqdt.unwrap().low_n_levels_cm
}

fn sr_table() -> &'static LowNE1Table {
    species_table("88Sr").unwrap()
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
        let start = Instant::now();
        let table = guarded_solve(z, mass, Some(&levels), &LowNE1Config::default());
        eprintln!(
            "{species} default table wall time including lock {:.3} s",
            start.elapsed().as_secs_f64()
        );
        table
    })
    .as_ref()
    .map_err(Clone::clone)
}

#[test]
fn sr_resonance_line_matches_clock_solver() {
    let d = sr_table().amplitude("5_1S0", "5_1P1").unwrap().abs();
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
fn sr_all_eleven_catalog_labels_are_identified_once() {
    let table = sr_table();
    let levels = sr_levels();
    let mut roots = BTreeSet::new();
    eprintln!("label J parity root e_ci_cm e_ref_cm dominant_l dominant_weight");
    for s in &table.states {
        if let Some(label) = &s.label {
            let reference = s.e_ref_cm.unwrap();
            assert_eq!(reference, levels[label]);
            assert!(roots.insert((s.j, s.parity, s.root)), "{label}");
            eprintln!(
                "{label} {} {} {} {:.6} {:.6} {:?} {:.9}",
                s.j, s.parity, s.root, s.e_ci_cm, reference, s.dominant_l, s.dominant_weight
            );
        }
    }
    assert_eq!(roots.len(), 11);
    for (label, ls) in [("6_3S1", (0, 0)), ("4_3D1", (0, 2))] {
        let s = table.state(label).unwrap();
        assert_eq!((s.j, s.parity, s.dominant_l), (1, 0, ls));
    }
    for (a, sa) in table.states.iter().enumerate() {
        for sb in &table.states[a + 1..] {
            let (Some(la), Some(lb)) = (&sa.label, &sb.label) else { continue };
            let d = table.amplitude(la, lb);
            let allowed = sa.parity != sb.parity && sa.j.abs_diff(sb.j) <= 1 && sa.j + sb.j > 0;
            assert_eq!(d.is_some(), allowed, "{la} {lb}");
            if let Some(d) = d {
                let phase = if sa.j == sb.j { 1.0 } else { -1.0 };
                assert_eq!(table.amplitude(lb, la), Some(phase * d));
                eprintln!("<{la} || D || {lb}> {d:+.10}");
            }
        }
    }
}

#[test]
fn identification_fails_loudly_on_a_wrong_energy() {
    let mut levels = sr_levels();
    *levels.get_mut("6_3S1").unwrap() = 24000.0;
    let err = guarded_solve(38, 88, Some(&levels), &LowNE1Config::default()).unwrap_err();
    eprintln!("Sr wrong-energy control: {err}");
    assert!(err.contains("state identification failed for 6_3S1"), "{err}");
}

#[test]
fn dressing_and_normalisation_matter() {
    let dressed = sr_table().amplitude("5_1S0", "5_1P1").unwrap().abs();
    let cfg = LowNE1Config { dress_rpa: false, brueckner_z_norm: false, ..Default::default() };
    let table = guarded_solve(38, 88, Some(&sr_levels()), &cfg).unwrap();
    let bare = table.amplitude("5_1S0", "5_1P1").unwrap().abs();
    let change = (bare / dressed - 1.0).abs();
    eprintln!("Sr dressed {dressed:.12}, bare {bare:.12}, relative change {change:.9}");
    assert!(change > 0.01);
}

#[test]
fn eigenvector_sign_convention_is_stable() {
    let first = &sr_table().amplitudes;
    let second = guarded_solve(38, 88, Some(&sr_levels()), &LowNE1Config::default()).unwrap();
    assert!(!first.is_empty());
    assert_eq!(first.len(), second.amplitudes.len());
    for (&(a, b, d), (aa, bb, dd)) in first.iter().zip(second.amplitudes) {
        assert_eq!((a, b, d.is_sign_negative()), (aa, bb, dd.is_sign_negative()));
    }
}

#[test]
fn open_core_species_are_rejected() {
    for (z, mass) in [(30, 64), (48, 114), (70, 174), (80, 202)] {
        let err = guarded_solve(z, mass, None, &LowNE1Config::default()).unwrap_err();
        assert_eq!(err, "open-core species are outside the validated domain of the low-n E1 table");
    }
}

#[test]
fn spread_is_none_unless_requested() {
    assert!(sr_table().basis_spread_rel.is_none());
}

fn check_triplet(d: [f64; 3], tolerance: f64) {
    let ratios = d.map(|amp| (amp / d[0]).powi(2));
    eprintln!("triplet amplitudes {d:.10?}, line strengths relative to J=0 {ratios:.10?}");
    for (ratio, expected) in ratios.into_iter().zip([1.0, 3.0, 5.0]) {
        assert!((ratio / expected - 1.0).abs() < tolerance, "{ratio} vs {expected}");
    }
}

#[test]
fn he_triplet_line_strengths_follow_2j_plus_1() {
    let cfg = LowNE1Config::default();
    let table = solve_low_n_e1(2, 4, None, &cfg).unwrap();
    assert!(table.states.iter().all(|s| s.label.is_none() && s.e_ref_cm.is_none()));
    for j in 0..=3 {
        for parity in 0..=1 {
            assert_eq!(
                table.states.iter().filter(|s| (s.j, s.parity) == (j, parity)).count(),
                cfg.n_roots_per_sector
            );
        }
    }
    let lowest = |j, parity| {
        table.states.iter().position(|s| (s.j, s.parity, s.root) == (j, parity, 0)).unwrap()
    };
    let s = lowest(1, 0);
    assert!(table.states[s].e_ci_cm > table.states[lowest(0, 0)].e_ci_cm);
    let d = [0, 1, 2].map(|j| {
        let p = lowest(j, 1);
        let &(_, _, dipole) = table
            .amplitudes
            .iter()
            .find(|&&(a, b, _)| (a, b) == (s, p) || (a, b) == (p, s))
            .unwrap();
        dipole
    });
    eprint!("He ");
    check_triplet(d, 1e-3);
}

#[test]
fn sr_triplet_branching_is_near_statistical() {
    let d = ["5_3P0", "5_3P1", "5_3P2"].map(|p| sr_table().amplitude(p, "6_3S1").unwrap());
    eprint!("Sr ");
    check_triplet(d, 0.05);
}

#[test]
fn requested_spread_compares_labelled_magnitudes_in_two_bases() {
    // Use computed He energies to identify the triplet lines in this bookkeeping test.
    let cfg = LowNE1Config {
        l_max: 1,
        n_roots_per_sector: 1,
        estimate_spread: true,
        ..LowNE1Config::default()
    };
    let spectrum = solve_low_n_e1(2, 4, None, &cfg).unwrap();
    let mut levels = BTreeMap::new();
    for (label, j, parity) in [("2_3S1", 1, 0), ("2_3P0", 0, 1), ("2_3P2", 2, 1)] {
        let state = spectrum.states.iter().find(|s| (s.j, s.parity) == (j, parity)).unwrap();
        levels.insert(label.to_owned(), state.e_ci_cm);
    }
    let first = solve_low_n_e1(2, 4, Some(&levels), &cfg).unwrap();
    let larger = LowNE1Config {
        r_max: 34.0,
        n_spans: 44,
        n_orb_per_kappa: 14,
        estimate_spread: false,
        ..cfg
    };
    let second = solve_low_n_e1(2, 4, Some(&levels), &larger).unwrap();
    let largest = ["2_3P0", "2_3P2"]
        .into_iter()
        .map(|label| {
            let a = first.amplitude("2_3S1", label).unwrap();
            let b = second.amplitude("2_3S1", label).unwrap();
            ((a.abs() - b.abs()) / b.abs()).abs()
        })
        .fold(0.0, f64::max);
    assert!(largest > 0.0);
    assert!((first.basis_spread_rel.unwrap() - largest).abs() < 1e-12);
}

#[test]
fn transition_rpa_changes_sr_resonance_by_less_than_two_percent() {
    let cfg = LowNE1Config::default();
    assert!(!cfg.rpa_at_transition);
    let static_table = sr_table();
    let d0 = static_table.amplitude("5_1S0", "5_1P1").unwrap();
    // The default (static) table is unchanged by the new flag. Bit-exact equality is not
    // reproducible across thread schedules, so compare at 1e-9.
    assert!((d0 / 5.255570250450672 - 1.0).abs() < 1e-9, "static amplitude {d0}");
    let cfg = LowNE1Config { rpa_at_transition: true, ..cfg };
    let table = guarded_solve(38, 88, Some(&sr_levels()), &cfg).unwrap();
    let dw = table.amplitude("5_1S0", "5_1P1").unwrap();
    let change = (dw.abs() / d0.abs() - 1.0).abs();
    eprintln!("Sr static {d0:.16} transition {dw:.16} relative change {change:.12}");
    assert!(change > 0.0 && change < 0.02, "relative change {change}");
}

#[derive(serde::Deserialize)]
struct RefereeRow {
    id: String,
    species: String,
    reference: serde_json::Value,
    gate_rel: Option<f64>,
}

fn referee_rows() -> Vec<RefereeRow> {
    serde_json::from_str(include_str!("../../../benchmarks/divalent_low_n_e1_referee.json"))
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
fn referee_resonance_lines_mg_ca_sr_ba() {
    check_referee(&referee_rows(), &["mg_1s0_1p1", "ca_1s0_1p1", "sr_1s0_1p1", "ba_1s0_1p1"]);
}

#[test]
fn referee_sr_intercombination_line() {
    check_referee(&referee_rows(), &["sr_1s0_3p1"]);
}

#[test]
fn referee_sr_3s1_lifetime() {
    check_referee(&referee_rows(), &["sr_3s1_tau"]);
}

#[test]
fn referee_report_only_rows_are_finite() {
    let rows = referee_rows();
    let ids =
        rows.iter().filter(|r| r.gate_rel.is_none()).map(|r| r.id.as_str()).collect::<Vec<_>>();
    assert_eq!(ids.len(), 7);
    check_referee(&rows, &ids);
}

#[test]
fn catalog_rates_use_measured_order_and_splitting() {
    // Reverse the CI ordering, then double only the measured splitting.
    let mut t = sr_table().clone();
    t.states.retain(|s| matches!(s.label.as_deref(), Some("5_1S0" | "5_1P1")));
    t.amplitudes = vec![(0, 1, -1.0)];
    t.states[0].e_ref_cm = Some(20.0);
    t.states[1].e_ref_cm = Some(10.0);
    let rates = t.catalog_rates();
    assert_eq!(rates.len(), 1);
    let r = &rates[0];
    assert_eq!((r.upper, r.lower, r.omega_source), ("5_1S0", "5_1P1", "catalog"));
    use fugu::constants::{C_AU, HA_TO_CM, TIME_AU_S};
    let expected = 4.0 * (10.0 / (HA_TO_CM * C_AU)).powi(3) / (3.0 * TIME_AU_S);
    assert!((r.a_s_inv / expected - 1.0).abs() < 1e-14);
    let first_rate = r.a_s_inv;
    t.states[0].e_ref_cm = Some(30.0);
    assert_eq!(t.catalog_rates()[0].a_s_inv, first_rate * 8.0);
}
