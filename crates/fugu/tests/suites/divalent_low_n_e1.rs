use fugu::{solve_low_n_e1, LowNE1Config, LowNE1Table, LowNState};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

pub(super) fn helium_config() -> LowNE1Config {
    LowNE1Config {
        r_max: 16.0,
        n_spans: 12,
        l_max: 2,
        n_orb_per_kappa: 3,
        n_roots_per_sector: 2,
        ..Default::default()
    }
}

fn helium() -> &'static LowNE1Table {
    static TABLE: OnceLock<LowNE1Table> = OnceLock::new();
    TABLE.get_or_init(|| solve_low_n_e1(2, 4, None, &helium_config()).unwrap())
}

fn energies(table: &LowNE1Table, labels: &[(&str, usize, usize)]) -> BTreeMap<String, f64> {
    labels
        .iter()
        .map(|&(label, j, parity)| {
            let state = table.states.iter().find(|s| (s.j, s.parity) == (j, parity)).unwrap();
            (label.to_owned(), state.e_ci_cm)
        })
        .collect()
}

fn check_triplet(d: [f64; 3], tolerance: f64) {
    let ratios = d.map(|amp| (amp / d[0]).powi(2));
    eprintln!("triplet amplitudes {d:.10?}, line strengths relative to J=0 {ratios:.10?}");
    for (ratio, expected) in ratios.into_iter().zip([1.0, 3.0, 5.0]) {
        assert!((ratio / expected - 1.0).abs() < tolerance, "{ratio} vs {expected}");
    }
}

#[test]
fn test_catalog_labels_are_identified_once() {
    let labels = [
        ("1_1S0", 0, 0, 0),
        ("2_1S0", 0, 0, 1),
        ("2_3S1", 1, 0, 0),
        ("2_3P0", 0, 1, 0),
        ("2_3P1", 1, 1, 0),
        ("2_3P2", 2, 1, 0),
    ];
    let levels = labels
        .map(|(label, j, parity, root)| {
            let state = helium()
                .states
                .iter()
                .find(|s| (s.j, s.parity, s.root) == (j, parity, root))
                .unwrap();
            (label.to_owned(), state.e_ci_cm)
        })
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let table = solve_low_n_e1(2, 4, Some(&levels), &helium_config()).unwrap();
    let mut roots = BTreeSet::new();
    for (label, j, parity, root) in labels {
        let state = table.state(label).unwrap();
        assert_eq!((state.j, state.parity, state.root), (j, parity, root));
        assert_eq!(state.e_ref_cm, Some(levels[label]));
        assert!(roots.insert((state.j, state.parity, state.root)), "{label}");
    }
    assert_eq!(table.state("2_3S1").unwrap().dominant_l, (0, 0));
    assert_eq!(table.states.len(), levels.len());
    for (a, sa) in table.states.iter().enumerate() {
        for sb in &table.states[a + 1..] {
            let (la, lb) = (sa.label.as_deref().unwrap(), sb.label.as_deref().unwrap());
            let d = table.amplitude(la, lb);
            let allowed = sa.parity != sb.parity && sa.j.abs_diff(sb.j) <= 1 && sa.j + sb.j > 0;
            assert_eq!(d.is_some(), allowed, "{la} {lb}");
            if let Some(d) = d {
                let phase = if sa.j == sb.j { 1.0 } else { -1.0 };
                assert_eq!(table.amplitude(lb, la), Some(phase * d));
            }
        }
    }
}

#[test]
fn test_identification_fails_loudly_on_a_wrong_energy() {
    let cfg = LowNE1Config { n_roots_per_sector: 1, ..helium_config() };
    let mut levels = energies(helium(), &[("2_3S1", 1, 0)]);
    *levels.get_mut("2_3S1").unwrap() += cfg.id_tolerance_cm + 1.0;
    let err = solve_low_n_e1(2, 4, Some(&levels), &cfg).unwrap_err();
    assert!(err.contains("state identification failed for 2_3S1: nearest DEA root"), "{err}");
}

#[test]
fn test_hole_self_energy_shifts_resonance_dipole() {
    // Compact Sr basis retains the 4p core shell so the (4p2h) IP hole self-energy
    // produces a clear nonzero shift on both the 5s5p excitation energy and dipole.
    let bare_cfg = LowNE1Config {
        r_max: 24.0,
        n_spans: 10,
        l_max: 1,
        n_orb_per_kappa: 2,
        n_roots_per_sector: 2,
        occ_threshold: None,
        core_min_energy_au: -1.6,
        include_hole_self_energy: false,
        ..LowNE1Config::default()
    };
    let dressed_cfg = LowNE1Config { include_hole_self_energy: true, ..bare_cfg.clone() };
    let resonance = |config| {
        let table = solve_low_n_e1(38, 88, None, config).unwrap();
        let index = |j, parity, root| {
            table.states.iter().position(|s| (s.j, s.parity, s.root) == (j, parity, root)).unwrap()
        };
        let (ground, odd) = (index(0, 0, 0), index(1, 1, 1));
        let d = table.amplitudes.iter().find(|&&(i, j, _)| (i, j) == (ground, odd)).unwrap().2;
        (table.states[odd].e_ci_cm, d)
    };
    let (e_bare, d_bare) = resonance(&bare_cfg);
    let (e_dressed, d_dressed) = resonance(&dressed_cfg);
    let de = (e_dressed - e_bare).abs();
    let dd = (d_bare.abs() / d_dressed.abs() - 1.0).abs();
    assert!(
        de > 0.1 && dd > 1e-4,
        "Sr bare (E={e_bare:.2}, d={d_bare:.12}), dressed (E={e_dressed:.2}, d={d_dressed:.12}), dE={de:.3}, dd={dd:.9}"
    );
}

#[test]
fn test_excited_energies_are_independent_of_ground_catalog_label() {
    let cfg = LowNE1Config {
        r_max: 24.0,
        n_spans: 10,
        l_max: 1,
        n_orb_per_kappa: 2,
        n_roots_per_sector: 2,
        occ_threshold: None,
        core_min_energy_au: -1.6,
        include_hole_self_energy: true,
        id_tolerance_cm: 2000.0,
        ..LowNE1Config::default()
    };
    let bare = solve_low_n_e1(38, 88, None, &cfg).unwrap();
    let p1 = bare.states.iter().find(|s| (s.j, s.parity, s.root) == (1, 1, 1)).unwrap().e_ci_cm;

    let with_ground = BTreeMap::from([("5_1S0".into(), 0.0), ("5_1P1".into(), p1)]);
    let without_ground = BTreeMap::from([("5_1P1".into(), p1)]);

    let t_with = solve_low_n_e1(38, 88, Some(&with_ground), &cfg).unwrap();
    let t_without = solve_low_n_e1(38, 88, Some(&without_ground), &cfg).unwrap();
    let e_with = t_with.state("5_1P1").unwrap().e_ci_cm;
    let e_without = t_without.state("5_1P1").unwrap().e_ci_cm;
    // The solver converges self-consistent roots to `1e-7 Ha` (~`2.2e-2 cm^-1`), so comparing
    // `nr0 = 2` (with ground label) vs `nr0 = 1` (without) can differ at the `~1e-5 cm^-1` level.
    assert!(
        (e_with - e_without).abs() < 1e-4,
        "ground convergence must not depend on ground label in catalog: with={e_with:.9} without={e_without:.9}"
    );
    assert_eq!(t_with.method(), fugu::Method::DeaEomCcsd);
    assert_eq!(helium().method(), fugu::Method::DcbCi);

    // At `n_roots_per_sector = 1` (plus 1 guard root), targeting a state whose energy sits at the
    // upper boundary of the 2-root prefix leaves the identification window open and must fail
    // loudly instead of accepting an uncertified assignment.
    let tight_cfg = LowNE1Config { n_roots_per_sector: 1, ..cfg };
    let open_window = BTreeMap::from([("5_1P1".into(), p1)]);
    let err = solve_low_n_e1(38, 88, Some(&open_window), &tight_cfg).unwrap_err();
    assert!(
        err.contains("n_roots_per_sector"),
        "expected root-cap identification error, got: {err}"
    );
}

#[test]
fn test_coreless_he_rejects_open_window_at_root_cap() {
    // The coreless He solver must apply the same open-window certification at the root cap:
    // targeting `2_1P1` (root #1 in J=1 odd) with `n_roots_per_sector = 1` (plus 1 guard root)
    // leaves the identification window open at `k_keep = 2 < evals.len()` and must fail loudly.
    let tight_he = LowNE1Config { n_roots_per_sector: 1, ..helium_config() };
    let e_2_1p1 =
        helium().states.iter().find(|s| (s.j, s.parity, s.root) == (1, 1, 1)).unwrap().e_ci_cm;
    let he_open = BTreeMap::from([("2_1P1".into(), e_2_1p1)]);
    let he_err = solve_low_n_e1(2, 4, Some(&he_open), &tight_he).unwrap_err();
    assert!(
        he_err.contains("n_roots_per_sector"),
        "expected coreless He root-cap identification error, got: {he_err}"
    );
}

#[test]
fn test_invalid_fno_threshold_is_rejected_before_cache_lookup() {
    let dir =
        std::env::temp_dir().join(format!("fugu-invalid-fno-threshold-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let cfg_none = LowNE1Config { occ_threshold: None, ..helium_config() };
    let cached = fugu::solve_low_n_e1_cached(2, 4, None, &cfg_none, Some(&dir)).unwrap();
    assert_eq!(cached.method(), fugu::Method::DcbCi);

    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-6] {
        let bad_cfg = LowNE1Config { occ_threshold: Some(bad), ..cfg_none.clone() };
        assert!(
            solve_low_n_e1(2, 4, None, &bad_cfg).is_err(),
            "solve_low_n_e1 must reject occ_threshold={bad:?}"
        );
        assert!(
            fugu::solve_low_n_e1_cached(2, 4, None, &bad_cfg, Some(&dir)).is_err(),
            "solve_low_n_e1_cached must reject occ_threshold={bad:?} before cache lookup"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn test_unsupported_species_are_rejected() {
    for (z, mass) in [(30, 64), (48, 114), (80, 202)] {
        let err = solve_low_n_e1(z, mass, None, &LowNE1Config::default()).unwrap_err();
        assert_eq!(err, format!("Z={z} is outside the validated domain of the low-n E1 table"));
    }
}

#[test]
fn test_he_triplet_line_strengths_follow_2j_plus_1() {
    let cfg = helium_config();
    let table = helium();
    assert!(table.states.iter().all(|s| s.label.is_none() && s.e_ref_cm.is_none()));
    // Uncatalogued coreless He tables must retain only bound roots below the ~198,310 cm^-1
    // first ionization threshold (excluding >500,000 cm^-1 doubly-excited continuum pseudostates).
    assert!(
        table.states.iter().all(|s| s.e_ci_cm < 200_000.0),
        "unbound continuum He root retained: {:?}",
        table.states.iter().map(|s| (s.j, s.parity, s.e_ci_cm)).collect::<Vec<_>>()
    );
    for j in 0..=3 {
        for parity in 0..=1 {
            let count = table.states.iter().filter(|s| (s.j, s.parity) == (j, parity)).count();
            assert!(count <= cfg.n_roots_per_sector, "J={j} parity={parity} count={count}");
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
fn test_requested_spread_compares_labelled_magnitudes_in_two_bases() {
    // Use computed He energies to identify the triplet lines in this bookkeeping test.
    let cfg = LowNE1Config {
        r_max: 24.0,
        n_spans: 18,
        l_max: 1,
        n_orb_per_kappa: 6,
        n_roots_per_sector: 1,
        estimate_spread: true,
        ..LowNE1Config::default()
    };
    let spectrum = solve_low_n_e1(2, 4, None, &cfg).unwrap();
    let levels = energies(&spectrum, &[("2_3S1", 1, 0), ("2_3P0", 0, 1), ("2_3P2", 2, 1)]);
    let first = solve_low_n_e1(2, 4, Some(&levels), &cfg).unwrap();
    let larger = LowNE1Config {
        r_max: 44.0,
        n_spans: 24,
        n_orb_per_kappa: 7,
        estimate_spread: false,
        ..cfg
    };
    let second = solve_low_n_e1(2, 4, Some(&levels), &larger).unwrap();
    assert!(second.basis_spread_rel.is_none());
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
fn test_catalog_rates_use_measured_order_and_splitting() {
    // The two-state fixture reverses the CI ordering in the measured energies.
    let state = |label: &str, parity, e_ci_cm, e_ref_cm| LowNState {
        label: Some(label.to_owned()),
        j: parity,
        parity,
        root: 0,
        e_ci_cm,
        e_ref_cm: Some(e_ref_cm),
        dominant_l: (0, parity),
        dominant_weight: 1.0,
        g_j: None,
    };
    let mut t = LowNE1Table {
        z: 38,
        mass_number: 88,
        method: fugu::Method::DeaEomCcsd,
        config: LowNE1Config::default(),
        states: vec![state("5_1S0", 0, 10.0, 20.0), state("5_1P1", 1, 20.0, 10.0)],
        amplitudes: vec![(0, 1, -1.0)],
        e2_amplitudes: Vec::new(),
        m1_amplitudes: Vec::new(),
        clock_quench_couplings: Vec::new(),
        basis_spread_rel: None,
    };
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
