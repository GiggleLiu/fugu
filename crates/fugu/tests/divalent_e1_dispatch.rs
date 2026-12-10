use fugu::{
    list_atoms, load_atom, low_n_e1_supported, solve_low_n_e1_cached, DivalentAtom, DivalentLevel,
    E1Source, LowNE1Config, StateSpec,
};
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;

fn cache_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("divalent-e1-dispatch-{}", std::process::id()))
}

fn sr() -> &'static DivalentAtom {
    static ATOM: OnceLock<DivalentAtom> = OnceLock::new();
    ATOM.get_or_init(|| {
        DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap().with_cache_dir(Some(cache_dir()))
    })
}

fn level(atom: &DivalentAtom, name: &str) -> DivalentLevel {
    let state = StateSpec::parse(name).unwrap();
    atom.level(state.n, state.l, state.s as usize, state.j).unwrap()
}

fn source(atom: &DivalentAtom, a: &str, b: &str) -> E1Source {
    atom.e1_source(&level(atom, a), &level(atom, b))
}

fn amplitude(atom: &DivalentAtom, a: &str, b: &str) -> f64 {
    atom.reduced_e1(&level(atom, a), &level(atom, b))
}

fn within_three_sigma(id: &str, value: f64) {
    static DATABASE: OnceLock<Value> = OnceLock::new();
    let database = DATABASE.get_or_init(|| {
        serde_json::from_str(include_str!("../../../benchmarks/ground_truth/Sr.json")).unwrap()
    });
    let row = database["rows"].as_array().unwrap().iter().find(|row| row["id"] == id).unwrap();
    let measured = row["value"].as_f64().unwrap();
    let sigma = row["sigma"].as_f64().unwrap();
    assert!((value - measured).abs() <= 3.0 * sigma, "{id}: {value} vs {measured} (sigma {sigma})");
}

#[test]
fn sr_sources() {
    for (a, b, expected) in [
        ("5_3P0", "6_3S1", E1Source::Ci),
        ("5_1S0", "5_1P1", E1Source::Ci),
        ("5_1S0", "5_3P1", E1Source::Ci),
        ("4_1D2", "5_1P1", E1Source::Ci),
        ("5_3P2", "7_3S1", E1Source::CoulombLowLevel),
        ("40_3S1", "41_3P0", E1Source::Coulomb),
    ] {
        assert_eq!(source(sr(), a, b), expected, "{a} {b}");
    }
}

#[test]
fn sr_triplet_dipoles_match_the_database() {
    for (a, b, row) in [
        ("5_3P0", "6_3S1", "sr88.reduced_e1.5s5p_3p0-5s6s_3s1"),
        ("5_3P1", "6_3S1", "sr88.reduced_e1.5s5p_3p1-5s6s_3s1"),
        ("5_3P2", "6_3S1", "sr88.reduced_e1.5s5p_3p2-5s6s_3s1"),
        ("5_1S0", "5_1P1", "sr88.reduced_e1.5s2_1s0-5s5p_1p1"),
    ] {
        within_three_sigma(row, amplitude(sr(), a, b).abs());
    }
}

#[test]
fn sr_3s1_lifetime_matches_the_database() {
    let lifetime = sr().compute_lifetime(6, 0, 1, 1.0, 0.0).unwrap();
    within_three_sigma("sr88.lifetime.5s6s_3s1.table8", lifetime.tau_radiative_us * 1000.0);
}

#[test]
fn sr_1d2_has_a_lifetime() {
    let lifetime = sr().compute_lifetime(4, 2, 0, 2.0, 0.0).unwrap();
    assert!(lifetime.tau_radiative_us.is_finite() && lifetime.tau_radiative_us > 0.0);
    for label in ["5_3P1", "5_3P2"] {
        assert!(
            lifetime.top_channels.iter().any(|c| c.final_state == label && c.rate_s_inv > 0.0),
            "{label}"
        );
    }
}

#[test]
fn sr_1p1_decays_to_the_d_levels() {
    let lifetime = sr().compute_lifetime(5, 1, 0, 1.0, 0.0).unwrap();
    for label in ["4_1D2", "4_3D1", "4_3D2"] {
        assert!(
            lifetime.top_channels.iter().any(|c| c.final_state == label && c.rate_s_inv > 0.0),
            "{label}"
        );
    }
}

#[test]
fn ci_sign_follows_the_coulomb_convention() {
    let sr = sr();
    let mut data = sr.data.clone();
    let labels = std::mem::take(&mut data.mqdt.as_mut().unwrap().low_n_levels_cm);
    let coulomb = DivalentAtom::new_data_free(data).unwrap();
    // Resolve levels with the original catalog and remove only dispatch to the CI table.
    for a in labels.keys().map(|label| level(sr, label)) {
        for b in labels.keys().map(|label| level(sr, label)) {
            if sr.e1_source(&a, &b) == E1Source::Ci {
                let baseline = coulomb.reduced_e1(&a, &b);
                let expected_negative = baseline != 0.0 && baseline.is_sign_negative();
                assert_eq!(
                    sr.reduced_e1(&a, &b).is_sign_negative(),
                    expected_negative,
                    "{} {}",
                    a.display_label(),
                    b.display_label(),
                );
            }
        }
    }
}

#[test]
fn rydberg_and_mixed_values_are_bitwise_unchanged() {
    // Evaluate the frozen numbers with the catalog inputs that produced them.
    let frozen = serde_json::from_str(include_str!("fixtures/sr-e1-c5ca1ef.json")).unwrap();
    let frozen = DivalentAtom::new(frozen).unwrap();

    // Resolve live levels once, then compare dispatch with the Coulomb fallback.
    let live = sr();
    let mut data = live.data.clone();
    data.mqdt.as_mut().unwrap().low_n_levels_cm.clear();
    let coulomb = DivalentAtom::new_data_free(data).unwrap();
    for (a, b, old) in [
        ("5_3P2", "7_3S1", -0.8751154599402995_f64),
        ("40_3S1", "41_3P0", 109.95464927459031_f64),
        ("5_1P1", "30_1D2", 0.02788767906840622_f64),
    ] {
        assert_eq!(amplitude(&frozen, a, b).to_bits(), old.to_bits(), "{a} {b}");
        let (a, b) = (level(live, a), level(live, b));
        assert_eq!(
            live.reduced_e1(&a, &b).to_bits(),
            coulomb.reduced_e1(&a, &b).to_bits(),
            "{} {}",
            a.display_label(),
            b.display_label()
        );
    }
}

#[test]
fn cache_roundtrip_and_corruption() {
    // Initialize the same isotope cache used by the other dispatch tests.
    assert_eq!(source(sr(), "5_1S0", "5_1P1"), E1Source::Ci);
    let levels = &sr().data.mqdt.as_ref().unwrap().low_n_levels_cm;
    let config = LowNE1Config::default();
    let dir = cache_dir();
    let solve = || solve_low_n_e1_cached(38, 88, Some(levels), &config, Some(&dir)).unwrap();
    let first = solve();
    let start = Instant::now();
    let second = solve();
    assert!(start.elapsed().as_secs_f64() < 2.0);
    let expected = serde_json::to_value(first).unwrap();
    assert_eq!(serde_json::to_value(second).unwrap(), expected);

    let files: Vec<_> = fs::read_dir(&dir).unwrap().map(|entry| entry.unwrap().path()).collect();
    let path = files
        .iter()
        .find(|path| {
            path.file_name().unwrap().to_string_lossy().starts_with("divalent_low_n_e1_v1_z38_a88_")
        })
        .unwrap();
    fs::write(path, b"{").unwrap();
    assert_eq!(serde_json::to_value(solve()).unwrap(), expected);
    assert!(serde_json::from_slice::<fugu::LowNE1Table>(&fs::read(path).unwrap()).is_ok());
}

#[test]
fn species_without_a_table_keep_their_values() {
    let atom = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    for (b, old) in [("6_1P1", 4.148_f64), ("6_3P1", 0.544_f64)] {
        assert_eq!(source(&atom, "6_1S0", b), E1Source::StoredLiterature);
        assert_eq!(amplitude(&atom, "6_1S0", b).to_bits(), old.to_bits(), "{b}");
    }
}

#[test]
fn stored_table_has_no_entry_a_table_replaces() {
    for data in list_atoms().unwrap() {
        if data.mqdt.is_none() || !low_n_e1_supported(data.atomic_number()) || data.is_one_valence()
        {
            continue;
        }
        let is_sr = data.species == "88Sr";
        let owned;
        let atom = if is_sr {
            sr()
        } else {
            owned = DivalentAtom::new(data).unwrap().with_cache_dir(Some(cache_dir()));
            &owned
        };
        let n = atom.ground_n();
        for mult in [1, 3] {
            assert_ne!(
                source(atom, &format!("{n}_1S0"), &format!("{n}_{mult}P1")),
                E1Source::StoredLiterature,
                "{} {mult}P1",
                atom.data.species,
            );
        }
    }
}
