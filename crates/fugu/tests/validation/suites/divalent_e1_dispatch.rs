use fugu::{load_atom, DivalentAtom, DivalentLevel, StateSpec};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::OnceLock;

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

fn amplitude(atom: &DivalentAtom, a: &str, b: &str) -> f64 {
    atom.reduced_e1(&level(atom, a), &level(atom, b))
}

fn within_three_sigma(id: &str, value: f64) {
    static DATABASE: OnceLock<Value> = OnceLock::new();
    let database = DATABASE.get_or_init(|| {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../benchmarks/ground_truth/Sr.json"
        )))
        .unwrap()
    });
    let row = database["rows"].as_array().unwrap().iter().find(|row| row["id"] == id).unwrap();
    let measured = row["value"].as_f64().unwrap();
    let sigma = row["sigma"].as_f64().unwrap();
    assert!((value - measured).abs() <= 3.0 * sigma, "{id}: {value} vs {measured} (sigma {sigma})");
}

#[test]
fn test_sr_triplet_dipoles_match_the_database() {
    for (a, b, row) in [
        ("5_3P0", "6_3S1", "sr88.reduced_e1.5s5p_3p0-5s6s_3s1"),
        ("5_3P1", "6_3S1", "sr88.reduced_e1.5s5p_3p1-5s6s_3s1"),
        ("5_3P2", "6_3S1", "sr88.reduced_e1.5s5p_3p2-5s6s_3s1"),
        ("5_1S0", "5_1P1", "sr88.reduced_e1.5s2_1s0-5s5p_1p1"),
    ] {
        within_three_sigma(row, amplitude(sr(), a, b).abs());
    }
}
