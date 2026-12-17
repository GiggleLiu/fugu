use super::divalent_low_n_e1::helium_config;
use fugu::{solve_low_n_e1_cached, LowNE1Table};
use std::fs;
use std::path::PathBuf;

#[test]
fn test_divalent_e1_cache_round_trip_and_corruption() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("divalent-e1-cache-{}", std::process::id()));
    let config = helium_config();
    let solve = || solve_low_n_e1_cached(2, 4, None, &config, Some(&dir)).unwrap();
    let first = solve();
    assert!(!first.amplitudes.is_empty());
    let expected = serde_json::to_value(first).unwrap();
    let mut files = fs::read_dir(&dir).unwrap();
    let path = files.next().unwrap().unwrap().path();
    assert!(files.next().is_none());
    let mut cached: LowNE1Table = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    assert_eq!(serde_json::to_value(&cached).unwrap(), expected);
    cached.basis_spread_rel = Some(0.125);
    fs::write(&path, serde_json::to_vec(&cached).unwrap()).unwrap();
    assert_eq!(solve().basis_spread_rel, cached.basis_spread_rel);

    cached.method = fugu::Method::DeaEomCcsd;
    fs::write(&path, serde_json::to_vec(&cached).unwrap()).unwrap();
    let refreshed = solve();
    assert_eq!(refreshed.method(), fugu::Method::DcbCi);
    assert_eq!(serde_json::to_value(refreshed).unwrap(), expected);

    fs::write(&path, b"{").unwrap();
    assert_eq!(serde_json::to_value(solve()).unwrap(), expected);
    let repaired: LowNE1Table = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(serde_json::to_value(repaired).unwrap(), expected);
    fs::remove_dir_all(dir).unwrap();
}
