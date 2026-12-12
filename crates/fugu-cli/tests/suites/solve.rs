use std::{fs, path::PathBuf};

use serde_json::Value;

use crate::command::{assert_error, run_raw};

#[test]
fn test_solve_problem_json_round_trip() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let original = manifest_dir.join("../../benchmarks/solve_conformance.json");
    let mut problem: Value = serde_json::from_slice(&fs::read(original).unwrap()).unwrap();
    // An empty task list exercises file transport without invoking a reference calculation.
    problem["tasks"].as_array_mut().unwrap().clear();
    let input = std::env::temp_dir().join(format!("fugu-solve-input-{}.json", std::process::id()));
    let output =
        std::env::temp_dir().join(format!("fugu-solve-result-{}.json", std::process::id()));
    fs::write(&input, serde_json::to_vec(&problem).unwrap()).unwrap();

    let status = run_raw(&[
        "solve",
        "--problem",
        input.to_str().unwrap(),
        "--output",
        output.to_str().unwrap(),
    ]);
    assert!(status.status.success(), "{}", String::from_utf8_lossy(&status.stderr));
    let v: Value = serde_json::from_slice(&fs::read(&output).unwrap()).unwrap();
    fs::remove_file(input).unwrap();
    fs::remove_file(output).unwrap();
    assert_eq!(v["schema_version"], 1);
    assert_eq!(v["mode"], "spectrum_free");
    assert!(v["results"].as_array().unwrap().is_empty());
}

#[test]
fn test_ritz_unknown_method_returns_usage_error() {
    assert_error(&["ritz", "--z", "3", "--method", "unknown"], "unknown --method");
}
