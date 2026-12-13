use std::{fs, path::PathBuf};

use serde_json::Value;

use crate::command::{assert_error, run_json, run_raw};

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

#[test]
fn test_solve_spectrum_free_inputs_and_provenance() {
    let mut problem = serde_json::json!({
        "schema_version": 1, "mode": "spectrum_free",
        "species": {"sample": {"z": 1, "mass_amu": 1.007825}},
        "tasks": [{"kind": "level", "id": "s", "species": "sample", "n": 3, "l": 0, "j": 0.5}]
    });
    let path = std::env::temp_dir().join(format!("fugu-solve-source-{}.json", std::process::id()));
    let args = ["solve", "--problem", path.to_str().unwrap()];
    fs::write(&path, problem.to_string()).unwrap();
    let result = run_json(&args);
    let level = &result["results"][0];
    assert!(level["values"]["binding_energy_cm"].as_f64().unwrap() > 0.);
    let source = &level["provenance"];
    assert_eq!(source["input_mode"], "spectrum_free");
    assert_eq!(source["electronic_data"], "pure_ab_initio");
    assert_eq!(source["uses_measured_energies"], false);
    assert_eq!(source["uses_empirical_amplitudes"], false);
    assert!(source["nuclear_inputs"].as_str().unwrap().contains("1.007825"));
    assert_eq!(level["sigma"]["model_discrepancy_status"], "unquantified");
    assert_error(
        &[args.as_slice(), &["--atom-file", "unused.json"]].concat(),
        "reads species from --problem",
    );
    problem["species"]["sample"]["ip_cm"] = 1.into();
    fs::write(&path, problem.to_string()).unwrap();
    assert_error(&args, "forbids empirical");
    fs::remove_file(path).unwrap();
}

#[cfg(not(feature = "embedded-data"))]
#[test]
fn test_solve_data_free_cli_requires_explicit_species_data() {
    assert_eq!(run_json(&["atom", "list"]), serde_json::json!([]));
    assert_error(&["level", "1H", "3S1/2"], "embedded atom catalog is disabled");
    let file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../atoms/1H.json");
    let level = run_json(&["--atom-file", file.to_str().unwrap(), "level", "1H", "3S1/2"]);
    assert_eq!(level["species"], "1H");
    assert!(level["binding_energy_cm"].as_f64().unwrap() > 0.);
}
