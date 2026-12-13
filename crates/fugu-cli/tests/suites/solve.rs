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

#[cfg(feature = "embedded-data")]
#[test]
fn test_public_schema_and_failure_fixture_contract() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let fixture_path = manifest_dir.join("tests/data/public_schema_fixture.json");
    let fixture: Value = serde_json::from_slice(&fs::read(fixture_path).unwrap()).unwrap();
    assert_eq!(fixture["schema_version"], 1);

    let as_args = |v: &Value| -> Vec<String> {
        v.as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect()
    };

    // 1. Level schema check.
    let lvl_spec = &fixture["supported_schemas"]["level_alkali"];
    let lvl_args = as_args(&lvl_spec["command"]);
    let lvl_refs: Vec<&str> = lvl_args.iter().map(String::as_str).collect();
    let lvl = run_json(&lvl_refs);
    for key in lvl_spec["required_keys"].as_array().unwrap() {
        let k = key.as_str().unwrap();
        assert!(lvl.get(k).is_some(), "level output missing key `{k}`");
    }

    // 2. Divalent series unavailable row != fabricated zero.
    let ser_spec = &fixture["supported_schemas"]["series_divalent_mixed"];
    let ser_args = as_args(&ser_spec["command"]);
    let ser_refs: Vec<&str> = ser_args.iter().map(String::as_str).collect();
    let rows = run_json(&ser_refs);
    let arr = rows.as_array().unwrap();
    let unavail = arr[0].as_object().unwrap();
    assert_eq!(unavail["status"], "unavailable");
    for key in ser_spec["unavailable_row_required_keys"].as_array().unwrap() {
        assert!(unavail.contains_key(key.as_str().unwrap()));
    }
    for key in ser_spec["unavailable_row_forbidden_keys"].as_array().unwrap() {
        assert!(!unavail.contains_key(key.as_str().unwrap()));
    }
    let resolved = arr[1].as_object().unwrap();
    for key in ser_spec["resolved_row_required_keys"].as_array().unwrap() {
        assert!(resolved.contains_key(key.as_str().unwrap()));
    }

    // 3. Divalent lifetime unavailable PI at T > 0 vs exact 0 at T == 0.
    let lf_spec = &fixture["supported_schemas"]["lifetime_divalent_warm_vs_cold"];
    let warm_args = as_args(&lf_spec["warm_command"]);
    let warm_refs: Vec<&str> = warm_args.iter().map(String::as_str).collect();
    let warm = run_json(&warm_refs);
    for key in lf_spec["warm_null_keys"].as_array().unwrap() {
        assert!(warm[key.as_str().unwrap()].is_null());
    }
    assert!(warm[lf_spec["warm_required_reason_key"].as_str().unwrap()].is_string());
    let cold_args = as_args(&lf_spec["cold_command"]);
    let cold_refs: Vec<&str> = cold_args.iter().map(String::as_str).collect();
    let cold = run_json(&cold_refs);
    assert_eq!(cold[lf_spec["cold_zero_key"].as_str().unwrap()], 0.0);

    // 4. Experimental CCSD C6 schema + resource breakdown.
    let c6_spec = &fixture["supported_schemas"]["dcb_cc_c6_experimental"];
    let c6_args = as_args(&c6_spec["command"]);
    let c6_refs: Vec<&str> = c6_args.iter().map(String::as_str).collect();
    let c6 = run_json(&c6_refs);
    for key in c6_spec["required_keys"].as_array().unwrap() {
        assert!(c6.get(key.as_str().unwrap()).is_some(), "c6 missing `{key}`");
    }
    for key in c6_spec["required_resource_keys"].as_array().unwrap() {
        assert!(c6["resources"].get(key.as_str().unwrap()).is_some(), "resources missing `{key}`");
    }

    // 5. Expected failure behaviors (including non-fallback of experimental routes).
    for case in fixture["expected_failures"].as_array().unwrap() {
        let args = as_args(&case["args"]);
        let refs: Vec<&str> = args.iter().map(String::as_str).collect();
        assert_error(&refs, case["error_contains"].as_str().unwrap());
    }
}
