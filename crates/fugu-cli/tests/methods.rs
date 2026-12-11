//! Method attribution at the public CLI boundary.

use std::process::Command;

use serde_json::{json, Value};

fn run(args: &[&str]) -> Value {
    let output =
        Command::new(env!("CARGO_BIN_EXE_fugu")).arg("--json").args(args).output().unwrap();
    assert!(output.status.success(), "{args:?}: {}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn alkali_model_potential_level() {
    assert_eq!(
        run(&["level", "87Rb", "5S1/2", "--ab-initio"])["method"],
        json!(["one_electron_model_potential"])
    );
}

#[test]
fn analytic_hydrogen_level() {
    assert_eq!(run(&["level", "1H", "3D5/2"])["method"], json!(["hydrogen_analytic"]));
}

#[test]
fn stored_strontium_level() {
    assert_eq!(run(&["level", "88Sr", "5_3P1"])["method"], json!(["stored_catalog"]));
}

#[test]
fn strontium_rydberg_level() {
    assert_eq!(run(&["level", "88Sr", "16_1D2"])["method"], json!(["two_electron_mqdt"]));
}

#[test]
fn strontium_hyperfine_level() {
    assert_eq!(run(&["level", "87Sr", "30_3S1_F11/2"])["method"], json!(["hyperfine_mqdt"]));
}

#[test]
fn strontium_lifetime_with_relativistic_ci_dipoles() {
    let output = run(&["lifetime", "88Sr", "6_3S1", "--temp", "0"]);
    assert_eq!(output["method"], json!(["stored_catalog", "dcb_ci"]));
    assert_eq!(output["top_channels"][0]["method"], json!(["stored_catalog", "dcb_ci"]));
}

#[test]
fn strontium_clock_polarizability() {
    assert_eq!(run(&["pol", "88Sr", "5_3P0"])["method"], json!(["ci_rpa"]));
}

#[test]
fn fitted_isotope_shift() {
    assert_eq!(
        run(&["transition", "86Sr", "5_1S0", "5_3P1", "--isotope-shift-only"])["method"],
        json!(["isotope_fit"])
    );
}

#[test]
fn pair_perturbation_and_diagonalisation() {
    let output = run(&["pair", "87Rb", "70S1/2", "--steps", "2"]);
    assert_eq!(
        output["field_methods"]["c6_ghz_um6"].as_array().unwrap().last().unwrap(),
        "perturbative_pair"
    );
    assert_eq!(
        output["curve"][0]["method"].as_array().unwrap().last().unwrap(),
        "pair_diagonalisation"
    );
}

#[test]
fn registry_matches_method_enum() {
    let registry: Value =
        serde_json::from_str(include_str!("../../../benchmarks/methods.json")).unwrap();
    let registry = registry.as_object().unwrap();
    assert_eq!(registry.len(), fugu::Method::ALL.len());
    for &method in fugu::Method::ALL {
        let entry = &registry[method.id()];
        assert_eq!(entry["display_name"], method.display_name());
        assert_eq!(entry["description"], method.description());
        assert!(matches!(entry["role"].as_str(), Some("method" | "step")));
        assert_eq!(json!(method), method.id());
    }
}
