use serde_json::Value;

use crate::command::{assert_error, run_json};

#[test]
fn test_hyperfine_reports_theory_and_stored_measurement() {
    let result = run_json(&["hyperfine", "7Li", "2S1/2"]);
    let levels = result["levels_of_theory"].as_object().unwrap();
    assert_eq!(result["method"], serde_json::json!(["ea_eom_ccsd"]));
    assert_eq!(levels.len(), 2);
    for name in ["a_df_mhz", "a_ccsd_mhz"] {
        assert!(levels[name].as_f64().unwrap().is_finite());
    }
    assert_eq!(result["a_mhz"], levels["a_ccsd_mhz"]);
    assert!(result["bohr_weisskopf_rel_shift"].is_number());
    assert_eq!(result["ccsd_converged"], true);
    assert_eq!(result["nuclear"]["spin"], 1.5);
    assert!(result["nuclear"]["mu_n"].is_number());
    assert!(result["nuclear"]["sigma"].is_number());
    assert_eq!(result["nuclear"]["magnetization_model"]["kind"], "uniform_ball");
    let stored = &result["stored"];
    assert_eq!(stored["kind"], "stored measurement");
    let interval = fugu::load_atom("7Li").unwrap().ground_hfs_ghz.unwrap();
    let value = interval.value * 1000.0 / 2.0;
    // Compare like with like. The JSON reader can round a decimal at the
    // last bit, so exercise the same wire conversion on the expected value.
    let expected: Value = serde_json::from_str(&serde_json::to_string(&value).unwrap()).unwrap();
    assert_eq!(stored["a_mhz"], expected);
    assert_eq!(stored["source"], interval.source);
    assert_ne!(result["a_mhz"], stored["a_mhz"]);
    assert_eq!(result.get("b_mhz"), Some(&Value::Null));
    assert_eq!(result["b_reason"], "J < 1 (no electric quadrupole interaction)");
    assert_error(&["hyperfine", "88Sr+", "5S1/2", "--json"], "nuclear spin is zero");
}

#[test]
fn test_hyperfine_principal_transition_matches_resolved_levels() {
    let species = "87Sr";
    let lower = "30_3S1_F11/2";
    let upper = "30_1S0_F9/2";
    let first = run_json(&["level", species, lower]);
    let second = run_json(&["level", species, upper]);
    assert_eq!(first["input_number_kind"], "principal_quantum_number");
    assert!(first["triplet_fraction"].as_f64().unwrap() > 0.5);
    let transition = run_json(&["transition", species, lower, upper]);
    let interval = (second["energy_cm"].as_f64().unwrap() - first["energy_cm"].as_f64().unwrap())
        .abs()
        * fugu::constants::CM_TO_GHZ;
    assert!((transition["frequency_ghz"].as_f64().unwrap() - interval).abs() < 1e-9);
}

#[test]
fn test_hyperfine_labels_resolve_or_explain_rejection() {
    let effective = run_json(&["level", "87Sr", "50_F9/2"]);
    assert_eq!(effective["input_number_kind"], "effective_quantum_number");
    assert!((50.0..51.0).contains(&effective["nu"].as_f64().unwrap()));
    assert_error(&["level", "87Sr", "30_1S0_F11/2", "--json"], "allowed F values are 9/2");
    assert_error(&["level", "87Sr", "120_3S1_F11/2", "--json"], "principal-n window");
}

#[test]
fn test_hyperfine_hydrogen_resolved_level_names_its_methods() {
    let allowed = run_json(&["level", "1H", "2P3/2_F2"]);
    assert_eq!(allowed["hyperfine"]["f"], 2.0);
    assert_eq!(
        allowed["hyperfine"]["method"],
        serde_json::json!(["dirac_fock", "angular_algebra"])
    );
}
