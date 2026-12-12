use crate::command::{assert_error, run_json};

#[test]
fn test_pair_curve_and_invalid_options() {
    let pair = run_json(&[
        "pair", "1H", "1S1/2", "--theta", "0", "--phi", "0", "--steps", "2", "--dn", "3",
    ]);
    assert_eq!(pair["method"], serde_json::json!(["casimir_polder"]));
    assert_eq!(pair["curve"].as_array().unwrap().len(), 2);
    assert!(pair["c6_ghz_um6"].is_number());
    assert!(pair["uncertainty"]["c6_ghz_um6_unc"].as_f64().unwrap() > 0.0);
    assert_error(
        &["--json", "pair", "7Li", "20S1/2", "--state2", "2P3/2"],
        "outside the Rydberg model domain",
    );
    assert_error(&["pair", "87Rb", "70S1/2", "--surface-z-um", "5"], "unexpected argument");
}

#[test]
fn test_forster_candidates() {
    let output =
        run_json(&["forster", "7Li", "15D3/2", "--max-defect-mhz", "10000", "--max-e-field", "0"]);
    assert_eq!(output["species1"], "7Li");
    assert!(!output["candidates"].as_array().unwrap().is_empty());
    assert!(output["uncertainty"]["defect_mhz_unc"].as_f64().unwrap() > 0.0);
}
