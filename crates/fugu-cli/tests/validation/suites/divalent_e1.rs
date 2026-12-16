use crate::command::run_json;

#[test]
#[ignore = "requires a full four-component Sr E1 calculation"]
fn test_divalent_e1_json_reports_dea_transition() {
    let output = run_json(&["transition", "88Sr", "5_3P0", "6_3S1"]);
    assert_eq!(output["e1_source"], "dea_eom_ccsd");
    assert_eq!(output["stored_literature"], false);
    assert!(output["e1_note"].as_str().unwrap().contains("DEA-EOM-CCSD"));
    assert!(output["uncertainty"].get("reduced_e1_ea0_unc").is_none());
    assert_eq!(
        output["uncertainty_note"],
        "uncertainty not available: no tested error model for this method"
    );
}

#[test]
#[ignore = "requires a full four-component Sr E1 calculation"]
fn test_divalent_e1_json_reports_dea_lifetime_channels() {
    let output = run_json(&["lifetime", "88Sr", "6_3S1", "--temp", "0"]);
    assert_eq!(output["method"], serde_json::json!(["stored_catalog", "dea_eom_ccsd"]));
    let channels = output["top_channels"].as_array().unwrap();
    assert_eq!(channels[0]["method"], serde_json::json!(["stored_catalog", "dea_eom_ccsd"]));
    assert!(!channels.is_empty());
    assert!(channels.iter().all(|ch| ch["e1_source"] == "dea_eom_ccsd"));
    assert_eq!(output["stored_literature"], false);
    assert!(output.get("uncertainty").is_none());
    assert_eq!(
        output["uncertainty_note"],
        "uncertainty not available: no tested error model for this method"
    );
}
