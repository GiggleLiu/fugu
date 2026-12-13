use serde_json::Value;

use crate::command::fugu_bin;

fn transition(args: &[&str]) -> Value {
    let output = fugu_bin().args(["--json", "transition"]).args(args).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
#[ignore = "requires full Sr E1 calculations for multiple transitions"]
fn test_transition_isotope_shift_is_applied_to_reference_frequency() {
    let base = transition(&["88Sr", "5_1S0", "5_3P1"]);
    let isotope = transition(&["86Sr", "5_1S0", "5_3P1"]);
    let frequency = base["frequency_ghz"].as_f64().unwrap();
    let shift = isotope["isotope_shift_mhz"].as_f64().unwrap();
    assert_eq!(isotope["isotope_shift_reference"], "88Sr");
    assert_eq!(isotope["unshifted_frequency_ghz"], frequency);
    assert_eq!(isotope["frequency_ghz"], frequency + shift / 1000.0);

    let reversed = transition(&["86Sr", "5_3P1", "5_1S0"]);
    assert_eq!(reversed["frequency_ghz"], isotope["frequency_ghz"]);
    assert_eq!(reversed["isotope_shift_mhz"], -shift);
    let missing = transition(&["86Sr", "5_1S0", "70_1S0"]);
    assert!(missing["isotope_shift_reason"].as_str().unwrap().contains("not connected"));
    assert!(missing.get("unshifted_frequency_ghz").is_none());

    let same_state = transition(&["86Sr", "5_1S0", "5_1S0"]);
    assert_eq!(same_state["frequency_ghz"], 0.0);
    assert_eq!(same_state["einstein_a_s_inv"], 0.0);
    let unknown_reference = transition(&["86Sr", "5_1S0", "5_3P1", "--isotope-reference", "999"]);
    assert_eq!(unknown_reference["frequency_ghz"], isotope["frequency_ghz"]);
    assert!(unknown_reference["isotope_shift_reason"]
        .as_str()
        .unwrap()
        .contains("no determined radius"));
}

#[test]
fn test_df_isotope_shift_combines_independent_components_without_king_fit() {
    let out =
        transition(&["7Li", "2S1/2", "2P3/2", "--df-isotope-shift", "--isotope-reference", "6"]);
    let components = &out["components"];
    let normal = &components["normal"];
    let m7 = normal["requested_mass_u"].as_f64().unwrap();
    let m6 = normal["reference_mass_u"].as_f64().unwrap();
    let factor = m6.recip() - m7.recip();
    let sms = components["k_sms_mhz_u"].as_f64().unwrap() * factor;
    let nms = normal["k_nms_mhz_u"].as_f64().unwrap() * factor;
    let field = components["field"]["field_shift_mhz"].as_f64().unwrap();
    let total = out["isotope_shift_mhz"].as_f64().unwrap();
    assert!(sms > 0. && nms > 0. && field > 0.);
    assert!((components["specific_mass_shift_mhz"].as_f64().unwrap() - sms).abs() < 1e-9);
    assert!((total - (sms + nms + field)).abs() < 1e-9);
    assert_eq!(out["isotope_shift_mhz"], components["isotope_shift_mhz"]);
    assert_eq!(
        out["method"],
        serde_json::json!(["dirac_fock", "normal_mass_shift", "specific_mass_shift"])
    );
    assert_eq!(out["uncertainty_status"], "unavailable");
    assert!(out.get("isotope_shift_sigma_mhz").is_none());
    assert!(out.get("isotope_shift_rows").is_none());
}
