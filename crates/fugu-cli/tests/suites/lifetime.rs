use crate::command::{run_json, run_raw};

#[test]
fn test_lifetime_hydrogen_spontaneous_channel_sums_to_total() {
    let result = run_json(&["lifetime", "1H", "2P3/2", "--temp", "0"]);
    let channels = result["top_channels"].as_array().unwrap();
    assert_eq!(channels.len(), 1);
    assert_eq!(channels[0]["final_state"], "1S1/2");
    assert_eq!(channels[0]["kind"], "spontaneous");
    assert_eq!(channels[0]["rate_s_inv"], result["rate_radiative_s_inv"]);
    assert_eq!(result["rate_bbr_s_inv"], 0.0);
    assert_eq!(result["rate_bbr_pi_s_inv"], 0.0);
    assert_eq!(result["tau_total_with_pi_us"], result["tau_total_us"]);
}

#[test]
fn test_lifetime_divalent_distinguishes_missing_photoionization_from_zero() {
    let warm = run_json(&["lifetime", "88Sr", "61_3S1", "--temp", "300"]);
    let bound =
        warm["rate_radiative_s_inv"].as_f64().unwrap() + warm["rate_bbr_s_inv"].as_f64().unwrap();
    assert!((warm["tau_total_us"].as_f64().unwrap() * bound / 1e6 - 1.0).abs() < 1e-12);
    for field in ["rate_bbr_pi_s_inv", "tau_total_with_pi_us"] {
        assert!(warm.get(field).unwrap().is_null());
        assert!(warm["field_methods"].get(field).is_none());
        assert!(warm["stored_literature_fields"].as_array().unwrap().iter().all(|s| s != field));
    }
    assert!(warm["bbr_pi_reason"].as_str().unwrap().contains("not modeled"));
    let cold = run_json(&["lifetime", "88Sr", "61_3S1", "--temp", "0"]);
    assert_eq!(cold["rate_bbr_pi_s_inv"], 0.0);
    assert_eq!(cold["tau_total_with_pi_us"], cold["tau_total_us"]);
    assert_eq!(cold["rate_radiative_s_inv"], warm["rate_radiative_s_inv"]);
    assert!(cold.get("bbr_pi_reason").is_none());
    let text = run_raw(&["lifetime", "88Sr", "61_3S1", "--temp", "300"]);
    assert!(text.status.success());
    assert!(String::from_utf8(text.stdout).unwrap().contains("BBR PI unavailable"));
}

#[test]
fn test_lifetime_one_valence_includes_computed_photoionization() {
    let result = run_json(&["lifetime", "1H", "20S1/2", "--temp", "300"]);
    let pi = result["rate_bbr_pi_s_inv"].as_f64().unwrap();
    assert!(pi > 0.0);
    let inclusive = result["tau_total_with_pi_us"].as_f64().unwrap();
    let bound = result["tau_total_us"].as_f64().unwrap();
    assert!(inclusive < bound);
    assert!((inclusive * (1e6 / bound + pi) / 1e6 - 1.0).abs() < 1e-12);
    for field in ["rate_bbr_pi_s_inv", "tau_total_with_pi_us"] {
        let methods = result["field_methods"][field].as_array().unwrap();
        assert!(methods.iter().any(|m| m == "bound_free_numerov"));
    }
    assert!(result.get("bbr_pi_reason").is_none());
}

#[test]
fn test_lifetime_derived_isotope_succeeds() {
    let result = run_json(&["lifetime", "174Yb+", "6P1/2", "--temp", "0"]);
    assert_eq!(result["species"], "174Yb+");
    let tau_us = result["tau_total_us"].as_f64().unwrap();
    assert!(tau_us.is_finite() && tau_us > 0.0);
    let channels = result["top_channels"].as_array().unwrap();
    assert!(!channels.is_empty());
}
