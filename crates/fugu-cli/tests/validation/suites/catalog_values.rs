use crate::command::run_json;

#[test]
#[ignore = "requires a cold Sr CI+RPA polarizability solve"]
fn test_strontium_clock_polarizability_reports_ci_method() {
    let output = run_json(&["pol", "88Sr", "5_3P0"]);
    assert_eq!(output["method"], serde_json::json!(["ci_rpa"]));
}

#[test]
fn test_catalog_strontium_ground_to_resonance_ci_energy() {
    let output = run_json(&["tuneout", "88Sr", "--ab-initio-ci", "--zero-shot"]);
    let value = output["e_1p1_cm"].as_f64().unwrap();
    let reference = 21698.452;
    assert!((value - reference).abs() / reference < 0.2, "{value}");
}

#[test]
fn test_catalog_rubidium_lifetime_and_d2_references() {
    let lifetime = run_json(&["lifetime", "87Rb", "5P3/2", "--temp", "0"]);
    let tau = lifetime["tau_radiative_us"].as_f64().unwrap();
    assert!((tau - 0.0262).abs() < 0.001, "tau {tau}");

    let transition = run_json(&["transition", "87Rb", "5S1/2", "5P3/2"]);
    let wavelength = transition["wavelength_nm"].as_f64().unwrap();
    let dipole = transition["reduced_e1_ea0"].as_f64().unwrap();
    assert!((wavelength - 780.24).abs() < 0.01, "{wavelength}");
    assert!((dipole.abs() - 5.97).abs() < 0.05, "{dipole}");
}

#[test]
fn test_catalog_rubidium_static_polarizability_reference() {
    let output = run_json(&["pol", "87Rb", "5S1/2", "--wavelength", "0"]);
    let value = output["alpha_scalar_au"].as_f64().unwrap();
    assert!((value - 319.7).abs() < 2.0, "{value}");
}

#[test]
fn test_catalog_rubidium_hyperfine_tuneout_reference() {
    let output = run_json(&["tuneout", "87Rb", "--state", "5S1/2_F2"]);
    let value = output["wavelength_nm"].as_f64().unwrap();
    assert!((value - 790.03).abs() < 0.05, "{value}");
}

#[test]
fn test_catalog_rydberg_c6_and_binding_energy_references() {
    let rb = run_json(&[
        "pair", "87Rb", "70S1/2", "--r-min", "8", "--r-max", "8", "--steps", "1", "--dn", "3",
    ]);
    let c6 = rb["c6_ghz_um6"].as_f64().unwrap();
    assert!((c6 / 862.6 - 1.0).abs() < 0.02, "{c6}");

    let sr = run_json(&["level", "88Sr", "60_1S0"]);
    let energy = sr["binding_energy_cm"].as_f64().unwrap();
    assert!((energy - 34.0966).abs() < 0.01, "{energy}");
}
