use crate::command::run_json;

#[test]
fn test_spectra_and_lifetime_reference_values() {
    let level = run_json(&["level", "87Rb", "70S1/2"]);
    assert!(level["binding_energy_cm"].as_f64().unwrap() > 24.0);
    let transition = run_json(&["transition", "87Rb", "5S1/2", "5P3/2"]);
    assert!((transition["wavelength_nm"].as_f64().unwrap() - 780.24).abs() < 0.1);
    assert!(transition["reduced_e1_ea0"].as_f64().unwrap().abs() > 5.9);
    let tr_e2 = run_json(&["transition", "87Rb", "5S1/2", "4D5/2", "--multipole", "e2"]);
    assert_eq!(tr_e2["multipole"], "E2");
    assert!((tr_e2["reduced_e2_ea02"].as_f64().unwrap().abs() - 40.37).abs() < 1.5);

    let tr_mw = run_json(&["transition", "87Rb", "70S1/2", "70P3/2", "--e-field-v-m", "1.0"]);
    assert!(tr_mw["omega_rabi_mhz"].as_f64().unwrap() > 30.0);

    let lf = run_json(&["lifetime", "87Rb", "70S1/2", "--temp", "300"]);
    assert!(lf["tau_total_us"].as_f64().unwrap() > 140.0);

    let cool = run_json(&["cooling", "87Rb"]);
    assert!((cool["transitions"][0]["gamma_mhz"].as_f64().unwrap() - 6.065).abs() < 0.2);

    let br = run_json(&["breit-rabi", "87Rb", "--b-min", "0", "--b-max", "10", "--steps", "3"]);
    assert!((br["points"][2]["clock_shift_khz"].as_f64().unwrap() - 57.5).abs() < 0.5);

    let ab_z = run_json(&["level", "--ab-initio-z", "37", "--mass", "86.90918", "15G9/2"]);
    assert!((ab_z["binding_energy_cm"].as_f64().unwrap() - 487.8).abs() < 0.2);

    let sr_tr2 = run_json(&["transition", "88Sr", "5_3P1", "61_3S1"]);
    assert!((sr_tr2["wavelength_nm"].as_f64().unwrap() - 318.52).abs() < 0.15);

    let yb_fj_lv = run_json(&["level", "171Yb", "54.28_S_F1/2"]);
    assert!((yb_fj_lv["nu"].as_f64().unwrap() - 54.284).abs() < 0.02);
}
