use crate::command::run_json;

#[test]
fn test_scalar_polarizability_and_magic_reference_values() {
    let pol = run_json(&["pol", "87Rb", "5S1/2", "--wavelength", "0", "--density", "1e18"]);
    assert!(pol["alpha_scalar_au"].as_f64().unwrap() > 315.0);

    let pol_tw = run_json(&[
        "pol",
        "87Rb",
        "70S1/2",
        "--wavelength",
        "1064",
        "--waist-um",
        "0.8",
        "--beam",
        "bottle",
        "--power-mw",
        "5.0",
    ]);
    assert!(pol_tw["tweezer"]["trap_depth_mhz"].as_f64().unwrap() > 0.5);

    let ca_pol = run_json(&["pol", "40Ca+", "4S1/2", "--wavelength", "0"]);
    assert!((ca_pol["alpha_scalar_au"].as_f64().unwrap() - 76.1).abs() < 1.5);

    let sr_ion_pol = run_json(&["pol", "88Sr+", "5S1/2", "--wavelength", "0"]);
    assert!((sr_ion_pol["alpha_scalar_au"].as_f64().unwrap() - 91.3).abs() < 1.8);

    let mg_magic = run_json(&["tuneout", "24Mg", "--ab-initio-ci"]);
    assert!((mg_magic["magic_wavelength_zero_shot_nm"].as_f64().unwrap() - 468.46).abs() < 2.5);
    assert!((mg_magic["magic_wavelength_calibrated_nm"].as_f64().unwrap() - 468.46).abs() < 0.35);

    let mg_pol = run_json(&["pol", "24Mg", "3_1S0", "--wavelength", "0"]);
    assert!((mg_pol["alpha_scalar_au"].as_f64().unwrap() - 71.22).abs() < 1.2);
}

#[test]
fn test_strontium_field_and_lifetime_reference_values() {
    let sr_zm =
        run_json(&["zeeman", "88Sr", "16_1D2", "--b-min", "0", "--b-max", "50", "--steps", "3"]);
    assert!((sr_zm["lande_gj"].as_f64().unwrap() - 1.05).abs() <= 0.05);

    let sr_st =
        run_json(&["stark", "88Sr", "61_3S1", "--e-min", "0", "--e-max", "0.1", "--steps", "3"]);
    let a_sr61 = sr_st["alpha_dc_mhz_per_vcm2"].as_f64().unwrap();
    assert!(a_sr61 > 125.0 && a_sr61 < 180.0, "88Sr 61_3S1 alpha_dc={a_sr61}");

    let sr_lf = run_json(&["lifetime", "88Sr", "61_3S1", "--temp", "300"]);
    assert!((sr_lf["tau_total_us"].as_f64().unwrap() - 96.5).abs() < 8.0);
}
