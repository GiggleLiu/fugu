use crate::command::{assert_error, run_json};

#[test]
#[ignore = "requires multiple Rb hyperfine calculations"]
fn test_hyperfine_resolved_transition_spacing() {
    let lower = run_json(&["level", "87Rb", "5S1/2_F2"]);
    let upper = run_json(&["level", "87Rb", "5P1/2_F1"]);
    let tr = run_json(&["transition", "87Rb", "5S1/2_F2", "5P1/2_F1"]);
    let expected = lower["binding_energy_ghz"].as_f64().unwrap()
        - upper["binding_energy_ghz"].as_f64().unwrap();
    let frequency = tr["frequency_ghz"].as_f64().unwrap();
    assert!((frequency - expected).abs() < 1e-9, "{frequency} vs {expected}");
    assert!(tr.get("reduced_e1_ea0").is_none());

    let centre = run_json(&["level", "87Rb", "5S1/2"]);
    let partner = run_json(&["level", "87Rb", "5S1/2_F1"]);
    let lj = partner["binding_energy_ghz"].as_f64().unwrap();
    let uj = lower["binding_energy_ghz"].as_f64().unwrap();
    let cj = centre["binding_energy_ghz"].as_f64().unwrap();
    assert!(((3.0 * lj + 5.0 * uj) / 8.0 - cj).abs() < 1e-9);
    assert_eq!(partner["hyperfine"]["kind"], "stored measurement");
    assert_eq!(lower["hyperfine"]["kind"], "stored measurement");
    assert_eq!(upper["hyperfine"]["kind"], "calculated");
    assert!(centre.get("hyperfine").is_none());
}

#[test]
#[ignore = "requires multiple Rb hyperfine calculations"]
fn test_hyperfine_missing_resolved_energy_reasons() {
    for (args, reason) in [
        (&["level", "87Rb", "20S1/2_F1", "--json"][..], "no hyperfine constant for this state"),
        (&["level", "88Sr", "50_F1", "--json"][..], "FJ shorthand requires"),
        (
            &["level", "41K", "4P3/2_F3", "--json"][..],
            "no evaluated nuclear quadrupole moment Q_barn",
        ),
    ] {
        assert_error(args, reason);
    }
}

#[test]
#[ignore = "requires multiple Rb hyperfine calculations"]
fn test_hyperfine_quadrupole_b_and_resolved_levels() {
    let hfs = run_json(&["hyperfine", "87Rb", "5P3/2"]);
    let a = hfs["a_mhz"].as_f64().unwrap();
    let b = hfs["b_mhz"].as_f64().unwrap();
    assert!((a - 83.0).abs() < 12.0, "A = {a} MHz");
    assert!((b - 11.9).abs() < 3.0, "B = {b} MHz");
    assert_eq!(hfs["levels_of_theory"]["b_ccsd_mhz"], hfs["b_mhz"]);
    assert!(hfs["levels_of_theory"]["b_df_mhz"].is_number());
    assert!(hfs.get("b_reason").is_none());

    let mut centroid = 0.0;
    for f in 0..=3 {
        let level = run_json(&["level", "87Rb", &format!("5P3/2_F{f}")]);
        let shift = &level["hyperfine"];
        assert!((shift["b_mhz"].as_f64().unwrap() - b).abs() < 1e-12);
        centroid += (2 * f + 1) as f64 * shift["shift_mhz"].as_f64().unwrap();
    }
    assert!(centroid.abs() < 1e-12, "weighted shift = {centroid} MHz");

    let upper = run_json(&["level", "87Rb", "5P3/2_F3"]);
    let shift = upper["hyperfine"]["shift_mhz"].as_f64().unwrap();
    assert!((shift - (2.25 * a + 0.25 * b)).abs() < 1e-12);
    let lower = run_json(&["level", "87Rb", "5S1/2_F2"]);
    let transition = run_json(&["transition", "87Rb", "5S1/2_F2", "5P3/2_F3"]);
    let expected = lower["binding_energy_ghz"].as_f64().unwrap()
        - upper["binding_energy_ghz"].as_f64().unwrap();
    assert!((transition["frequency_ghz"].as_f64().unwrap() - expected).abs() < 1e-9);
}
