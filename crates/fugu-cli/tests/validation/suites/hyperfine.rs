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
        (&["level", "87Rb", "5P3/2_F3", "--json"][..], "needs the quadrupole constant B"),
    ] {
        assert_error(args, reason);
    }
}
