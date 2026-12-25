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
    let c6_phi0 = pair["c6_au"].as_f64().unwrap();
    let exact_c6 = 6.499026705406;
    assert!((c6_phi0 - exact_c6).abs() / exact_c6 < 1.0e-11);
    let phi90 = run_json(&[
        "pair", "1H", "1S1/2", "--theta", "0", "--phi", "90", "--steps", "2", "--dn", "3",
    ]);
    let c6_phi90 = phi90["c6_au"].as_f64().unwrap();
    assert!((c6_phi0 - c6_phi90).abs() < 1.0e-12, "H C6: {c6_phi0} vs {c6_phi90}");
    assert_error(
        &["--json", "pair", "7Li", "20S1/2", "--state2", "2P3/2"],
        "outside the Rydberg model domain",
    );
    assert_error(&["pair", "87Rb", "70S1/2", "--surface-z-um", "5"], "unexpected argument");
    assert_error(
        &["--json", "pair", "85Rb", "41S1/2", "--mj", "1.5", "--e-field", "0.1"],
        "invalid magnetic projection",
    );
    assert_error(
        &["--json", "pair", "88Sr", "5_1S0", "--r-min", "0"],
        "r_min_um must be finite and positive",
    );
    assert_error(
        &["--json", "pair", "88Sr", "5_1S0", "--omega-mhz", "0"],
        "omega_mhz must be finite and positive",
    );
    assert_error(&["--json", "pair", "88Sr", "5_1S0", "--mj", "1"], "invalid magnetic projection");
}

#[test]
fn test_order5_pair_polar_azimuthal_invariance() {
    let pair = |phi| {
        run_json(&[
            "pair",
            "87Rb",
            "53D3/2",
            "--theta",
            "0",
            "--phi",
            phi,
            "--multipole-order",
            "5",
            "--dn",
            "5",
            "--r-min",
            "4",
            "--r-max",
            "4",
            "--steps",
            "1",
        ])
    };
    let phi0 = pair("0");
    let phi90 = pair("90");
    let basis = phi0["basis_size"].as_u64().unwrap();
    assert!(basis > 1);
    assert_eq!(phi90["basis_size"].as_u64().unwrap(), basis);
    let v0 = phi0["curve"][0]["energy_shift_mhz"].as_f64().unwrap();
    let v90 = phi90["curve"][0]["energy_shift_mhz"].as_f64().unwrap();
    assert!(v0.abs() > 1.0e-9, "Rb V(4 µm) = {v0} MHz");
    assert!((v0 - v90).abs() < 1.0e-12, "Rb V(4 µm): {v0} vs {v90} MHz");
    for coefficient in ["c5_ghz_um5", "c6_ghz_um6", "c8_ghz_um8"] {
        let a = phi0[coefficient].as_f64().unwrap();
        let b = phi90[coefficient].as_f64().unwrap();
        assert!(
            a.abs() > 1.0e-9 && (a - b).abs() <= 1.0e-6 * a.abs(),
            "Rb {coefficient}: {a} vs {b}"
        );
    }
}

#[test]
fn test_forster_candidates() {
    let output =
        run_json(&["forster", "7Li", "15D3/2", "--max-defect-mhz", "10000", "--max-e-field", "0"]);
    assert_eq!(output["species1"], "7Li");
    assert!(!output["candidates"].as_array().unwrap().is_empty());
    assert!(output["uncertainty"]["defect_mhz_unc"].as_f64().unwrap() > 0.0);
}
