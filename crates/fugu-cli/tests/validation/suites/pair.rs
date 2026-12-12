use crate::command::run_json;

#[test]
fn test_pair_and_forster_reference_values() {
    let pair = run_json(&["pair", "87Rb", "70S1/2", "--steps", "3"]);
    assert!(pair["c6_ghz_um6"].as_f64().unwrap() > 800.0);

    let pair_het = run_json(&[
        "pair",
        "87Rb",
        "70S1/2",
        "--species2",
        "133Cs",
        "--state2",
        "70S1/2",
        "--steps",
        "3",
    ]);
    assert!((pair_het["c6_ghz_um6"].as_f64().unwrap() - 1127.3).abs() < 35.0);

    let pair_m5 = run_json(&["pair", "87Rb", "53D3/2", "--multipole-order", "5", "--steps", "3"]);
    assert!(pair_m5["c5_ghz_um5"].as_f64().unwrap() > 0.15);
    // Complete order-5 C8 = C8^(dq) + C8^(dd-do) includes coherent dipole-octupole interference (~ -0.65 GHz um^8)
    assert!(pair_m5["c8_ghz_um8"].as_f64().unwrap() < -0.2);

    let forster = run_json(&["forster", "87Rb", "59D3/2", "--max-defect-mhz", "100"]);
    assert!((forster["candidates"][0]["e_res_mv_cm"].as_f64().unwrap() - 32.0).abs() <= 4.0);

    let sr_pair = run_json(&["pair", "88Sr", "60_1S0"]);
    assert!(sr_pair["c6_ghz_um6"].as_f64().unwrap() < -70.0);

    let yb_fj_pair = run_json(&[
        "pair",
        "171Yb",
        "54_F1/2",
        "--mj",
        "-0.5",
        "--b-field",
        "4.88",
        "--theta",
        "90",
        "--steps",
        "3",
    ]);
    assert!((yb_fj_pair["c6_ghz_um6"].as_f64().unwrap() - 34.0).abs() <= 4.5);

    let yb_fj_forster = run_json(&["forster", "171Yb", "54_F3/2", "--max-defect-mhz", "50"]);
    assert!(
        (yb_fj_forster["candidates"][0]["defect_zero_field_mhz"].as_f64().unwrap().abs() - 3.0)
            .abs()
            <= 3.0
    );
}

#[test]
#[ignore = "requires a full Rb Rydberg pair diagonalization"]
fn test_pair_perturbative_and_diagonalized_methods() {
    let pair = run_json(&["pair", "87Rb", "70S1/2", "--steps", "2"]);
    assert_eq!(
        pair["field_methods"]["c6_ghz_um6"].as_array().unwrap().last().unwrap(),
        "perturbative_pair"
    );
    assert_eq!(
        pair["curve"][0]["method"].as_array().unwrap().last().unwrap(),
        "pair_diagonalisation"
    );
}

#[test]
fn test_pair_closed_shell_ground_uses_ccsd_dispersion() {
    let helium = run_json(&[
        "--ab-initio-z",
        "2",
        "--mass",
        "4",
        "--no-cache",
        "pair",
        "1_1S0",
        "--r-min",
        "1",
        "--r-max",
        "2",
        "--steps",
        "2",
    ]);
    assert_eq!(helium["method"], serde_json::json!(["ccsd", "ccsd_response", "casimir_polder"]));
    assert_eq!(helium["atom1"], helium["atom2"]);
    // Two electrons: CCSD is exact, so the EOM and CCSD response coincide.
    let eom = helium["atom1"]["ground_alpha0_eom_au"].as_f64().unwrap();
    assert_eq!(helium["atom1"]["ground_alpha0_ccsd_au"].as_f64(), Some(eom));
    let c6 = helium["c6_au"].as_f64().unwrap();
    assert!((1.4..1.5).contains(&c6), "helium C6 = {c6}");
    assert!(helium["quadrature_spread_au"].as_f64().unwrap() < 1e-6);
    let v1 = helium["curve"][0]["energy_shift_mhz"].as_f64().unwrap();
    let v2 = helium["curve"][1]["energy_shift_mhz"].as_f64().unwrap();
    assert!(v1 < 0.0);
    assert_eq!(v1, 64.0 * v2);
}
