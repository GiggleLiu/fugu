use crate::command::run_json;

#[test]
fn test_pair_and_forster_reference_values() {
    let pair = run_json(&["pair", "87Rb", "70S1/2", "--steps", "3"]);
    assert!(pair["c6_ghz_um6"].as_f64().unwrap() > 800.0);

    let h_phi0 = run_json(&[
        "pair", "1H", "1S1/2", "--theta", "0", "--phi", "0", "--steps", "2", "--dn", "3",
    ]);
    let c6_p0 = h_phi0["c6_au"].as_f64().unwrap();
    assert!((c6_p0 - 6.499026705406).abs() / 6.499026705406 < 1.0e-11);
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
