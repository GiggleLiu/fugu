use fugu_wasm::eval_json;
use serde_json::Value;

#[test]
fn test_wasm_rpc_reference_values() {
    let pol: Value =
        serde_json::from_str(&eval_json(r#"{"op":"pol","species":"87Rb","wavelength_nm":1064.0}"#))
            .unwrap();
    assert_eq!(pol["ok"], true);
    assert!(pol["result"]["alpha_scalar_au"].as_f64().unwrap() > 600.0);
    assert!(pol["uncertainty"]["alpha_scalar_au_unc"].as_f64().unwrap() > 0.0);

    let pol_sr: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pol","species":"87Sr","wavelength_nm":813.427}"#,
    ))
    .unwrap();
    assert_eq!(pol_sr["ok"], true);
    let a1 = pol_sr["result"]["alpha_scalar_au"].as_f64().unwrap();
    let a3 = pol_sr["result"]["alpha_3p0_au"].as_f64().unwrap();
    assert!(a1 > 200.0 && (a1 - a3).abs() < 2.0, "Sr magic pol: a1={a1}, a3={a3}");

    let br: Value = serde_json::from_str(&eval_json(
        r#"{"op":"breit_rabi","species":"87Rb","b_min":0.0,"b_max":10.0,"steps":3}"#,
    ))
    .unwrap();
    assert_eq!(br["ok"], true);
    assert!((br["result"]["points"][2]["clock_shift_khz"].as_f64().unwrap() - 57.5).abs() < 0.5);

    let ryd_yb: Value = serde_json::from_str(&eval_json(
        r#"{"op":"rydberg_state","species":"174Yb","n":50,"l":0,"j":0.0,"temp_k":300.0}"#,
    ))
    .unwrap();
    assert_eq!(ryd_yb["ok"], true);
    assert!(
        (ryd_yb["level"]["energy_cm"].as_f64().unwrap() - 50390.58279).abs() < 0.005,
        "174Yb 50_1S0 E={}",
        ryd_yb["level"]["energy_cm"]
    );

    let pair: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pair","species":"87Rb","n":70,"l":0,"j":0.5,"r_min":4.0,"r_max":10.0,"steps":5,"omega_mhz":2.0}"#,
    ))
    .unwrap();
    assert_eq!(pair["ok"], true);
    assert!(pair["result"]["c6_ghz_um6"].as_f64().unwrap() > 800.0);

    let het: Value = serde_json::from_str(&eval_json(
        r#"{"op":"pair","species":"88Sr","n":60,"l":0,"s":0,"j":0.0,"species2":"174Yb","n2":60,"l2":0,"s2":0,"j2":0.0,"r_min":3.5,"r_max":8.0,"steps":4}"#,
    ))
    .unwrap();
    assert_eq!(het["ok"], true);
    assert_eq!(het["result"]["species2"], "174Yb");
    assert!(het["result"]["c6_ghz_um6"].as_f64().unwrap().abs() > 1.0);
}
