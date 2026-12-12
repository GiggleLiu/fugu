use crate::command::run_json;

#[test]
fn test_fit_mqdt_holdout_accounting() {
    let base =
        run_json(&["fit-mqdt", "--species", "88Sr", "--series", "1D2,3D2", "--from-anchors"]);
    let held = run_json(&[
        "fit-mqdt",
        "--species",
        "88Sr",
        "--series",
        "1D2,3D2",
        "--from-anchors",
        "--train-n-max",
        "12",
    ]);
    let holdout = held["holdout"].as_array().expect("holdout array");
    assert!(!holdout.is_empty());
    for h in holdout {
        assert!(h["n"].as_u64().unwrap() > 12);
        let exp = h["exp_cm"].as_f64().unwrap();
        let pred = h["pred_cm"].as_f64().unwrap();
        assert!((h["resid_cm"].as_f64().unwrap() - (pred - exp)).abs() < 1e-9);
    }
    assert!(held["n_train"].as_u64().unwrap() < base["n_train"].as_u64().unwrap());
    let rms = held["holdout_rms_cm"].as_f64().unwrap();
    let want = (holdout.iter().map(|h| h["resid_cm"].as_f64().unwrap().powi(2)).sum::<f64>()
        / holdout.len() as f64)
        .sqrt();
    assert!(rms.is_finite() && (rms - want).abs() < 1e-9);

    assert_eq!(base["n_train"], 14);
    assert!(base.get("holdout").is_none());
    assert!(base.get("holdout_rms_cm").is_none());
}
#[test]
fn test_fit_mqdt_reports_unpredicted_holdouts() {
    // n <= 5 leaves no training levels: the fit refuses, but all 14 measured
    // anchors must still be listed as held out, with pred_cm = null.
    let v = run_json(&[
        "fit-mqdt",
        "--species",
        "88Sr",
        "--series",
        "1D2,3D2",
        "--from-anchors",
        "--train-n-max",
        "5",
    ]);
    let holdout = v["holdout"].as_array().expect("holdout array");
    assert_eq!(holdout.len(), 14);
    assert!(holdout.iter().all(|h| h["pred_cm"].is_null() && h["resid_cm"].is_null()));
    assert_eq!(v["holdout_missing"].as_u64().unwrap(), 14);
    assert!(v["holdout_rms_cm"].is_null());
}
