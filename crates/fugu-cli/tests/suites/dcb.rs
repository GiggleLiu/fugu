use crate::command::{run_json, run_raw};

#[test]
fn test_dcb_cc_report_and_error_contract() {
    let (z, mass, l, radius, sector) = ("3", "7", "1", "25", "OneValenceEa");
    let report = run_json(&[
        "dcb",
        "--z",
        z,
        "--mass-number",
        mass,
        "--cc",
        "--l-max",
        l,
        "--n-virt",
        "2",
        "--n-spans",
        "20",
        "--r-max",
        radius,
    ]);
    assert_eq!(report["sector_kind"], sector);
    assert_eq!(report["method"], serde_json::json!(["ccsd"]));
    assert_eq!(report["mass_number"].as_u64(), Some(mass.parse().unwrap()));
    assert_eq!(report["n_fno"], 2);
    assert!(report["core_corr_au"].as_f64().unwrap() < 0.0);
    let states = report["states"].as_array().unwrap();
    let sector_method = "ea_eom_ccsd";
    assert!(states.iter().any(|state| state["method"] == serde_json::json!([sector_method])));
    assert!(states[0]["alpha0_au"].as_f64().unwrap() > 0.0);
    assert!(states.iter().any(|state| state["lifetime_s"].as_f64().is_some_and(|t| t > 0.0)));
    assert!(states[0]["hfs_a_per_gi_mhz"].as_f64().unwrap().is_finite());
    assert!(states[0]["hfs_b_mhz"].is_null());
    assert!(report["transitions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|line| line["multipole"] == "E1" && line["einstein_a_s_inv"].as_f64().unwrap() > 0.0));
    for args in [&["dcb", "--z", "0"][..], &["dcb", "--z", "3", "--no-breit", "--gaunt-only"][..]] {
        let output = run_raw(args);
        assert!(!output.status.success(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stderr.is_empty() && !stderr.contains("panicked at"), "{stderr}");
    }
}
