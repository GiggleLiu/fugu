use crate::command::run_json;

#[test]
fn test_dcb_li7_df_and_lccsd_accuracy() {
    // 1. Happy-path DF-only JSON on 7Li with ablation flags (--no-breit --no-qed)
    let df_li = run_json(&[
        "dcb",
        "--z",
        "3",
        "--mass-number",
        "7",
        "--no-breit",
        "--no-qed",
        "--df-only",
        "--l-max",
        "2",
        "--n-spans",
        "18",
    ]);
    assert_eq!(df_li["z"].as_u64(), Some(3));
    assert_eq!(df_li["z_net"].as_u64(), Some(1));
    assert_eq!(df_li["breit"].as_str(), Some("none"));
    assert_eq!(df_li["qed"].as_str(), Some("none"));
    assert_eq!(df_li["method_detail"].as_str(), Some("4c-DKB-DC+RPA"));
    assert_eq!(df_li["scf_converged"].as_bool(), Some(true));
    assert_eq!(df_li["rpa_converged"].as_bool(), Some(true));
    assert!(df_li["i_s_sd_cm"].is_null());
    assert!((df_li["i_s_df_cm"].as_f64().unwrap() - 43087.0).abs() < 30.0);

    // 2. Happy-path full LCCSD JSON on 7Li (small fast cavity)
    let sd_li = run_json(&[
        "dcb",
        "--z",
        "3",
        "--mass-number",
        "7",
        "--l-max",
        "3",
        "--n-spans",
        "20",
        "--n-virt",
        "14",
    ]);
    assert_eq!(sd_li["lccsd_converged"].as_bool(), Some(true));
    assert_eq!(
        sd_li["method_detail"].as_str(),
        Some("4c-DKB-DCB+QED(fg2005)+RPA+LCCSD (zero lambda_l scaling)")
    );
    assert!((sd_li["i_s_sd_cm"].as_f64().unwrap() - 43487.15).abs() < 80.0);
    assert!((sd_li["alpha0_sd_au"].as_f64().unwrap() - 164.11).abs() < 2.0);
}
#[test]
fn test_dcb_li7_and_he4_ccsdpt_and_bloch_accuracy() {
    // 1. Focal nonlinear CBS-EA-CCSD(T) + Brueckner + 4c RPA on 7Li
    let cc_li = run_json(&["dcb", "--z", "3", "--mass-number", "7", "--ccsdpt"]);
    assert_eq!(cc_li["ccsd_converged"].as_bool(), Some(true));
    assert!((cc_li["i_s_ccsdpt_cm"].as_f64().unwrap() - 43487.2).abs() < 60.0);
    assert!((cc_li["d1_au"].as_f64().unwrap() - 3.317).abs() < 0.02);
    assert!((cc_li["alpha0_ccsdpt_au"].as_f64().unwrap() - 164.2).abs() < 1.5);

    // 2. Pure ab initio 4c Dirac-Bloch QDT on 7Li
    let bq_li = run_json(&["dcb", "--z", "3", "--mass-number", "7", "--bloch-qdt"]);
    let d0_s = bq_li["series"]["S1/2"]["ritz"][0].as_f64().unwrap();
    assert!((d0_s - 0.3995).abs() < 0.015, "7Li Bloch-QDT S1/2 delta_0={d0_s}");

    // 3. Pure ab initio 4c divalent Dirac-Bloch MQDT on 4He
    let bm_he = run_json(&["dcb", "--z", "2", "--mass-number", "4", "--bloch-mqdt"]);
    let secs = bm_he["sectors"].as_array().unwrap();
    assert!(secs.len() >= 8);
    let mu_1s0 = secs[0]["eigen_mus_nu40"][0].as_f64().unwrap();
    assert!((mu_1s0 - 0.140).abs() < 0.02, "4He Bloch-MQDT 1S0 mu={mu_1s0}");

    // 4. Global --ab-initio-dcb bridge into Rydberg level calculation on 7Li
    let lv_li =
        run_json(&["--ab-initio-z", "3", "--mass", "7.016", "--ab-initio-dcb", "level", "70S1/2"]);
    assert_eq!(lv_li["method_detail"].as_str(), Some("ab_initio_4c_bloch_qdt"));
    let qd = lv_li["quantum_defect"].as_f64().unwrap();
    assert!((qd - 0.3995).abs() < 0.015, "7Li --ab-initio-dcb 70S1/2 qd={qd}");
}

#[test]
fn test_dcb_cc_c6_helium_quadrature() {
    let helium = run_json(&[
        "dcb",
        "--cc",
        "--c6",
        "--z",
        "2",
        "--mass-number",
        "4",
        "--l-max",
        "2",
        "--n-virt",
        "12",
        "--n-spans",
        "32",
    ]);
    let c6 = helium["c6_au"].as_f64().unwrap();
    assert!((1.4..1.5).contains(&c6), "helium C6 = {c6}");
    assert!(helium["quadrature_spread_au"].as_f64().unwrap() < 1e-6);
}
