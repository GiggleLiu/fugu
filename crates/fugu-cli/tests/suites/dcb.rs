use crate::command::{assert_error, run_json, run_raw};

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
    assert_eq!(report["recoil_mode"], "RelativisticShabaev");
    let expected_li_mass = fugu::DcbConfig::standard(3, Some(7), 1).nuclear_mass_amu;
    #[cfg(feature = "embedded-data")]
    assert!((expected_li_mass - 7.016_003_434).abs() < 1e-5);
    assert!((report["recoil_mass_amu"].as_f64().unwrap() - expected_li_mass).abs() < 1e-12);
    assert_eq!(report["n_fno"], 2);
    let no_recoil_cc = run_json(&[
        "dcb",
        "--z",
        z,
        "--mass-number",
        mass,
        "--cc",
        "--no-recoil",
        "--no-pol",
        "--no-relaxed",
        "--l-max",
        l,
        "--n-virt",
        "2",
        "--n-spans",
        "20",
        "--r-max",
        radius,
    ]);
    assert_eq!(no_recoil_cc["recoil_mode"], "None");
    assert!(no_recoil_cc["recoil_mass_amu"].is_null());
    assert_ne!(no_recoil_cc["states"][0]["energy_au"], report["states"][0]["energy_au"]);
    assert!(report["core_corr_au"].as_f64().unwrap() < 0.0);
    let states = report["states"].as_array().unwrap();
    let transitions = report["transitions"].as_array().unwrap();
    let sector_method = "ea_eom_ccsd";
    let expected_methods = serde_json::json!([sector_method, "ea_ccsd_response"]);
    assert!(states.iter().any(|state| state["method"] == serde_json::json!([sector_method])));
    assert!(states[0]["alpha0_au"].as_f64().unwrap() > 0.0);
    assert!(states.iter().any(|state| state["lifetime_s"].as_f64().is_some_and(|t| t > 0.0)));
    for state in states {
        let Some(lifetime) = state["lifetime_s"].as_f64() else {
            continue;
        };
        assert_eq!(state["field_methods"]["lifetime_s"], expected_methods);
        let label = state["label"].as_str().unwrap();
        let total_rate: f64 = transitions
            .iter()
            .filter(|line| line["upper"].as_str() == Some(label))
            .map(|line| line["einstein_a_s_inv"].as_f64().unwrap())
            .sum();
        assert!(
            (lifetime * total_rate - 1.0).abs() <= 1e-12,
            "{label}: lifetime {lifetime} vs rate sum {total_rate}"
        );
    }
    assert!(states[0]["hfs_a_per_gi_mhz"].as_f64().unwrap().is_finite());
    assert!(states[0]["hfs_b_mhz"].is_null());
    assert!(transitions.iter().all(|line| line["method"] == expected_methods));
    assert!(transitions
        .iter()
        .any(|line| line["multipole"] == "E1" && line["einstein_a_s_inv"].as_f64().unwrap() > 0.0));
    for args in [
        &["dcb", "--z", "0"][..],
        &["dcb", "--z", "3", "--no-breit", "--gaunt-only"][..],
        &["dcb", "--z", "3", "--no-recoil"][..],
        &["dcb", "--cc", "--z", "3", "--mass-number", "0"][..],
    ] {
        let output = run_raw(args);
        assert!(!output.status.success(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stderr.is_empty() && !stderr.contains("panicked at"), "{stderr}");
    }
}

#[test]
fn test_dcb_cc_c6_rejects_invalid_modes_and_budgets() {
    assert_error(&["dcb", "--z", "2", "--c6"], "requires --cc or --ccsdpt");
    // The old route must still parse. Invalid Z stops it before any solve.
    assert_error(&["dcb", "--z", "0", "--ccsdpt", "--c6"], "--z must be >= 1");
    assert_error(&["dcb", "--z", "3", "--cc", "--c6"], "closed-shell");
    let base = &["dcb", "--z", "2", "--cc", "--c6"][..];
    // The default basis must clear preflight without a large calculation.
    assert_error(
        &[base, &["--l-max", "3", "--n-virt", "4", "--c6-timeout-ms", "1"]].concat(),
        "time budget exceeded",
    );
    assert_error(&[base, &["--c6-timeout-ms", "1"]].concat(), "time budget exceeded");
    for flag in ["--triples", "--no-pol"] {
        assert_error(&[base, &[flag]].concat(), "cannot be used with");
    }
    for (flag, value) in [("--c6-timeout-ms", "300001"), ("--c6-memory-mib", "513")] {
        assert_error(&[base, &[flag, value]].concat(), "invalid value");
    }
    for flag in ["--l-max", "--n-virt", "--n-spans"] {
        assert_error(&[base, &[flag, &usize::MAX.to_string()]].concat(), "workspace estimate");
    }
}

#[test]
fn test_dcb_cc_c6_budget_failure_and_recovery() {
    let base = &[
        "dcb",
        "--cc",
        "--c6",
        "--z",
        "2",
        "--mass-number",
        "4",
        "--l-max",
        "1",
        "--n-virt",
        "3",
        "--n-spans",
        "18",
    ][..];
    assert_error(&[base, &["--c6-memory-mib", "1"]].concat(), "exceeds 1 MiB budget");
    assert_error(&[base, &["--c6-timeout-ms", "1"]].concat(), "time budget exceeded");
    let report = run_json(base);
    assert_eq!(report["method"], serde_json::json!(["ccsd", "ccsd_response", "casimir_polder"]));
    assert_eq!(report["basis"]["recoil"], "RelativisticShabaev");
    let expected_he_mass = fugu::DcbConfig::standard(2, Some(4), 0).nuclear_mass_amu;
    assert!(
        (report["basis"]["recoil_mass_amu"].as_f64().unwrap() - expected_he_mass).abs() < 1e-12
    );
    assert_eq!(report["atom1"], report["atom2"]);
    let atom = &report["atom1"];
    // For two electrons EE-EOM and CCSD response agree in the same basis.
    assert_eq!(atom["ground_alpha0_ccsd_au"], atom["ground_alpha0_eom_au"]);
    assert!(atom["ground_alpha0_ccsd_au"].as_f64().unwrap() > 0.);
    assert_eq!(report["n_quad_coarse"], 16);
    assert_eq!(report["n_quad"], 24);
    let fine = report["c6_au"].as_f64().unwrap();
    let coarse = report["c6_coarse_au"].as_f64().unwrap();
    let spread = report["quadrature_spread_au"].as_f64().unwrap();
    assert!(fine > 0. && coarse > 0. && (spread - (fine - coarse).abs()).abs() < 1e-14);
    let no_recoil = run_json(&[base, &["--no-recoil"]].concat());
    assert_eq!(no_recoil["basis"]["recoil"], "None");
    assert!(no_recoil["basis"]["recoil_mass_amu"].is_null());
    assert_ne!(no_recoil["c6_au"], report["c6_au"]);
    assert_eq!(report["uncertainty_status"], "unavailable");
    assert_eq!(report["model_discrepancy_status"], "model_discrepancy_unquantified");
    let usage = &report["resources"];
    assert_eq!(usage["cache"], "disabled");
    assert_eq!(usage["workers"], 1);
    assert_eq!(usage["atom_solves"], 1);
    assert_eq!(usage["frequency_nodes"], 40);
    assert_eq!(usage["timeout_ms"], 300_000);
    assert_eq!(usage["workspace_limit_mib"], 512);
    assert!(usage["estimated_workspace_bytes"].as_u64().unwrap() > 0);
}

#[test]
fn test_dcb_cc_dea_and_divalent_hyperfine_cli_contract() {
    let report = run_json(&[
        "dcb",
        "--z",
        "4",
        "--mass-number",
        "9",
        "--cc",
        "--dea",
        "--l-max",
        "1",
        "--n-virt",
        "2",
        "--n-spans",
        "16",
        "--r-max",
        "25",
    ]);
    assert_eq!(report["sector_kind"], "TwoValenceDea");
    assert_eq!(report["method"], serde_json::json!(["ccsd"]));
    let states = report["states"].as_array().unwrap();
    assert_eq!(states[0]["label"], "1S0");
    assert_eq!(states[0]["method"], serde_json::json!(["dea_eom_ccsd"]));
    assert!(report["transitions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|line| line["multipole"] == "E1" && line["einstein_a_s_inv"].as_f64().unwrap() > 0.0));

    // CLI divalent hyperfine input-validation contract (fast; full 9Be/43Ca/87Sr accuracy is in validation suite).
    assert_error(&["hyperfine", "88Sr", "5_3P1"], "nuclear spin is zero");
    assert_error(&["hyperfine", "87Sr", "5_3P0"], "J = 0");
    assert_error(&["hyperfine", "87Sr", "5S1/2"], "integer-J LSJ state");
}

#[test]
fn test_dcb_cc_cbs_report_and_flag_conflicts() {
    let args = [
        "dcb",
        "--z",
        "3",
        "--mass-number",
        "7",
        "--cc",
        "--cbs",
        "--triples",
        "--no-pol",
        "--no-relaxed",
        "--l-max",
        "3",
        "--n-virt",
        "2",
        "--n-spans",
        "18",
        "--r-max",
        "25",
    ];
    let report = run_json(&args);
    assert_eq!(report["cbs_l_pair"], serde_json::json!([2, 3]));
    assert_eq!(report["qed_model"], "FlambaumGinges2005");
    assert!(report["core_corr_cbs_au"].is_number());
    let state = &report["states"][0];
    assert!(state["cbs_energy_cm"].is_number());
    assert!(state["triples_shift_cm"].is_null());
    assert!(state["triples_cbs_shift_cm"].is_null());
    assert_eq!(
        state["field_methods"]["cbs_energy_cm"],
        serde_json::json!(["ea_eom_ccsdt", "cbs_extrapolation"])
    );
    let text = run_raw(&args);
    assert!(text.status.success());
    let table = String::from_utf8(text.stdout).unwrap();
    for label in ["EA-EOM-CCSDT", "Core correlation (CBS l=2,3)", "Δ_CBS cm⁻¹", "E_CBS cm⁻¹"]
    {
        assert!(table.contains(label), "{table}");
    }

    let base = ["dcb", "--z", "3", "--cc", "--cbs"];
    assert_error(&[&base[..], &["--l-max", "2"]].concat(), "requires l_max >= 3");
    assert_error(&[&base[..], &["--c6"]].concat(), "cannot be used with");
    assert_error(&[&base[..], &["--dea"]].concat(), "even-electron");
}
