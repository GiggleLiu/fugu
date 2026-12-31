use serde_json::Value;

use crate::command::{assert_error, run_json};

#[test]
fn test_hyperfine_reports_theory_and_stored_measurement() {
    let result = run_json(&["hyperfine", "7Li", "2S1/2"]);
    let levels = result["levels_of_theory"].as_object().unwrap();
    assert_eq!(result["method"], serde_json::json!(["ea_eom_ccsd", "ea_ccsd_response"]));
    assert_eq!(levels.len(), 2);
    for name in ["a_df_mhz", "a_ccsd_mhz"] {
        assert!(levels[name].as_f64().unwrap().is_finite());
    }
    assert_eq!(result["a_mhz"], levels["a_ccsd_mhz"]);
    assert!(result["bohr_weisskopf_rel_shift"].is_number());
    assert_eq!(result["ccsd_converged"], true);
    assert_eq!(result["nuclear"]["spin"], 1.5);
    assert!(result["nuclear"]["mu_n"].is_number());
    assert!(result["nuclear"]["sigma"].is_number());
    assert_eq!(result["nuclear"]["magnetization_model"]["kind"], "single_particle_shell");
    let stored = &result["stored"];
    assert_eq!(stored["kind"], "stored measurement");
    let interval = fugu::load_atom("7Li").unwrap().ground_hfs_ghz.unwrap();
    let value = interval.value * 1000.0 / 2.0;
    // Compare like with like. The JSON reader can round a decimal at the
    // last bit, so exercise the same wire conversion on the expected value.
    let expected: Value = serde_json::from_str(&serde_json::to_string(&value).unwrap()).unwrap();
    assert_eq!(stored["a_mhz"], expected);
    assert_eq!(stored["source"], interval.source);
    assert_ne!(result["a_mhz"], stored["a_mhz"]);
    assert_eq!(result.get("b_mhz"), Some(&Value::Null));
    assert_eq!(result["b_reason"], "J < 1 (no electric quadrupole interaction)");
    assert_error(&["hyperfine", "88Sr+", "5S1/2", "--json"], "nuclear spin is zero");
}

#[test]
fn test_hyperfine_principal_transition_matches_resolved_levels() {
    let species = "87Sr";
    let lower = "30_3S1_F11/2";
    let upper = "30_1S0_F9/2";
    let first = run_json(&["level", species, lower]);
    let second = run_json(&["level", species, upper]);
    assert_eq!(first["input_number_kind"], "principal_quantum_number");
    assert!(first["triplet_fraction"].as_f64().unwrap() > 0.5);
    let transition = run_json(&["transition", species, lower, upper]);
    let interval = (second["energy_cm"].as_f64().unwrap() - first["energy_cm"].as_f64().unwrap())
        .abs()
        * fugu::constants::CM_TO_GHZ;
    assert!((transition["frequency_ghz"].as_f64().unwrap() - interval).abs() < 1e-9);
}

#[test]
fn test_hyperfine_labels_resolve_or_explain_rejection() {
    let effective = run_json(&["level", "87Sr", "50_F9/2"]);
    assert_eq!(effective["input_number_kind"], "effective_quantum_number");
    assert!((50.0..51.0).contains(&effective["nu"].as_f64().unwrap()));
    assert_error(&["level", "87Sr", "30_1S0_F11/2", "--json"], "allowed F values are 9/2");
    assert_error(&["level", "87Sr", "120_3S1_F11/2", "--json"], "principal-n window");
}

#[test]
fn test_hyperfine_hydrogen_resolved_level_names_its_methods() {
    let allowed = run_json(&["level", "1H", "2P3/2_F2"]);
    assert_eq!(allowed["hyperfine"]["f"], 2.0);
    assert_eq!(
        allowed["hyperfine"]["method"],
        serde_json::json!(["hydrogen_analytic", "bound_state_qed", "angular_algebra"])
    );
    // 1H 4P1/2_F1 is solved directly in an automatically expanded cavity without wall bias.
    let p4 = run_json(&["level", "1H", "4P1/2_F1"]);
    assert_eq!(
        p4["hyperfine"]["method"],
        serde_json::json!(["hydrogen_analytic", "bound_state_qed", "angular_algebra"])
    );
    let a4 = p4["hyperfine"]["a_mhz"].as_f64().unwrap();
    assert!((7.39..7.42).contains(&a4), "expected uncompressed 1H 4P1/2 A ≈ 7.403 MHz, got {a4}");

    // Analytic bound-state QED is independent of DF cavity limits: `hyperfine` and `level`
    // return identical A for 1H 9P1/2 and 10P1/2 without clamped-wall compression warnings.
    let h9p = run_json(&["hyperfine", "1H", "9P1/2"]);
    let p9 = run_json(&["level", "1H", "9P1/2_F1"]);
    assert!(h9p.get("box_warning").is_none());
    assert_eq!(h9p["box_edge_weight"], 0.0);
    assert_eq!(h9p["nuclear"]["magnetization_model"]["kind"], "point");
    assert!(h9p["levels_of_theory"]["df_box_edge_weight"].as_f64().unwrap() > 1e-4);
    assert_eq!(h9p["levels_of_theory"]["df_magnetization_model"]["kind"], "uniform_ball");
    assert_eq!(p9["hyperfine"]["a_mhz"], h9p["a_mhz"]);

    let h10p = run_json(&["hyperfine", "1H", "10P1/2"]);
    let p10 = run_json(&["level", "1H", "10P1/2_F1"]);
    assert_eq!(
        p10["hyperfine"]["method"],
        serde_json::json!(["hydrogen_analytic", "bound_state_qed", "angular_algebra"])
    );
    let a10 = p10["hyperfine"]["a_mhz"].as_f64().unwrap();
    assert!((0.470..0.476).contains(&a10), "expected 1H 10P1/2 A ≈ 0.4734 MHz, got {a10}");
    assert_eq!(p10["hyperfine"]["a_mhz"], h10p["a_mhz"]);

    // 1H 1S1/2 exposes evaluated_zemach as the primary nuclear model and uniform_ball as DF baseline.
    let h1s = run_json(&["hyperfine", "1H", "1S1/2"]);
    assert_eq!(h1s["nuclear"]["magnetization_model"]["kind"], "evaluated_zemach");
    assert_eq!(h1s["levels_of_theory"]["df_magnetization_model"]["kind"], "uniform_ball");
    assert!(h1s["levels_of_theory"]["df_bohr_weisskopf_rel_shift"].is_number());

    // 2H 2P3/2 labels quadrupole B as hydrogen-analytic rather than bound-state QED.
    let d2p3 = run_json(&["hyperfine", "2H", "2P3/2"]);
    assert!(d2p3["levels_of_theory"]["b_hydrogen_analytic_mhz"].is_number());
    assert!(d2p3["levels_of_theory"].get("b_bound_qed_mhz").is_none());

    // Diffuse untabulated 1H 10S1/2_F1 preserves its 3S1/2 scaling provenance on the level.
    let s10 = run_json(&["level", "1H", "10S1/2_F1"]);
    assert_eq!(s10["hyperfine"]["kind"], "scaled from anchor");
    assert_eq!(s10["hyperfine"]["qdt_scaling"]["anchor_state"], "3S1/2");
    assert!(s10["hyperfine"]["source"].as_str().unwrap().contains("3S1/2"));

    // Resolved transitions distinguish hyperfine-only QED (PointDirac) from full spectral --bound-qed.
    let tr_default = run_json(&["transition", "1H", "2S1/2_F1", "2P1/2_F1"]);
    let tr_qed = run_json(&["transition", "1H", "2S1/2_F1", "2P1/2_F1", "--bound-qed"]);
    assert_eq!(tr_default["electronic_spectrum"], "point_dirac_reduced_mass");
    assert_eq!(tr_default["electronic_method"], serde_json::json!(["hydrogen_analytic"]));
    assert_eq!(
        tr_default["hyperfine_method"],
        serde_json::json!(["hydrogen_analytic", "bound_state_qed", "angular_algebra"])
    );
    assert_eq!(tr_qed["electronic_spectrum"], "point_dirac_bound_qed");
    assert_eq!(
        tr_qed["electronic_method"],
        serde_json::json!(["hydrogen_analytic", "bound_state_qed"])
    );
    assert_ne!(tr_default["electronic_spectrum"], tr_qed["electronic_spectrum"]);

    // Point-Dirac levels with bound-state QED hyperfine shifts distinguish electronic vs hyperfine caveats,
    // reporting Zemach finite-size corrections only for S states and spin-orbit recoil for l >= 1.
    let s2 = run_json(&["level", "1H", "2S1/2_F1"]);
    let caveat_s = s2["uncertainty"]["caveat"].as_str().unwrap();
    assert!(caveat_s.contains("Electronic spectrum uses reduced mass only"), "{caveat_s}");
    assert!(caveat_s.contains("Zemach"), "{caveat_s}");
    let p2 = run_json(&["level", "1H", "2P1/2_F1"]);
    let caveat_p = p2["uncertainty"]["caveat"].as_str().unwrap();
    assert!(caveat_p.contains("spin-orbit recoil"), "{caveat_p}");
    assert!(!caveat_p.contains("Zemach"), "{caveat_p}");

    // Diffuse scaled hydrogen transitions preserve per-endpoint anchor provenance.
    let tr_10s = run_json(&["transition", "1H", "10S1/2_F1", "10S1/2_F0"]);
    assert_eq!(tr_10s["hyperfine_qdt_scaling"]["state1"]["anchor_state"], "3S1/2");
    assert_eq!(tr_10s["hyperfine_qdt_scaling"]["state2"]["anchor_state"], "3S1/2");
}

#[test]
fn test_hyperfine_explicit_qdt_scaling_cli_and_validation() {
    let anchor = run_json(&["hyperfine", "7Li", "3S1/2"]);
    let scaled = run_json(&[
        "hyperfine",
        "7Li",
        "6S1/2",
        "--qdt-anchor",
        "3S1/2",
        "--ritz-mu",
        "0.3995101,0.029",
        "--ritz-convention",
        "iterative",
    ]);
    assert_eq!(
        scaled["method"],
        serde_json::json!(["ea_eom_ccsd", "ea_ccsd_response", "ritz_quantum_defect"])
    );
    let qdt = &scaled["qdt_scaling"];
    assert_eq!(qdt["anchor_state"], "3S1/2");
    let scale = qdt["scale_factor"].as_f64().unwrap();
    let expected_a = anchor["a_mhz"].as_f64().unwrap() * scale;
    assert!((scaled["a_mhz"].as_f64().unwrap() - expected_a).abs() < 1e-10);
    assert!(scaled.get("box_warning").is_none());

    // Explicit --anchor-nu / --target-nu scaling on 1H 2P1/2 -> 4P1/2 gives exact 1/8 ratio.
    let h2p = run_json(&["hyperfine", "1H", "2P1/2"]);
    let h4p_qdt = run_json(&[
        "hyperfine",
        "1H",
        "4P1/2",
        "--qdt-anchor",
        "2P1/2",
        "--anchor-nu",
        "2.0",
        "--target-nu",
        "4.0",
    ]);
    assert!((h4p_qdt["qdt_scaling"]["scale_factor"].as_f64().unwrap() - 0.125).abs() < 1e-14);
    assert!(
        (h4p_qdt["a_mhz"].as_f64().unwrap() - h2p["a_mhz"].as_f64().unwrap() * 0.125).abs() < 1e-11
    );
    assert!(h4p_qdt["levels_of_theory"].get("a_bound_qed_mhz").is_none());
    assert!(h2p["levels_of_theory"]["a_bound_qed_mhz"].is_number());

    // Invalid flag combinations and diffuse anchors are rejected cleanly.
    assert_error(&["hyperfine", "7Li", "6S1/2", "--ritz-mu", "0.4"], "require --qdt-anchor");
    assert_error(&["hyperfine", "7Li", "6S1/2", "--qdt-anchor", "3S1/2"], "requires either");
    assert_error(
        &[
            "hyperfine",
            "7Li",
            "6S1/2",
            "--qdt-anchor",
            "3S1/2",
            "--ritz-mu",
            "0.4",
            "--anchor-nu",
            "2.6",
        ],
        "cannot be combined",
    );
    assert_error(
        &[
            "hyperfine",
            "1H",
            "12S1/2",
            "--qdt-anchor",
            "9S1/2",
            "--anchor-nu",
            "9.0",
            "--target-nu",
            "12.0",
        ],
        "not cleanly localized",
    );
}

#[test]
fn test_hyperfine_auto_qdt_matches_explicit_and_rejects_missing_series() {
    let li = fugu::load_atom("7Li").unwrap();
    let qd = li.quantum_defects.as_ref().unwrap();
    let coefs = qd.series.get("S1/2").unwrap();
    let mu_arg = coefs.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",");
    let auto = run_json(&["hyperfine", "7Li", "60S1/2", "--auto-qdt"]);
    let explicit = run_json(&[
        "hyperfine",
        "7Li",
        "60S1/2",
        "--qdt-anchor",
        "6S1/2",
        "--ritz-mu",
        &mu_arg,
        "--ritz-convention",
        "iterative",
    ]);
    assert_eq!(auto["qdt_scaling"]["anchor_state"], "6S1/2");
    assert_eq!(
        auto["qdt_scaling"]["ritz_coefficients"],
        explicit["qdt_scaling"]["ritz_coefficients"]
    );
    assert_eq!(auto["qdt_scaling"]["ritz_convention"], explicit["qdt_scaling"]["ritz_convention"]);
    assert_eq!(
        auto["method"],
        serde_json::json!(["ea_eom_ccsd", "ea_ccsd_response", "ritz_quantum_defect"])
    );
    let a_auto = auto["a_mhz"].as_f64().unwrap();
    let a_exp = explicit["a_mhz"].as_f64().unwrap();
    assert!((a_auto - a_exp).abs() / a_exp.abs() < 1e-12, "auto={a_auto} explicit={a_exp}");

    // Explicit in-domain --qdt-anchor combined with --auto-qdt uses the requested anchor.
    let auto_7s = run_json(&["hyperfine", "7Li", "60S1/2", "--auto-qdt", "--qdt-anchor", "7S1/2"]);
    assert_eq!(auto_7s["qdt_scaling"]["anchor_state"], "7S1/2");
    // Out-of-domain anchor below n_min=6 is rejected clearly.
    assert_error(
        &["hyperfine", "7Li", "60S1/2", "--auto-qdt", "--qdt-anchor", "3S1/2", "--json"],
        "below the validated Ritz domain",
    );
    // Unrelated solver errors (e.g. zero nuclear spin) propagate unchanged.
    assert_error(&["hyperfine", "40Ca+", "4S1/2", "--auto-qdt", "--json"], "nuclear spin is zero");

    // Negative controls: no silent fallback, missing G-series fails clearly, override rejected.
    assert_error(&["hyperfine", "87Rb", "60S1/2", "--json"], "outside the radial box basis");
    assert_error(
        &["hyperfine", "87Rb", "60G9/2", "--auto-qdt", "--json"],
        "no Ritz quantum-defect series",
    );
    assert_error(
        &["hyperfine", "7Li", "60S1/2", "--auto-qdt", "--ritz-mu", "0.4", "--json"],
        "cannot be combined",
    );
}

#[test]
fn test_hyperfine_atom_file_and_shorthand_and_derived_isotope() {
    // 1) --atom-file overrides embedded 171Yb clock transition energy instead of reloading isotope fit.
    let mut yb171 = fugu::load_atom("171Yb").unwrap();
    yb171.mqdt.as_mut().unwrap().low_n_levels_cm.insert("6_3P0".to_string(), 18_000.0);
    let tmp = std::env::temp_dir().join(format!("fugu_test_171yb_{}.json", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec(&yb171).unwrap()).unwrap();
    let tr = run_json(&[
        "--atom-file",
        tmp.to_str().unwrap(),
        "transition",
        "171Yb",
        "6_1S0_F1/2",
        "6_3P0_F1/2",
    ]);
    let _ = std::fs::remove_file(&tmp);
    let expected_ghz = 18_000.0 * fugu::constants::CM_TO_GHZ;
    let got_ghz = tr["frequency_ghz"].as_f64().unwrap();
    assert!(
        (got_ghz - expected_ghz).abs() < 1e-3,
        "external atom-file energy ignored: got {got_ghz}, expected {expected_ghz}"
    );

    // 2) Effective-nu FJ shorthand must not match low-n catalog levels.
    assert_error(
        &["transition", "171Yb", "6.1_S_F1/2", "6_3P0_F1/2", "--json"],
        "no FJ MQDT level found",
    );

    // 3) Derived isotopes without catalog files must not silently return unshifted sibling energies.
    assert_error(&["level", "176Yb", "6_3P0", "--json"], "unknown");
}

#[test]
fn test_one_valence_resolved_transition_isotope_fit_selection_and_reversal() {
    let anchor_d1_ghz = |species: &str, s_lbl: &str, p_lbl: &str| {
        let data = fugu::load_atom(species).unwrap();
        let anchors = &data.quantum_defects.as_ref().unwrap().low_n_anchors;
        (anchors[s_lbl].0 - anchors[p_lbl].0) * fugu::constants::CM_TO_GHZ
    };
    let ground_f_shift_ghz = |species: &str, f: f64| {
        let data = fugu::load_atom(species).unwrap();
        let i = data.nuclear_spin_i.value;
        let split = data.ground_hfs_ghz.as_ref().unwrap().value;
        let moment = data.nuclear_record().unwrap().mu_n.as_ref().unwrap().value;
        let a_ghz = (split / (i + 0.5)).copysign(moment);
        0.5 * a_ghz * (f * (f + 1.0) - i * (i + 1.0) - 0.75)
    };

    let rb85_fwd = run_json(&["transition", "85Rb", "5S1/2_F3", "5P1/2"]);
    let rb85_rev = run_json(&["transition", "85Rb", "5P1/2", "5S1/2_F3"]);
    assert!(
        rb85_fwd["electronic_method"].as_array().unwrap().iter().any(|m| m == "isotope_fit"),
        "missing isotope_fit in electronic_method: {rb85_fwd}"
    );
    assert!(
        rb85_fwd["method"].as_array().unwrap().iter().any(|m| m == "isotope_fit"),
        "missing isotope_fit in method: {rb85_fwd}"
    );
    let f_fwd = rb85_fwd["frequency_ghz"].as_f64().unwrap();
    let f_rev = rb85_rev["frequency_ghz"].as_f64().unwrap();
    assert!((f_fwd - f_rev).abs() < 1e-11, "forward={f_fwd} reverse={f_rev}");
    assert_eq!(rb85_fwd["method"], rb85_rev["method"]);
    assert_eq!(rb85_fwd["electronic_method"], rb85_rev["electronic_method"]);

    let rb87_d1 = anchor_d1_ghz("87Rb", "5S1/2", "5P1/2");
    let iso = run_json(&["transition", "85Rb", "5S1/2", "5P1/2", "--isotope-shift-only"]);
    let f3_shift_ghz = ground_f_shift_ghz("85Rb", 3.0);
    // `isotope_shift_mhz` is signed as nu(85Rb) - nu(87Rb).
    let expected = rb87_d1 + iso["isotope_shift_mhz"].as_f64().unwrap() * 1e-3 - f3_shift_ghz;
    assert!((f_fwd - expected).abs() < 1e-9, "got={f_fwd} expected={expected}");

    // Holdout removes isotope_fit and falls back to the direct 85Rb anchor.
    let held = run_json(&[
        "transition",
        "85Rb",
        "5S1/2_F3",
        "5P1/2",
        "--holdout",
        "rb.isotope_shift.5s1_2-5p1_2.banerjee2002",
    ]);
    assert!(
        held["electronic_method"].as_array().is_none_or(|a| !a.iter().any(|m| m == "isotope_fit")),
        "held-out transition must not use isotope_fit: {held}"
    );
    let rb85_d1 = anchor_d1_ghz("85Rb", "5S1/2", "5P1/2");
    assert!((held["frequency_ghz"].as_f64().unwrap() - (rb85_d1 - f3_shift_ghz)).abs() < 1e-9);

    // Same-electronic ground hyperfine interval omits isotope_fit and electronic uncertainty.
    let same_elec = run_json(&["transition", "85Rb", "5S1/2_F2", "5S1/2_F3"]);
    assert!(same_elec["electronic_method"]
        .as_array()
        .is_none_or(|a| !a.iter().any(|m| m == "isotope_fit")));
    assert!(!same_elec["method"].as_array().unwrap().iter().any(|m| m == "isotope_fit"));
    let split = fugu::load_atom("85Rb").unwrap().ground_hfs_ghz.as_ref().unwrap().value;
    assert!((same_elec["frequency_ghz"].as_f64().unwrap() - split).abs() < 1e-11);
    assert!(same_elec["uncertainty"]["frequency_ghz_unc"].as_f64().unwrap() < 1e-6);

    // Tighter covariance-propagated direct anchors (41K D1, 6Li D1) keep direct values.
    let k41 = run_json(&["transition", "41K", "4S1/2_F2", "4P1/2"]);
    assert!(k41["electronic_method"]
        .as_array()
        .is_none_or(|a| !a.iter().any(|m| m == "isotope_fit")));
    assert!(k41["uncertainty"]["frequency_ghz_unc"].as_f64().unwrap() < 1e-4);
    let k41_d1 = anchor_d1_ghz("41K", "4S1/2", "4P1/2");
    let k41_f2 = ground_f_shift_ghz("41K", 2.0);
    assert!((k41["frequency_ghz"].as_f64().unwrap() - (k41_d1 - k41_f2)).abs() < 1e-9);

    let li6 = run_json(&["transition", "6Li", "2S1/2_F1/2", "2P1/2"]);
    assert!(li6["electronic_method"]
        .as_array()
        .is_none_or(|a| !a.iter().any(|m| m == "isotope_fit")));
    assert!(li6["uncertainty"]["frequency_ghz_unc"].as_f64().unwrap() < 1e-5);
    let li6_d1 = anchor_d1_ghz("6Li", "2S1/2", "2P1/2");
    let li6_f = ground_f_shift_ghz("6Li", 0.5);
    assert!((li6["frequency_ghz"].as_f64().unwrap() - (li6_d1 - li6_f)).abs() < 1e-9);
}

#[test]
fn test_na23_ciocca_ritz_levels_and_microwave_intervals() {
    let ip_cm = fugu::load_atom("23Na").unwrap().ip_cm.value;
    for (state, ref_cm) in [("10D3/2", 40_348.918), ("10D5/2", 40_348.915), ("10P1/2", 40_136.810)]
    {
        let lv = run_json(&["level", "23Na", state]);
        let energy_cm = ip_cm - lv["binding_energy_cm"].as_f64().unwrap();
        assert!(
            (energy_cm - ref_cm).abs() < 0.006,
            "23Na {state} energy {energy_cm:.6} cm^-1 differs from {ref_cm:.3} cm^-1 by > 0.006"
        );
    }

    let lv32 = run_json(&["level", "23Na", "32S1/2"]);
    let lv33 = run_json(&["level", "23Na", "33S1/2"]);
    let freq_ghz = (lv32["binding_energy_cm"].as_f64().unwrap()
        - lv33["binding_energy_cm"].as_f64().unwrap())
    .abs()
        * fugu::constants::CM_TO_GHZ;
    assert!(
        (freq_ghz - 217.752_809).abs() < 2.7e-5,
        "23Na 32S1/2 -> 33S1/2 frequency {freq_ghz:.9} GHz differs from 217.752809 GHz by > 27 kHz"
    );
}
