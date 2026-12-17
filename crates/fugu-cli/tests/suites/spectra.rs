use std::path::PathBuf;

use serde_json::Value;

use crate::command::{assert_error, run_json, run_raw};

#[test]
fn test_atom_catalog_json() {
    let atoms = run_json(&["atom", "list"]);
    assert_eq!(atoms.as_array().unwrap().len(), 28);
    let rb = run_json(&["atom", "show", "87Rb"]);
    assert_eq!(rb["species"], "87Rb");
    assert_eq!(rb["class"], "alkali");
    let series = &rb["quantum_defects"]["series_meta"]["S1/2"];
    assert_eq!(series["n_min"], 19);
    assert_eq!(series["n_max"], 65);
}

#[test]
fn test_level_atom_file_and_input_errors() {
    let atom_file = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../atoms/7Li.json");
    let level = run_json(&["--atom-file", atom_file.to_str().unwrap(), "level", "7Li", "15S1/2"]);
    assert_eq!(level["species"], "7Li");
    assert!(level["binding_energy_cm"].is_number());
    assert!(level["uncertainty"]["binding_energy_cm_unc"].as_f64().unwrap() > 0.0);
    assert_error(&["level", "999Unobtanium", "10S1/2"], "999Unobtanium");
    assert_error(&["level", "87Rb", "not_a_state"], "not_a_state");
}

#[test]
fn test_series_requested_range() {
    let series =
        run_json(&["series", "1H", "--l", "0", "--j", "0.5", "--n-min", "12", "--n-max", "14"]);
    let rows = series.as_array().unwrap();
    assert_eq!(rows.len(), 3);
    for (row, n) in rows.iter().zip(12..=14) {
        assert_eq!(row["n"], n);
        assert!(row["uncertainty"]["binding_energy_cm_unc"].as_f64().unwrap() > 0.0);
    }
}

fn assert_json_close(actual: &Value, expected: &Value, path: &str) {
    match (actual, expected) {
        (Value::Number(a), Value::Number(b)) => {
            if a != b {
                let a = a.as_f64().unwrap();
                let b = b.as_f64().unwrap();
                assert!((a - b).abs() <= 1e-12 * a.abs().max(b.abs()), "{path}: {a} vs {b}");
            }
        }
        (Value::Object(a), Value::Object(b)) => {
            assert_eq!(a.len(), b.len(), "{path}");
            for (key, expected) in b {
                let actual = a.get(key).unwrap_or_else(|| panic!("{path}.{key} missing"));
                assert_json_close(actual, expected, &format!("{path}.{key}"));
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            assert_eq!(a.len(), b.len(), "{path}");
            for (i, (actual, expected)) in a.iter().zip(b).enumerate() {
                assert_json_close(actual, expected, &format!("{path}[{i}]"));
            }
        }
        _ => assert_eq!(actual, expected, "{path}"),
    }
}

#[test]
fn test_transition_frozen_atom_matches_reference_json() {
    // Unchanged release of eb96eb6, fugu --json transition 88Sr 40_3S1 41_3P0.
    let before: Value = serde_json::from_str(r#"{
        "species": "88Sr",
        "isotope_shift_reason": "Sr level 40_3S1 is not connected to ground 5_1S0 by retained transitions",
        "state1": "40_3S1",
        "state2": "41_3P0",
        "multipole": "E1",
        "frequency_ghz": 187.05452973682588,
        "wavelength_nm": 1602700.8724236158,
        "reduced_e1_ea0": 109.95464927459031,
        "max_m_coupling_au": 63.482346357335615,
        "einstein_a_s_inv": 5.950266472436262,
        "uncertainty": {
            "frequency_ghz_unc": 0.12726548091808948,
            "wavelength_nm_unc": 1090.4226568787403,
            "reduced_e1_ea0_unc": 5.497732463729516,
            "basis": "MQDT level quadrature + channel-weighted E1 dipole (5%)"
        }
    }"#).unwrap();
    let command = ["transition", "88Sr", "40_3S1", "41_3P0"];
    let frozen_atom = concat!(env!("CARGO_MANIFEST_DIR"), "/../fugu/tests/data/sr-e1-c5ca1ef.json");
    let mut frozen_command = vec!["--atom-file", frozen_atom];
    frozen_command.extend(command);

    let mut frozen = run_json(&frozen_command);
    let mut live = run_json(&command);
    for output in [&mut frozen, &mut live] {
        let fields = output.as_object_mut().unwrap();
        assert_eq!(fields.remove("e1_source").unwrap(), "coulomb");
        assert_eq!(
            fields.remove("method").unwrap(),
            serde_json::json!(["two_electron_mqdt", "coulomb_radial"])
        );
        assert!(fields.remove("field_methods").is_some());
        assert!(fields.remove("e1_note").is_some());
        assert_eq!(fields.remove("stored_literature").unwrap(), false);
        assert_eq!(fields.remove("stored_literature_fields").unwrap(), serde_json::json!([]));
    }
    // An external atom file has no isotope-shift fit. Check the live diagnostic separately.
    assert_eq!(frozen["isotope_shift_reason"], "no isotope-shift fit for this electronic model");
    assert_eq!(
        live["isotope_shift_reason"],
        "Sr level 40_3S1 is not connected to ground 5_1S0 by retained transitions"
    );
    frozen["isotope_shift_reason"] = live["isotope_shift_reason"].take();
    assert_json_close(&frozen, &before, "$");
}

#[test]
fn test_level_ab_initio_does_not_echo_calibrated_anchor() {
    let cal = run_json(&["level", "7Li", "2P3/2"]);
    let ab = run_json(&["level", "7Li", "2P3/2", "--ab-initio"]);
    assert_eq!(ab["method_detail"], "ab_initio_zora_dfcp");
    let diff = (ab["binding_energy_cm"].as_f64().unwrap()
        - cal["binding_energy_cm"].as_f64().unwrap())
    .abs();
    assert!(diff > 1.0, "--ab-initio echoes the calibrated anchor (diff {diff})");
}

#[test]
fn test_transition_reports_stored_dipole_provenance() {
    // Clone 174Yb with Z=80 (outside the validated DEA-EOM-CCSD domain) to exercise
    // the stored-literature fallback path without triggering an ab initio solve.
    let yb_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../atoms/174Yb.json");
    let mut atom: Value =
        serde_json::from_str(&std::fs::read_to_string(&yb_path).unwrap()).unwrap();
    atom["Z"]["value"] = serde_json::json!(80);
    atom["mass_amu"]["value"] = serde_json::json!(201.970643);
    let tmp = std::env::temp_dir()
        .join(format!("fugu-stored-dipole-fallback-{}.json", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec(&atom).unwrap()).unwrap();
    let tmp_str = tmp.to_str().unwrap();

    let transition = run_json(&["--atom-file", tmp_str, "transition", "174Yb", "6_1S0", "6_1P1"]);
    assert_eq!(transition["e1_source"], "stored_literature");
    assert_eq!(transition["stored_literature"], true);
    assert_eq!(
        transition["stored_literature_fields"],
        serde_json::json!(["reduced_e1_ea0", "max_m_coupling_au", "einstein_a_s_inv"])
    );
    let note = transition["e1_note"].as_str().unwrap();
    assert!(note.contains("Beloy") && note.contains("outside the validated domain"), "{note}");
    assert!(transition["uncertainty"].get("reduced_e1_ea0_unc").is_none());

    let driven = run_json(&[
        "--atom-file",
        tmp_str,
        "transition",
        "174Yb",
        "6_1S0",
        "6_1P1",
        "--e-field-v-m",
        "1",
    ]);
    assert_eq!(
        driven["stored_literature_fields"],
        serde_json::json!([
            "reduced_e1_ea0",
            "max_m_coupling_au",
            "einstein_a_s_inv",
            "omega_rabi_mhz",
            "pi_pulse_us"
        ])
    );
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_level_rejects_conflicting_sources_and_methods() {
    assert_error(
        &["--atom-file", "missing.json", "--ab-initio-z", "1", "level", "3S1/2"],
        "different atom sources",
    );
    assert_error(&["level", "1H", "3S1/2", "--ab-initio-dcb"], "requires --ab-initio-z");
    assert_error(&["dcb", "--z", "0", "--ab-initio-z", "1"], "use --z instead");
    assert_error(&["dcb", "--z", "0", "--atom-file", "unused.json"], "catalog matching");
    for flags in [
        &["--ab-initio-dcb", "--ab-initio-ccsdpt"][..],
        &["--ab-initio-mode", "zora", "--ab-initio-dcb"],
        &["--ab-initio-mode", "dcb", "--ab-initio-ccsdpt"],
    ] {
        assert_error(
            &[&["--ab-initio-z", "1", "level", "3S1/2"][..], flags].concat(),
            "conflicting ab initio methods",
        );
    }
    // A bare nucleus needs no core solve. Matching aliases remain compatible.
    for (mode, alias) in [("dcb", "--ab-initio-dcb"), ("ccsdpt", "--ab-initio-ccsdpt")] {
        let args = ["--ab-initio-z", "1", "level", "3S1/2", "--ab-initio-mode", mode];
        let explicit = run_json(&args);
        let both = run_json(&[args.as_slice(), &[alias]].concat());
        assert_eq!(explicit["binding_energy_cm"], both["binding_energy_cm"]);
        assert_eq!(explicit["method"], both["method"]);
    }
}

#[test]
fn test_divalent_series_success_and_unavailable_rows() {
    let ok = run_json(&[
        "series", "88Sr", "--l", "0", "--s", "0", "--j", "0", "--n-min", "30", "--n-max", "32",
    ]);
    let ok_rows = ok.as_array().unwrap();
    assert_eq!(ok_rows.len(), 3);
    for (row, n) in ok_rows.iter().zip(30..=32) {
        let obj = row.as_object().unwrap();
        assert_eq!(obj["n"], n);
        assert!(obj["method"].is_array());
        assert!(obj["energy_cm"].is_number());
        assert!(obj["binding_energy_cm"].is_number());
        assert!(obj["uncertainty"]["binding_energy_cm_unc"].is_number());
        assert!(!obj.contains_key("status"));
        assert!(!obj.contains_key("reason"));
    }

    let missing = run_json(&[
        "series", "88Sr", "--l", "2", "--s", "0", "--j", "1", "--n-min", "20", "--n-max", "21",
    ]);
    let missing_rows = missing.as_array().unwrap();
    assert_eq!(missing_rows.len(), 2);
    for (row, n) in missing_rows.iter().zip(20..=21) {
        let obj = row.as_object().unwrap();
        assert_eq!(obj["n"], n);
        assert_eq!(obj["status"], "unavailable");
        assert!(obj["reason"].as_str().unwrap().contains("no MQDT channel for 88Sr"));
        assert!(!obj.contains_key("energy_cm"));
        assert!(!obj.contains_key("binding_energy_cm"));
        assert!(!obj.contains_key("uncertainty"));
    }

    let mixed_args =
        ["series", "88Sr", "--l", "0", "--s", "0", "--j", "0", "--n-min", "4", "--n-max", "5"];
    let mixed_json = run_json(&mixed_args);
    let mixed_rows = mixed_json.as_array().unwrap();
    assert_eq!(mixed_rows.len(), 2);
    assert_eq!(mixed_rows[0]["n"], 4);
    assert_eq!(mixed_rows[0]["status"], "unavailable");
    assert!(mixed_rows[0]["reason"].as_str().unwrap().contains("n=4, l=0, s=0, j=0"));
    assert_eq!(mixed_rows[1]["n"], 5);
    assert!(mixed_rows[1]["energy_cm"].is_number());
    assert!(mixed_rows[1]["method"].is_array());

    let mixed_text = run_raw(&mixed_args);
    assert!(mixed_text.status.success());
    let stdout = String::from_utf8_lossy(&mixed_text.stdout);
    assert!(stdout.contains("unavailable (no MQDT channel for 88Sr (n=4, l=0, s=0, j=0))"));

    assert_error(
        &["series", "88Sr", "--l", "0", "--s", "0", "--j", "0", "--n-min", "32", "--n-max", "30"],
        "--n-min",
    );
}

#[test]
fn test_bound_qed_opt_in_level_and_transition() {
    let s2 = run_json(&["level", "1H", "2S1/2", "--bound-qed"]);
    let p2 = run_json(&["level", "1H", "2P1/2", "--bound-qed"]);
    assert_eq!(s2["method"], serde_json::json!(["hydrogen_analytic", "bound_state_qed"]));
    assert_eq!(s2["method_detail"], "point_dirac_bound_qed");
    assert_eq!(s2["uncertainty"], Value::Null);
    assert!(s2["uncertainty_note"].as_str().unwrap().contains("QED"));
    let lamb_ghz = (p2["binding_energy_cm"].as_f64().unwrap()
        - s2["binding_energy_cm"].as_f64().unwrap())
        * fugu::constants::CM_TO_GHZ;
    assert!((1.05..1.07).contains(&lamb_ghz), "2S-2P1/2 Lamb shift {lamb_ghz} GHz");

    let line = run_json(&["transition", "1H", "2S1/2", "2P1/2", "--bound-qed"]);
    assert_eq!(line["uncertainty"], Value::Null);
    assert!((line["frequency_ghz"].as_f64().unwrap() - lamb_ghz).abs() < 1e-8);
    assert!(line["field_methods"]["frequency_ghz"]
        .as_array()
        .unwrap()
        .contains(&serde_json::json!("bound_state_qed")));

    let line_2p3 = run_json(&["transition", "1H", "2S1/2", "2P3/2", "--bound-qed"]);
    let f_2p3_ghz = line_2p3["frequency_ghz"].as_f64().unwrap();
    assert!(f_2p3_ghz > lamb_ghz && line_2p3["uncertainty"] == Value::Null);
    assert!(line_2p3["field_methods"]["frequency_ghz"]
        .as_array()
        .unwrap()
        .contains(&serde_json::json!("bound_state_qed")));

    let h_1s2s = run_json(&["transition", "1H", "1S1/2", "2S1/2", "--bound-qed"]);
    let d_1s2s = run_json(&["transition", "2H", "1S1/2", "2S1/2", "--bound-qed"]);
    assert!(
        d_1s2s["frequency_ghz"].as_f64().unwrap() > h_1s2s["frequency_ghz"].as_f64().unwrap(),
        "2H 1S-2S --bound-qed frequency should exceed 1H via reduced mass"
    );
    assert!(
        d_1s2s.get("isotope_shift_mhz").is_none(),
        "bound-QED deuterium transition must not attach a fitted King-plot isotope shift: {d_1s2s}"
    );
    assert!(
        d_1s2s["isotope_shift_reason"].as_str().is_some_and(|s| s.contains("bound-state QED")),
        "expected bound-state QED isotope_shift_reason: {d_1s2s}"
    );

    // Missing Bethe logarithm and multi-electron atoms are rejected explicitly.
    assert_error(&["level", "1H", "5S1/2", "--bound-qed"], "Bethe logarithm");
    assert_error(&["transition", "7Li", "2S1/2", "2P3/2", "--bound-qed"], "one-electron");
}

#[test]
fn test_hydrogen_default_uses_uniform_point_dirac_fine_structure() {
    let p1 = run_json(&["level", "1H", "2P1/2"]);
    let p3 = run_json(&["level", "1H", "2P3/2"]);
    assert_eq!(p1["method"], serde_json::json!(["hydrogen_analytic"]));
    assert_eq!(p1["method_detail"], "point_dirac_reduced_mass");
    assert!(p1["uncertainty"]["binding_energy_cm_unc"].as_f64().unwrap() > 0.0);
    let fs_2p_ghz = (p1["binding_energy_cm"].as_f64().unwrap()
        - p3["binding_energy_cm"].as_f64().unwrap())
        * fugu::constants::CM_TO_GHZ;
    assert!((10.93..10.96).contains(&fs_2p_ghz), "2P fine structure {fs_2p_ghz} GHz");

    let line_2s_2p3 = run_json(&["transition", "1H", "2S1/2", "2P3/2"]);
    assert!((line_2s_2p3["frequency_ghz"].as_f64().unwrap() - fs_2p_ghz).abs() < 1e-8);

    let line_8d = run_json(&["transition", "1H", "8D3/2", "8D5/2"]);
    let fs_8d_mhz = line_8d["frequency_ghz"].as_f64().unwrap() * 1000.0;
    assert!((56.9..57.1).contains(&fs_8d_mhz), "8D fine structure {fs_8d_mhz} MHz");

    // Hyperfine-resolved 2S1/2(F=0) -> 4P_J(F=1) transitions preserve 4P fine-structure ordering.
    let f4p1 =
        run_json(&["transition", "1H", "2S1/2_F0", "4P1/2_F1"])["frequency_ghz"].as_f64().unwrap();
    let f4p3 =
        run_json(&["transition", "1H", "2S1/2_F0", "4P3/2_F1"])["frequency_ghz"].as_f64().unwrap();
    let split_4p_ghz = f4p3 - f4p1;
    assert!((1.36..1.38).contains(&split_4p_ghz), "4P F=1 splitting {split_4p_ghz} GHz");
}
