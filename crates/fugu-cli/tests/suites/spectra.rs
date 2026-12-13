use std::path::PathBuf;

use serde_json::Value;

use crate::command::{assert_error, run_json};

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
    let transition = run_json(&["transition", "174Yb", "6_1S0", "6_1P1"]);
    assert_eq!(transition["e1_source"], "stored_literature");
    assert_eq!(transition["stored_literature"], true);
    assert_eq!(
        transition["stored_literature_fields"],
        serde_json::json!(["reduced_e1_ea0", "max_m_coupling_au", "einstein_a_s_inv"])
    );
    let note = transition["e1_note"].as_str().unwrap();
    assert!(note.contains("Beloy") && note.contains("open-core species"));
    assert!(transition["uncertainty"].get("reduced_e1_ea0_unc").is_none());

    let driven = run_json(&["transition", "174Yb", "6_1S0", "6_1P1", "--e-field-v-m", "1"]);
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
