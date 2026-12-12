use std::{fs, path::Path};

use crate::command::fugu_bin;

use fugu::nuclear_data::NuclearData;
use serde_json::{json, Value};

#[test]
fn test_fit_isotope_shifts_joint_fit_keeps_holdouts_within_charge_state() {
    let dir = std::env::temp_dir().join(format!("fugu-isotope-fit-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let rows_path = dir.join("Ca.json");
    let nuclear = |a| NuclearData::get(20, a).unwrap();
    let mass = |a| nuclear(a).mass_u.value;
    let r2 = |a| nuclear(a).squared_radius_prior().unwrap().0;

    // Both species intentionally use the same labels with different constants.
    // The neutral g-d-p path has two independent pairs, so it determines g-p.
    let shift = |b, k, f| k * (1.0 / mass(b) - 1.0 / mass(40)) + f * (r2(b) - r2(40));
    let row = |id, species, (lower, upper), b, (k, f)| {
        let mhz = shift(b, k, f);
        json!({"id": id, "species": species, "lower": lower, "upper": upper,
               "iso_a": 40, "iso_b": b, "mhz": mhz, "sigma_mhz": 0.01})
    };
    let ions = [
        row("i42", "Ca+", ("g", "p"), 42, (2400.0, 5.0)),
        row("i44", "Ca+", ("g", "p"), 44, (2400.0, 5.0)),
        row("i48", "Ca+", ("g", "p"), 48, (2400.0, 5.0)),
    ];
    let neutrals = [
        row("gd42", "Ca", ("g", "d"), 42, (1200.0, 2.0)),
        row("gd44", "Ca", ("g", "d"), 44, (1200.0, 2.0)),
        row("dp42", "Ca", ("d", "p"), 42, (1200.0, 1.0)),
        row("dp44", "Ca", ("d", "p"), 44, (1200.0, 1.0)),
        row("gp42", "Ca", ("g", "p"), 42, (2400.0, 3.0)),
        // Deliberately wrong measurements verify neither holdout leaks into the fit.
        json!({"id": "gp48", "species": "Ca", "lower": "g", "upper": "p",
               "iso_a": 40, "iso_b": 48, "mhz": 700.0, "sigma_mhz": 0.01}),
        json!({"id": "gp48-reverse", "species": "Ca", "lower": "g", "upper": "p",
               "iso_a": 48, "iso_b": 40, "mhz": -900.0, "sigma_mhz": 0.01}),
    ];
    let run = |rows_path: &Path, grounds: Value, rows: &[Value], holdout: &[&str]| {
        let input = json!({"z": 20, "grounds": grounds, "rows": rows});
        fs::write(rows_path, input.to_string()).unwrap();
        fugu_bin()
            .args(["fit-isotope-shifts", "--json"])
            .arg(rows_path)
            .args(holdout)
            .output()
            .unwrap()
    };
    let holdout = ["--holdout", "gp48"];
    let combined = [ions.as_slice(), neutrals.as_slice()].concat();
    let joint = run(&rows_path, json!({"Ca": "g", "Ca+": "g"}), &combined, &holdout);
    let ion_only = run(&rows_path, json!({"Ca+": "g"}), &ions, &[]);
    let neutral_only = run(&rows_path, json!({"Ca": "g"}), &neutrals, &holdout);
    fs::remove_dir_all(dir).unwrap();

    assert!(joint.status.success(), "{}", String::from_utf8_lossy(&joint.stderr));
    let joint: Value = serde_json::from_slice(&joint.stdout).unwrap();
    let used = joint["fit"]["rows_used"].as_array().unwrap();
    assert!(used.contains(&json!("i48")), "ion row incorrectly held out: {used:?}");
    let predictions = joint["predictions"].as_array().unwrap();
    assert_eq!(predictions.len(), 2);
    let expected = shift(48, 2400.0, 3.0);
    for (prediction, id, expected) in
        [(&predictions[0], "gp48", expected), (&predictions[1], "gp48-reverse", -expected)]
    {
        assert_eq!(prediction["id"], id);
        assert!((prediction["mhz"].as_f64().unwrap() - expected).abs() < 1e-7);
        assert!(prediction["sigma_mhz"].as_f64().unwrap() > 0.0);
    }
    for species in ["Ca", "Ca+"] {
        let ground = &joint["fit"]["levels"][species]["g"];
        assert_eq!(ground["k_mhz_u"], 0.0);
        assert_eq!(ground["f_mhz_per_fm2"], 0.0);
    }
    assert!(
        (joint["fit"]["levels"]["Ca"]["p"]["f_mhz_per_fm2"].as_f64().unwrap() - 3.0).abs() < 1e-7
    );
    assert!(
        (joint["fit"]["levels"]["Ca+"]["p"]["f_mhz_per_fm2"].as_f64().unwrap() - 5.0).abs() < 1e-7
    );

    assert!(ion_only.status.success(), "{}", String::from_utf8_lossy(&ion_only.stderr));
    let ion_only: Value = serde_json::from_slice(&ion_only.stdout).unwrap();
    assert!(neutral_only.status.success(), "{}", String::from_utf8_lossy(&neutral_only.stderr));
    let neutral_only: Value = serde_json::from_slice(&neutral_only.stdout).unwrap();
    for result in [joint, ion_only, neutral_only] {
        assert!((result["fit"]["lambda"]["48"].as_f64().unwrap() - r2(48)).abs() < 1e-7);
    }
}

fn transition(args: &[&str]) -> Value {
    let output = fugu_bin().args(["--json", "transition"]).args(args).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn test_transition_isotope_shift_holdout_excludes_measurement_group() {
    let held = "sr86.isotope_shift.5s2_1s0-5s5p_3p1";
    let full = transition(&["86Sr", "5_1S0", "5_3P1", "--isotope-shift-only"]);
    let result = transition(&["86Sr", "5_1S0", "5_3P1", "--isotope-shift-only", "--holdout", held]);
    assert_ne!(result["isotope_shift_mhz"], full["isotope_shift_mhz"]);
    assert!(!result["isotope_shift_rows"].as_array().unwrap().contains(&json!(held)));
    assert!(result["isotope_shift_sigma_scale"].as_f64().unwrap() > 1.0);
    assert_eq!(result["isotope_shift_sigma_scale_basis"], "species Birge ratio");
}

#[test]
fn test_transition_missing_isotope_derives_electronic_model() {
    let output = transition(&["135Ba", "6_1S0", "6_1P1", "--isotope-shift-only"]);
    assert_eq!(output["species"], "135Ba");
    assert_eq!(output["isotope_model"], "derived from 138Ba");
}
