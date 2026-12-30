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
fn test_transition_sr_core_isolated_core_holdout_uses_sr_plus() {
    let held = "sr.isotope_shift.core_5s1_2-5p1_2_84-88.odahara2026";
    let derived = "sr84+.isotope_shift.5s_2s1_2-4d_2d3_2.palmes2026";
    let holdout = format!("{held},{derived}");
    let result = transition(&[
        "84Sr",
        "Sr+ core 5s1/2 nl",
        "Sr+ core 5p1/2 nl",
        "--isotope-reference",
        "88",
        "--isotope-shift-only",
        "--holdout",
        &holdout,
    ]);
    let shift = result["isotope_shift_mhz"]
        .as_f64()
        .expect("Sr+ core 84-88 holdout must return a finite prediction");
    let used = result["isotope_shift_rows"].as_array().unwrap();
    // Neither the held-out core row, any Sr+ 5S1/2-5P1/2 (84, 88) row, nor the derived S-D3/2 row may remain.
    assert!(!used.contains(&json!(held)), "held-out core row leaked: {used:?}");
    assert!(
        !used.contains(&json!("sr84+.isotope_shift.5s_2s1_2-5p_2p1_2.palmes2026")),
        "same-group Sr+ 5S1/2-5P1/2 84-88 row leaked: {used:?}"
    );
    assert!(!used.contains(&json!(derived)), "derived S-D3/2 row leaked: {used:?}");
    // Odahara & Haze (2026) measured -387(6) MHz; independent measured Sr+ loop predicts ~-377.0 MHz.
    assert!((shift - (-377.0)).abs() < 2.0, "unexpected shift {shift}");
    // Joint Sr+Sr+ Birge ratio (~3.38) replaces stale neutral-only Birge ratio (5.70).
    let scale = result["isotope_shift_sigma_scale"].as_f64().unwrap();
    assert!(scale > 3.0 && scale < 4.0, "expected joint Birge ratio ~3.38, got {scale}");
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

#[test]
fn test_transition_field_shift_requires_reference_and_rejects_unrelated_options() {
    use crate::command::assert_error;

    let mut args = vec!["transition", "7Li", "2S1/2", "2P3/2", "--field-shift-only"];
    assert_error(&args, "--isotope-reference");
    args.extend(["--isotope-reference", "6"]);
    for option in [
        &["--isotope-shift-only"][..],
        &["--e-field-v-m", "1"],
        &["--multipole", "e1"],
        &["--holdout", "row"],
        &["--ab-initio-z", "3"],
    ] {
        assert_error(&[&args[..], option].concat(), "cannot be used with");
    }
    // Global flags can also precede the subcommand.
    assert_error(&[&["--ab-initio-z", "3"][..], &args[..]].concat(), "requires a named isotope");
}

#[test]
fn test_transition_field_shift_is_opt_in_and_separate_from_fit() {
    let args = ["7Li", "2S1/2", "2P3/2", "--isotope-reference", "6", "--field-shift-only"];
    let output = transition(&args);
    assert_eq!(output["method"], json!(["dirac_fock"]));
    assert_eq!(output["uncertainty_status"], "unavailable");
    assert!(output.get("isotope_shift_mhz").is_none());
    let field = &output["field_shift"];
    assert_eq!(field["reference_a"], 6);
    let r2 = |a| NuclearData::get(3, a).unwrap().r_rms_fm.as_ref().unwrap().value.powi(2);
    assert!((field["delta_r2_fm2"].as_f64().unwrap() - (r2(7) - r2(6))).abs() < 1e-14);
    assert!(field["field_factor_mhz_per_fm2"].as_f64().unwrap() < 0.);
    let shift = field["field_shift_mhz"].as_f64().unwrap();
    assert!(shift > 0.);
    let expected = field["field_factor_mhz_per_fm2"].as_f64().unwrap()
        * field["delta_r2_fm2"].as_f64().unwrap();
    assert!((shift - expected).abs() < 1e-12 * shift);
    crate::command::assert_error(
        &[
            "transition",
            "88Sr",
            "5_1S0",
            "5_3P1",
            "--field-shift-only",
            "--isotope-reference",
            "86",
        ],
        "requires one valence electron",
    );
}

#[test]
fn test_normal_mass_shift_only_is_signed_and_separate_from_the_king_fit() {
    let nms = |first, second| {
        transition(&[
            "88Sr",
            first,
            second,
            "--isotope-reference",
            "86",
            "--normal-mass-shift-only",
        ])
    };
    let forward = nms("5_1S0", "5_3P1");
    let reverse = nms("5_3P1", "5_1S0");
    let methods = forward["method"].as_array().unwrap();
    assert!(methods.contains(&json!("normal_mass_shift")));
    assert!(methods.contains(&json!("stored_catalog")));
    assert!(!methods.contains(&json!("isotope_fit")));
    assert!(forward.get("isotope_shift_mhz").is_none());
    assert_eq!(forward["uncertainty_status"], "unavailable");
    let component = &forward["normal_mass_shift"];
    let delta = component["normal_mass_shift_mhz"].as_f64().unwrap();
    let mass = |a| NuclearData::get(38, a).unwrap().mass_u.value;
    let frequency = component["frequency_mhz"].as_f64().unwrap();
    let expected = frequency * fugu::constants::M_E_AMU * (mass(86).recip() - mass(88).recip());
    assert!(delta > 0.0 && (delta - expected).abs() < 1e-12 * delta);
    assert_eq!(reverse["normal_mass_shift"]["normal_mass_shift_mhz"], -delta);
    assert_eq!(reverse["normal_mass_shift"]["frequency_mhz"], -frequency);
}

#[test]
fn test_normal_mass_shift_rejects_incompatible_requests() {
    use crate::command::assert_error;
    let mut args = vec!["transition", "7Li", "2S1/2", "2P3/2", "--normal-mass-shift-only"];
    assert_error(&args, "--isotope-reference");
    args.extend(["--isotope-reference", "6"]);
    for flag in ["--isotope-shift-only", "--field-shift-only"] {
        assert_error(&[&args[..], &[flag]].concat(), "cannot be used with");
    }
    args[2] = "2S1/2_F2";
    assert_error(&args, "electronic fine-structure");
    args[2] = "2_1S0";
    assert_error(&args, "electronic fine-structure");
}

#[test]
fn test_df_isotope_shift_rejects_incompatible_or_unsupported_requests() {
    use crate::command::assert_error;
    let mut args = vec!["transition", "7Li", "2S1/2", "2P3/2", "--df-isotope-shift"];
    assert_error(&args, "--isotope-reference");
    args.extend(["--isotope-reference", "6"]);
    for option in [
        "--normal-mass-shift-only",
        "--field-shift-only",
        "--isotope-shift-only",
        "--cc-isotope-shift",
    ] {
        assert_error(&[&args[..], &[option]].concat(), "cannot be used with");
    }
    args[3] = "20P3/2";
    assert_error(&args, "lowest electronic valence orbital");
}

#[test]
fn test_cc_isotope_shift_opt_in_and_rydberg_dispatch() {
    use crate::command::assert_error;
    let mut args = vec!["transition", "7Li", "2S1/2", "2P3/2", "--cc-isotope-shift"];
    assert_error(&args, "--isotope-reference");
    args.extend(["--isotope-reference", "6"]);
    for option in [
        "--normal-mass-shift-only",
        "--field-shift-only",
        "--isotope-shift-only",
        "--df-isotope-shift",
    ] {
        assert_error(&[&args[..], &[option]].concat(), "cannot be used with");
    }
    // Compact correlated run on 7Li-6Li including Rydberg endpoint extrapolation.
    let out = transition(&[
        "7Li",
        "2S1/2",
        "30P3/2",
        "--isotope-reference",
        "6",
        "--cc-isotope-shift",
        "--cc-l-max",
        "1",
        "--cc-n-virt",
        "6",
        "--cc-n-spans",
        "18",
    ]);
    assert_eq!(
        out["method"],
        json!(["dirac_fock", "ccsd", "ea_eom_ccsd", "normal_mass_shift", "specific_mass_shift"])
    );
    assert_eq!(out["uncertainty_status"], "unavailable");
    assert_eq!(out["components"]["rydberg_extrapolated"], json!([false, true]));
    assert!(out["components"]["min_continuum_virtuals_per_kappa"].as_u64().unwrap() >= 1);
    let total = out["isotope_shift_mhz"].as_f64().unwrap();
    let nms = out["components"]["normal"]["normal_mass_shift_mhz"].as_f64().unwrap();
    let sms = out["components"]["specific_mass_shift_mhz"].as_f64().unwrap();
    let field = out["components"]["field_shift_mhz"].as_f64().unwrap();
    assert!((total - (nms + sms + field)).abs() < 1e-9);

    // Explicit --cc-core-min-ha flag is accepted and reflected in the basis metadata.
    let frozen = transition(&[
        "7Li",
        "2S1/2",
        "2P3/2",
        "--isotope-reference",
        "6",
        "--cc-isotope-shift",
        "--cc-l-max",
        "1",
        "--cc-n-virt",
        "6",
        "--cc-n-spans",
        "18",
        "--cc-core-min-ha",
        "-5.0",
    ]);
    assert_eq!(frozen["components"]["basis"]["core_min_energy_au"], json!(-5.0));
    assert_eq!(frozen["components"]["active_core_shells"], json!([[1, -1]]));
    assert_eq!(frozen["components"]["effective_core_min_energy_au"], serde_json::Value::Null);

    // Nonfinite or positive --cc-core-min-ha values must be rejected explicitly.
    for bad in ["NaN", "inf", "-inf", "1.0"] {
        assert_error(
            &[
                "transition",
                "7Li",
                "2S1/2",
                "2P3/2",
                "--isotope-reference",
                "6",
                "--cc-isotope-shift",
                "--cc-core-min-ha",
                bad,
            ],
            "--cc-core-min-ha",
        );
    }

    // Invalid holdout IDs must fail explicitly rather than falling back to CCSD.
    assert_error(
        &[
            "transition",
            "7Li",
            "2S1/2",
            "2P3/2",
            "--isotope-reference",
            "6",
            "--isotope-shift-only",
            "--holdout",
            "bogus_nonexistent_row_id",
        ],
        "unknown holdout row",
    );
}
