use crate::command::{assert_error, run_json, run_raw};

#[test]
fn test_lab_problem_models_ground_return() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/lab_return.json");
    let args = ["lab", "--problem", path];
    let result = run_json(&args);
    assert_eq!(result["system"], "87Sr");
    assert_eq!(result["uncertainty_status"], "unavailable");
    let sample = result["samples"].as_array().unwrap().last().unwrap();
    let survival = (-1.0_f64).exp();
    assert_eq!(sample["time_s"], 100.0);
    assert!((sample["ground"].as_f64().unwrap() - (1.0 - survival)).abs() < 1e-8);
    assert!((sample["excited"].as_f64().unwrap() - survival).abs() < 1e-8);
    assert_eq!(sample["lost"], 0.0);

    let table = run_raw(&args);
    assert!(table.status.success(), "{}", String::from_utf8_lossy(&table.stderr));
    assert!(String::from_utf8_lossy(&table.stdout).contains("Ramsey amplitude"));

    assert_error(
        &["lab", "--problem", concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")],
        "parse lab problem",
    );
    assert_error(
        &["lab", "--problem", concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/missing-lab.json")],
        "read lab problem",
    );
    for conflicting_flag in [["--atom-file", path], ["--ab-initio-z", "38"]] {
        assert_error(
            &[args.as_slice(), &conflicting_flag].concat(),
            "lab reads its system from --problem",
        );
    }
}

#[test]
fn test_lab_examples_match_analytic_final_populations() {
    let electric_hz = 4.07873e-39 * 100.0_f64.powi(2) / (2.0 * 6.62607015e-34);
    let magnetic_hz = 23.8e6 * (0.001001_f64.powi(2) - 0.001_f64.powi(2));
    let ramsey_excited = (std::f64::consts::PI * (electric_hz + 0.5 * magnetic_hz)).cos().powi(2);

    let hold_87_excited = (-0.006_f64 * 100.0).exp();

    let depth = 15.0;
    let return_rate = 0.00223 + 0.000498 * depth;
    let shelving_rate = 0.000284 * depth;
    let ground_loss_rate = 1.0 / 101.0;
    let excited_out_rate = return_rate + shelving_rate + 1.0 / 92.0;
    let hold_s = 100.0_f64;
    let hold_88_excited = (-excited_out_rate * hold_s).exp();
    // Integrate feeding from the exponentially decaying excited population,
    // including ground-state loss after transfer and no loss from dark states.
    let hold_88_ground = return_rate * ((-ground_loss_rate * hold_s).exp() - hold_88_excited)
        / (excited_out_rate - ground_loss_rate);
    let hold_88_dark = shelving_rate * (1.0 - hold_88_excited) / excited_out_rate;

    for (file, expected) in [
        ("sr88_ramsey.json", [1.0 - ramsey_excited, ramsey_excited, 0.0, 0.0]),
        ("sr87_hold.json", [1.0 - hold_87_excited, hold_87_excited, 0.0, 0.0]),
        (
            "sr88_hold.json",
            [
                hold_88_ground,
                hold_88_excited,
                hold_88_dark,
                1.0 - hold_88_ground - hold_88_excited - hold_88_dark,
            ],
        ),
    ] {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/lab").join(file);
        let result = run_json(&["lab", "--problem", path.to_str().unwrap()]);
        let sample = result["samples"].as_array().unwrap().last().unwrap();
        for (field, expected) in ["ground", "excited", "dark", "lost"].into_iter().zip(expected) {
            let actual = sample[field].as_f64().unwrap();
            assert!((actual - expected).abs() <= 1e-8, "{file} {field}: {actual} vs {expected}");
        }
    }
}

#[test]
fn test_lab_replay_echo_restores_contrast() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/lab/echo.json");
    let result = run_json(&["lab", "--problem", path]);
    assert_eq!(result["histories"], 2);
    let samples = &result["samples"];
    assert!(samples[2]["ramsey_amplitude"].as_f64().unwrap() < 1e-8);
    assert!((samples[4]["ramsey_amplitude"].as_f64().unwrap() - 1.0).abs() < 1e-8);
    assert!((samples[5]["ground"].as_f64().unwrap() - 1.0).abs() < 1e-8);
}
