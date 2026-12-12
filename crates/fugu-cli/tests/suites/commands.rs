use crate::command::{run_json, run_raw};

#[test]
fn test_reference_command_metadata() {
    let output = run_json(&["reference"]);
    assert_eq!(output["binary"], "fugu");
    assert_eq!(output["contract_version"], "0.6.0");
    assert!(output["commands"].as_array().unwrap().iter().any(|cmd| cmd["name"] == "hyperfine"));
}

#[test]
fn test_verify_help_lists_full_benchmark_flag() {
    // Running verify would execute its reference-data comparisons.
    let output = run_raw(&["verify", "--help"]);
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("--all"));
}

#[test]
fn test_cli_removed_commands_return_usage_error() {
    for args in [
        &["molecule", "87Rb", "35S1/2"][..],
        &["surface", "87Rb"][..],
        &["coherence", "87Rb"][..],
        &["raman-gate", "87Rb"][..],
        &["rabi", "87Rb", "--ground", "5S1/2", "--inter", "6P3/2", "--rydberg", "70S1/2"][..],
    ] {
        let out = run_raw(args);
        assert!(!out.status.success(), "removed command {args:?} unexpectedly succeeded");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("unrecognized subcommand"),
            "removed command {args:?} should fail with unrecognized subcommand, got:\n{stderr}"
        );
    }
}
