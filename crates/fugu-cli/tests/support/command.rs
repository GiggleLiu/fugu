use std::process::{Command, Output};

use serde_json::Value;

pub fn fugu_bin() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_fugu"));
    if std::env::var_os("FUGU_CACHE_DIR").is_none() {
        command.env("FUGU_CACHE_DIR", concat!(env!("CARGO_TARGET_TMPDIR"), "/cli-test-cache"));
    }
    command
}

pub fn run_raw(args: &[&str]) -> Output {
    fugu_bin().args(args).output().expect("failed to execute fugu")
}

pub fn run_json(args: &[&str]) -> Value {
    let output = fugu_bin().arg("--json").args(args).output().expect("failed to execute fugu");
    assert!(
        output.status.success(),
        "fugu --json {args:?} failed:
stdout: {}
stderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    serde_json::from_slice(&output.stdout).expect("stdout must be valid JSON")
}

pub fn assert_error(args: &[&str], message: &str) {
    let output = run_raw(args);
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    assert!(output.stdout.is_empty(), "{args:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(message), "{args:?}: {stderr}");
}
