use std::process::Command;

use serde_json::Value;

#[test]
fn transition_isotope_species_derives_electronic_models_only_where_needed() {
    for (isotope, lower, upper, reference, shift_only) in [
        ("135Ba", "6_1S0", "6_1P1", "138Ba", true),
        ("44Ca", "4_1S0", "4_3P1", "40Ca", false),
        ("25Mg", "3_1S0", "3_3P1", "24Mg", false),
        ("212Fr", "7S1/2", "7P3/2", "223Fr", true),
        ("84Sr+", "5S1/2", "5P1/2", "88Sr+", true),
    ] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_fugu"));
        cmd.args(["--json", "transition", isotope, lower, upper]);
        if shift_only {
            cmd.arg("--isotope-shift-only");
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{isotope}: {}", String::from_utf8_lossy(&out.stderr));
        let out: Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(out["species"], isotope);
        assert_eq!(out["isotope_model"], format!("derived from {reference}"));
    }
}
