use serde_json::Value;

use crate::command::{run_json, run_raw};

#[test]
fn test_ritz_li7_quantum_defect_accuracy() {
    let out_path =
        std::env::temp_dir().join(format!("fugu-validate-ritz-li7-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let out = run_raw(&[
        "ritz",
        "--z",
        "3",
        "--mass-number",
        "7",
        "--method",
        "bloch-qdt",
        "--out",
        out_path.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "fugu ritz failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    assert_eq!(v["schema_version"], 2);
    assert_eq!(v["quantum_defects"]["series_meta"]["S1/2"]["source"], "computed");

    // Round-trip generated AtomData JSON through `--atom-file` into `level`.
    let lv = run_json(&["--atom-file", out_path.to_str().unwrap(), "level", "7Li", "30S1/2"]);
    let _ = std::fs::remove_file(&out_path);
    assert_eq!(lv["method_detail"], "ab_initio_4c_bloch_qdt");
    assert!((lv["quantum_defect"].as_f64().unwrap() - 0.3995).abs() < 0.01);

    // Verify unified `--ab-initio-mode dcb` flag produces identical 4c Bloch-QDT route:
    let lv_mode = run_json(&[
        "--ab-initio-z",
        "3",
        "--mass",
        "7.016003",
        "--ab-initio-mode",
        "dcb",
        "level",
        "30S1/2",
    ]);
    assert_eq!(lv_mode["method_detail"], "ab_initio_4c_bloch_qdt");
    assert!((lv_mode["quantum_defect"].as_f64().unwrap() - 0.3995).abs() < 0.01);
}
