use std::path::PathBuf;

use serde_json::Value;

use crate::command::run_raw;

#[test]
fn test_solve_li7_conformance_accuracy() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let prob = manifest_dir.join("../../benchmarks/solve_conformance.json");
    let out_path = std::env::temp_dir().join(format!("fugu-solve-out-{}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let out = run_raw(&[
        "solve",
        "--problem",
        prob.to_str().unwrap(),
        "--output",
        out_path.to_str().unwrap(),
    ]);
    assert!(
        out.status.success(),
        "fugu solve failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: Value = serde_json::from_str(&std::fs::read_to_string(&out_path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&out_path);
    assert_eq!(v["schema_version"], 1);
    assert_eq!(v["mode"], "spectrum_free");
    assert_eq!(v["results"].as_array().unwrap().len(), 2);
    assert_eq!(v["results"][0]["provenance"]["input_mode"], "spectrum_free");
    assert_eq!(v["results"][0]["provenance"]["uses_measured_energies"], false);
    assert!((v["results"][0]["values"]["quantum_defect"].as_f64().unwrap() - 0.3995).abs() < 0.015);
    assert!((v["results"][1]["values"]["i_s_ccsdpt_cm"].as_f64().unwrap() - 43487.15).abs() < 50.0);
}
