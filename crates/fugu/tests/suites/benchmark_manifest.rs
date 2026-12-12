use serde_json::Value;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn load_roadmap_json() -> Value {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let path = manifest_dir.join("../../benchmarks/roadmap.json");
    let raw = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    serde_json::from_str(&raw).expect("benchmarks/roadmap.json must be valid JSON")
}

#[test]
fn test_benchmark_manifest_schema_and_references() {
    let doc = load_roadmap_json();
    let guards = &doc["program_goal"]["global_guards"];
    assert!(guards["exact_operator_rel_err_max"].as_f64().unwrap() <= 1.0e-10);
    assert!(guards["gauge_and_trk_residual_max"].as_f64().unwrap() <= 1.0e-11);
    assert!(guards["exp_interaction_chi2_red_max"].as_f64().unwrap() <= 1.5);
    assert!(guards["forbidden_runtime_dependencies"].as_array().unwrap().len() >= 5);

    let milestones = doc["milestones"].as_array().expect("milestones array");
    assert_eq!(milestones.len(), 4);
    let m_ids: Vec<&str> = milestones.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(m_ids, vec!["M1", "M2", "M3", "M4"]);

    let benchmarks = doc["benchmarks"].as_array().expect("benchmarks array");
    assert!(benchmarks.len() >= 24, "expected >= 24 roadmap benchmarks, got {}", benchmarks.len());

    let mut covered_milestones = BTreeSet::new();
    let mut covered_issues = BTreeSet::new();
    let mut seen_ids = BTreeSet::new();

    for b in benchmarks {
        let id = b["id"].as_str().expect("benchmark id");
        assert!(seen_ids.insert(id.to_string()), "duplicate benchmark id: {id}");

        let ms = b["milestone"].as_str().expect("milestone");
        let issue = b["issue"].as_u64().expect("issue");
        let provenance = b["provenance"].as_str().expect("provenance");
        let gate = b["acceptance_gate"].as_str().expect("acceptance_gate");
        let neg = b["negative_control"].as_str().expect("negative_control");
        let unc = b["reference_uncertainty"].as_f64().expect("reference_uncertainty");

        assert!(!provenance.trim().is_empty(), "{id}: missing provenance");
        assert!(!gate.trim().is_empty(), "{id}: missing acceptance_gate");
        assert!(!neg.trim().is_empty(), "{id}: missing negative_control");
        assert!(unc > 0.0 && unc.is_finite(), "{id}: reference_uncertainty must be positive");

        covered_milestones.insert(ms.to_string());
        covered_issues.insert(issue);
    }

    assert_eq!(
        covered_milestones,
        ["M1", "M2", "M3", "M4"].into_iter().map(String::from).collect::<BTreeSet<_>>()
    );
    assert_eq!(covered_issues, (1..=8).collect::<BTreeSet<_>>());
}
