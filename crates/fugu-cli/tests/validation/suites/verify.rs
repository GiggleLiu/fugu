use crate::command::run_json;

#[test]
fn test_verify_unmapped_reference_checks() {
    let output = run_json(&["verify"]);
    let rows = output.as_array().unwrap();
    assert_eq!(rows.len(), 6);
    for row in rows {
        assert!(matches!(
            row["ref_class"].as_str(),
            Some("experimental" | "theoretical" | "exact_identity")
        ));
        if row["name"] != "87Rb 5S₁/₂ F=2 tune-out" {
            assert_eq!(row["pass"], true, "{row}");
        }
    }
}
