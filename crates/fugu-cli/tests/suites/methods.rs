use serde_json::{json, Value};

use crate::command::run_json;

#[test]
fn test_method_labels_from_cli_and_registry() {
    let levels: &[(&[&str], &str)] = &[
        (&["level", "7Li", "2S1/2", "--ab-initio"], "one_electron_model_potential"),
        (&["level", "1H", "3D5/2"], "hydrogen_analytic"),
        (&["level", "88Sr", "5_1S0"], "stored_catalog"),
        (&["level", "88Sr", "16_1D2"], "two_electron_mqdt"),
        (&["level", "87Sr", "30_3S1_F11/2"], "hyperfine_mqdt"),
        (&["transition", "86Sr", "5_1S0", "5_3P1", "--isotope-shift-only"], "isotope_fit"),
    ];
    for (args, method) in levels {
        assert_eq!(run_json(args)["method"], json!([method]), "{args:?}");
    }

    // `dcb --divalent-e1` flattens `LowNE1Table` and wraps it with `with_methods`; verify both
    // the CLI attribution array and lossless deserialization back into `fugu::LowNE1Table`.
    let he_cli = run_json(&[
        "dcb",
        "--divalent-e1",
        "--z",
        "2",
        "--mass-number",
        "4",
        "--r-max",
        "20",
        "--n-spans",
        "8",
        "--l-max",
        "1",
        "--n-orb",
        "2",
    ]);
    assert_eq!(he_cli["method"], json!(["dcb_ci"]));
    assert!(he_cli.get("method_detail").is_none());
    let table: fugu::LowNE1Table = serde_json::from_value(he_cli).unwrap();
    assert_eq!(table.method(), fugu::Method::DcbCi);

    check_registry();
}

fn check_registry() {
    let registry: Value =
        serde_json::from_str(include_str!("../../../../benchmarks/methods.json")).unwrap();
    let registry = registry.as_object().unwrap();
    assert_eq!(registry.len(), fugu::Method::ALL.len());
    for &method in fugu::Method::ALL {
        let entry = &registry[method.id()];
        assert_eq!(entry["display_name"], method.display_name());
        assert_eq!(entry["description"], method.description());
        assert!(matches!(entry["role"].as_str(), Some("method" | "step")));
        assert_eq!(json!(method), method.id());
    }
}
