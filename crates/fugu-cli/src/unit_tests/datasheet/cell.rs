use super::*;

fn cell(value: f64, unc: Option<f64>) -> Cell {
    Cell {
        key: "levels.5P3/2.binding_energy_cm".into(),
        value,
        unc,
        unit: "cm-1".into(),
        method: Method::SemiEmpirical,
        cmd: "fugu levels 87Rb".into(),
        json_path: "x".into(),
        reference: None,
        bracket: false,
    }
}

fn r(value: f64, unc: Option<f64>, citation: &str) -> Reference {
    Reference { value, unc, citation: citation.into() }
}

#[test]
fn test_method_classifies_input_provenance() {
    assert_eq!(classify_method("calibrated_anchor"), None);
    assert_eq!(classify_method("ab_initio_brueckner_fedvr"), Some(Method::AbInitio));
    assert_eq!(classify_method("calibrated_ritz_rmu"), Some(Method::SemiEmpirical));
}

#[test]
fn test_method_serializes_snake_case() {
    assert_eq!(serde_json::to_string(&Method::SemiEmpirical).unwrap(), "\"semi_empirical\"");
}

#[test]
fn test_reference_brackets_only_with_smaller_known_sigma() {
    for (fugu_sigma, ref_sigma, bracket) in [
        (Some(0.4), Some(0.0005), true),
        (Some(0.4), Some(1.0), false),
        (None, Some(0.0005), false),
        (Some(0.4), None, false),
    ] {
        let c = cell(817.22, fugu_sigma).with_reference(Some(r(813.428, ref_sigma, "X")));
        assert_eq!(c.bracket, bracket, "{fugu_sigma:?} {ref_sigma:?}");
        assert!(c.reference.is_some());
    }
}
