use super::*;

fn one(citation: &str) -> String {
    format!(r#"{{"87Rb":{{"k":{{"value":1.0,"unc":0.1,"citation":"{citation}"}}}}}}"#)
}

#[test]
fn test_refs_reject_circular_citation() {
    for c in ["ARC 3.10 table", "see pairinteraction docs", "PairInteraction"] {
        assert!(RefTable::parse(&one(c)).is_err(), "{c}");
    }
}

#[test]
fn test_citation_problem_flags_empty_and_circular() {
    assert!(citation_problem("").is_some());
    assert!(citation_problem("  ").is_some());
    assert!(citation_problem("ARC").is_some());
    assert!(citation_problem("NIST ASD").is_none());
}

#[test]
fn test_refs_allow_word_containing_arc() {
    let t = RefTable::parse(&one("Search for dark matter; arcsine")).unwrap();
    assert_eq!(t.get("87Rb", "k").unwrap().value, 1.0);
    assert!(t.get("87Rb", "missing").is_none());
    assert!(t.get("85Rb", "k").is_none());
}

#[test]
fn test_refs_allow_null_unc() {
    let t = RefTable::parse(r#"{"87Rb":{"k":{"value":1.0,"unc":null,"citation":"X"}}}"#).unwrap();
    assert_eq!(t.get("87Rb", "k").unwrap().unc, None);
}

#[test]
fn test_shipped_refs_load() {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../atoms/refs/catalog_refs.json");
    let refs = RefTable::load(&p).unwrap();
    let alpha = refs.get("87Rb", "pol.5S1/2.alpha_scalar_au@static").unwrap();
    assert!(alpha.citation.contains("Gregoire"));
    let dipole = refs.get("87Rb", "transitions.5S1/2-5P3/2.reduced_e1_ea0").unwrap();
    assert!(dipole.citation.contains("Steck"));
    for f in ["F1", "F2"] {
        assert!(refs.get("87Rb", &format!("tuneout.5S1/2_{f}.wavelength_nm")).is_some());
    }
}
