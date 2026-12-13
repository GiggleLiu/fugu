use super::*;

#[test]
fn test_atoms_with_two_valence_electrons_are_refused() {
    let error = hyperfine_a("88Sr", "5S1/2").unwrap_err();
    assert!(error.contains("2 valence electrons"), "{error}");
}

#[test]
fn test_spin_zero_is_refused() {
    let error = hyperfine_a("88Sr+", "5S1/2").unwrap_err();
    assert!(error.contains("nuclear spin is zero"), "{error}");
}

#[test]
fn test_radial_box_requires_a_bound_state_and_a_localized_tail() {
    let check = |energy, edge| require_localized_orbital("S", "test", energy, edge, 30.0);
    assert!(check(-0.1, 0.0).is_ok());
    assert!(check(-0.1, MAX_EDGE_WEIGHT).is_ok());
    for (energy, edge) in
        [(0.0, 0.0), (0.1, 0.0), (-0.1, MAX_EDGE_WEIGHT.next_up()), (-0.1, -0.01), (-0.1, f64::NAN)]
    {
        let error = check(energy, edge).unwrap_err();
        assert!(error.contains("radial box"), "{error}");
    }
}

#[test]
fn test_hyperfine_reports_box_compression_warning_on_diffuse_hydrogen_4p() {
    let h2p = hyperfine_a_with_cache("1H", "2P1/2", None).unwrap();
    assert!(h2p.box_edge_weight < WARN_EDGE_WEIGHT);
    assert!(h2p.box_warning.is_none());

    let h4p = hyperfine_a_with_cache("1H", "4P1/2", None).unwrap();
    assert!(
        h4p.box_edge_weight > WARN_EDGE_WEIGHT,
        "expected 1H 4P1/2 edge weight > {WARN_EDGE_WEIGHT:e}, got {:e}",
        h4p.box_edge_weight
    );
    assert!(
        h4p.box_warning.as_deref().is_some_and(|w| w.contains("clamped-wall compression")),
        "expected clamped-wall compression warning on 1H 4P1/2, got {:?}",
        h4p.box_warning
    );
}
