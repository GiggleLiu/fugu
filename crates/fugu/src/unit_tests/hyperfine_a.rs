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
