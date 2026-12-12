use super::*;
#[test]
fn test_negative_nuclear_moment_gives_negative_ground_state_a() {
    let hfs = hyperfine_a("9Be+", "2S1/2").unwrap();
    assert!(hfs.nuclear.mu_n < 0.0 && hfs.a_mhz < 0.0);
}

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
fn test_a_state_that_does_not_fit_the_radial_box_is_refused() {
    let outside_basis = hyperfine_a("1H", "100S1/2").unwrap_err();
    assert!(outside_basis.contains("radial box basis"), "{outside_basis}");
    let delocalized = hyperfine_a("1H", "15S1/2").unwrap_err();
    assert!(delocalized.contains("radial box range"), "{delocalized}");
    assert!(delocalized.contains("Dirac-Fock"), "{delocalized}");
}
