use super::*;

#[test]
fn test_dirac_fock_supplies_a_fraction_of_the_correlated_hyperfine_constant() {
    let mut failures = Vec::new();
    for (species, state) in [("87Rb", "5S1/2"), ("133Cs", "6S1/2"), ("133Cs", "6P1/2")] {
        match hyperfine_a(species, state) {
            Ok(hfs) => {
                let ratio = hfs.a_df_mhz / hfs.a_mhz;
                if hfs.a_mhz.signum() != hfs.nuclear.mu_n.signum() || !(0.35..0.95).contains(&ratio)
                {
                    failures.push(format!(
                        "{species} {state}: A={}, mu_N={}, DF/final={ratio}",
                        hfs.a_mhz, hfs.nuclear.mu_n,
                    ));
                }
            }
            Err(reason) => failures.push(format!("{species} {state}: {reason}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn test_negative_nuclear_moment_gives_negative_ground_state_a() {
    let hfs = hyperfine_a("43Ca+", "4S1/2").unwrap();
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
fn test_hydrogen_uses_dirac_fock_and_excited_lithium_ordinal_one_converges() {
    let h = hyperfine_a("1H", "1S1/2").unwrap();
    assert_eq!(h.methods, [Method::DiracFock]);
    assert!((h.a_mhz - 1420.4).abs() < 5.0, "1H 1S1/2 A = {} MHz", h.a_mhz);
    assert_eq!(h.b_mhz, None);

    let li = hyperfine_a("7Li", "3S1/2").unwrap();
    assert_eq!(li.methods, [Method::EaEomCcsd]);
    assert!((li.a_mhz - 93.1).abs() < 3.0, "7Li 3S1/2 A = {} MHz", li.a_mhz);
}

#[test]
fn test_a_state_that_does_not_fit_the_radial_box_is_refused() {
    for state in ["100S1/2", "15S1/2"] {
        let error = hyperfine_a("87Rb", state).unwrap_err();
        assert!(error.contains("radial box"), "{error}");
    }
}
