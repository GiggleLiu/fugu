use fugu::hyperfine_a;

#[test]
fn test_dirac_fock_supplies_a_fraction_of_the_correlated_hyperfine_constant() {
    let mut failures = Vec::new();
    for (species, state) in [("87Rb", "5S1/2"), ("133Cs", "6S1/2"), ("133Cs", "6P1/2")] {
        match hyperfine_a(species, state) {
            Ok(hfs) => {
                let ratio = hfs.levels_of_theory.a_df_mhz / hfs.a_mhz;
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
