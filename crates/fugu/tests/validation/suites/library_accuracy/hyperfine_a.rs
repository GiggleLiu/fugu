use fugu::{hyperfine_a, Method};

#[test]
fn test_dirac_fock_supplies_a_fraction_of_the_correlated_hyperfine_constant() {
    let mut failures = Vec::new();
    for (species, state) in [("87Rb", "5S1/2"), ("133Cs", "6S1/2"), ("133Cs", "6P1/2")] {
        match hyperfine_a(species, state) {
            Ok(hfs) => {
                let ratio = hfs.a_df_mhz.expect("one-valence DF baseline") / hfs.a_mhz;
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
fn test_hydrogen_uses_bound_qed_and_excited_lithium_ordinal_one_converges() {
    let h = hyperfine_a("1H", "1S1/2").unwrap();
    assert_eq!(h.methods, [Method::HydrogenAnalytic, Method::BoundStateQed]);
    assert!((h.a_mhz - 1420.40575).abs() < 0.05, "1H 1S1/2 A = {} MHz", h.a_mhz);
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

#[test]
fn test_expanded_cavity_boundary_anchors_are_cleanly_localized() {
    for (species, state) in [("23Na", "6S1/2"), ("23Na", "4D3/2"), ("39K", "6S1/2")] {
        let hfs = hyperfine_a(species, state).unwrap();
        assert!(
            hfs.box_warning.is_none() && hfs.box_edge_weight <= 1e-4,
            "{species} {state}: expected clean localization, edge={:e}, warning={:?}",
            hfs.box_edge_weight,
            hfs.box_warning
        );
    }
}

#[test]
fn test_divalent_hyperfine_a_and_b_match_experiment_via_dea_eom_ccsd() {
    // 9Be 2s2p 3P1 & 3P2 (Blachman & Lurio 1967): A(3P1) = -139.373, A(3P2) = -124.537, B(3P2) = +1.429 MHz
    let cache_dir =
        std::env::temp_dir().join(format!("fugu_dea_hfs_cache_val_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let be_3p1 = fugu::hyperfine_a_with_cache("9Be", "2_3P1", Some(&cache_dir)).unwrap();
    assert_eq!(be_3p1.methods, [Method::DeaEomCcsd]);
    assert!(be_3p1.a_df_mhz.is_none() && be_3p1.b_df_mhz.is_none());
    assert!(be_3p1.a_2p_ci_mhz.is_some() && be_3p1.b_2p_ci_mhz.is_some());
    assert!(
        std::fs::read_dir(&cache_dir).unwrap().next().is_some(),
        "9Be 2_3P1 must populate the divalent hyperfine disk cache"
    );
    let be_1p1 = fugu::hyperfine_a_with_cache("9Be", "2_1P1", Some(&cache_dir)).unwrap();
    assert_eq!(be_1p1.methods, [Method::DeaEomCcsd]);
    assert!(be_1p1.a_mhz.is_finite());
    let _ = std::fs::remove_dir_all(&cache_dir);
    assert!(
        (be_3p1.a_mhz - (-139.373)).abs() / 139.373 < 0.08,
        "9Be 2_3P1 A = {} MHz (ref -139.373)",
        be_3p1.a_mhz
    );
    let be_3p2 = hyperfine_a("9Be", "2_3P2").unwrap();
    assert_eq!(be_3p2.methods, [Method::DeaEomCcsd]);
    assert!(
        (be_3p2.a_mhz - (-124.537)).abs() / 124.537 < 0.08,
        "9Be 2_3P2 A = {} MHz (ref -124.537)",
        be_3p2.a_mhz
    );
    assert!(
        be_3p2.b_mhz.is_some_and(|b| (b - 1.429).abs() / 1.429 < 0.25),
        "9Be 2_3P2 B = {:?} MHz (ref +1.429)",
        be_3p2.b_mhz
    );

    // 43Ca 4s4p 3P1 (Tang 2025): A = -198.871 MHz, B = +2.672 MHz
    let ca_3p1 = hyperfine_a("43Ca", "4_3P1").unwrap();
    assert_eq!(ca_3p1.methods, [Method::DeaEomCcsd]);
    assert!(
        (ca_3p1.a_mhz - (-198.871)).abs() / 198.871 < 0.12,
        "43Ca 4_3P1 A = {} MHz (ref -198.871)",
        ca_3p1.a_mhz
    );
    assert!(
        ca_3p1.b_mhz.is_some_and(|b| b > 0.0 && (b - 2.672).abs() / 2.672 < 0.25),
        "43Ca 4_3P1 B = {:?} MHz (ref +2.672)",
        ca_3p1.b_mhz
    );

    // 87Sr 5s5p 3P1 & 3P2: A(3P1) = -260.084, B(3P1) = -35.658; A(3P2) = -212.765, B(3P2) = +67.215 MHz
    let sr_3p1 = hyperfine_a("87Sr", "5_3P1").unwrap();
    assert_eq!(sr_3p1.methods, [Method::DeaEomCcsd]);
    assert!(
        (sr_3p1.a_mhz - (-260.084)).abs() / 260.084 < 0.12,
        "87Sr 5_3P1 A = {} MHz (ref -260.084)",
        sr_3p1.a_mhz
    );
    assert!(
        sr_3p1.b_mhz.is_some_and(|b| b < 0.0 && (b - (-35.658)).abs() / 35.658 < 0.25),
        "87Sr 5_3P1 B = {:?} MHz (ref -35.658)",
        sr_3p1.b_mhz
    );

    let sr_3p2 = hyperfine_a("87Sr", "5_3P2").unwrap();
    assert_eq!(sr_3p2.methods, [Method::DeaEomCcsd]);
    assert!(
        (sr_3p2.a_mhz - (-212.765)).abs() / 212.765 < 0.12,
        "87Sr 5_3P2 A = {} MHz (ref -212.765)",
        sr_3p2.a_mhz
    );
    assert!(
        sr_3p2.b_mhz.is_some_and(|b| b > 0.0 && (b - 67.215).abs() / 67.215 < 0.25),
        "87Sr 5_3P2 B = {:?} MHz (ref +67.215)",
        sr_3p2.b_mhz
    );
}
