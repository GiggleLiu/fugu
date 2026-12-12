use fugu::{load_atom, AlkaliAtom, DivalentAtom};

fn alkali(species: &str) -> AlkaliAtom {
    AlkaliAtom::new(load_atom(species).unwrap()).unwrap()
}

#[test]
fn test_rydberg_spectra_against_reference_energies() {
    // 87Rb 70S1/2 (Mack et al., PRA 83, 052515, 2011)
    let rb = alkali("87Rb");
    let rb70 = rb.level(70, 0, 0.5);
    assert!(
        (rb70.binding_energy_cm - 24.5417).abs() < 0.002,
        "Rb 70S eb={}",
        rb70.binding_energy_cm
    );

    // 39K 50S1/2 (Peper et al., PRA 100, 012501, 2019)
    let k39 = alkali("39K");
    let k50 = k39.level(50, 0, 0.5);
    assert!((k50.binding_energy_cm - 47.9881).abs() < 0.005, "K 50S eb={}", k50.binding_energy_cm);

    // 133Cs zero-shot high-l 15G9/2 (Allinson 2025 Table I: 488.16353 cm^-1) &
    // 15H11/2 (Allinson 2025 App. C: 487.87308 cm^-1), plus 87Rb 18G7/2->18H9/2 (Berl 2020: 2870.4 MHz)
    let cs = alkali("133Cs");
    let cs15g = cs.level(15, 4, 4.5);
    assert_eq!(cs15g.method, "ab_initio_rpa_pol_dirac");
    assert!(
        (cs15g.binding_energy_cm - 488.16353).abs() < 0.01,
        "Cs 15G9/2 eb={}",
        cs15g.binding_energy_cm
    );
    let cs15h = cs.level(15, 5, 5.5);
    assert_eq!(cs15h.method, "ab_initio_rpa_pol_dirac");
    assert!(
        (cs15h.binding_energy_cm - 487.87308).abs() < 0.003,
        "Cs 15H11/2 eb={}",
        cs15h.binding_energy_cm
    );
    let rb_18gh_mhz =
        (rb.level(18, 4, 3.5).binding_energy_ghz - rb.level(18, 5, 4.5).binding_energy_ghz) * 1.0e3;
    assert!(
        (rb_18gh_mhz - 2870.4).abs() < 3.0,
        "Rb 18G7/2->18H9/2 = {rb_18gh_mhz:.2} MHz vs Berl 2020 2870.4(6)"
    );

    // 174Yb coupled MQDT (Peper et al., PRX 15, 011009, 2025)
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let yb26 = yb.level(26, 2, 1, 2.0).unwrap();
    assert!((yb26.energy_cm - 50240.0358).abs() < 0.05, "Yb 26 3D2 E={}", yb26.energy_cm);
}
