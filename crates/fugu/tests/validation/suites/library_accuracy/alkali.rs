use fugu::{load_atom, AlkaliAtom};

#[test]
fn test_sturmian_second_order_polarization_matches_berl_and_allinson() {
    // 2. Berl et al. (2020, PRA 102, 062818, Table I) direct microwave intervals in 87Rb:
    //    18g_{7/2} -> 18h_{9/2} = 16815.6(6) - 13945.2(2) = 2870.4(6) MHz
    //    19g_{7/2} -> 19h_{9/2} = 14317.0(8) - 11872.3(3) = 2444.7(9) MHz
    let rb = AlkaliAtom::new_with_cache(load_atom("87Rb").unwrap(), None).unwrap();
    let d18_mhz =
        (rb.level(18, 4, 3.5).binding_energy_ghz - rb.level(18, 5, 4.5).binding_energy_ghz) * 1.0e3;
    let d19_mhz =
        (rb.level(19, 4, 3.5).binding_energy_ghz - rb.level(19, 5, 4.5).binding_energy_ghz) * 1.0e3;
    assert!(
        (d18_mhz - 2870.4).abs() < 2.5,
        "87Rb 18G7/2->18H9/2 = {d18_mhz:.2} MHz vs Berl 2020 2870.4(6) MHz"
    );
    assert!(
        (d19_mhz - 2444.7).abs() < 2.5,
        "87Rb 19G7/2->19H9/2 = {d19_mhz:.2} MHz vs Berl 2020 2444.7(9) MHz"
    );

    // 3. Allinson et al. (2025, PRA 111, 062802) non-penetrating 133Cs 15H11/2 (487.87308 cm^-1)
    let cs = AlkaliAtom::new_with_cache(load_atom("133Cs").unwrap(), None).unwrap();
    let cs15h = cs.level(15, 5, 5.5);
    assert!(
        (cs15h.binding_energy_cm - 487.87308).abs() < 0.002,
        "133Cs 15H11/2 = {:.5} vs Allinson 2025 487.87308 cm^-1",
        cs15h.binding_energy_cm
    );
}
