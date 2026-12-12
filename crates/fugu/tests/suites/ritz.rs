use fugu::{load_atom, AlkaliAtom};

#[test]
fn test_ritz_convention_and_extrapolation_flags() {
    let rb87_data = load_atom("87Rb").unwrap();
    let rb85_data = load_atom("85Rb").unwrap();
    let mut atom = AlkaliAtom::new(load_atom("1H").unwrap()).unwrap();

    // 2. 87Rb vs 85Rb carry distinct Mack (2011) / Li (2003) Table I quantum defects.
    let qd87 = rb87_data.quantum_defects.as_ref().unwrap();
    let qd85 = rb85_data.quantum_defects.as_ref().unwrap();
    assert_ne!(qd87.series["S1/2"], qd85.series["S1/2"]);
    assert_ne!(qd87.series["D3/2"], qd85.series["D3/2"]);
    assert_ne!(qd87.series["D5/2"], qd85.series["D5/2"]);

    // 3. Mack Eq. (2) fixed (n - delta_0) evaluation at n=60S1/2 agrees with Mack 2011 (< 1 MHz).
    atom.data.quantum_defects = Some(qd85.clone());
    let lv60_85 = atom.level(60, 0, 0.5);
    atom.data.quantum_defects = Some(qd87.clone());
    let lv60_87 = atom.level(60, 0, 0.5);
    assert_eq!(lv60_87.method, "calibrated_ritz_rmu");
    assert_eq!(lv60_85.method, "calibrated_ritz_rmu");
    assert!(
        (lv60_87.quantum_defect - (3.1311807 + 0.1787 / (60.0 - 3.1311807_f64).powi(2))).abs()
            < 1.0e-12
    );
    assert!(
        (lv60_85.quantum_defect - (3.1311804 + 0.1784 / (60.0 - 3.1311804_f64).powi(2))).abs()
            < 1.0e-12
    );

    // 4. Unanchored state below n_min=19 is flagged calibrated_ritz_extrapolated with honest sigma & caveat.
    let lv14 = atom.level(14, 0, 0.5);
    assert_eq!(lv14.method, "calibrated_ritz_extrapolated");
    let unc14 = fugu::uncertainty::alkali_level_unc(&atom.data, &lv14);
    assert!(unc14.caveat.is_some(), "out-of-domain Ritz must attach a caveat");
    assert!(
        unc14.binding_energy_cm_unc > 0.05,
        "out-of-domain Ritz sigma must not claim 0.22 ppm: got {}",
        unc14.binding_energy_cm_unc
    );
}
