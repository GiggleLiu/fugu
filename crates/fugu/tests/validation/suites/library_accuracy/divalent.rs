use fugu::{load_atom, DivalentAtom};

#[test]
fn test_divalent_cooling_matches_broad_and_narrow_mot_benchmarks() {
    let sr = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let cool_sr = sr.compute_cooling_properties().unwrap();
    assert_eq!(cool_sr.transitions.len(), 2);
    // 88Sr 461 nm broad MOT (Gamma ~ 30.2 MHz) and 689 nm narrow MOT (Gamma ~ 7.4-8.2 kHz)
    assert!((cool_sr.transitions[0].wavelength_vac_nm - 460.862).abs() < 0.05);
    assert!((cool_sr.transitions[0].gamma_mhz - 30.24).abs() < 0.5);
    assert!((cool_sr.transitions[1].wavelength_vac_nm - 689.449).abs() < 0.05);
    assert!(cool_sr.transitions[1].gamma_mhz > 0.006 && cool_sr.transitions[1].gamma_mhz < 0.010);

    let yb = DivalentAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let cool_yb = yb.compute_cooling_properties().unwrap();
    assert!((cool_yb.transitions[0].gamma_mhz - 29.13).abs() < 0.5);
    assert!((cool_yb.transitions[1].gamma_mhz - 0.185).abs() < 0.015);

    for sp in ["24Mg", "40Ca", "138Ba"] {
        let atom = DivalentAtom::new(load_atom(sp).unwrap()).unwrap();
        let c = atom.compute_cooling_properties().unwrap();
        assert_eq!(c.transitions.len(), 2, "missing cooling lines for {sp}");
        assert!(c.transitions[0].gamma_mhz > 10.0, "{sp} broad MOT Gamma too small");
        assert!(c.transitions[1].gamma_mhz < 0.2, "{sp} narrow MOT Gamma too large");
    }
}
