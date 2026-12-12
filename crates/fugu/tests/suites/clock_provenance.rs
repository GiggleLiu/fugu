use fugu::provenance::InputMode;
use fugu::{load_atom, DivalentAtom};

#[test]
fn test_clock_magic_reference_provenance() {
    // 2. Typed provenance enforcement for divalent clock calculations (5.6 / 5.7)
    let sr_default = DivalentAtom::new(load_atom("88Sr").unwrap()).unwrap();
    let (_, src) = sr_default.clock_magic_wavelength_nm().unwrap();
    let prov = sr_default.provenance_for_clock_magic_reference(src);
    assert_eq!(prov.input_mode, InputMode::PublishedReference);
    assert!(prov.uses_empirical_amplitudes);

    let sr_free = DivalentAtom::new_data_free(load_atom("88Sr").unwrap()).unwrap();
    assert!(
        sr_free.clock_magic_wavelength_nm().is_err(),
        "data-free DivalentAtom must refuse embedded published clock dipole tables"
    );
}
