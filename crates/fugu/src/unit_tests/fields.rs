use super::compute_zeeman_map;
use crate::atoms::load_atom;
use crate::constants::G_S;
use crate::{AlkaliAtom, Method};

#[test]
fn test_zeeman_hydrogen_uses_angular_algebra_gj() {
    let h = AlkaliAtom::new_with_cache(load_atom("1H").unwrap(), None).unwrap();
    let zm = compute_zeeman_map(&h, 2, 0, 0.5, 0.5, 0.0, 10.0, 2, 0);
    assert_eq!(
        zm.field_methods.get("lande_gj").map(Vec::as_slice),
        Some(&[Method::AngularAlgebra][..])
    );
    assert!((zm.lande_gj - G_S).abs() < 1.0e-12);
}

#[test]
fn test_zeeman_rydberg_uses_angular_algebra_gj() {
    let rb = AlkaliAtom::new_with_cache(load_atom("87Rb").unwrap(), None).unwrap();
    let zm = compute_zeeman_map(&rb, 70, 0, 0.5, 0.5, 0.0, 10.0, 2, 1);
    assert_eq!(
        zm.field_methods.get("lande_gj").map(Vec::as_slice),
        Some(&[Method::AngularAlgebra][..])
    );
    assert!((zm.lande_gj - G_S).abs() < 1.0e-12);
}

#[cfg(all(feature = "dcb", not(target_arch = "wasm32")))]
#[test]
fn test_ea_properties_state_gating_and_labels() {
    use crate::dcb::ea_properties::{ea_properties_config, ea_state_label, is_low_n_ea_state};

    let ca_plus = load_atom("40Ca+").unwrap();
    assert!(is_low_n_ea_state(&ca_plus, 4, 0));
    assert!(is_low_n_ea_state(&ca_plus, 4, 1));
    assert!(is_low_n_ea_state(&ca_plus, 3, 2));
    assert!(!is_low_n_ea_state(&ca_plus, 5, 0));
    assert!(!is_low_n_ea_state(&ca_plus, 4, 3));
    assert_eq!(ea_state_label(4, 0, 0.5), "4S1/2");
    assert_eq!(ea_state_label(3, 2, 2.5), "3D5/2");

    let cfg = ea_properties_config(&ca_plus);
    assert_eq!(cfg.z, 20);
    assert_eq!(cfg.ion_charge, 1);
    assert_eq!(cfg.mass_number, Some(40));
    assert_eq!(cfg.l_max, 3);
    assert_eq!(cfg.n_fno, 6);
    assert!(!cfg.include_triples);
    assert!(cfg.include_relaxed_moments);
    assert!(!cfg.include_polarizability);
    assert!(cfg.qed.any_enabled());

    let h = load_atom("1H").unwrap();
    assert!(!is_low_n_ea_state(&h, 1, 0));

    let cs = load_atom("133Cs").unwrap();
    assert!(is_low_n_ea_state(&cs, 6, 0));
    assert!(is_low_n_ea_state(&cs, 6, 1));
    assert!(is_low_n_ea_state(&cs, 5, 2));
    assert!(!is_low_n_ea_state(&cs, 7, 0));
    assert_eq!(ea_state_label(6, 1, 1.5), "6P3/2");
}
