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
    use crate::dcb::ea_properties::{ea_properties_config, is_low_n_ea_state};

    let ca_plus = load_atom("40Ca+").unwrap();
    assert!(is_low_n_ea_state(&ca_plus, 4, 0));
    assert!(is_low_n_ea_state(&ca_plus, 4, 1));
    assert!(is_low_n_ea_state(&ca_plus, 3, 2));
    assert!(!is_low_n_ea_state(&ca_plus, 5, 0));
    assert!(!is_low_n_ea_state(&ca_plus, 4, 3));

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

    // Synthetic ab-initio atoms must carry their explicit isotope mass into CcConfig.
    let ab6 = crate::atoms::AtomData::ab_initio(3, 6.015_122_887_4, 0).unwrap();
    let ab7 = crate::atoms::AtomData::ab_initio(3, 7.016_003_434_26, 0).unwrap();
    assert_eq!(ea_properties_config(&ab6).mass_number, Some(6));
    assert_eq!(ea_properties_config(&ab7).mass_number, Some(7));
}

#[cfg(all(feature = "dcb", not(target_arch = "wasm32")))]
#[test]
fn test_ea_gj_table_matches_full_relaxed_cc_properties() {
    use crate::dcb::cc::{compute_cc_properties, compute_ea_gj_table, CcConfig};

    let cfg = CcConfig {
        z: 3,
        mass_number: Some(7),
        ion_charge: 0,
        l_max: 2,
        n_fno: 4,
        n_spans: 16,
        r_max: Some(30.0),
        core_min_energy_au: -5.0,
        include_relaxed_moments: true,
        include_polarizability: false,
        include_triples: false,
        include_cbs: false,
        ..CcConfig::default()
    };
    let full = compute_cc_properties(&cfg).unwrap();
    let focused = compute_ea_gj_table(&CcConfig {
        include_triples: true,
        triples_virt_per_kappa: Some(2),
        triples_virt_l_max: Some(1),
        ..cfg
    })
    .unwrap();
    assert!(!focused.is_empty());
    for st in &full.states {
        if let Some(full_g) = st.g_j_relaxed {
            let j2 = (2.0 * st.j).round() as i32;
            let l = if ((j2 - 1) / 2) % 2 == i32::from(st.parity) {
                ((j2 - 1) / 2) as usize
            } else {
                ((j2 + 1) / 2) as usize
            };
            let kap = crate::dcb::bspline::kappa_from_lj(l, st.j);
            let (_, focused_g) = focused[&kap];
            assert!(
                (focused_g - full_g).abs() < 1.0e-12,
                "g_j_relaxed mismatch for kap={kap}: {focused_g} vs {full_g}"
            );
        }
    }
}

#[cfg(all(feature = "dcb", not(target_arch = "wasm32")))]
#[test]
fn test_zeeman_hamiltonian_uses_consistent_ea_gj_across_fine_structure_partners() {
    use crate::constants::HA_TO_MHZ;

    let tmp_dir = std::env::temp_dir().join(format!("fugu_zeeman_gj_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let li = AlkaliAtom::new_with_cache(load_atom("7Li").unwrap(), Some(&tmp_dir)).unwrap();
    let p1 = compute_zeeman_map(&li, 2, 1, 0.5, 0.5, 0.0, 100.0, 2, 0);
    let p3 = compute_zeeman_map(&li, 2, 1, 1.5, 0.5, 0.0, 100.0, 2, 0);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert_eq!(
        p1.field_methods.get("lande_gj").map(Vec::as_slice),
        Some(&[Method::EaEomCcsd, Method::EaCcsdResponse][..])
    );
    assert_eq!(
        p3.field_methods.get("lande_gj").map(Vec::as_slice),
        Some(&[Method::EaEomCcsd, Method::EaCcsdResponse][..])
    );
    // Partner-invariant Hamiltonian: switching target_idx only shifts the energy origin e0,
    // so both partners use the exact same correlated g_J factors (differing from angular algebra).
    assert_eq!(p1.basis_size, p3.basis_size);
    let e_p1 = li.level(2, 1, 0.5).energy_au;
    let e_p3 = li.level(2, 1, 1.5).energy_au;
    let de_mhz = (e_p3 - e_p1) * HA_TO_MHZ;
    assert!(de_mhz.abs() > 1.0e3);
    assert!((p1.lande_gj - 2.0 / 3.0).abs() > 1.0e-5);
    assert!((p3.lande_gj - 4.0 / 3.0).abs() > 1.0e-5);
    assert!(p1.points[1].total_shift_mhz.is_finite());
    assert!(p3.points[1].total_shift_mhz.is_finite());
}
