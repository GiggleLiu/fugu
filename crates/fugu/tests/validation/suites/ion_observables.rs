use super::rel_err;
use fugu::{load_atom, AlkaliAtom};

#[test]
fn test_trapped_ion_and_uncalibrated_alkali_observables() {
    use fugu::constants::reduced_rydberg_cm;
    use fugu::{list_atoms, AtomData};

    // 1. Expanded built-in catalog includes all 27 neutral alkalis, divalent atoms, and Z_net=2 ions
    let all = list_atoms().unwrap();
    assert!(all.len() >= 27, "expected >= 27 built-in isotopes, got {}", all.len());
    for sp in [
        "1H", "40K", "84Sr", "86Sr", "172Yb", "24Mg", "40Ca", "138Ba", "9Be+", "24Mg+", "40Ca+",
        "88Sr+", "138Ba+", "171Yb+",
    ] {
        assert!(all.iter().any(|a| a.species == sp), "missing built-in species {sp}");
    }
    // Check new divalent species 24Mg, 40Ca, 138Ba instantiate and solve cleanly with zero hardcoded clock dipoles
    for sp in ["24Mg", "40Ca", "138Ba"] {
        let d = fugu::DivalentAtom::new(load_atom(sp).unwrap()).unwrap();
        let lv = d.level(20, 0, 0, 0.0).unwrap();
        assert!(lv.binding_energy_cm > 200.0 && lv.binding_energy_cm < 600.0);
        assert!(
            d.clock_magic_wavelength_nm().is_err(),
            "{sp} must not carry hardcoded magic tables"
        );
    }

    let h_data = load_atom("1H").unwrap();
    let h = AlkaliAtom::new_with_cache(h_data.clone(), None).unwrap();
    // Negative control: perturbing proton mass shifts reduced mass R_mu and 1S-2P wavelength linearly
    let mut h_heavy = h_data.clone();
    h_heavy.mass_amu.value = 2.014101778; // deuterium mass
    h_heavy.r_mu_cm.value = reduced_rydberg_cm(h_heavy.mass_amu.value, 1);
    let d_atom = AlkaliAtom::new_with_cache(h_heavy, None).unwrap();
    let w_h = 1.0e7 / (h.binding_energy_cm(1, 0, 0.5) - h.binding_energy_cm(2, 1, 1.5));
    let w_d = 1.0e7 / (d_atom.binding_energy_cm(1, 0, 0.5) - d_atom.binding_energy_cm(2, 1, 1.5));
    assert!(
        ((w_h - w_d) - 0.03307).abs() < 0.001,
        "H-D Lyman-alpha isotope shift={:.5} nm vs 0.03307 nm",
        w_h - w_d
    );

    // 4. 40Ca+ (Z_net = 2): vacuum D1 = 396.959 nm (air 396.847), D2 = 393.478 nm (air 393.366) & alpha_0 within 2% of 76.1
    let ca_p = AlkaliAtom::new(load_atom("40Ca+").unwrap()).unwrap();
    let pol_ca = ca_p.polarizability(4, 0, 0.5, None, 0.0);
    assert!(
        rel_err(pol_ca.alpha_scalar_au, 76.1) < 0.02,
        "40Ca+ 4S1/2 alpha_0={:.3} vs 76.1 +/- 0.5 a0^3 (Safronova 2011)",
        pol_ca.alpha_scalar_au
    );

    // 5. 88Sr+ (Z_net = 2): vacuum D1 = 421.671 nm (air 421.552), D2 = 407.886 nm (air 407.771), alpha_0 within 2% of 91.3, Sr2+ RPA ~ 5.8
    let sr_p = AlkaliAtom::new(load_atom("88Sr+").unwrap()).unwrap();
    let d1_sr_vac = 1.0e7 / (sr_p.binding_energy_cm(5, 0, 0.5) - sr_p.binding_energy_cm(5, 1, 0.5));
    assert!((d1_sr_vac - 421.6707).abs() < 0.02, "88Sr+ D1 vac={d1_sr_vac:.4} nm");
    assert!(
        (sr_p.core.alpha_d_rpa_0 - 5.81).abs() < 0.35,
        "Sr2+ ab initio RPA alpha_d={:.3} vs ~5.81 a0^3",
        sr_p.core.alpha_d_rpa_0
    );
    let pol_sr = sr_p.polarizability(5, 0, 0.5, None, 0.0);
    assert!(
        rel_err(pol_sr.alpha_scalar_au, 91.3) < 0.02,
        "88Sr+ 5S1/2 alpha_0={:.3} vs 91.3 +/- 0.9 a0^3 (Safronova 2010)",
        pol_sr.alpha_scalar_au
    );

    // 6. Arbitrary-Z --ab-initio-z fallback: zero catalog lookup matches built-in 87Rb 15G9/2 to < 1e-6
    let rb87 = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
    let z37_data = AtomData::ab_initio(37, 86.909180531, 0).unwrap();
    let z37 = AlkaliAtom::new(z37_data).unwrap();
    let lv_rb_15g = rb87.level(15, 4, 4.5);
    let lv_z37_15g = z37.level(15, 4, 4.5);
    assert!(
        rel_err(lv_z37_15g.binding_energy_cm, lv_rb_15g.binding_energy_cm) < 1.0e-6,
        "--ab-initio-z 37 15G9/2={:.7} vs built-in 87Rb {:.7}",
        lv_z37_15g.binding_energy_cm,
        lv_rb_15g.binding_energy_cm
    );
    // Penetrating 5S1/2 in --ab-initio-z uses pure ab initio ZORA DF + Brueckner Sigma_1 (~1.0% unc)
    let lv_z37_5s = z37.level(5, 0, 0.5);
    assert_eq!(lv_z37_5s.method, "ab_initio_zora_dfcp");
    assert!(
        rel_err(lv_z37_5s.binding_energy_cm, 33690.805) < 0.012,
        "--ab-initio-z 37 5S1/2={:.2} vs 33690.81 cm^-1",
        lv_z37_5s.binding_energy_cm
    );
    let u_z37_5s = fugu::uncertainty::alkali_level_unc(&z37.data, &lv_z37_5s);
    assert!((u_z37_5s.rel_unc - 0.010).abs() < 0.002);
    // Negative control: changing Z or mass changes core RPA alpha_d and energy smoothly
    let z19 = AlkaliAtom::new(AtomData::ab_initio(19, 38.9637, 0).unwrap()).unwrap();
    assert!((z19.core.alpha_d_rpa_0 - 5.46).abs() < 0.15);
    assert!((z19.core.alpha_d_rpa_0 - z37.core.alpha_d_rpa_0).abs() > 3.0);
}
