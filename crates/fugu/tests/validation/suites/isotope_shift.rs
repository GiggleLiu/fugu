//! Basis-limited helium check for the opt-in recoil operator (issue #18).
use fugu::dcb::all_order::{CoulombSpace, LccsdConfig};
use fugu::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use fugu::dcb::sms::{NonrelSmsOperator, TwoElectronSmsCi};

#[test]
fn test_helium_specific_mass_shift_finite_field() {
    // The nonrelativistic reference is a check on the sign and scale. The
    // finite DKB basis and relativistic orbitals limit the attainable accuracy.
    const REFERENCE: f64 = 0.159069;
    let mut cfg = DcbConfig::coulomb_only(2, Some(4), 2);
    cfg.r_max = 10.0;
    cfg.n_spans = 18;
    cfg.order_k = 7;
    cfg.n_gauss = 9;
    cfg.l_max = 3;
    let df = DiracFockAtom::solve(cfg);
    let cs = CoulombSpace::build(
        &df,
        &LccsdConfig {
            l_max: 3,
            n_virt_per_kappa: 10,
            k_max: 6,
            kernel_rank_tol: 1.0e-13,
            ..LccsdConfig::default()
        },
    );
    let sms = NonrelSmsOperator::from_coulomb_space(&df, &cs, 1.0).unwrap();
    let ci = TwoElectronSmsCi::new(&cs, sms);
    let (pairs, _, vectors) = ci.solve_sector(0, 0, 0.0);
    let (_, recoil) = ci.sms_matrix(0, 0, 1.0);
    let mut expectation = 0.0;
    for i in 0..pairs.len() {
        for j in 0..pairs.len() {
            expectation += vectors[(i, 0)] * recoil[(i, j)] * vectors[(j, 0)];
        }
    }
    let step = 1.0e-4;
    let ground = |lambda| ci.solve_sector(0, 0, lambda).1[0];
    let slope = (ground(step) - ground(-step)) / (2.0 * step);
    eprintln!("He 1s² K_SMS in a.u.  finite field {slope:.9}, expectation {expectation:.9}, reference {REFERENCE}");
    assert!((slope - expectation).abs() < 1.0e-7);
    assert!((slope / REFERENCE - 1.0).abs() < 0.02);
}

#[test]
fn test_hydrogen_bound_qed_lamb_shift_and_deuterium_isotope_shift() {
    use fugu::alkali::HydrogenSpectrum;
    use fugu::constants::CM_TO_GHZ;
    use fugu::{load_atom, AtomData, StateSpec};

    let h1 = load_atom("1H").unwrap();
    let d_mass = fugu::nuclear_data::NuclearData::get(1, 2).unwrap().mass_u.value;
    let h2 = AtomData::ab_initio(1, d_mass, 0).unwrap();
    let freq_mhz = |atom: &AtomData, a: &str, b: &str| -> f64 {
        let sa = StateSpec::parse(a).unwrap();
        let sb = StateSpec::parse(b).unwrap();
        let ea = HydrogenSpectrum::BoundQed.binding_cm(atom, &sa).unwrap();
        let eb = HydrogenSpectrum::BoundQed.binding_cm(atom, &sb).unwrap();
        (ea - eb).abs() * CM_TO_GHZ * 1000.0
    };

    // 1H 2S1/2 - 2P1/2 Lamb shift (Bezginov et al., Science 2019: 1057.8298 MHz).
    let lamb_2s_2p1 = freq_mhz(&h1, "2S1/2", "2P1/2");
    assert!(
        (lamb_2s_2p1 / 1057.8298 - 1.0).abs() < 5.0e-4,
        "1H 2S-2P1/2 Lamb shift {lamb_2s_2p1:.4} MHz vs 1057.8298 MHz"
    );

    // 1H 2S1/2 - 2P3/2 interval (Hagley & Pipkin, PRL 1994: 9911.200 MHz).
    let int_2s_2p3 = freq_mhz(&h1, "2S1/2", "2P3/2");
    assert!(
        (int_2s_2p3 / 9911.200 - 1.0).abs() < 5.0e-4,
        "1H 2S-2P3/2 interval {int_2s_2p3:.4} MHz vs 9911.200 MHz"
    );

    // 1H 1S1/2 - 2S1/2 (Parthey et al., PRL 2011: 2 466 061 413.187 MHz).
    let f_1s_2s = freq_mhz(&h1, "1S1/2", "2S1/2");
    assert!(
        (f_1s_2s / 2_466_061_413.187 - 1.0).abs() < 1.0e-8,
        "1H 1S-2S {f_1s_2s:.3} MHz vs 2466061413.187 MHz"
    );

    // 2H - 1H 1S1/2 - 2S1/2 isotope shift (Parthey et al., PRL 2010: 670 994.335 MHz).
    let hd_shift = freq_mhz(&h2, "1S1/2", "2S1/2") - f_1s_2s;
    assert!(
        (hd_shift / 670_994.3346 - 1.0).abs() < 2.0e-5,
        "2H-1H 1S-2S shift {hd_shift:.4} MHz vs 670994.3346 MHz"
    );

    // Light H-like ion 4He+ 2S1/2 - 2P1/2 Lamb shift (~14 041.1 MHz).
    let he_plus = AtomData::ab_initio(2, 4.002_603_254, 1).unwrap();
    let he_lamb = freq_mhz(&he_plus, "2S1/2", "2P1/2");
    assert!(
        (he_lamb / 14_041.1 - 1.0).abs() < 5.0e-3,
        "4He+ 2S-2P1/2 Lamb shift {he_lamb:.2} MHz vs 14041.1 MHz"
    );
}

#[test]
#[ignore = "runs correlated EA-CCSD isotope shifts on K and Rb (~120 s cold)"]
fn test_ccsd_isotope_shift_potassium_and_rubidium() {
    use fugu::dcb::isotope_shift::{ccsd_isotope_shift_cached, CcsdIsotopeConfig};
    use fugu::{load_atom, StateSpec};

    let cfg = CcsdIsotopeConfig::default();
    let cache = std::env::temp_dir().join(format!("fugu-val-cc-iso-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache);

    let k41 = load_atom("41K").unwrap();
    let k_d1 = ccsd_isotope_shift_cached(
        &k41,
        39,
        [&StateSpec::parse("4S1/2").unwrap(), &StateSpec::parse("4P1/2").unwrap()],
        cfg,
        Some(&cache),
    )
    .unwrap();
    assert!(
        (k_d1.isotope_shift_mhz / 235.27 - 1.0).abs() < 0.15,
        "41K-39K 4S-4P1/2 EA-CCSD {:.2} MHz vs +235.27 MHz",
        k_d1.isotope_shift_mhz
    );
    let k_5p = ccsd_isotope_shift_cached(
        &k41,
        39,
        [&StateSpec::parse("4S1/2").unwrap(), &StateSpec::parse("5P1/2").unwrap()],
        cfg,
        Some(&cache),
    )
    .unwrap();
    assert!(
        (k_5p.isotope_shift_mhz / 454.2 - 1.0).abs() < 0.15,
        "41K-39K 4S-5P1/2 EA-CCSD {:.2} MHz vs +454.2 MHz",
        k_5p.isotope_shift_mhz
    );

    let rb87 = load_atom("87Rb").unwrap();
    let rb_d1 = ccsd_isotope_shift_cached(
        &rb87,
        85,
        [&StateSpec::parse("5S1/2").unwrap(), &StateSpec::parse("5P1/2").unwrap()],
        cfg,
        Some(&cache),
    )
    .unwrap();
    assert!(
        (rb_d1.isotope_shift_mhz / 77.583 - 1.0).abs() < 0.20,
        "87Rb-85Rb 5S-5P1/2 EA-CCSD {:.2} MHz vs +77.583 MHz",
        rb_d1.isotope_shift_mhz
    );
    let rb_7s = ccsd_isotope_shift_cached(
        &rb87,
        85,
        [&StateSpec::parse("5S1/2").unwrap(), &StateSpec::parse("7S1/2").unwrap()],
        cfg,
        Some(&cache),
    )
    .unwrap();
    assert!(
        (rb_7s.isotope_shift_mhz / 131.533 - 1.0).abs() < 0.15,
        "87Rb-85Rb 5S-7S1/2 EA-CCSD {:.2} MHz vs +131.533 MHz",
        rb_7s.isotope_shift_mhz
    );
    let _ = std::fs::remove_dir_all(&cache);
}
