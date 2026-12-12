use fugu::constants::{wavelength_nm_to_omega_au, HA_TO_CM};
use fugu::provenance::InputMode;
use fugu::{
    load_atom, DcbCacheKey, DcbCacheStore, DcbConfig, DiracFockAtom, EnergyMatched4cInput,
    EnergyMatched4cMonovalent, Rpa4cWorkspace, SigmaInfConfig,
};

#[test]
fn test_energy_matched_4c_tuneout_and_cache_round_trip() {
    // 1. Evaluate 5.1 energy-matched 4c DCB+QED+scaled Sigma^(inf)+dynamic 4c RPA on 23Na and 87Rb.
    let rb_data = load_atom("87Rb").unwrap();
    let qd = rb_data.quantum_defects.as_ref().unwrap();
    let e_s = -qd.low_n_anchors["5S1/2"].0 / HA_TO_CM;
    let e_p1 = -qd.low_n_anchors["5P1/2"].0 / HA_TO_CM;
    let e_p3 = -qd.low_n_anchors["5P3/2"].0 / HA_TO_CM;

    let mut dcb_cfg = DcbConfig::standard(37, Some(87), 1);
    dcb_cfg.l_max = 3;
    dcb_cfg.n_spans = 38;
    dcb_cfg.r_max = 45.0;

    let df = DiracFockAtom::solve(dcb_cfg.clone());
    let sig_cfg = SigmaInfConfig { l_max: 3, n_brueckner_orbs: 14, ..SigmaInfConfig::default() };
    let model = EnergyMatched4cMonovalent::build(
        &df,
        &sig_cfg,
        EnergyMatched4cInput {
            e_s_au: e_s,
            e_p1_au: e_p1,
            e_p3_au: e_p3,
            source_label: "87Rb NIST/Steck anchors".to_string(),
        },
    )
    .expect("energy-matched 4c build must succeed");

    assert_eq!(model.provenance.input_mode, InputMode::MeasuredAssisted);
    assert!(model.provenance.uses_measured_energies);
    assert!((model.d1_rpa_au.abs() - 4.231).abs() / 4.231 < 0.015, "4c D1={}", model.d1_rpa_au);
    assert!((model.d2_rpa_au.abs() - 5.978).abs() / 5.978 < 0.015, "4c D2={}", model.d2_rpa_au);
    assert!((model.alpha0_au - 319.8).abs() / 319.8 < 0.025, "4c alpha0={}", model.alpha0_au);

    let ws = Rpa4cWorkspace::new(&df, 1);
    let w_1064 = wavelength_nm_to_omega_au(1064.0);
    let (pol_1064, _) = model.eval_real_frequency(&df, &ws, w_1064, 0.0, None).unwrap();
    assert!(
        (pol_1064.alpha_scalar_au - 687.3).abs() / 687.3 < 0.03,
        "4c alpha(1064)={:.2}",
        pol_1064.alpha_scalar_au
    );
    assert!(
        pol_1064.alpha_vector_au.abs() > 1.0,
        "4c ground vector polarizability at 1064 nm must be nonzero: {:.4}",
        pol_1064.alpha_vector_au
    );

    // 87Rb F=2 ground HFS shift: +3/8 * 6.8346826109 GHz
    let de_hfs_f2_au = (3.0 / 8.0) * 6.8346826109 / fugu::constants::HA_TO_GHZ;
    let to_4c_nm = model.find_tune_out_nm(&df, &ws, de_hfs_f2_au).unwrap();
    let to_4c_res_pm = (to_4c_nm - 790.032326).abs() * 1000.0;

    // 2. Round-trip through versioned 4c cache store and benchmark 100-wavelength warm sweep!
    let key = DcbCacheKey::from_dcb_config(&dcb_cfg, Some(87), Some([e_s, e_p1, e_p3]));
    let rec = model.to_cache_record(&df, &key).unwrap();
    let cache_dir =
        std::env::temp_dir().join(format!("fugu-dcb-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let mut store = DcbCacheStore::at_dir(&cache_dir);
    store.put(rec).unwrap();

    let mut store2 = DcbCacheStore::at_dir(&cache_dir);
    let loaded = store2.get(&key).expect("4c cache record must reload from disk");
    let _ = std::fs::remove_dir_all(&cache_dir);
    assert_eq!(loaded.input_hash, key.hash_hex());
    assert_eq!(loaded.provenance.input_mode, InputMode::MeasuredAssisted);

    for i in 0..100 {
        let lam_nm = 850.0 + (i as f64) * 5.0;
        let w = wavelength_nm_to_omega_au(lam_nm);
        let (a_s, _a_v, _a_c, _dvc) = loaded.pole_spectrum.eval_real_frequency(w, 0.0).unwrap();
        assert!(a_s.is_finite());
    }
    let to_cached_nm = loaded.pole_spectrum.find_tune_out_nm(de_hfs_f2_au).unwrap();

    // Verify pole-proximity guard refuses evaluating directly on D1 pole:
    let pole_err = loaded.pole_spectrum.eval_real_frequency(e_p1 - e_s, 0.0);
    assert!(pole_err.is_err(), "cached pole spectrum must reject exact pole evaluation");

    eprintln!(
        "[5.1/5.3 87Rb 4c gate] D1={:.4}, D2={:.4}, a0={:.2}, a1064={:.2} (vec={:.2}), TO_4c={to_4c_nm:.6} nm (|res|={to_4c_res_pm:.2} pm), TO_cached={to_cached_nm:.6} nm",
        model.d1_rpa_au.abs(),
        model.d2_rpa_au.abs(),
        model.alpha0_au,
        pol_1064.alpha_scalar_au,
        pol_1064.alpha_vector_au,
    );
    assert!(
        to_4c_res_pm < 1.0,
        "energy-matched 4c 87Rb F=2 tune-out residual {to_4c_res_pm:.3} pm exceeded 1.0 pm gate"
    );
    assert!(
        (to_cached_nm - to_4c_nm).abs() < 0.002,
        "cached tune-out {to_cached_nm:.6} nm drifted from full 4c {to_4c_nm:.6} nm"
    );
}
