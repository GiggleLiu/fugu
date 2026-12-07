//! Phase 5.1, 5.2, and 5.3 acceptance tests:
//! - Frozen-residual regression gate separating frozen baseline residuals from hard tolerances
//!   across 39K, 87Rb, and 133Cs (D1/D2 dipoles, static alpha_0, dynamic alpha(1064 nm),
//!   tune-out wavelengths, Cooper-minimum 5S->6P3/2, and high-n 6P3/2->70S1/2 radial element).
//! - Energy-matched 4c DCB+QED+scaled Sigma^(inf)+dynamic 4c TDHF-RPA evaluation vs the frozen gate.
//! - Versioned 4c intermediate cache (`DcbCacheStore` + `PoleSpectrumCache`) round-trip, sweep
//!   latency, and pole-proximity guard.

use fugu::constants::{wavelength_nm_to_omega_au, HA_TO_CM};
use fugu::provenance::InputMode;
use fugu::{
    load_atom, AlkaliAtom, DcbCacheKey, DcbCacheStore, DcbConfig, DiracFockAtom,
    EnergyMatched4cInput, EnergyMatched4cMonovalent, Rpa4cWorkspace, SigmaInfConfig,
};

struct FrozenMonovalentRow {
    species: &'static str,
    n_g: usize,
    d1_ref: f64,
    d1_tol_rel: f64,
    d2_ref: f64,
    d2_tol_rel: f64,
    alpha0_ref: f64,
    alpha0_tol_rel: f64,
    alpha1064_frozen: f64,
    alpha1064_tol_rel: f64,
}

#[test]
fn frozen_residual_regression_gate_monovalent_zora_baseline() {
    // Frozen experimental references and separate non-loosened tolerances:
    // - D1/D2 dipoles: Falke 2006 (39K), Volz & Schmoranzer 1996 (87Rb), Rafac 1999 (133Cs)
    // - Static alpha_0: Holmgren 2010 (39K), Gregoire 2015 (87Rb), Amini & Gould 2003 (133Cs)
    // - Dynamic alpha(1064 nm): Safronova / Arora benchmarks (~604 K, ~687 Rb, ~1163 Cs)
    let rows = [
        FrozenMonovalentRow {
            species: "39K",
            n_g: 4,
            d1_ref: 4.106,
            d1_tol_rel: 0.015,
            d2_ref: 5.807,
            d2_tol_rel: 0.015,
            alpha0_ref: 290.6,
            alpha0_tol_rel: 0.015,
            alpha1064_frozen: 604.0,
            alpha1064_tol_rel: 0.025,
        },
        FrozenMonovalentRow {
            species: "87Rb",
            n_g: 5,
            d1_ref: 4.231,
            d1_tol_rel: 0.010,
            d2_ref: 5.978,
            d2_tol_rel: 0.010,
            alpha0_ref: 319.8,
            alpha0_tol_rel: 0.012,
            alpha1064_frozen: 687.3,
            alpha1064_tol_rel: 0.020,
        },
        FrozenMonovalentRow {
            species: "133Cs",
            n_g: 6,
            d1_ref: 4.505,
            d1_tol_rel: 0.012,
            d2_ref: 6.335,
            d2_tol_rel: 0.012,
            alpha0_ref: 400.8,
            alpha0_tol_rel: 0.012,
            alpha1064_frozen: 1163.0,
            alpha1064_tol_rel: 0.025,
        },
    ];

    for row in &rows {
        let atom = AlkaliAtom::new(load_atom(row.species).unwrap()).unwrap();
        let d1 = atom.reduced_e1(row.n_g, 0, 0.5, row.n_g, 1, 0.5).abs();
        let d2 = atom.reduced_e1(row.n_g, 0, 0.5, row.n_g, 1, 1.5).abs();
        let a0 = atom.polarizability(row.n_g, 0, 0.5, None, 0.0).alpha_scalar_au;
        let a1064 = atom.polarizability(row.n_g, 0, 0.5, None, 1064.0).alpha_scalar_au;

        let e_d1 = (d1 - row.d1_ref).abs() / row.d1_ref;
        let e_d2 = (d2 - row.d2_ref).abs() / row.d2_ref;
        let e_a0 = (a0 - row.alpha0_ref).abs() / row.alpha0_ref;
        let e_a1064 = (a1064 - row.alpha1064_frozen).abs() / row.alpha1064_frozen;
        eprintln!(
            "[5.2 frozen gate {}] D1={d1:.4} ({:.2}%), D2={d2:.4} ({:.2}%), a0={a0:.2} ({:.2}%), a(1064)={a1064:.2} ({:.2}%)",
            row.species,
            100.0 * e_d1,
            100.0 * e_d2,
            100.0 * e_a0,
            100.0 * e_a1064
        );
        assert!(
            e_d1 < row.d1_tol_rel,
            "{} D1 rel err {:.4} >= {}",
            row.species,
            e_d1,
            row.d1_tol_rel
        );
        assert!(
            e_d2 < row.d2_tol_rel,
            "{} D2 rel err {:.4} >= {}",
            row.species,
            e_d2,
            row.d2_tol_rel
        );
        assert!(
            e_a0 < row.alpha0_tol_rel,
            "{} alpha0 rel err {:.4} >= {}",
            row.species,
            e_a0,
            row.alpha0_tol_rel
        );
        assert!(
            e_a1064 < row.alpha1064_tol_rel,
            "{} alpha(1064) rel err {:.4} >= {}",
            row.species,
            e_a1064,
            row.alpha1064_tol_rel
        );
    }

    // Strict sub-2-pm tune-out gates (never loosened to 5 pm):
    let k39 = AlkaliAtom::new(load_atom("39K").unwrap()).unwrap();
    let rb87 = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
    let to_k = k39.find_tune_out_nm(None).unwrap().wavelength_nm;
    let to_rb_f2 = rb87.find_tune_out_nm(Some(2.0)).unwrap().wavelength_nm;
    let res_k_pm = (to_k - 768.971).abs() * 1000.0;
    let res_rb_pm = (to_rb_f2 - 790.032326).abs() * 1000.0;
    eprintln!(
        "[5.2 frozen tune-out] 39K={to_k:.6} nm (|res|={res_k_pm:.3} pm), 87Rb F=2={to_rb_f2:.6} nm (|res|={res_rb_pm:.3} pm)"
    );
    assert!(
        res_k_pm < 1.0,
        "39K tune-out residual {res_k_pm:.3} pm regressed past frozen 1.0 pm gate"
    );
    assert!(
        res_rb_pm < 1.2,
        "87Rb F=2 tune-out residual {res_rb_pm:.3} pm regressed past frozen 1.2 pm gate"
    );

    // Cooper-minimum 87Rb 5S1/2 -> 6P3/2 (Herold 2012: 0.5230 +/- 0.0008 e a0)
    // and high-n 6P3/2 -> 70S1/2 radial matrix element:
    let d_5s_6p3 = rb87.reduced_e1(5, 0, 0.5, 6, 1, 1.5).abs();
    assert!(
        (d_5s_6p3 - 0.5230).abs() / 0.5230 < 0.01,
        "87Rb 5S-6P3/2 dipole {d_5s_6p3:.5} drifted > 1% from 0.5230"
    );
    let d_6p3_70s = rb87.reduced_e1(6, 1, 1.5, 70, 0, 0.5).abs();
    assert!(
        d_6p3_70s > 0.005 && d_6p3_70s < 0.03 && d_6p3_70s.is_finite(),
        "87Rb 6P3/2->70S1/2 high-n dipole out of range: {d_6p3_70s:.6}"
    );
}

#[test]
fn energy_matched_4c_route_and_versioned_cache_sweep_budget() {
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

    let t_cold = std::time::Instant::now();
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
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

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

    let t_sweep = std::time::Instant::now();
    for i in 0..100 {
        let lam_nm = 850.0 + (i as f64) * 5.0;
        let w = wavelength_nm_to_omega_au(lam_nm);
        let (a_s, _a_v, _a_c, _dvc) = loaded.pole_spectrum.eval_real_frequency(w, 0.0).unwrap();
        assert!(a_s.is_finite());
    }
    let to_cached_nm = loaded.pole_spectrum.find_tune_out_nm(de_hfs_f2_au).unwrap();
    let sweep_ms = t_sweep.elapsed().as_secs_f64() * 1000.0;

    // Verify pole-proximity guard refuses evaluating directly on D1 pole:
    let pole_err = loaded.pole_spectrum.eval_real_frequency(e_p1 - e_s, 0.0);
    assert!(pole_err.is_err(), "cached pole spectrum must reject exact pole evaluation");

    eprintln!(
        "[5.1/5.3 87Rb 4c gate] cold={cold_ms:.0} ms, 100-pt cached sweep={sweep_ms:.2} ms | D1={:.4}, D2={:.4}, a0={:.2}, a1064={:.2} (vec={:.2}), TO_4c={to_4c_nm:.6} nm (|res|={to_4c_res_pm:.2} pm), TO_cached={to_cached_nm:.6} nm",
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
    assert!(sweep_ms < 50.0, "100-point cached sweep took {sweep_ms:.2} ms (budget < 50 ms)");
}
