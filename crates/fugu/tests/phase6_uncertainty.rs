//! Phase 6 acceptance tests:
//! - 6.1: 4c DCB numerical convergence ladder (`compute_dcb_convergence_ladder`) labeled
//!   `numerical_truncation_sensitivity` + `ModelDiscrepancyUnquantified` + nuclear radius sensitivity
//! - 6.2: Correlated input propagation (`propagate_ritz_level_sigma` + `series_meta.sigma_mu`
//!   scaling + MQDT pole-proximity detection near avoided perturber crossing `88Sr 16_1D2`)
//! - 6.3 & 6.4: Derived uncertainties using real discarded-space truncation estimates and honest
//!   `ModelDiscrepancyUnquantified` labels (no bug-hiding via widened sigma)
//! - 6.5: Stratified coverage reporting (`compute_stratified_coverage`) separating experimental,
//!   theoretical, and exact-identity references with RMS standardized residuals and proper 95%
//!   interval scores.

use fugu::pair::{compute_pair_interaction_ext, PairConfig};
use fugu::uncertainty::{
    alkali_level_unc, alkali_pair_unc, ci_rpa_magic_unc, compute_stratified_coverage,
    divalent_level_unc, propagate_ritz_level_sigma, CoverageRecord, ModelDiscrepancyStatus,
    PoleProximityStatus, ReferenceClass,
};
use fugu::{
    compute_dcb_convergence_ladder, load_atom, solve_divalent_ci_rpa_cached, AlkaliAtom,
    DivalentAtom,
};

#[test]
fn dcb_convergence_ladder_reports_numerical_sensitivity_and_nuclear_radius() {
    let ladder =
        compute_dcb_convergence_ladder(3, Some(7), 1, &[(3, 14, 40.0), (4, 18, 45.0)]).unwrap();
    assert_eq!(ladder.steps.len(), 2);
    assert!(ladder.steps.iter().all(|s| s.converged));
    assert_eq!(ladder.uncertainty_kind, "numerical_truncation_sensitivity");
    assert_eq!(
        ladder.model_discrepancy_status,
        ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
    );
    assert!(ladder.i_s_spread_cm.is_finite() && ladder.i_s_spread_cm < 15.0);
    assert!(ladder.d1_spread_au.is_finite() && ladder.d1_spread_au < 0.02);
    assert!(ladder.alpha0_spread_au.is_finite() && ladder.alpha0_spread_au < 2.0);
    let nuc = ladder.nuclear_radius_sensitivity.expect("7Li has AM2013 r_rms uncertainty");
    assert!(nuc.sigma_i_s_cm.is_finite() && nuc.sigma_i_s_cm.abs() < 0.05);
    eprintln!(
        "[6.1 7Li DCB ladder] I_s spread={:.3} cm^-1, D1 spread={:.5}, a0 spread={:.4}, sigma_nuc={:.3e} cm^-1",
        ladder.i_s_spread_cm, ladder.d1_spread_au, ladder.alpha0_spread_au, nuc.sigma_i_s_cm
    );
}

#[test]
fn correlated_ritz_propagation_and_mqdt_pole_proximity_detection() {
    // 1. Correlated Ritz propagation formula exact checks:
    let s_uncorr = propagate_ritz_level_sigma(1.0, 109736.6, 50.0, 1.0e-5, 1.0e-4, 0.0);
    let s_pos = propagate_ritz_level_sigma(1.0, 109736.6, 50.0, 1.0e-5, 1.0e-4, 0.8);
    let s_neg = propagate_ritz_level_sigma(1.0, 109736.6, 50.0, 1.0e-5, 1.0e-4, -0.8);
    assert!(s_pos > s_uncorr && s_uncorr > s_neg && s_neg > 0.0);

    // 2. Doubling series_meta.sigma_mu scales alkali_level_unc proportionally (not a static lookup table!):
    let mut rb_base = load_atom("87Rb").unwrap();
    rb_base
        .quantum_defects
        .as_mut()
        .unwrap()
        .series_meta
        .get_mut("S1/2")
        .unwrap()
        .threshold_unc_cm = Some(0.0);
    rb_base.quantum_defects.as_mut().unwrap().series_meta.get_mut("S1/2").unwrap().sigma_mu =
        Some(1.0e-4);
    let mut rb_2x = rb_base.clone();
    rb_2x.quantum_defects.as_mut().unwrap().series_meta.get_mut("S1/2").unwrap().sigma_mu =
        Some(2.0e-4);

    let a1 = AlkaliAtom::new(rb_base).unwrap();
    let a2 = AlkaliAtom::new(rb_2x).unwrap();
    let lv1 = a1.level(40, 0, 0.5);
    let lv2 = a2.level(40, 0, 0.5);
    let u1 = alkali_level_unc(&a1.data, &lv1);
    let u2 = alkali_level_unc(&a2.data, &lv2);
    let ratio = u2.binding_energy_cm_unc / u1.binding_energy_cm_unc;
    assert!(
        (ratio - 2.0).abs() < 1.0e-6,
        "doubling series_meta.sigma_mu must double binding_energy_cm_unc (got ratio {ratio:.6})"
    );
    assert_eq!(
        u1.components.as_ref().unwrap().model_discrepancy_status,
        ModelDiscrepancyStatus::DerivedInputOnly
    );

    // 3. MQDT pole-proximity detection: 88Sr 16_1D2 sits directly on the 4d6s perturber crossing
    //    (large closed-channel mixing) vs clean 88Sr 60_1S0.
    let sr_data = load_atom("88Sr").unwrap();
    let sr = DivalentAtom::new(sr_data.clone()).unwrap();
    let lv_clean = sr.level(60, 0, 0, 0.0).unwrap();
    let u_clean = divalent_level_unc(&sr_data, &lv_clean);
    assert_eq!(
        u_clean.components.as_ref().unwrap().pole_proximity,
        Some(PoleProximityStatus::Clear)
    );

    let lv_pert15 = sr.level(15, 2, 0, 2.0).unwrap();
    let u_pert15 = divalent_level_unc(&sr_data, &lv_pert15);
    let prox15 = u_pert15.components.as_ref().unwrap().pole_proximity.unwrap();
    let lv_pert16 = sr.level(16, 2, 0, 2.0).unwrap();
    let u_pert16 = divalent_level_unc(&sr_data, &lv_pert16);
    let prox16 = u_pert16.components.as_ref().unwrap().pole_proximity.unwrap();
    eprintln!(
        "[6.2 88Sr pole proximity] 60_1S0 open={:.3} ({:?}) | 15_1D2 open={:.3} ({:?}) | 16_1D2 open={:.3} ({:?})",
        lv_clean.open_channel_fraction,
        u_clean.components.as_ref().unwrap().pole_proximity,
        lv_pert15.open_channel_fraction,
        prox15,
        lv_pert16.open_channel_fraction,
        prox16
    );
    assert_ne!(
        prox15,
        PoleProximityStatus::Clear,
        "88Sr 15_1D2 near 4d6s perturber must flag NearPerturberCrossing or UnresolvedNearPole"
    );
    assert_ne!(
        prox16,
        PoleProximityStatus::Clear,
        "88Sr 16_1D2 near 4d6s perturber must flag NearPerturberCrossing or UnresolvedNearPole"
    );
}

#[test]
fn derived_pair_truncation_and_unquantified_discrepancy_labeling() {
    // 1. Pair uncertainty propagates real discarded-space truncation_unc from pair.rs:
    let rb = AlkaliAtom::new(load_atom("87Rb").unwrap()).unwrap();
    let pair = compute_pair_interaction_ext(&PairConfig {
        atom1: &rb,
        state1: (60, 0, 0.5, 0.5),
        atom2: &rb,
        state2: (60, 0, 0.5, 0.5),
        theta_deg: 0.0,
        e_field_v_cm: 0.0,
        b_field_gauss: 0.0,
        multipole_order: 3,
        r_min_um: 5.0,
        r_max_um: 10.0,
        steps: 4,
        omega_mhz: 2.0,
        dn_cut: 4,
    });
    let pu = alkali_pair_unc(0, &pair);
    let comp = pu.components.as_ref().unwrap();
    assert!(comp.truncation_unc.is_some());
    assert_eq!(comp.model_discrepancy_status, ModelDiscrepancyStatus::NumericalPlusInput);

    // 2. Uncalibrated frozen-4f14 Yb CI+RPA honestly marks ModelDiscrepancyUnquantified:
    let yb_ci = solve_divalent_ci_rpa_cached(70.0, true, None, None).unwrap();
    let u_yb = ci_rpa_magic_unc(&yb_ci, false);
    assert_eq!(
        u_yb.components.as_ref().unwrap().model_discrepancy_status,
        ModelDiscrepancyStatus::ModelDiscrepancyUnquantified
    );
    assert!(u_yb.caveat.as_deref().unwrap_or("").contains("model discrepancy unquantified"));
}

#[test]
fn stratified_coverage_scoring_separates_reference_classes_and_penalizes_inflated_sigma() {
    let tight_records = vec![
        CoverageRecord {
            label: "87Rb D1".into(),
            ref_class: ReferenceClass::Experimental,
            predicted: 4.241,
            reference: 4.231,
            sigma: 0.013,
        },
        CoverageRecord {
            label: "87Rb alpha0".into(),
            ref_class: ReferenceClass::Experimental,
            predicted: 319.23,
            reference: 319.8,
            sigma: 1.3,
        },
        CoverageRecord {
            label: "87Rb 70S C6".into(),
            ref_class: ReferenceClass::Theoretical,
            predicted: 858.0,
            reference: 862.0,
            sigma: 5.0,
        },
        CoverageRecord {
            label: "1H alpha0".into(),
            ref_class: ReferenceClass::ExactIdentity,
            predicted: 4.5,
            reference: 4.5,
            sigma: 1.0e-9,
        },
    ];
    let strata = compute_stratified_coverage(&tight_records);
    assert_eq!(strata.len(), 3);
    assert_eq!(strata[&ReferenceClass::Experimental].count, 2);
    assert_eq!(strata[&ReferenceClass::Theoretical].count, 1);
    assert_eq!(strata[&ReferenceClass::ExactIdentity].count, 1);
    assert!(strata[&ReferenceClass::Experimental].z_rms < 1.0);
    assert_eq!(strata[&ReferenceClass::Experimental].coverage_1sigma, 1.0);

    // Verify proper 95% interval score strictly penalizes gratuitously inflated sigma (no bug-hiding!):
    let inflated_records: Vec<CoverageRecord> = tight_records
        .iter()
        .map(|r| CoverageRecord { sigma: r.sigma * 10.0, ..r.clone() })
        .collect();
    let strata_inf = compute_stratified_coverage(&inflated_records);
    assert!(
        strata_inf[&ReferenceClass::Experimental].mean_interval_score_95
            > 5.0 * strata[&ReferenceClass::Experimental].mean_interval_score_95,
        "proper 95% interval score must strictly penalize inflated sigma"
    );
}
