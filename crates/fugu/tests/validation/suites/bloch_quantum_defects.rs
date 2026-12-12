use fugu::{
    compute_ab_initio_ritz_table_bloch_qdt, load_atom, try_compute_ab_initio_ritz_table_bloch_qdt,
    DivalentBlochMqdtWorkspace, DivalentCiConfig,
};

#[test]
fn test_bloch_quantum_defect_residuals() {
    // Evaluate certified 4c Bloch-QDT generator on 7Li and 23Na (14 independent S..F channels)
    // and verify fail-loud diagnostics, empirical n_min, and R4-aligned residual statistics.
    let cases = [("7Li", 3u32, 7u32), ("23Na", 11u32, 23u32)];
    let mut z_scores = Vec::new();

    for (name, z, a) in cases {
        let kappas = [-1, 1, -2, 2, -3, 3, -4];
        let tab = try_compute_ab_initio_ritz_table_bloch_qdt(z, Some(a), 1, &kappas, None)
            .unwrap_or_else(|e| panic!("certified Bloch-QDT failed for {name}: {e}"));
        assert!(
            tab.failed_channels.is_empty(),
            "{name} had failed channels: {:?}",
            tab.failed_channels
        );

        let ref_atom = load_atom(name).unwrap();
        let ref_qd = ref_atom.quantum_defects.as_ref().unwrap();
        for s in tab.series.values() {
            assert!(
                s.validated_n_min >= s.n_min,
                "{name} {}: validated_n_min {} < n_min {}",
                s.label,
                s.validated_n_min,
                s.n_min
            );
            assert!(
                s.fit_rms_mu.is_finite() && s.fit_rms_mu < 5.0e-4,
                "{name} {}: fit_rms_mu = {:.3e} too large",
                s.label,
                s.fit_rms_mu
            );
            if let Some(ref_coefs) = ref_qd.series.get(&s.label) {
                let d0_ref = ref_coefs[0];
                // Honest uncalibrated 4c Bloch-QDT sigma scale: 2e-3 for penetrating l<=1,
                // 5e-4 for weakly penetrating l>=2.
                let sigma = if s.l <= 1 { 2.0e-3 } else { 5.0e-4 };
                let z_res = (s.ritz[0] - d0_ref) / sigma;
                z_scores.push((name, s.label.clone(), s.ritz[0] - d0_ref, z_res));
            }
        }
    }

    assert_eq!(z_scores.len(), 14, "expected 14 S..F channels across 7Li + 23Na");
    let n = z_scores.len() as f64;
    let z_rms = (z_scores.iter().map(|t| t.3 * t.3).sum::<f64>() / n).sqrt();
    let cov_1s = z_scores.iter().filter(|t| t.3.abs() <= 1.0).count() as f64 / n;
    let cov_2s = z_scores.iter().filter(|t| t.3.abs() <= 2.0).count() as f64 / n;
    eprintln!(
        "Phase 4.5 R4-aligned residual report (14 independent 7Li+23Na channels): z_rms={z_rms:.3}, cov_1sigma={:.1}%, cov_2sigma={:.1}%",
        cov_1s * 100.0,
        cov_2s * 100.0
    );
    assert!(z_rms.is_finite() && z_rms < 2.5, "standardized residual z_rms={z_rms:.3} too large");
    assert!(cov_2s >= 0.70, "2-sigma coverage too low: {:.1}%", cov_2s * 100.0);
}

#[test]
fn test_bloch_qdt_and_mqdt_reference_defects() {
    // 1. Fast pure ab initio 4c Dirac-Bloch QDT on 7Li (zero empirical defects)
    let tab = compute_ab_initio_ritz_table_bloch_qdt(3, Some(7), 1, &[-1, 1, -2, 2, -3], None);
    let s = &tab.series["S1/2"];
    let p1 = &tab.series["P1/2"];
    assert!((s.ritz[0] - 0.3995).abs() < 0.015, "7Li S1/2 delta_0={:.5}", s.ritz[0]);
    assert!((p1.ritz[0] - 0.0472).abs() < 0.010, "7Li P1/2 delta_0={:.5}", p1.ritz[0]);
    assert!((tab.alpha_d_core_au - 0.19).abs() < 0.03, "Li+ alpha_d={:.4}", tab.alpha_d_core_au);

    // 2. Pure ab initio 4c `AtomData::ab_initio_dcb` -> `AlkaliAtom` bridge on 7Li (zero catalog)
    let li_data = fugu::AtomData::ab_initio_dcb(3, Some(7), 7.016003, 0, false).unwrap();
    let li_atom = fugu::AlkaliAtom::new_with_cache(li_data, None).unwrap();
    let lv70 = li_atom.level(70, 0, 0.5);
    assert!(
        (lv70.quantum_defect - 0.3995).abs() < 0.015,
        "7Li 70S1/2 4c ab-initio defect={:.5}",
        lv70.quantum_defect
    );

    // 3. Fast pure ab initio 4c divalent Dirac-Bloch MQDT on 4He
    let ci_cfg = DivalentCiConfig {
        l_ci: 3,
        n_orb_per_kappa: 12,
        n_orb_high_l: 6,
        include_sigma1: false,
        include_sigma2: false,
        include_l_extrap_sigma1: false,
        ..DivalentCiConfig::default()
    };
    let ws = DivalentBlochMqdtWorkspace::build(2, Some(4), 18.0, ci_cfg);
    let sec_0p = ws.build_sector(0, 0, &[-1, 1, -2]);
    let lvls = sec_0p.find_bound_levels(4.0, 9.0, 0.05);
    assert!(lvls.len() >= 4, "expected >=4 4He 1S0 Rydberg states in nu=[4,9], got {}", lvls.len());
    // 4He 1S0 quantum defect mu ~= 0.1397
    let mu_last = lvls.last().unwrap().mu_mod1;
    assert!((mu_last - 0.140).abs() < 0.02, "4He 1S0 mu={mu_last:.4}");
}
