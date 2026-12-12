use fugu::{compute_stark_map, load_atom, AlkaliAtom, DivalentAtom, SeriesSource};

#[test]
fn test_computed_ritz_series_work_across_consumers() {
    // 1. 40Ca+ computed F5/2 & F7/2 series work across level, polarizability, and Stark consumers.
    let ca_data = load_atom("40Ca+").unwrap();
    for key in ["F5/2", "F7/2"] {
        let meta = ca_data.series_meta(key).unwrap();
        assert_eq!(meta.source, SeriesSource::Computed);
        assert!(meta.n_min.unwrap() <= 10);
    }
    let ca = AlkaliAtom::new(ca_data).unwrap();
    let lv_f5 = ca.level(20, 3, 2.5);
    let lv_f7 = ca.level(20, 3, 3.5);
    assert_eq!(lv_f5.method, "ab_initio_4c_bloch_qdt");
    assert_eq!(lv_f7.method, "ab_initio_4c_bloch_qdt");
    assert!(
        (lv_f5.quantum_defect - 0.029).abs() < 0.005,
        "40Ca+ 20F5/2 qd={}",
        lv_f5.quantum_defect
    );
    assert!(
        (lv_f7.quantum_defect - 0.029).abs() < 0.005,
        "40Ca+ 20F7/2 qd={}",
        lv_f7.quantum_defect
    );

    let pol_f5 = ca.polarizability(20, 3, 2.5, None, 0.0);
    assert!(pol_f5.alpha_scalar_au.is_finite() && pol_f5.alpha_scalar_au.abs() > 1.0);
    let stark_f5 = compute_stark_map(&ca, 20, 3, 2.5, 0.5, 0.0, 20.0, 5, 2, 5);
    assert_eq!(stark_f5.points.len(), 5);
    assert!(stark_f5.alpha_dc_mhz_per_vcm2.is_finite());

    // 2. 138Ba divalent consumer parity (MQDT level + DC Stark polarizability).
    let ba = DivalentAtom::new(load_atom("138Ba").unwrap()).unwrap();
    let lv_ba = ba.level(40, 0, 0, 0.0).unwrap();
    assert!(lv_ba.binding_energy_cm > 10.0 && lv_ba.binding_energy_cm.is_finite());
    let stark_ba = ba.compute_stark_map(40, 0, 0, 0.0, 0.0, 0.0, 5.0, 5, 2, 3).unwrap();
    assert_eq!(stark_ba.points.len(), 5);
    assert!(stark_ba.alpha_dc_mhz_per_vcm2.is_finite());
}
