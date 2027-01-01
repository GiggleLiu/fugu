use super::*;

#[test]
fn test_codata_2022_constants_algebraic_consistency() {
    let alpha = 1.0 / C_AU;
    assert!((ALPHA_FS - alpha).abs() < 1e-16);
    assert!((HA_TO_CM - 2.0 * R_INF_CM).abs() < 1e-12);
    assert!((HA_TO_J - 2.0 * R_INF_CM * 100.0 * H_SI * C_SI).abs() / HA_TO_J < 1e-12);
    let hbar = H_SI / (2.0 * std::f64::consts::PI);
    assert!((TIME_AU_S - hbar / HA_TO_J).abs() / TIME_AU_S < 1e-12);
    assert!((E_AU_V_PER_CM - HA_TO_J / (E_CHARGE_SI * A0_M * 100.0)).abs() / E_AU_V_PER_CM < 1e-10);
    assert!((B_AU_GAUSS - hbar / (E_CHARGE_SI * A0_M * A0_M) * 1.0e4).abs() / B_AU_GAUSS < 1e-10);
    assert!(
        (POL_AU_TO_SI - 4.0 * std::f64::consts::PI * EPS0_SI * A0_M.powi(3)).abs() / POL_AU_TO_SI
            < 1e-10
    );
    assert!(
        (A0_M - H_SI / (2.0 * std::f64::consts::PI) / (ALPHA_FS * 9.109_383_713_9e-31 * C_SI))
            .abs()
            / A0_M
            < 1e-9
    );
    // Check electron mass ratio consistency with CODATA 2022 m_p/m_e and m_d/m_e.
    assert!((M_E_OVER_M_P - 1.0 / 1_836.152_673_426).abs() / M_E_OVER_M_P < 1e-11);
    assert!((M_E_OVER_M_D - 1.0 / 3_670.482_967_655).abs() / M_E_OVER_M_D < 1e-11);
    assert!((TIME_AU_S - 2.418_884_326_586_4e-17).abs() < 1e-30);
    assert!((KB_AU_PER_K - 1.380_649e-23 / HA_TO_J).abs() / KB_AU_PER_K < 1e-15);
    assert!(
        (bare_nucleus_rydberg_cm(1.007_825_031_898, 1) - R_INF_CM / (1.0 + M_E_OVER_M_P)).abs()
            < 1e-12
    );
    assert!(
        (bare_nucleus_rydberg_cm(2.014_101_777_844, 1) - R_INF_CM / (1.0 + M_E_OVER_M_D)).abs()
            < 1e-12
    );
}

#[test]
fn test_state_spec_odd_parity_roundtrip_and_validation() {
    let spec = StateSpec::parse("33.0043773_ODD_F3/2").unwrap();
    assert!(spec.odd_parity);
    assert_eq!(spec.nu_target, Some(33.0043773));
    assert_eq!(spec.f, Some(1.5));
    assert_eq!(spec.l, 1);
    assert_eq!(spec.display_label(), "33.0043773_ODD_F3/2");
    let json = serde_json::to_value(&spec).unwrap();
    assert_eq!(serde_json::from_value::<StateSpec>(json).unwrap(), spec);
    let p = StateSpec::parse("33.0043773_P_F3/2").unwrap();
    let legacy = serde_json::to_value(&p).unwrap();
    assert!(legacy.get("odd_parity").is_none());
    assert_eq!(serde_json::from_value::<StateSpec>(legacy).unwrap(), p);

    // With I = 1/2, F = 9/2 is allowed only by the f component.
    let high_f = StateSpec::parse("50.1234_ODD_F9/2").unwrap();
    assert!(high_f.check_hyperfine_f(0.5, true).is_ok());
    let p_only = StateSpec::parse("50.1234_P_F9/2").unwrap();
    assert!(p_only.check_hyperfine_f(0.5, true).is_err());

    // Integer nu_target, negative/zero nu_target, and missing F must be rejected.
    assert!(StateSpec::parse("50_ODD_F3/2").is_err());
    assert!(StateSpec::parse("50.0_ODD_F3/2").is_err());
    assert!(StateSpec::parse("-49.5_ODD_F3/2").is_err());
    assert!(StateSpec::parse("0.0_ODD_F3/2").is_err());
    assert!(StateSpec::parse("49.5_ODD").is_err());
}
