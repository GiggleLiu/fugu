use super::*;

#[test]
fn test_imaginary_response_quadrature_integrates_two_different_oscillators() {
    let oscillator = |alpha0: f64, omega: f64| CcImagPolCurves {
        ground: CcGroundPolarizabilities {
            ground_alpha0_eom_au: alpha0,
            ground_alpha0_ccsd_au: alpha0,
        },
        quadratures: NODE_COUNTS.map(|n| {
            let (xi_nodes, weights_jac) = casimir_polder_grid(n);
            let alpha_imag_au =
                xi_nodes.iter().map(|&xi| alpha0 / (1.0 + (xi / omega).powi(2))).collect();
            CcImagPolCurve { xi_nodes, weights_jac, alpha_imag_au }
        }),
    };
    let a = oscillator(2.0, 0.2);
    let b = oscillator(5.0, 0.4);
    let ab = cc_dispersion_from_curves(&a, &b).unwrap();
    let ba = cc_dispersion_from_curves(&b, &a).unwrap();
    let aa = cc_dispersion_from_curves(&a, &a).unwrap();
    assert!((ab.c6_au - 2.0).abs() < 1e-13);
    assert!((ab.c6_au - ba.c6_au).abs() < 1e-14);
    assert!((aa.c6_au - 0.6).abs() < 1e-13);
    assert!(ab.quadrature_spread_au < 1e-10);
}

#[test]
fn test_two_electron_dispersion_is_exact_ccsd_and_positive() {
    // Two electrons: CCSD equals full CI, so the EOM pole sum and the CCSD
    // response must coincide at every imaginary frequency, not only at zero.
    let cfg = CcConfig { z: 2, mass_number: Some(4), l_max: 1, n_fno: 3, ..CcConfig::default() };
    let curves = compute_cc_imag_curves(&cfg, None).unwrap();
    let g = &curves.ground;
    assert!(
        (g.ground_alpha0_eom_au - g.ground_alpha0_ccsd_au).abs() < 1e-9 * g.ground_alpha0_eom_au
    );
    let c6 = cc_dispersion_from_curves(&curves, &curves).unwrap();
    assert!(c6.c6_au > 0.0 && c6.quadrature_spread_au < 1e-5 * c6.c6_au, "{c6:?}");
}
