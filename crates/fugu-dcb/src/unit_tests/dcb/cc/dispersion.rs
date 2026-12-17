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
    assert_eq!((ab.n_quad_coarse, ab.n_quad), (16, 24));
    let report = serde_json::to_value(ab).unwrap();
    for name in ["atom1", "atom2"] {
        let methods = &report[name]["field_methods"];
        assert_eq!(methods["ground_alpha0_ccsd_au"][0], "ccsd_response");
        assert_eq!(methods["ground_alpha0_eom_au"][0], Method::EeEomCcsd.id());
    }
    assert!(ab.quadrature_spread_au < 1e-10);

    let mut empty = a.clone();
    empty.quadratures[0] =
        CcImagPolCurve { xi_nodes: Vec::new(), weights_jac: Vec::new(), alpha_imag_au: Vec::new() };
    assert!(cc_dispersion_from_curves(&empty, &empty).is_err());

    let mut mismatched = b.clone();
    mismatched.quadratures[1].xi_nodes[0] += 0.1;
    assert!(cc_dispersion_from_curves(&a, &mismatched).is_err());

    let mut nonfinite = a.clone();
    nonfinite.quadratures[1].alpha_imag_au[0] = f64::NAN;
    assert!(cc_dispersion_from_curves(&nonfinite, &b).is_err());

    let mut invalid = a.clone();
    invalid.ground.ground_alpha0_ccsd_au = f64::NAN;
    assert!(cc_dispersion_from_curves(&invalid, &b).is_err());
    let mut negative = b.clone();
    negative.quadratures[1].alpha_imag_au[0] = -1.0;
    assert!(cc_dispersion_from_curves(&negative, &negative).is_err());

    let mut overflow = a.clone();
    overflow.quadratures[1].alpha_imag_au.fill(1e200);
    assert!(cc_dispersion_from_curves(&overflow, &overflow).is_err());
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

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_curve_cache_rejects_corrupt_responses_and_incompatible_grids() {
    let mut curves = CcImagPolCurves {
        ground: CcGroundPolarizabilities { ground_alpha0_eom_au: 1., ground_alpha0_ccsd_au: 1. },
        quadratures: NODE_COUNTS.map(|n| {
            let (xi_nodes, weights_jac) = casimir_polder_grid(n);
            let alpha_imag_au = xi_nodes.iter().map(|x| 1. / (1. + x * x)).collect();
            CcImagPolCurve { xi_nodes, weights_jac, alpha_imag_au }
        }),
    };
    let decode = |v: &CcImagPolCurves| decode_cache(&serde_json::to_vec(v).unwrap());
    let cached = decode(&curves).unwrap();
    assert!(cc_dispersion_from_curves(&curves, &cached).is_ok());
    assert!(decode_cache(b"{}").is_none());
    curves.quadratures[0].xi_nodes[0] *= 2.;
    assert!(decode(&curves).is_none());
    curves.quadratures[0] = cached.quadratures[0].clone();
    curves.quadratures[1].weights_jac.pop();
    assert!(decode(&curves).is_none());
    curves.quadratures[1] = cached.quadratures[1].clone();
    curves.quadratures[1].alpha_imag_au[0] = -1.;
    assert!(decode(&curves).is_none());
}
