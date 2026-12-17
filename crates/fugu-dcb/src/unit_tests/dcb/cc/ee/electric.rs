use super::*;
use crate::angular::wigner3j;
use crate::dcb::cc::tensor::triangle;

#[test]
fn test_longitudinal_weights_match_scalar_and_tensor() {
    let mut max_error: f64 = 0.0;
    for j in 0_usize..=3 {
        for k in j.saturating_sub(1)..=j + 1 {
            if !triangle(j as f64, k as f64, 1.0) {
                continue;
            }
            let (scalar, tensor) = channel_weights(j, k);
            for m in -(j as i32)..=j as i32 {
                let actual = EeStatePolarizability { scalar, tensor }.substate(j, m).unwrap();
                let m = f64::from(m);
                let expected = wigner3j(j as f64, 1.0, k as f64, -m, 0.0, m).powi(2);
                let error = (actual - expected).abs();
                max_error = max_error.max(error);
                assert!(error < 1e-14, "J={j}, J'={k}, M={m}");
            }
        }
    }
    eprintln!("EE longitudinal angular weights max error {max_error:.3e}");
}

#[test]
fn test_crossing_checks_the_unscaled_residual() {
    let result = crossing(0.01, 0.2, 1e-12, |w| Ok(7.0 + 4.0 * w), |_| Ok(7.32)).unwrap();
    assert!((result.omega - 0.08).abs() < 1e-12);
    assert!(result.alpha_residual_au.abs() <= 1e-12);
    assert_eq!(result.evaluations, 3);
    let pole = |w: f64| Ok(1e-15 / (w - 0.05837));
    assert!(crossing(0.01, 0.2, 1e-7, pole, |_| Ok(0.0)).is_err());
    assert!(crossing(f64::NAN, 0.2, 1e-7, pole, |_| Ok(0.0)).is_err());
    // Tight valid bracket with tiny endpoint residuals still converges cleanly.
    let tight =
        crossing(0.08 - 1e-11, 0.08 + 1e-11, 1e-9, |w| Ok(7.0 + 4.0 * w), |_| Ok(7.32)).unwrap();
    assert!((tight.omega - 0.08).abs() < 1e-12);
}
