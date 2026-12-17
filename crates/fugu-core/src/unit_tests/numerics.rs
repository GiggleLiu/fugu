use super::*;

#[test]
fn test_brentq_bisect_wrap_half_and_gauss_legendre() {
    let r_brent = brentq(|x| x * x - 2.0, 1.0, 2.0, 1e-13, 100);
    assert!((r_brent - std::f64::consts::SQRT_2).abs() < 1e-12);

    let r_bisect = bisect(|x| x * x - 2.0, 1.0, 2.0, 1e-13, 1e-14, 80);
    assert!((r_bisect - std::f64::consts::SQRT_2).abs() < 1e-12);

    assert!((wrap_half(0.75) - (-0.25)).abs() < 1e-15);
    assert!((wrap_half(-0.75) - 0.25).abs() < 1e-15);

    let (x, w) = gauss_legendre(8);
    let integral: f64 = x.iter().zip(&w).map(|(&xi, &wi)| wi * xi.powi(6)).sum();
    assert!((integral - 2.0 / 7.0).abs() < 1e-14);
}

#[test]
fn test_bisect_and_brentq_preserve_sign_on_underflowing_residuals() {
    let r_bisect = bisect(|x| 1.0e-200 * (x - 0.73), 0.0, 1.0, 1e-12, 0.0, 90);
    assert!((r_bisect - 0.73).abs() < 1e-11, "got {r_bisect}");

    let r_brent = brentq(|x| 1.0e-200 * (x - 0.73), 0.0, 1.0, 1e-12, 90);
    assert!((r_brent - 0.73).abs() < 1e-11, "got {r_brent}");

    // Verify `brentq_with_endpoints` does not re-evaluate endpoints.
    let mut evals = 0usize;
    let mut f = |x: f64| {
        evals += 1;
        x - 0.25
    };
    let fa = f(0.0);
    let fb = f(1.0);
    let root = brentq_with_endpoints(f, 0.0, 1.0, fa, fb, 1e-12, 40);
    assert!((root - 0.25).abs() < 1e-12);
    assert!(evals <= 4, "expected no redundant endpoint solves, got {evals}");
}
