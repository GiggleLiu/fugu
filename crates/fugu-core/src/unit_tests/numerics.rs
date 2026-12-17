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
