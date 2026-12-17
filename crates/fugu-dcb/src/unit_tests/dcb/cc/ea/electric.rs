use super::*;

#[test]
fn test_interdoublet_search_checks_the_unscaled_response() {
    let poles = [0.058, 0.059];
    let alpha = |w| 1.2 / (poles[0] - w) + 2.7 / (poles[1] - w) + 34.;
    let result = interdoublet_zero(poles, |w| Ok(alpha(w))).unwrap();
    assert!(poles[0] < result.omega && result.omega < poles[1]);
    assert_eq!(result.alpha_residual_au, alpha(result.omega));
    assert!(result.alpha_residual_au.abs() < 1e-7);
    assert!(interdoublet_zero(poles, |_| Ok(1.)).is_err());
    // A weak internal pole changes sign and stays below the absolute
    // residual tolerance over most of the interval, but has no zero.
    assert!(interdoublet_zero(poles, |w| Ok(1e-15 / (w - 0.05837))).is_err());
}
