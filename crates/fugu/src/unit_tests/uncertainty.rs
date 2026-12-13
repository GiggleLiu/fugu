use super::*;

#[test]
fn test_propagate_ritz_level_sigma_rho_neg_one_cancellation() {
    let sigma_ip = 1.0 + 1.0e-9;
    let got = propagate_ritz_level_sigma(1.0, 0.5, 1.0, 1.0, sigma_ip, -1.0);
    let expected = (sigma_ip - 1.0).abs();
    assert!(got > 0.0, "expected nonzero sigma, got {got}");
    assert!(
        (got - expected).abs() / expected < 1.0e-14,
        "rho=-1 cancellation mismatch: got={got:.16e}, expected={expected:.16e}"
    );
}

#[test]
fn test_propagate_ritz_level_sigma_near_neg_one() {
    let eps = 2.0_f64.powi(-40);
    let rho = -1.0 + eps;

    let got_eq = propagate_ritz_level_sigma(1.0, 0.5, 1.0, 1.0, 1.0, rho);
    let expected_eq = (2.0 * eps).sqrt();
    assert!(
        (got_eq - expected_eq).abs() / expected_eq < 1.0e-14,
        "near rho=-1 (equal sigmas) mismatch: got={got_eq:.16e}, expected={expected_eq:.16e}"
    );

    let delta = 2.0_f64.powi(-30);
    let sigma_ip = 1.0 + delta;
    let got_uneq = propagate_ritz_level_sigma(1.0, 0.5, 1.0, 1.0, sigma_ip, rho);
    let expected_uneq = delta.hypot((2.0 * eps * sigma_ip).sqrt());
    assert!(
        (got_uneq - expected_uneq).abs() / expected_uneq < 1.0e-14,
        "near rho=-1 (unequal sigmas) mismatch: got={got_uneq:.16e}, expected={expected_uneq:.16e}"
    );
}

#[test]
fn test_propagate_ritz_level_sigma_uncorrelated_and_pos_one() {
    let got_uncorr = propagate_ritz_level_sigma(1.0, 0.5, 1.0, 3.0, 4.0, 0.0);
    assert!(
        (got_uncorr - 5.0).abs() / 5.0 < 1.0e-14,
        "uncorrelated mismatch: got={got_uncorr:.16e}, expected=5.0"
    );

    let got_pos = propagate_ritz_level_sigma(1.0, 0.5, 1.0, 3.0, 4.0, 1.0);
    assert!(
        (got_pos - 7.0).abs() / 7.0 < 1.0e-14,
        "rho=+1 mismatch: got={got_pos:.16e}, expected=7.0"
    );
}

#[test]
fn test_propagate_ritz_level_sigma_physical_derivative() {
    // E_b = Z^2 * R_mu / nu^2 => |dE_b/dmu| = 2 * Z^2 * R_mu / nu^3.
    // For Z = 2, R_mu = 109_737, nu = 5: |dE_b/dmu| = 8 * 109_737 / 125 = 7023.168.
    let s_mu: f64 = 7_023.168 * 1.0e-4;
    let s_ip = 0.25;
    let expected = (s_mu * s_mu + s_ip * s_ip + s_mu * s_ip).sqrt();
    let got = propagate_ritz_level_sigma(2.0, 109_737.0, 5.0, 1.0e-4, s_ip, 0.5);
    assert!(
        (got - expected).abs() / expected < 1.0e-14,
        "physical derivative mismatch: got={got:.16e}, expected={expected:.16e}"
    );
}
