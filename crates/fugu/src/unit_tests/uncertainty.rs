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

#[test]
fn test_alkali_transition_freq_unc_cancels_shared_ip_and_is_symmetric() {
    let k41 = crate::AlkaliAtom::new(crate::load_atom("41K").unwrap()).unwrap();
    let k41_s = k41.level(4, 0, 0.5);
    let k41_p = k41.level(4, 1, 0.5);
    let u_k41 = alkali_transition_freq_unc_ghz(&k41.data, &k41_s, &k41_p);
    assert!(
        (u_k41 - 6.2e-5).abs() < 2.0e-6,
        "41K D1 must cancel shared Ip_cm unc (~0.062 MHz), got {u_k41:.9} GHz"
    );
    assert_eq!(u_k41, alkali_transition_freq_unc_ghz(&k41.data, &k41_p, &k41_s));
    assert_eq!(alkali_transition_freq_unc_ghz(&k41.data, &k41_s, &k41_s), 0.0);

    let li6 = crate::AlkaliAtom::new(crate::load_atom("6Li").unwrap()).unwrap();
    let li6_s = li6.level(2, 0, 0.5);
    let li6_p = li6.level(2, 1, 0.5);
    let u_li6 = alkali_transition_freq_unc_ghz(&li6.data, &li6_s, &li6_p);
    assert!(
        (u_li6 - 8.0e-7).abs() < 1.0e-7,
        "6Li D1 must cancel shared Ip_cm unc (~0.0008 MHz), got {u_li6:.9} GHz"
    );

    let rb85 = crate::AlkaliAtom::new(crate::load_atom("85Rb").unwrap()).unwrap();
    let rb87 = crate::AlkaliAtom::new(crate::load_atom("87Rb").unwrap()).unwrap();
    let u_rb85 =
        alkali_transition_freq_unc_ghz(&rb85.data, &rb85.level(5, 0, 0.5), &rb85.level(5, 1, 0.5));
    let u_rb87 =
        alkali_transition_freq_unc_ghz(&rb87.data, &rb87.level(5, 0, 0.5), &rb87.level(5, 1, 0.5));
    assert!(
        (u_rb85 - 0.0084794).abs() < 1.0e-5,
        "85Rb legacy D1 anchor must keep ~8.48 MHz, got {u_rb85:.9} GHz"
    );
    assert!(
        (u_rb87 - 0.003013).abs() < 1.0e-5,
        "87Rb legacy D1 anchor must keep ~3.01 MHz, got {u_rb87:.9} GHz"
    );
    assert!(u_rb85 > u_rb87);

    // Ground-to-Rydberg transition retains the ionization-limit uncertainty.
    let na23 = crate::AlkaliAtom::new(crate::load_atom("23Na").unwrap()).unwrap();
    let u_na_ryd =
        alkali_transition_freq_unc_ghz(&na23.data, &na23.level(3, 0, 0.5), &na23.level(32, 0, 0.5));
    let ip_ghz = na23.data.ip_cm.uncertainty.unwrap() * crate::constants::CM_TO_GHZ;
    assert!(
        u_na_ryd >= ip_ghz * 0.999999,
        "ground-to-Rydberg must retain Ip_cm unc ({ip_ghz:.9} GHz), got {u_na_ryd:.9} GHz"
    );
}
