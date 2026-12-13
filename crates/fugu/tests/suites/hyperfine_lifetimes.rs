use fugu::{load_atom, HyperfineMqdtAtom};

#[test]
fn test_hyperfine_lifetime_includes_blackbody_decay() {
    // 1. 171Yb FJ hyperfine-resolved multichannel lifetime
    let hf = HyperfineMqdtAtom::new(load_atom("171Yb").unwrap()).unwrap();
    let lv = hf.find_level(0, 0.5, None, 54).unwrap();
    let life = hf.compute_lifetime(&lv, 300.0).unwrap();
    eprintln!(
        "[5.8 171Yb 54_F1/2] tau_rad={:.2} us, tau_bbr={:.2} us, tau_tot={:.2} us ({} channels)",
        life.tau_radiative_us,
        life.tau_bbr_us,
        life.tau_total_us,
        life.top_channels.len()
    );
    assert!(life.tau_radiative_us.is_finite() && life.tau_radiative_us > 10.0);
    assert!(life.tau_total_us.is_finite() && life.tau_total_us < life.tau_radiative_us);
    assert!(!life.top_channels.is_empty());
    assert_eq!(life.rate_bbr_pi_s_inv, None);
    assert_eq!(life.tau_total_with_pi_us, None);
    assert!(life.rate_methods(true, true, true).is_empty());
    assert!(!life.rate_methods(true, true, false).is_empty());

    let cold = hf.compute_lifetime(&lv, 0.0).unwrap();
    assert_eq!(cold.rate_bbr_pi_s_inv, Some(0.0));
    assert_eq!(cold.tau_total_with_pi_us, Some(cold.tau_total_us));
    assert_eq!(cold.rate_radiative_s_inv, life.rate_radiative_s_inv);
}
