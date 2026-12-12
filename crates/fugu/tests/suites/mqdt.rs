use fugu::{load_atom, DivalentAtom};

#[test]
fn test_yb174_singlet_mqdt_weights_normalize() {
    let yb = DivalentAtom::new(load_atom("174Yb").unwrap()).unwrap();
    let lv = yb.level(30, 0, 0, 0.0).unwrap();
    assert!(
        lv.open_channel_fraction > 0.90 && lv.open_channel_fraction <= 1.0001,
        "174Yb 30_1S0 open fraction = {}",
        lv.open_channel_fraction
    );
    assert_eq!(
        lv.closed_channel_fractions.len(),
        5,
        "6-channel 1S0 model must expose 5 closed-channel weights"
    );
    let weight_sum = lv.open_channel_fraction + lv.closed_channel_fractions.iter().sum::<f64>();
    assert!((weight_sum - 1.0).abs() < 1.0e-6, "174Yb 30_1S0 channel weight sum = {weight_sum}");
    // On-demand high-n root above pre-solved window (n=95) converges smoothly toward the series limit.
    let lv95 = yb.level(95, 0, 0, 0.0).unwrap();
    assert!(lv95.energy_cm > 50423.93220 && lv95.energy_cm < yb.data.ip_cm.value);
}
