use fugu::numerov::RydbergRadialCache;

#[test]
fn test_rydberg_radial_wf_and_derivative_match_exact_hydrogen() {
    let mut cache = RydbergRadialCache::new(0.0, 1.0);
    // Exact hydrogen 2p: R_{2p}(r) = (1 / (2 sqrt(6))) r exp(-r/2)
    // dR/dr = (1 / (2 sqrt(6))) (1 - r/2) exp(-r/2)
    let c2p = 1.0 / (2.0 * 6.0_f64.sqrt());
    // Determine overall sign from Numerov boundary convention at r = 3.0
    let (r_probe, _) = cache.eval_radial_and_deriv(2.0, 1, 3.0);
    let sgn_2p = if r_probe >= 0.0 { 1.0 } else { -1.0 };
    for &r in &[1.5, 3.0, 6.0, 10.0] {
        let (rv, drv) = cache.eval_radial_and_deriv(2.0, 1, r);
        let exact_r = sgn_2p * c2p * r * (-0.5 * r).exp();
        let exact_dr = sgn_2p * c2p * (1.0 - 0.5 * r) * (-0.5 * r).exp();
        assert!((rv - exact_r).abs() < 2.0e-5, "H 2p R({r})={rv:.8} vs exact {exact_r:.8}");
        assert!((drv - exact_dr).abs() < 2.0e-5, "H 2p R'({r})={drv:.8} vs exact {exact_dr:.8}");
    }

    // Exact hydrogen 3d: R_{3d}(r) = (4 / (81 sqrt(30))) r^2 exp(-r/3)
    // dR/dr = (4 / (81 sqrt(30))) r (2 - r/3) exp(-r/3)
    let c3d = 4.0 / (81.0 * 30.0_f64.sqrt());
    let (r_probe3, _) = cache.eval_radial_and_deriv(3.0, 2, 6.0);
    let sgn_3d = if r_probe3 >= 0.0 { 1.0 } else { -1.0 };
    for &r in &[3.0, 6.0, 10.0, 15.0] {
        let (rv, drv) = cache.eval_radial_and_deriv(3.0, 2, r);
        let exact_r = sgn_3d * c3d * r * r * (-r / 3.0).exp();
        let exact_dr = sgn_3d * c3d * r * (2.0 - r / 3.0) * (-r / 3.0).exp();
        assert!((rv - exact_r).abs() < 2.0e-5, "H 3d R({r})={rv:.8} vs exact {exact_r:.8}");
        assert!((drv - exact_dr).abs() < 2.0e-5, "H 3d R'({r})={drv:.8} vs exact {exact_dr:.8}");
    }
}
