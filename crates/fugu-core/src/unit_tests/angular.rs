use super::wigner3j;

#[test]
fn test_wigner3j_exact_small_and_boundary_orthogonality() {
    // Exact value: (2, 5/2, 5/2; -1, -3/2, 5/2) = sqrt(1/14)
    let got = wigner3j(2.0, 2.5, 2.5, -1.0, -1.5, 2.5);
    let expected = (1.0_f64 / 14.0).sqrt();
    assert!((got - expected).abs() < 1e-15, "got {got:.17e}, expected {expected:.17e}");

    // Orthogonality sum rule across the s = 25 (fast path) / s = 26 (log path) boundary:
    // sum_{m1, m2} (2 j3 + 1) * (j1 j2 j3; m1 m2 -m3)^2 = 1.
    for &(j1, j2, j3, m3) in &[(8.0_f64, 8.0_f64, 8.0_f64, 0.0_f64), (8.0, 8.0, 9.0, 1.0)] {
        let m1_steps = (2.0 * j1).round() as i32;
        let m2_steps = (2.0 * j2).round() as i32;
        let mut sum = 0.0;
        for m1_i in (-m1_steps..=m1_steps).step_by(2) {
            let m1 = 0.5 * f64::from(m1_i);
            for m2_i in (-m2_steps..=m2_steps).step_by(2) {
                let m2 = 0.5 * f64::from(m2_i);
                if (m1 + m2 - m3).abs() < 1e-9 {
                    let v = wigner3j(j1, j2, j3, m1, m2, -m3);
                    sum += (2.0 * j3 + 1.0) * v * v;
                }
            }
        }
        assert!(
            (sum - 1.0).abs() < 1e-13,
            "3j orthogonality for ({j1}, {j2}, {j3}; m3={m3}): sum={sum:.16e}"
        );
    }
}
