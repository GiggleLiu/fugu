use fugu::angular::{angular_e1_me, wigner3j, wigner6j};

#[test]
fn test_wigner_symbols_and_dipole_sum_rule() {
    let w3 = wigner3j(1.0, 1.0, 2.0, 0.0, 0.0, 0.0);
    assert!((w3 - (2.0 / 15.0f64).sqrt()).abs() < 1.0e-14);
    let w6 = wigner6j(1.0, 1.0, 1.0, 0.5, 0.5, 0.5);
    assert!((w6 + (1.0 / 3.0)).abs() < 1.0e-14);
    // Dipole angular norm from 1S1/2 (m=+1/2) to all P_j m' sums to 1
    let mut sum = 0.0;
    for j in [0.5, 1.5] {
        for q in [-1, 0, 1] {
            let m = 0.5 + q as f64;
            if m.abs() <= j + 1.0e-9 {
                let a = angular_e1_me(1, j, m, 0, 0.5, 0.5, q);
                sum += a * a;
            }
        }
    }
    assert!((sum - 1.0).abs() < 1.0e-13);
}
