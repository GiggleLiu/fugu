use super::*;

#[test]
fn test_longitudinal_agrees_with_clebsch_gordan() {
    for k in [0, 2, 4] {
        for j in 0..=11 {
            let m = 0.5 * f64::from(j % 2);
            for out in (j % 2..=15).step_by(2) {
                let actual = longitudinal(k, j, out);
                let [kf, jf, outf] = [k, j, out].map(|v| 0.5 * f64::from(v));
                let expected = crate::angular::clebsch_gordan(kf, 0., jf, m, outf, m);
                assert!(
                    (actual - expected).abs() < 2e-14,
                    "k={k}, j={j}, out={out}: got {actual}, want {expected}"
                );
            }
        }
    }
}
