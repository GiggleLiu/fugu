use super::*;

#[test]
fn test_resolved_hyperfine_poles_preserve_line_strength() {
    for i in [1.5, 3.5] {
        for f in [i - 0.5, i + 0.5] {
            for j in [0.5, 1.5] {
                let line = DipolePole { gap_au: 0.1, even_au: 2.0, odd_au: -0.01 };
                let hfs =
                    ExcitedHyperfine { nuclear_spin: i, ground_f: f, a_au: [0.; 2], b_au: [0.; 2] };
                let sum = hfs.scalar(line, j, 0.09);
                assert!((sum - line.scalar(0.09)).abs() < 1e-11);
            }
        }
    }
}
