use super::*;
use std::cell::Cell;

const A: [[f64; 4]; 4] =
    [[2.0, 0.7, -0.3, 0.2], [0.0, 3.5, 0.9, -0.4], [0.0, 0.0, 5.0, 0.6], [0.0, 0.0, 0.0, 7.5]];
const DIAG: [f64; 4] = [2.0, 3.5, 5.0, 7.5];
const RHS: [f64; 4] = [1.0, -0.5, 0.25, 0.75];

fn matvec(v: &[f64]) -> Vec<f64> {
    A.iter().map(|row| row.iter().zip(v).map(|(a, x)| a * x).sum()).collect()
}

fn counted(calls: &Cell<usize>) -> impl Fn(&[f64]) -> Vec<f64> + '_ {
    move |v| {
        calls.set(calls.get() + 1);
        matvec(v)
    }
}

#[test]
fn test_shifted_basis_solves_shifts_with_operator_savings() {
    let shifts = [0.0, 0.05, 0.25, 1.0, 3.0, 10.0, 30.0, 100.0];
    let calls = Cell::new(0);
    let basis = ShiftedBasis::build(&RHS, &shifts, DIAG.len(), counted(&calls))
        .expect("full-dimension basis should build");

    for &xi in &shifts {
        let sol = basis
            .solve(xi, &DIAG, counted(&calls))
            .expect("full-dimension basis should solve every shift");
        assert_eq!(sol.len(), 2 * DIAG.len());
        let (re, im) = sol.split_at(DIAG.len());
        let a_re = matvec(re);
        let a_im = matvec(im);
        for i in 0..DIAG.len() {
            let res_re = (a_re[i] + xi * im[i] - RHS[i]).abs();
            let res_im = (a_im[i] - xi * re[i]).abs();
            assert!(res_re < 1e-10, "xi={xi}, i={i}, res_re={res_re}");
            assert!(res_im < 1e-10, "xi={xi}, i={i}, res_im={res_im}");
        }
    }

    let max_calls = DIAG.len() + 2 * shifts.len();
    assert!(
        calls.get() <= max_calls,
        "expected at most {max_calls} operator calls, got {}",
        calls.get()
    );
}

#[test]
fn test_shifted_basis_truncated_returns_none() {
    let basis = ShiftedBasis::build(&RHS, &[0.5], 1, matvec)
        .expect("non-zero rhs should build a truncated basis");
    assert!(basis.solve(0.5, &DIAG, matvec).is_none());
}

#[test]
fn test_shifted_basis_zero_rhs_returns_none() {
    assert!(ShiftedBasis::build(&[0.0; 4], &[0.0, 1.0], 4, matvec).is_none());
}
