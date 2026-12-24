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

#[test]
fn test_shifted_subspace_preconditioned_scaled_nonsymmetric() {
    let n = 64;
    let diag: Vec<f64> = (0..n).map(|i| 1.5 * 3000.0_f64.powf(i as f64 / 63.0)).collect();
    let mut mat = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                mat[i][j] = diag[i];
            } else {
                let sgn = if i < j { 1.0 } else { -0.7 };
                mat[i][j] = 0.12 * (diag[i] * diag[j]).sqrt()
                    / (1.0 + (i.abs_diff(j) as f64).powi(2))
                    * sgn;
            }
        }
    }
    let b: Vec<f64> = (0..n).map(|i| ((i as f64) + 1.0).sin() + 0.3).collect();
    let b_norm = norm(&b);
    let shifts = [0.077, -0.077, 0.0771, -0.0771, 0.056, -0.056, 0.05605, -0.05605, 0.11, -0.11];

    let apply = |v: &[f64]| -> Vec<f64> {
        mat.iter().map(|row| row.iter().zip(v).map(|(a, x)| a * x).sum()).collect()
    };

    let mut indep_calls = 0usize;
    for &shift in &shifts {
        let calls = Cell::new(0);
        let x = linear_bounded_shifted_subspace(
            &diag,
            &b,
            shift,
            1e-13,
            48,
            |v| {
                calls.set(calls.get() + 1);
                apply(v)
            },
            None,
        )
        .expect("independent solve should converge");
        indep_calls += calls.get();
        let mut r = b.clone();
        axpy(&mut r, -1.0, &apply(&x));
        axpy(&mut r, shift, &x);
        assert!(norm(&r) <= 1e-11 * b_norm, "shift={shift} residual={:e}", norm(&r));
    }

    let mut ss = ShiftedSubspace::new(64);
    let mut shared_calls = 0usize;
    let mut per_shift_calls = Vec::new();
    for &shift in &shifts {
        let calls = Cell::new(0);
        let x = linear_bounded_shifted_subspace(
            &diag,
            &b,
            shift,
            1e-13,
            48,
            |v| {
                calls.set(calls.get() + 1);
                apply(v)
            },
            Some(&mut ss),
        )
        .expect("shared subspace solve should converge");
        let c = calls.get();
        per_shift_calls.push(c);
        shared_calls += c;
        let mut r = b.clone();
        axpy(&mut r, -1.0, &apply(&x));
        axpy(&mut r, shift, &x);
        assert!(norm(&r) <= 1e-11 * b_norm, "shift={shift} residual={:e}", norm(&r));
    }

    assert!(
        shared_calls * 2 < indep_calls,
        "expected shared_calls ({shared_calls}) < 0.5 * indep_calls ({indep_calls}); per_shift={per_shift_calls:?}"
    );
    for (idx, &c) in per_shift_calls.iter().enumerate().skip(shifts.len() - 4) {
        assert!(
            c <= 4,
            "expected shift idx={idx} ({}) to use <= 4 calls, got {c}; per_shift={per_shift_calls:?}",
            shifts[idx]
        );
    }
    assert!(
        ss.len() <= shifts.len(),
        "expected solution-only subspace len ({}) <= shifts.len() ({})",
        ss.len(),
        shifts.len()
    );
}

#[test]
fn test_linear_bounded_shifted_subspace_singular_rhs_preconditioned_accuracy() {
    use colmat::{linalg::solvers::Solve, Col};
    let n = 6;
    let diag = [1.0_f64, 2.0, 3.0, 1e4, 5e4, 1e5];
    let mut a = [[0.0_f64; 6]; 6];
    for i in 0..n {
        for j in 0..n {
            if i == j {
                a[i][j] = diag[i];
            } else {
                let sgn = if i < j { 1.0 } else { -0.8 };
                a[i][j] = 0.1 * sgn / (1.0 + i.abs_diff(j) as f64);
            }
        }
    }
    let b = [1e-2_f64, 1e-2, 1e-2, 1e3, 2e3, 5e3];
    let apply = |v: &[f64]| -> Vec<f64> {
        a.iter().map(|row| row.iter().zip(v).map(|(aij, x)| aij * x).sum()).collect()
    };
    let exact_solve = |shift: f64| -> Vec<f64> {
        let mat = Mat::from_fn(n, n, |i, j| a[i][j] - if i == j { shift } else { 0.0 });
        let lu = mat.partial_piv_lu(Par::Seq);
        let mut rhs = Col::from_fn(n, |i| b[i]);
        lu.solve_in_place(rhs.as_mut().as_mat_mut(), Par::Seq);
        (0..n).map(|i| rhs[i]).collect()
    };

    // Fresh solves and subspace reuse at two shifts.
    let shifts = [0.0_f64, 0.25];
    let mut ss = ShiftedSubspace::new(6);
    for &shift in &shifts {
        let x_exact = exact_solve(shift);
        let x_exact_inf = x_exact.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);

        let x_fresh = linear_bounded_shifted_subspace(&diag, &b, shift, 1e-12, 6, apply, None)
            .expect("fresh singular-RHS solve should converge");
        let err_fresh =
            x_fresh.iter().zip(&x_exact).map(|(x, xe)| (x - xe).abs()).fold(0.0_f64, f64::max)
                / x_exact_inf;
        assert!(err_fresh < 1e-10, "fresh shift={shift} rel_err={err_fresh:e}");

        let x_sub =
            linear_bounded_shifted_subspace(&diag, &b, shift, 1e-12, 6, apply, Some(&mut ss))
                .expect("subspace singular-RHS solve should converge");
        let err_sub =
            x_sub.iter().zip(&x_exact).map(|(x, xe)| (x - xe).abs()).fold(0.0_f64, f64::max)
                / x_exact_inf;
        assert!(err_sub < 1e-10, "subspace shift={shift} rel_err={err_sub:e}");
    }
}

#[test]
fn test_shifted_subspace_verifies_recycled_solution_against_operator() {
    let diag = [1.0_f64, 3.0];
    let b = [1.0_f64, 1.0];
    let apply = |v: &[f64]| vec![diag[0] * v[0], diag[1] * v[1]];
    let mut ss = ShiftedSubspace::new(8);
    for shift in [0.0_f64, 1e-10, 0.5] {
        let x = linear_bounded_shifted_subspace(&diag, &b, shift, 1e-11, 8, apply, Some(&mut ss))
            .expect("shifted diagonal solve should converge");
        let mut r = b.to_vec();
        axpy(&mut r, -1.0, &apply(&x));
        axpy(&mut r, shift, &x);
        assert!(norm(&r) <= 1e-10, "shift={shift} true residual {:e} exceeded tolerance", norm(&r));
    }
}

#[test]
fn test_shifted_solver_rejects_stagnated_unconverged_system() {
    let n = 49;
    let diag = vec![1.0_f64; n];
    let mut b = vec![0.0_f64; n];
    b[0] = 1.0;
    let apply = |v: &[f64]| {
        let mut out = vec![0.0; n];
        for i in 0..n {
            out[(i + 1) % n] = v[i];
        }
        out
    };
    let err = linear_bounded_shifted_subspace(&diag, &b, 0.0, 1e-11, 48, apply, None)
        .expect_err("stagnated 49-dim cyclic permutation with krylov=48 must fail");
    assert!(err.to_string().contains("stagnated"), "unexpected error: {err}");
}
