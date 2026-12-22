//! Coupled-cluster response solvers.

pub(super) use crate::dcb::davidson::{
    axpy, davidson, davidson_preconditioned_targeted_batch, dot, norm,
};
use anyhow::{bail, ensure, Result};
use colmat::{Mat, Par};

/// Solve A x = b using a restarted Arnoldi basis and Givens rotations. Check
/// the residual of the original equation after each restart.
pub(super) fn linear(
    diag: &[f64],
    b: &[f64],
    tol: f64,
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<f64>> {
    let pre = |v: &mut [f64]| {
        for (w, d) in v.iter_mut().zip(diag) {
            if d.abs() > 1e-8 {
                *w /= d;
            }
        }
    };
    let max_diag = diag.iter().map(|x| x.abs()).fold(1.0, f64::max);
    linear_preconditioned(b, tol, max_diag, pre, apply)
}

pub(super) fn linear_preconditioned(
    b: &[f64],
    tol: f64,
    max_diag: f64,
    pre: impl Fn(&mut [f64]),
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<f64>> {
    linear_preconditioned_checked(b, tol, max_diag, pre, apply, &|| Ok(()))
}

pub(super) fn linear_preconditioned_checked(
    b: &[f64],
    tol: f64,
    max_diag: f64,
    pre: impl Fn(&mut [f64]),
    apply: impl Fn(&[f64]) -> Vec<f64>,
    check_cancel: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<f64>> {
    linear_preconditioned_with_guess_checked(b, None, tol, max_diag, pre, apply, check_cancel)
}

pub(super) fn linear_preconditioned_with_guess(
    b: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_diag: f64,
    pre: impl Fn(&mut [f64]),
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<f64>> {
    linear_preconditioned_with_guess_checked(b, x0, tol, max_diag, pre, apply, &|| Ok(()))
}

fn linear_preconditioned_with_guess_checked(
    b: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_diag: f64,
    pre: impl Fn(&mut [f64]),
    apply: impl Fn(&[f64]) -> Vec<f64>,
    check_cancel: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<f64>> {
    let n = b.len();
    let b_norm = norm(b);
    let (mut x, mut r) = match x0 {
        Some(guess) if guess.len() == n && guess.iter().any(|&v| v != 0.0) => {
            let mut r0 = b.to_vec();
            axpy(&mut r0, -1.0, &apply(guess));
            if norm(&r0).is_finite() && norm(&r0) < b_norm {
                (guess.to_vec(), r0)
            } else {
                (vec![0.0; n], b.to_vec())
            }
        }
        _ => (vec![0.0; n], b.to_vec()),
    };
    let scale = tol * b_norm.max(1.0);
    let converged =
        |r: &[f64], x: &[f64]| norm(r) <= scale.max(32.0 * f64::EPSILON * max_diag * norm(x));
    let preconditioned_tol = scale / max_diag;
    for _ in 0..100 {
        check_cancel()?;
        if converged(&r, &x) {
            return Ok(x);
        }
        pre(&mut r);
        let beta = norm(&r);
        ensure!(beta.is_finite() && beta > 0.0, "invalid CC response residual");
        r.iter_mut().for_each(|v| *v /= beta);
        let mut basis = vec![r];
        let m = n.min(48);
        let mut h = Mat::zeros(m + 1, m);
        let mut g = vec![0.0; m + 1];
        g[0] = beta;
        let mut rotations: Vec<(f64, f64)> = Vec::new();
        for j in 0..m {
            check_cancel()?;
            let mut w = apply(&basis[j]);
            pre(&mut w);
            for _ in 0..2 {
                for i in 0..=j {
                    let a = dot(&basis[i], &w);
                    h[(i, j)] += a;
                    axpy(&mut w, -a, &basis[i]);
                }
            }
            let len = norm(&w);
            h[(j + 1, j)] = len;
            for (i, &(c, s)) in rotations.iter().enumerate() {
                let (a, b) = (h[(i, j)], h[(i + 1, j)]);
                h[(i, j)] = c * a + s * b;
                h[(i + 1, j)] = -s * a + c * b;
            }
            let hyp = h[(j, j)].hypot(h[(j + 1, j)]);
            ensure!(hyp.is_finite() && hyp > 1e-24, "singular CC response operator");
            let (c, s) = (h[(j, j)] / hyp, h[(j + 1, j)] / hyp);
            rotations.push((c, s));
            h[(j, j)] = hyp;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            if len <= 1e-15 || g[j + 1].abs() < (1e-14 * beta).max(preconditioned_tol) {
                break;
            }
            w.iter_mut().for_each(|v| *v /= len);
            basis.push(w);
        }
        let m = rotations.len();
        let mut dx = vec![0.0; n];
        for j in (0..m).rev() {
            g[j] = (g[j] - (j + 1..m).map(|k| h[(j, k)] * g[k]).sum::<f64>()) / h[(j, j)];
            axpy(&mut dx, g[j], &basis[j]);
        }
        axpy(&mut x, 1.0, &dx);
        r = b.to_vec();
        axpy(&mut r, -1.0, &apply(&x));
        if converged(&r, &x) || norm(&dx) <= 4.0 * f64::EPSILON * norm(&x).max(1.0) {
            return Ok(x);
        }
    }
    bail!("CC response failed to converge, residual {:e}", norm(&r))
}

/// One real Arnoldi factorization for (A - iξ I)x = b at many frequencies.
/// A frequency-dependent preconditioner would destroy shift invariance.
pub(super) struct ShiftedBasis<'a> {
    rhs: &'a [f64],
    beta: f64,
    vectors: Vec<Vec<f64>>,
    h: Mat<f64>,
}

impl<'a> ShiftedBasis<'a> {
    #[cfg(test)]
    pub(super) fn build(
        rhs: &'a [f64],
        shifts: &[f64],
        max_vectors: usize,
        apply: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Option<Self> {
        Self::build_checked(rhs, shifts, max_vectors, apply, &|| Ok(())).ok().flatten()
    }

    pub(super) fn build_checked(
        rhs: &'a [f64],
        shifts: &[f64],
        max_vectors: usize,
        apply: impl Fn(&[f64]) -> Vec<f64>,
        check_cancel: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Option<Self>> {
        check_cancel()?;
        let beta = norm(rhs);
        let limit = max_vectors.min(rhs.len());
        let Some(lowest) = shifts.iter().copied().min_by(f64::total_cmp) else {
            return Ok(None);
        };
        if !beta.is_finite() || beta == 0.0 || limit == 0 {
            return Ok(None);
        }
        let mut basis = Self {
            rhs,
            beta,
            vectors: vec![rhs.iter().map(|v| v / beta).collect()],
            h: Mat::zeros(limit + 1, limit),
        };
        for j in 0..limit {
            check_cancel()?;
            let mut w = apply(&basis.vectors[j]);
            for _ in 0..2 {
                for (i, v) in basis.vectors.iter().enumerate() {
                    let a = dot(v, &w);
                    basis.h[(i, j)] += a;
                    axpy(&mut w, -a, v);
                }
            }
            let len = norm(&w);
            if !len.is_finite() {
                return Ok(None);
            }
            basis.h[(j + 1, j)] = len;
            if j + 1 == limit || len <= 1e-15 {
                break;
            }
            // The lowest frequency is only a stopping heuristic. Each solution
            // must independently pass the full residual check below.
            if (j + 1) % 8 == 0 && basis.project(lowest).is_some() {
                break;
            }
            for v in &mut w {
                *v /= len;
            }
            basis.vectors.push(w);
        }
        Ok(Some(basis))
    }

    fn project(&self, xi: f64) -> Option<colmat::Col<colmat::c64>> {
        use colmat::{c64, linalg::solvers::Solve, Col};
        let m = self.vectors.len();
        let h = Mat::from_fn(m, m, |i, j| c64::new(self.h[(i, j)], if i == j { -xi } else { 0.0 }));
        let lu = h.partial_piv_lu(Par::Seq);
        if (0..m).any(|i| lu.U()[(i, i)].norm() == 0.0) {
            return None;
        }
        let mut y = Col::zeros(m);
        y[0] = c64::new(self.beta, 0.0);
        lu.solve_in_place(y.as_mut().as_mat_mut(), Par::Seq);
        // Arnoldi relation: the projected solution leaves just h[m,m-1] y[m-1].
        let estimate = self.h[(m, m - 1)] * y[m - 1].norm();
        (estimate <= 1e-14 * self.beta.max(1.0)).then_some(y)
    }

    pub(super) fn solve(
        &self,
        xi: f64,
        diagonal: &[f64],
        apply: impl Fn(&[f64]) -> Vec<f64>,
    ) -> Option<Vec<f64>> {
        let y = self.project(xi)?;
        let mut x = vec![0.0; 2 * self.rhs.len()];
        let (re, im) = x.split_at_mut(self.rhs.len());
        for (i, v) in self.vectors.iter().enumerate() {
            axpy(re, y[i].re, v);
            axpy(im, y[i].im, v);
        }
        let mut r = apply(re);
        axpy(&mut r, xi, im);
        axpy(&mut r, -1.0, self.rhs);
        let mut s = apply(im);
        axpy(&mut s, -xi, re);
        let residual = (dot(&r, &r) + dot(&s, &s)).sqrt();
        let max_diag = diagonal.iter().map(|d| d.hypot(xi)).fold(1.0, f64::max);
        let bound = (1e-14 * self.beta.max(1.0)).max(32.0 * f64::EPSILON * max_diag * norm(&x));
        (residual.is_finite() && residual <= bound).then_some(x)
    }
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/solver.rs"]
mod tests;
