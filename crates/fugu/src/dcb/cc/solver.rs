//! Coupled-cluster response solvers.

use crate::dcb::davidson::norm;
pub(super) use crate::dcb::davidson::{axpy, davidson, dot};
use anyhow::{bail, ensure, Result};
use colmat::Mat;

/// Solve A x = b using a restarted Arnoldi basis and Givens rotations. Check
/// the residual of the original equation after each restart.
pub(super) fn linear(
    diag: &[f64],
    b: &[f64],
    tol: f64,
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<f64>> {
    let n = b.len();
    let pre = |v: &mut [f64]| {
        for (w, d) in v.iter_mut().zip(diag) {
            if d.abs() > 1e-8 {
                *w /= d;
            }
        }
    };
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let scale = tol * norm(b).max(1.0);
    let max_diag = diag.iter().map(|x| x.abs()).fold(1.0, f64::max);
    let converged =
        |r: &[f64], x: &[f64]| norm(r) <= scale.max(32.0 * f64::EPSILON * max_diag * norm(x));
    let preconditioned_tol = scale / max_diag;
    for _ in 0..100 {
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
