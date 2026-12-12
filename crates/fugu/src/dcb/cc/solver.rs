//! Real, non-Hermitian block Davidson and restarted, left-preconditioned GMRES.

use anyhow::{bail, ensure, Result};
use colmat::{Mat, Par};

pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn norm(x: &[f64]) -> f64 {
    dot(x, x).sqrt()
}
pub(super) fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

fn orthogonalize(mut x: Vec<f64>, basis: &[Vec<f64>]) -> Option<Vec<f64>> {
    let initial = norm(&x);
    for _ in 0..2 {
        for b in basis {
            let w = dot(&x, b);
            axpy(&mut x, -w, b);
        }
    }
    let len = norm(&x);
    if !len.is_finite() || len <= 1e-13 * initial {
        return None;
    }
    for v in &mut x {
        *v /= len;
    }
    Some(x)
}

pub(super) struct Ritz {
    pub omega: f64,
    pub vector: Vec<f64>,
    pub image: Vec<f64>,
}
fn combine(basis: &[Vec<f64>], coeff: &[f64]) -> Vec<f64> {
    let mut x = vec![0.0; basis[0].len()];
    for (b, &v) in basis.iter().zip(coeff) {
        axpy(&mut x, v, b);
    }
    x
}

pub(super) fn davidson(
    diagonal: &[f64],
    count: usize,
    tol: f64,
    guesses: &[&[f64]],
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<Ritz>> {
    let n = diagonal.len();
    ensure!(count > 0 && count <= n, "requested {count} roots in dimension {n}");
    ensure!(tol.is_finite() && tol > 0.0, "invalid Davidson tolerance");
    let mut order = (0..n).collect::<Vec<_>>();
    order.sort_by(|&a, &b| diagonal[a].total_cmp(&diagonal[b]));
    let unit = |k| {
        let mut v = vec![0.0; n];
        v[k] = 1.0;
        v
    };
    let max_subspace = (4 * count + 12).max(48).min(n);
    let mut basis = Vec::new();
    for &v in guesses {
        if let Some(q) = orthogonalize(v.to_vec(), &basis) {
            basis.push(q);
        }
    }
    let initial_size = (count + 3).min(n);
    for &k in order.iter().take(initial_size) {
        if basis.len() == max_subspace {
            break;
        }
        if let Some(q) = orthogonalize(unit(k), &basis) {
            basis.push(q);
        }
    }
    let mut images = Vec::new();
    let mut projected = Mat::zeros(max_subspace, max_subspace);
    let mut filled = 0;
    let mut last = f64::INFINITY;
    #[cfg(any(test, feature = "benchmark-timing"))]
    let profile = std::env::var_os("FUGU_EE_TIMING").map(|_| (std::time::Instant::now(), 0usize));
    #[cfg(any(test, feature = "benchmark-timing"))]
    let mut profile = profile;
    for _ in 0..200 {
        for b in &basis[images.len()..] {
            images.push(apply(b));
            #[cfg(any(test, feature = "benchmark-timing"))]
            if let Some((start, count)) = profile.as_mut() {
                *count += 1;
                if *count == 1 || count.is_multiple_of(10) {
                    eprintln!(
                        "EE Davidson: dimension {n}, actions {count}, elapsed {:.2} s",
                        start.elapsed().as_secs_f64()
                    );
                }
            }
        }
        let m = basis.len();
        for j in 0..m {
            let start = if j < filled { filled } else { 0 };
            for i in start..m {
                projected[(i, j)] = dot(&basis[i], &images[j]);
            }
        }
        filled = m;
        let matrix = projected.submatrix(0, 0, m, m);
        ensure!(
            (0..m).all(|i| (0..m).all(|j| matrix[(i, j)].is_finite())),
            "nonfinite Davidson projection"
        );
        let eig = matrix
            .eigen(Par::Seq)
            .map_err(|e| anyhow::anyhow!("EE Ritz diagonalization failed: {e:?}"))?;
        let mut ids = (0..m)
            .filter(|&j| eig.S()[j].im.abs() < tol.max(1e-12) && eig.S()[j].re.is_finite())
            .collect::<Vec<_>>();
        ids.sort_by(|&a, &b| eig.S()[a].re.total_cmp(&eig.S()[b].re));
        let mut roots = Vec::new();
        let mut corrections = Vec::new();
        let mut coefficients = Vec::new();
        last = 0.0;
        for k in ids.into_iter().take(count) {
            let omega = eig.S()[k].re;
            let col = eig.U().col(k);
            // Eigenvectors have an arbitrary complex phase even at real eigenvalues.
            let pivot =
                (0..m).max_by(|&a, &b| col[a].norm_sqr().total_cmp(&col[b].norm_sqr())).unwrap();
            let phase = col[pivot].conj() / col[pivot].norm();
            let coeff = (0..m).map(|i| (col[i] * phase).re).collect::<Vec<_>>();
            let vector = combine(&basis, &coeff);
            let image = combine(&images, &coeff);
            let mut residual = image.clone();
            axpy(&mut residual, -omega, &vector);
            let err = norm(&residual);
            ensure!(err.is_finite(), "nonfinite EE Ritz residual");
            last = last.max(err);
            coefficients.push(coeff);
            if err > tol {
                for (r, &d) in residual.iter_mut().zip(diagonal) {
                    let denom = omega - d;
                    if denom.abs() > 1e-8 {
                        *r /= denom;
                    }
                }
                corrections.push(residual);
            }
            roots.push(Ritz { omega, vector, image });
        }
        if roots.len() == count && last <= tol {
            return Ok(roots);
        }
        if m == n {
            bail!(
                "EE diagonalization has {} real roots, requested {count}, residual {last:e}",
                roots.len()
            );
        }
        if m + corrections.len() > max_subspace || m == max_subspace {
            // Restart in the retained Ritz space. Rotate the cached images by
            // the same coefficients to avoid reapplying the many-body operator.
            let mut rotation = Vec::new();
            for c in coefficients {
                if let Some(v) = orthogonalize(c, &rotation) {
                    rotation.push(v);
                }
            }
            basis = rotation.iter().map(|v| combine(&basis, v)).collect();
            images = rotation.iter().map(|v| combine(&images, v)).collect();
            filled = 0;
        }
        let before = basis.len();
        for c in corrections {
            if let Some(v) = orthogonalize(c, &basis) {
                basis.push(v);
            }
            if basis.len() == max_subspace {
                break;
            }
        }
        if before == basis.len() {
            if let Some(v) = order.iter().find_map(|&k| orthogonalize(unit(k), &basis)) {
                basis.push(v);
            } else {
                bail!("EE Davidson stagnated at residual {last:e}");
            }
        }
    }
    bail!("EE Davidson exceeded 200 iterations, residual {last:e}")
}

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
    let n = b.len();
    let mut x = vec![0.0; n];
    let mut r = b.to_vec();
    let scale = tol * norm(b).max(1.0);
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
