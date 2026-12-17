//! Block Davidson for real symmetric CI and non-Hermitian coupled-cluster operators.

use anyhow::{bail, ensure, Result};
use colmat::{Mat, Par};

pub(super) fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
pub(super) fn norm(x: &[f64]) -> f64 {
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
    let pre = |omega: f64, r: &mut [f64]| {
        for (v, &d) in r.iter_mut().zip(diagonal) {
            let denom = omega - d;
            if denom.abs() > 1e-8 {
                *v /= denom;
            }
        }
    };
    solve(diagonal, count, tol, None, None, guesses, true, pre, apply, Projection::General)
}

/// Block Davidson with a custom shift-dependent preconditioner `pre(omega, &mut residual)`.
/// When `extra_unit_seeds` is `false` and `guesses` already provides at least `count` vectors,
/// skips appending low-diagonal unit vectors to avoid redundant initial matvecs.
pub(super) fn davidson_preconditioned(
    diagonal: &[f64],
    count: usize,
    tol: f64,
    guesses: &[&[f64]],
    extra_unit_seeds: bool,
    pre: impl Fn(f64, &mut [f64]),
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<Ritz>> {
    solve(
        diagonal,
        count,
        tol,
        None,
        None,
        guesses,
        extra_unit_seeds,
        pre,
        apply,
        Projection::General,
    )
}

/// Block Davidson with explicit per-root tolerances `root_tols` (length `<= count`; missing entries
/// default to `tol`) and an optional upper-energy guard horizon `(cutoff, loose_tol)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn davidson_preconditioned_targeted(
    diagonal: &[f64],
    count: usize,
    tol: f64,
    horizon: Option<(f64, f64)>,
    root_tols: Option<&[f64]>,
    guesses: &[&[f64]],
    extra_unit_seeds: bool,
    pre: impl Fn(f64, &mut [f64]),
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<Ritz>> {
    solve(
        diagonal,
        count,
        tol,
        horizon,
        root_tols,
        guesses,
        extra_unit_seeds,
        pre,
        apply,
        Projection::General,
    )
}

enum Projection {
    General,
    Symmetric,
}

pub(super) fn symmetric(
    diagonal: &[f64],
    count: usize,
    tol: f64,
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<Ritz>> {
    // A low diagonal alone can miss a whole disconnected block. Include
    // reproducible full-support probes, one per requested root, to also
    // resolve degeneracies. Keep memory bounded even for bad requests.
    ensure!(
        (1..=16).contains(&count) && count <= diagonal.len(),
        "invalid CI root count {count} (maximum 16)"
    );
    let mut seed = 0x243f6a8885a308d3u64;
    let mut sample = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed as i64) as f64 / i64::MAX as f64
    };
    let probes: Vec<Vec<_>> =
        (0..count).map(|_| (0..diagonal.len()).map(|_| sample()).collect()).collect();
    let guesses: Vec<_> = probes.iter().map(Vec::as_slice).collect();
    let pre = |omega: f64, r: &mut [f64]| {
        for (v, &d) in r.iter_mut().zip(diagonal) {
            let denom = omega - d;
            if denom.abs() > 1e-8 {
                *v /= denom;
            }
        }
    };
    solve(diagonal, count, tol, None, None, &guesses, true, pre, apply, Projection::Symmetric)
}

#[allow(clippy::too_many_arguments)]
fn solve(
    diagonal: &[f64],
    count: usize,
    tol: f64,
    horizon: Option<(f64, f64)>,
    root_tols: Option<&[f64]>,
    guesses: &[&[f64]],
    extra_unit_seeds: bool,
    pre: impl Fn(f64, &mut [f64]),
    apply: impl Fn(&[f64]) -> Vec<f64>,
    projection: Projection,
) -> Result<Vec<Ritz>> {
    let n = diagonal.len();
    ensure!(count > 0 && count <= n, "requested {count} roots in dimension {n}");
    ensure!(tol.is_finite() && tol > 0.0, "invalid Davidson tolerance");
    if let Some((cutoff, loose_tol)) = horizon {
        ensure!(
            cutoff.is_finite() && loose_tol.is_finite() && loose_tol > 0.0,
            "invalid Davidson horizon ({cutoff}, {loose_tol})"
        );
    }
    if let Some(tols) = root_tols {
        ensure!(
            tols.iter().all(|t| t.is_finite() && *t > 0.0),
            "invalid Davidson per-root tolerance"
        );
    }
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
        if basis.len() == max_subspace {
            break;
        }
        if let Some(q) = orthogonalize(v.to_vec(), &basis) {
            basis.push(q);
        }
    }
    let mut images = Vec::new();
    if matches!(projection, Projection::Symmetric) {
        // Resolve both signs of a mixed probe before accepting exact low
        // diagonal roots. Reuse the products in the first projection.
        images.extend(basis.iter().map(|v| apply(v)));
        for image in &images {
            if basis.len() == max_subspace {
                break;
            }
            if let Some(q) = orthogonalize(image.clone(), &basis) {
                basis.push(q);
            }
        }
    }
    if extra_unit_seeds || basis.len() < count {
        let initial_size = if extra_unit_seeds { (count + 3).min(n) } else { count.min(n) };
        for &k in order.iter().take(initial_size) {
            if basis.len() == max_subspace {
                break;
            }
            if !extra_unit_seeds && basis.len() >= count {
                break;
            }
            if let Some(q) = orthogonalize(unit(k), &basis) {
                basis.push(q);
            }
        }
    }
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
                        "Davidson: dimension {n}, actions {count}, elapsed {:.2} s",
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
        let pairs: Vec<(f64, Vec<f64>)> = match projection {
            Projection::Symmetric => {
                let (values, vectors) = crate::linalg::symmetric_eigen(&matrix.to_owned());
                values
                    .into_iter()
                    .take(count)
                    .enumerate()
                    .map(|(k, value)| (value, (0..m).map(|i| vectors[(i, k)]).collect()))
                    .collect()
            }
            Projection::General => {
                let eig = matrix
                    .eigen(Par::Seq)
                    .map_err(|e| anyhow::anyhow!("EE Ritz diagonalization failed: {e:?}"))?;
                let mut ids = (0..m)
                    .filter(|&j| eig.S()[j].im.abs() < tol.max(1e-12) && eig.S()[j].re.is_finite())
                    .collect::<Vec<_>>();
                ids.sort_by(|&a, &b| eig.S()[a].re.total_cmp(&eig.S()[b].re));
                ids.into_iter()
                    .take(count)
                    .map(|k| {
                        let omega = eig.S()[k].re;
                        let col = eig.U().col(k);
                        // Eigenvectors have an arbitrary complex phase even at real eigenvalues.
                        let pivot = (0..m)
                            .max_by(|&a, &b| col[a].norm_sqr().total_cmp(&col[b].norm_sqr()))
                            .unwrap();
                        let phase = col[pivot].conj() / col[pivot].norm();
                        let coeff = (0..m).map(|i| (col[i] * phase).re).collect::<Vec<_>>();
                        (omega, coeff)
                    })
                    .collect()
            }
        };
        let mut roots = Vec::new();
        let mut corrections = Vec::new();
        let mut coefficients = Vec::new();
        last = 0.0;
        let mut all_converged = true;
        for (idx, (omega, coeff)) in pairs.into_iter().enumerate() {
            let vector = combine(&basis, &coeff);
            let image = combine(&images, &coeff);
            let mut residual = image.clone();
            axpy(&mut residual, -omega, &vector);
            let err = norm(&residual);
            ensure!(err.is_finite(), "nonfinite Ritz residual");
            let base_tol = root_tols.and_then(|t| t.get(idx).copied()).unwrap_or(tol);
            let root_tol = match horizon {
                Some((cutoff, loose_tol)) if omega > cutoff => loose_tol.max(base_tol),
                _ => base_tol,
            };
            last = last.max(err);
            coefficients.push(coeff);
            if err > root_tol {
                all_converged = false;
                pre(omega, &mut residual);
                corrections.push(residual);
            }
            roots.push(Ritz { omega, vector, image });
        }
        if roots.len() == count && all_converged {
            return Ok(roots);
        }
        if m == n {
            bail!(
                "Davidson diagonalization has {} real roots, requested {count}, residual {last:e}",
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
                bail!("Davidson stagnated at residual {last:e}");
            }
        }
    }
    bail!("Davidson exceeded 200 iterations, residual {last:e}")
}
