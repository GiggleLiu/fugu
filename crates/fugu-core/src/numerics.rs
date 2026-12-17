//! Shared scalar numerical routines: root-finding, quadrature, and phase wrapping.

use std::f64::consts::PI;

use colmat::Mat;

/// Wrap `x` modulo `1` into `[-0.5, 0.5)`.
#[inline]
pub fn wrap_half(x: f64) -> f64 {
    (x + 0.5).rem_euclid(1.0) - 0.5
}

/// Classic Brent's root-finding algorithm on a sign-changing bracket `[a, b]`.
///
/// If `f(a)` and `f(b)` have the same sign, returns the midpoint `0.5 * (a + b)` without
/// iterating.
pub fn brentq(
    mut f: impl FnMut(f64) -> f64,
    mut a: f64,
    mut b: f64,
    tol: f64,
    max_iters: usize,
) -> f64 {
    let mut fa = f(a);
    let mut fb = f(b);
    if fa * fb > 0.0 {
        return 0.5 * (a + b);
    }
    let mut c = a;
    let mut fc = fa;
    let mut d = b - a;
    let mut e = d;
    for _ in 0..max_iters {
        if fb * fc > 0.0 {
            c = a;
            fc = fa;
            d = b - a;
            e = d;
        }
        if fc.abs() < fb.abs() {
            a = b;
            b = c;
            c = a;
            fa = fb;
            fb = fc;
            fc = fa;
        }
        let tol1 = 2.0 * f64::EPSILON * b.abs() + 0.5 * tol;
        let xm = 0.5 * (c - b);
        if xm.abs() <= tol1 || fb == 0.0 {
            return b;
        }
        if e.abs() >= tol1 && fa.abs() > fb.abs() {
            let s = fb / fa;
            let (mut p, mut q) = if (a - c).abs() < 1.0e-15 {
                (2.0 * xm * s, 1.0 - s)
            } else {
                let q0 = fa / fc;
                let r0 = fb / fc;
                (
                    s * (2.0 * xm * q0 * (q0 - r0) - (b - a) * (r0 - 1.0)),
                    (q0 - 1.0) * (r0 - 1.0) * (s - 1.0),
                )
            };
            if p > 0.0 {
                q = -q;
            } else {
                p = -p;
            }
            let min1 = 3.0 * xm * q - (tol1 * q).abs();
            let min2 = (e * q).abs();
            if 2.0 * p < min1.min(min2) && q.abs() > 1.0e-30 {
                e = d;
                d = p / q;
            } else {
                d = xm;
                e = d;
            }
        } else {
            d = xm;
            e = d;
        }
        a = b;
        fa = fb;
        if d.abs() > tol1 {
            b += d;
        } else {
            b += if xm > 0.0 { tol1 } else { -tol1 };
        }
        fb = f(b);
    }
    b
}

/// Pole-safe bisection root finder on a sign-changing bracket `[a, b]`.
///
/// Returns `0.5 * (a + b)` immediately when `f(a) * f(b) > 0.0`.
pub fn bisect(
    mut f: impl FnMut(f64) -> f64,
    mut a: f64,
    mut b: f64,
    tol: f64,
    f_tol: f64,
    max_iters: usize,
) -> f64 {
    let mut fa = f(a);
    let fb = f(b);
    if fa * fb > 0.0 {
        return 0.5 * (a + b);
    }
    for _ in 0..max_iters {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm.abs() <= f_tol || (b - a).abs() < tol {
            return m;
        }
        if fa * fm <= 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

/// Exact `n`-point Gauss-Legendre nodes and weights on `[-1, 1]` via Golub-Welsch.
pub fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut j = Mat::<f64>::zeros(n, n);
    for k in 1..n {
        let kf = k as f64;
        let b = kf / (4.0 * kf * kf - 1.0).sqrt();
        j[(k - 1, k)] = b;
        j[(k, k - 1)] = b;
    }
    let (evals, evecs) = crate::linalg::symmetric_eigen(&j);
    let w: Vec<f64> = (0..n).map(|col| 2.0 * evecs[(0, col)].powi(2)).collect();
    (evals, w)
}

/// Rational-mapped Gauss-Legendre imaginary-frequency nodes `xi_k = xi0 * (1 + t_k) / (1 - t_k)`
/// and Jacobian-weighted quadrature weights `w_k * 2 * xi0 / (1 - t_k)^2` on `(0, inf)`.
pub fn casimir_polder_grid(n: usize, xi0_au: f64) -> (Vec<f64>, Vec<f64>) {
    let (mut nodes, mut weights) = crate::nucleus::gauss_legendre_nodes_weights(n);
    for (xi, weight) in nodes.iter_mut().zip(&mut weights) {
        let d = 1.0 - *xi;
        *xi = xi0_au * (1.0 + *xi) / d;
        *weight *= 2.0 * xi0_au / (d * d);
    }
    (nodes, weights)
}

/// Casimir-Polder dispersion integral `(3 / pi) * sum_k w_k * alpha_A(i xi_k) * alpha_B(i xi_k)`.
pub fn casimir_polder_integral(weights: &[f64], a: &[f64], b: &[f64]) -> f64 {
    let integral: f64 = weights.iter().zip(a.iter().zip(b)).map(|(&w, (&a, &b))| w * a * b).sum();
    (3.0 / PI) * integral
}

#[cfg(test)]
#[path = "unit_tests/numerics.rs"]
mod tests;
