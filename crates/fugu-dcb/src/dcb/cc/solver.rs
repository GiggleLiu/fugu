//! Coupled-cluster response solvers.

pub(super) use crate::dcb::davidson::{
    axpy, davidson, davidson_bounded, davidson_preconditioned_targeted_batch, dot, norm, Ritz,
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

/// Solve A x = b using a restarted Arnoldi basis bounded to `max_krylov` vectors.
pub(super) fn linear_bounded(
    diag: &[f64],
    b: &[f64],
    tol: f64,
    max_krylov: usize,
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
    linear_preconditioned_with_guess_checked_cap(
        b,
        None,
        tol,
        max_diag,
        max_krylov.max(2),
        pre,
        apply,
        &|| Ok(()),
    )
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
    linear_preconditioned_with_guess_checked_cap(b, x0, tol, max_diag, 48, pre, apply, check_cancel)
}

#[allow(clippy::too_many_arguments)]
fn linear_preconditioned_with_guess_checked_cap(
    b: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    max_diag: f64,
    max_krylov: usize,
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
        let m = n.min(max_krylov.max(1));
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
        if converged(&r, &x) {
            return Ok(x);
        }
        if norm(&dx) <= 4.0 * f64::EPSILON * norm(&x).max(1.0) {
            bail!("CC response stagnated before tolerance, residual {:e}", norm(&r));
        }
    }
    bail!("CC response failed to converge, residual {:e}", norm(&r))
}

/// Restarted left-preconditioned GMRES with warm start and zero-matvec trial-residual early exit.
///
/// Tracks `A * basis[j]` alongside `basis[j]` so unpreconditioned residual checks cost only
/// `O(j * n)` vector axpys, exiting as soon as the true residual meets `tol` (verified by one
/// exact operator evaluation).
pub(super) fn linear_preconditioned_fast_trial(
    b: &[f64],
    x0: Option<&[f64]>,
    tol: f64,
    energy_scale: f64,
    max_krylov: usize,
    pre: impl Fn(&mut [f64]),
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<Vec<f64>> {
    let n = b.len();
    let b_norm = norm(b);
    let tol_abs = tol * b_norm.max(1.0);
    let e_scale = energy_scale.max(1.0);
    let converged = |r: &[f64], x: &[f64]| {
        norm(r) <= tol_abs.max(64.0 * f64::EPSILON * e_scale * norm(x).max(1.0))
    };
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
    let trial_thresh = (200.0 * tol_abs).max(1e-8);
    for _ in 0..100 {
        if converged(&r, &x) {
            return Ok(x);
        }
        let r_outer = r.clone();
        let r_outer_norm = norm(&r_outer);
        pre(&mut r);
        let beta = norm(&r);
        ensure!(beta.is_finite() && beta > 0.0, "invalid CC response residual");
        r.iter_mut().for_each(|v| *v /= beta);
        let m = n.min(max_krylov.max(2));
        let mut basis = vec![r];
        let mut az_basis: Vec<Vec<f64>> = Vec::with_capacity(m);
        let mut h = Mat::zeros(m + 1, m);
        let mut g = vec![0.0; m + 1];
        g[0] = beta;
        let mut rotations: Vec<(f64, f64)> = Vec::new();
        let mut accepted_trial: Option<(Vec<f64>, Vec<f64>)> = None;
        for j in 0..m {
            let az = apply(&basis[j]);
            let mut w = az.clone();
            az_basis.push(az);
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
                let (a, b_val) = (h[(i, j)], h[(i + 1, j)]);
                h[(i, j)] = c * a + s * b_val;
                h[(i + 1, j)] = -s * a + c * b_val;
            }
            let hyp = h[(j, j)].hypot(h[(j + 1, j)]);
            ensure!(hyp.is_finite() && hyp > 1e-24, "singular CC response operator");
            let (c, s) = (h[(j, j)] / hyp, h[(j + 1, j)] / hyp);
            rotations.push((c, s));
            h[(j, j)] = hyp;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            if g[j + 1].abs() <= trial_thresh || len <= 1e-15 {
                let mut y_cur = g[..=j].to_vec();
                for i in (0..=j).rev() {
                    let s_sum: f64 = (i + 1..=j).map(|kk| h[(i, kk)] * y_cur[kk]).sum();
                    y_cur[i] = (y_cur[i] - s_sum) / h[(i, i)];
                }
                if y_cur.iter().all(|v| v.is_finite()) {
                    let mut r_trial = r_outer.clone();
                    for (i, &yi) in y_cur.iter().enumerate() {
                        axpy(&mut r_trial, -yi, &az_basis[i]);
                    }
                    let floor = 64.0 * f64::EPSILON * e_scale * norm(&x).max(1.0);
                    if norm(&r_trial) <= (0.5 * tol_abs).max(floor) || len <= 1e-15 {
                        let mut x_trial = x.clone();
                        for (i, &yi) in y_cur.iter().enumerate() {
                            axpy(&mut x_trial, yi, &basis[i]);
                        }
                        let mut r_exact = b.to_vec();
                        axpy(&mut r_exact, -1.0, &apply(&x_trial));
                        if converged(&r_exact, &x_trial) {
                            return Ok(x_trial);
                        }
                        let r_ex_norm = norm(&r_exact);
                        if r_ex_norm.is_finite() && r_ex_norm < 0.5 * r_outer_norm {
                            accepted_trial = Some((x_trial, r_exact));
                            break;
                        }
                    }
                }
            }
            if len <= 1e-15 {
                break;
            }
            w.iter_mut().for_each(|v| *v /= len);
            basis.push(w);
        }
        if let Some((x_tr, r_tr)) = accepted_trial {
            x = x_tr;
            r = r_tr;
            continue;
        }
        let k_done = rotations.len();
        let mut dx = vec![0.0; n];
        for j in (0..k_done).rev() {
            g[j] = (g[j] - (j + 1..k_done).map(|k| h[(j, k)] * g[k]).sum::<f64>()) / h[(j, j)];
            axpy(&mut dx, g[j], &basis[j]);
        }
        axpy(&mut x, 1.0, &dx);
        r = b.to_vec();
        axpy(&mut r, -1.0, &apply(&x));
        if converged(&r, &x) {
            return Ok(x);
        }
        if norm(&dx) <= 4.0 * f64::EPSILON * norm(&x).max(1.0) {
            bail!("CC response stagnated before tolerance, residual {:e}", norm(&r));
        }
    }
    bail!("CC response failed to converge, residual {:e}", norm(&r))
}

/// Reusable unshifted Krylov subspace `{Q, A Q}` for solving `(A - shift I) x = b` across
/// multiple shifts sharing the same operator `A` and right-hand side `b`.
pub(super) struct ShiftedSubspace {
    q: Vec<Vec<f64>>,
    w: Vec<Vec<f64>>,
    max_basis: usize,
}

#[inline]
fn inv_scale(v: f64, d: f64) -> f64 {
    if d.abs() > 1e-8 {
        v / d
    } else {
        v
    }
}

impl ShiftedSubspace {
    pub(super) fn new(max_basis: usize) -> Self {
        Self { q: Vec::new(), w: Vec::new(), max_basis }
    }

    pub(super) fn len(&self) -> usize {
        self.q.len()
    }

    pub(super) fn push(&mut self, v: &[f64], av: &[f64]) {
        if self.q.len() >= self.max_basis || self.max_basis == 0 {
            return;
        }
        let v_norm = norm(v);
        if !v_norm.is_finite() || v_norm == 0.0 {
            return;
        }
        let mut u = v.to_vec();
        let mut au = av.to_vec();
        for _ in 0..2 {
            for (qi, wi) in self.q.iter().zip(&self.w) {
                let c = dot(qi, &u);
                if c != 0.0 {
                    axpy(&mut u, -c, qi);
                    axpy(&mut au, -c, wi);
                }
            }
        }
        let nrm = norm(&u);
        if !nrm.is_finite() || nrm <= 1e-12 * v_norm.max(1.0) {
            return;
        }
        let inv = 1.0 / nrm;
        u.iter_mut().for_each(|x| *x *= inv);
        au.iter_mut().for_each(|x| *x *= inv);
        self.q.push(u);
        self.w.push(au);
    }

    fn push_with_apply(&mut self, v: &[f64], av: &[f64], apply: &impl Fn(&[f64]) -> Vec<f64>) {
        if self.q.len() >= self.max_basis || self.max_basis == 0 {
            return;
        }
        let v_norm = norm(v);
        if !v_norm.is_finite() || v_norm == 0.0 {
            return;
        }
        let mut u = v.to_vec();
        let mut au = av.to_vec();
        for _ in 0..2 {
            for (qi, wi) in self.q.iter().zip(&self.w) {
                let c = dot(qi, &u);
                if c != 0.0 {
                    axpy(&mut u, -c, qi);
                    axpy(&mut au, -c, wi);
                }
            }
        }
        let nrm = norm(&u);
        if !nrm.is_finite() || nrm <= 1e-12 * v_norm {
            return;
        }
        let inv = 1.0 / nrm;
        u.iter_mut().for_each(|x| *x *= inv);
        if nrm < 0.25 * v_norm {
            au = apply(&u);
        } else {
            au.iter_mut().for_each(|x| *x *= inv);
        }
        self.q.push(u);
        self.w.push(au);
    }

    #[allow(clippy::type_complexity)]
    fn project(
        &self,
        diag_shifted: &[f64],
        b: &[f64],
        shift: f64,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>, f64)> {
        let k = self.q.len();
        if k == 0 {
            return None;
        }
        let n = b.len();
        let b_pre: Vec<f64> =
            b.iter().zip(diag_shifted).map(|(&bv, &d)| inv_scale(bv, d)).collect();
        let pre_b_norm = norm(&b_pre);
        if !pre_b_norm.is_finite() || pre_b_norm == 0.0 {
            return None;
        }

        let mut active_cols: Vec<usize> = Vec::with_capacity(k);
        let mut v_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut r_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
        for j in 0..k {
            let mut u: Vec<f64> = self.w[j]
                .iter()
                .zip(&self.q[j])
                .zip(diag_shifted)
                .map(|((&wv, &qv), &d)| inv_scale(wv - shift * qv, d))
                .collect();
            let u_norm = norm(&u);
            if !u_norm.is_finite() || u_norm == 0.0 {
                continue;
            }
            let col = v_cols.len();
            let mut r_col = vec![0.0; col + 1];
            for _ in 0..2 {
                for (i, vi) in v_cols.iter().enumerate() {
                    let c = dot(vi, &u);
                    r_col[i] += c;
                    axpy(&mut u, -c, vi);
                }
            }
            let diag_r = norm(&u);
            if !diag_r.is_finite() || diag_r <= 1e-13 * u_norm {
                continue;
            }
            let inv = 1.0 / diag_r;
            u.iter_mut().for_each(|x| *x *= inv);
            r_col[col] = diag_r;
            active_cols.push(j);
            v_cols.push(u);
            r_cols.push(r_col);
        }

        let m = active_cols.len();
        if m == 0 {
            return None;
        }
        let rhs_q: Vec<f64> = v_cols.iter().map(|vi| dot(vi, &b_pre)).collect();
        let mut y_act = vec![0.0; m];
        for i in (0..m).rev() {
            let s: f64 = (i + 1..m).map(|c| r_cols[c][i] * y_act[c]).sum();
            y_act[i] = (rhs_q[i] - s) / r_cols[i][i];
        }
        if y_act.iter().any(|v| !v.is_finite()) {
            return None;
        }

        let mut x0 = vec![0.0; n];
        let mut ax0 = vec![0.0; n];
        for (idx, &orig_j) in active_cols.iter().enumerate() {
            let yi = y_act[idx];
            if yi != 0.0 {
                axpy(&mut x0, yi, &self.q[orig_j]);
                axpy(&mut ax0, yi, &self.w[orig_j]);
            }
        }
        let mut r0 = b.to_vec();
        axpy(&mut r0, -1.0, &ax0);
        axpy(&mut r0, shift, &x0);
        let pre_r0_norm = r0
            .iter()
            .zip(diag_shifted)
            .map(|(&rv, &d)| {
                let v = inv_scale(rv, d);
                v * v
            })
            .sum::<f64>()
            .sqrt();
        (pre_r0_norm.is_finite() && pre_r0_norm < pre_b_norm).then_some((x0, r0, ax0, pre_r0_norm))
    }
}

/// Solve `(A - shift I) x = b` using restarted Arnoldi/Givens while optionally seeding from
/// and expanding a shared unshifted [`ShiftedSubspace`]. Always verifies the returned solution
/// against the exact unshifted operator `apply_unshifted`.
pub(super) fn linear_bounded_shifted_subspace(
    diag_unshifted: &[f64],
    b: &[f64],
    shift: f64,
    tol: f64,
    max_krylov: usize,
    apply_unshifted: impl Fn(&[f64]) -> Vec<f64>,
    mut subspace: Option<&mut ShiftedSubspace>,
) -> Result<Vec<f64>> {
    let n = b.len();
    let diag: Vec<f64> = diag_unshifted.iter().map(|&d| d - shift).collect();
    let pre = |v: &mut [f64]| {
        for (w, &d) in v.iter_mut().zip(&diag) {
            if d.abs() > 1e-8 {
                *w /= d;
            }
        }
    };
    let max_diag = diag.iter().map(|x| x.abs()).fold(1.0, f64::max);
    let b_norm = norm(b);
    let b_inf = b.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let pre_norm = |v: &[f64]| -> f64 {
        v.iter()
            .zip(&diag)
            .map(|(&vi, &d)| {
                let s = inv_scale(vi, d);
                s * s
            })
            .sum::<f64>()
            .sqrt()
    };
    let pre_b_norm = pre_norm(b);
    let pre_converged =
        |r: &[f64], x: &[f64]| pre_norm(r) <= (tol * pre_b_norm).max(32.0 * f64::EPSILON * norm(x));
    let scale = tol * b_norm.max(1.0);
    let inf_tol = (2.0 * tol).max(1e-12) * b_inf.max(1.0);
    let diag_x_norm = |v: &[f64]| -> f64 {
        diag.iter()
            .zip(v)
            .map(|(&d, &vi)| {
                let dv = d * vi;
                dv * dv
            })
            .sum::<f64>()
            .sqrt()
    };
    let converged =
        |r: &[f64], x: &[f64]| norm(r) <= scale.max(32.0 * f64::EPSILON * diag_x_norm(x));
    let inf_ok = |r: &[f64]| r.iter().map(|v| v.abs()).fold(0.0_f64, f64::max) <= inf_tol;
    let preconditioned_tol = scale / max_diag;
    let base_tol = (0.1 * tol * pre_b_norm)
        .max(1e-14 * pre_b_norm)
        .min(preconditioned_tol.max(1e-14 * pre_b_norm));
    let max_k = max_krylov.max(2);

    let (mut x, mut r, mut ax) =
        match subspace.as_deref().and_then(|ss| ss.project(&diag, b, shift)) {
            Some((x0, r0, ax0, pre_r0_norm)) => {
                let pre_tol_x0 = (tol * pre_b_norm).max(32.0 * f64::EPSILON * norm(&x0));
                if converged(&r0, &x0) && pre_r0_norm <= pre_tol_x0 && inf_ok(&r0) {
                    let ax_exact = apply_unshifted(&x0);
                    let mut r_exact = b.to_vec();
                    axpy(&mut r_exact, -1.0, &ax_exact);
                    axpy(&mut r_exact, shift, &x0);
                    if converged(&r_exact, &x0) && pre_converged(&r_exact, &x0) && inf_ok(&r_exact)
                    {
                        return Ok(x0);
                    }
                    (x0, r_exact, ax_exact)
                } else {
                    (x0, r0, ax0)
                }
            }
            None => (vec![0.0; n], b.to_vec(), vec![0.0; n]),
        };

    let keep_az = max_k.saturating_mul(n).saturating_mul(std::mem::size_of::<f64>()) <= 64_000_000;
    let mut delta_acc: Option<(Vec<f64>, Vec<f64>)> =
        (subspace.is_some() && keep_az).then(|| (vec![0.0; n], vec![0.0; n]));
    let mut last_res = norm(&r);
    for outer in 0..100 {
        if converged(&r, &x) && pre_converged(&r, &x) && inf_ok(&r) {
            return Ok(x);
        }
        pre(&mut r);
        let beta = norm(&r);
        ensure!(beta.is_finite() && beta > 0.0, "invalid CC response residual");
        let inner_tol = if outer == 0 && beta > 10.0 * base_tol {
            base_tol
        } else {
            (1e-14 * beta).max(preconditioned_tol)
        };
        r.iter_mut().for_each(|v| *v /= beta);
        let mut basis = vec![r];
        let m = n.min(max_k);
        let mut az_basis: Vec<Vec<f64>> = Vec::with_capacity(if keep_az { m } else { 0 });
        let trial_thresh = (2.0 * tol * pre_b_norm).max(1e-10 * pre_b_norm);
        let mut h = Mat::zeros(m + 1, m);
        let mut g = vec![0.0; m + 1];
        g[0] = beta;
        let mut rotations: Vec<(f64, f64)> = Vec::new();
        let mut restarted_from_trial: Option<Vec<f64>> = None;
        for j in 0..m {
            let az = apply_unshifted(&basis[j]);
            let mut w = if keep_az {
                let w_copy = az.clone();
                az_basis.push(az);
                w_copy
            } else {
                az
            };
            axpy(&mut w, -shift, &basis[j]);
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
                let (a, b_val) = (h[(i, j)], h[(i + 1, j)]);
                h[(i, j)] = c * a + s * b_val;
                h[(i + 1, j)] = -s * a + c * b_val;
            }
            let hyp = h[(j, j)].hypot(h[(j + 1, j)]);
            ensure!(hyp.is_finite() && hyp > 1e-24, "singular CC response operator");
            let (c, s) = (h[(j, j)] / hyp, h[(j + 1, j)] / hyp);
            rotations.push((c, s));
            h[(j, j)] = hyp;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            let mut trial_unconverged = false;
            if keep_az && g[j + 1].abs() <= trial_thresh {
                let mut y_cur = g[..=j].to_vec();
                for i in (0..=j).rev() {
                    let s_sum: f64 = (i + 1..=j).map(|kk| h[(i, kk)] * y_cur[kk]).sum();
                    y_cur[i] = (y_cur[i] - s_sum) / h[(i, i)];
                }
                if y_cur.iter().all(|v| v.is_finite()) {
                    let mut dx_trial = vec![0.0; n];
                    let mut dax_trial = vec![0.0; n];
                    for (i, &yi) in y_cur.iter().enumerate() {
                        axpy(&mut dx_trial, yi, &basis[i]);
                        axpy(&mut dax_trial, yi, &az_basis[i]);
                    }
                    let mut x_trial = x.clone();
                    axpy(&mut x_trial, 1.0, &dx_trial);
                    let mut ax_trial = ax.clone();
                    axpy(&mut ax_trial, 1.0, &dax_trial);
                    let mut r_trial = b.to_vec();
                    axpy(&mut r_trial, -1.0, &ax_trial);
                    axpy(&mut r_trial, shift, &x_trial);
                    let r_tr_norm = norm(&r_trial);
                    let dxn = diag_x_norm(&x_trial);
                    let tol_tr = scale.max(32.0 * f64::EPSILON * dxn);
                    let pre_tol_tr = (tol * pre_b_norm).max(32.0 * f64::EPSILON * norm(&x_trial));
                    if g[j + 1].abs() <= pre_tol_tr
                        && (r_tr_norm <= 0.5 * tol_tr || r_tr_norm <= 32.0 * f64::EPSILON * dxn)
                        && inf_ok(&r_trial)
                    {
                        let ax_exact = apply_unshifted(&x_trial);
                        let mut r_exact = b.to_vec();
                        axpy(&mut r_exact, -1.0, &ax_exact);
                        axpy(&mut r_exact, shift, &x_trial);
                        if let Some((dx_tot, dax_tot)) = &mut delta_acc {
                            axpy(dx_tot, 1.0, &dx_trial);
                            axpy(dax_tot, 1.0, &dax_trial);
                        }
                        if converged(&r_exact, &x_trial)
                            && pre_converged(&r_exact, &x_trial)
                            && inf_ok(&r_exact)
                        {
                            if let Some(ss) = subspace.as_deref_mut() {
                                if let Some((dx_tot, dax_tot)) = &delta_acc {
                                    ss.push_with_apply(dx_tot, dax_tot, &apply_unshifted);
                                } else {
                                    ss.push_with_apply(&x_trial, &ax_exact, &apply_unshifted);
                                }
                            }
                            return Ok(x_trial);
                        }
                        x = x_trial;
                        ax = ax_exact;
                        last_res = norm(&r_exact);
                        restarted_from_trial = Some(r_exact);
                        break;
                    } else if r_tr_norm > tol_tr || !inf_ok(&r_trial) {
                        trial_unconverged = true;
                    }
                }
            }
            if len <= 1e-15
                || (g[j + 1].abs() < inner_tol
                    && (!trial_unconverged || g[j + 1].abs() <= 1e-15 * beta))
            {
                break;
            }
            w.iter_mut().for_each(|v| *v /= len);
            basis.push(w);
        }
        if let Some(r_exact) = restarted_from_trial {
            r = r_exact;
            continue;
        }
        let m_used = rotations.len();
        let mut dx = vec![0.0; n];
        for j in (0..m_used).rev() {
            g[j] = (g[j] - (j + 1..m_used).map(|k| h[(j, k)] * g[k]).sum::<f64>()) / h[(j, j)];
            axpy(&mut dx, g[j], &basis[j]);
        }
        if let Some((dx_tot, dax_tot)) = &mut delta_acc {
            axpy(dx_tot, 1.0, &dx);
            for (j, az) in az_basis.iter().enumerate().take(m_used) {
                axpy(dax_tot, g[j], az);
            }
        }
        axpy(&mut x, 1.0, &dx);
        ax = apply_unshifted(&x);
        r = b.to_vec();
        axpy(&mut r, -1.0, &ax);
        axpy(&mut r, shift, &x);
        last_res = norm(&r);
        if converged(&r, &x) && pre_converged(&r, &x) && inf_ok(&r) {
            if let Some(ss) = subspace.as_deref_mut() {
                if let Some((dx_tot, dax_tot)) = &delta_acc {
                    ss.push_with_apply(dx_tot, dax_tot, &apply_unshifted);
                } else {
                    ss.push_with_apply(&x, &ax, &apply_unshifted);
                }
            }
            return Ok(x);
        }
        if norm(&dx) <= 4.0 * f64::EPSILON * norm(&x).max(1.0) {
            bail!("CC response stagnated before converging, residual {:e}", last_res);
        }
    }
    bail!("CC response failed to converge, residual {:e}", last_res)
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
