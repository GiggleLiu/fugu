//! Exact `x = sqrt(r)` Numerov Rydberg radial integrator, dipole and quadrupole
//! radial matrix elements, diamagnetic `<r^2>`, and outer core-polarization matching.

use std::collections::HashMap;

/// Exact WKB Airy-tail outer cutoff `r_max` (in `a0`) so `|u(r_max)| < 1e-17` for all `nu >= 1`.
///
/// Beyond the outer classical turning point `r_out = 2 nu^2 / z_net`, the classically forbidden
/// momentum scales as `p(r) ~ (z_net / nu^2) * sqrt(dr / 2)`, giving a WKB decay exponent
/// `(sqrt(2)/3) * (z_net * dr / nu^(4/3))^(3/2)`. Requiring that exponent `>= 40` sets the
/// Airy-tail pad `dr >= 24 nu^(4/3) / z_net` alongside the small-`nu` exponential pad `45 nu / z_net`.
#[inline]
fn rydberg_r_max(nu: f64, z_net: f64) -> f64 {
    ((2.0 * nu * nu + 24.0 * nu.powf(4.0 / 3.0) + 45.0 * nu) / z_net).max(80.0 / z_net)
}

/// Integrate the Rydberg radial wavefunction `u(r)` on `x = sqrt(r)` inward for asymptotic core
/// charge `z_net` (`1.0` neutral, `2.0` singly charged ion) via 6th-order symmetric Chawla-Numerov.
///
/// The grid uses exact uniform spacing `hx` anchored at `x_min = sqrt(max(r_in / z_net, r_floor))`
/// with step count snapped to a multiple of 4, so any two states integrated with the same
/// `(r_in, hx, z_net)` share identical grid points `xs[i]` with zero interpolation error and exact
/// 6th-order composite Boole quadrature.
///
/// Returns `(xs, y)` where `r = x^2`, `u(r) = sqrt(x) * y(x)`, normalized such that
/// `int_0^inf |u(r)|^2 dr = int 2 x^2 y(x)^2 dx = 1`, with the outermost lobe positive.
pub fn integrate_rydberg_wf_sqrt_znet(
    nu: f64,
    l: usize,
    alpha_d: f64,
    r_in: f64,
    h: f64,
    z_net: f64,
) -> (Vec<f64>, Vec<f64>) {
    // Exact 6th-order symmetric Chawla-Numerov coefficients (O(h^8) local, O(h^6) global):
    //   y_{i+1} - 2 y_i + y_{i-1} = h^2 [b1 (f_{i+1} + f_{i-1}) + b0 f_i + bh (f_{i+1/2} + f_{i-1/2})]
    // with symmetric O(h^5) half-step predictors:
    //   y_{i+1/2} = (y_i + y_{i+1})/2 + h^2 (fd1 f_{i+1} + fd0 f_i + fdm f_{i-1}).
    const B1: f64 = 1.0 / 60.0;
    const BH: f64 = 4.0 / 15.0;
    const B0: f64 = 13.0 / 30.0;
    const FD1: f64 = -19.0 / 384.0;
    const FD0: f64 = -17.0 / 192.0;
    const FDM: f64 = 5.0 / 384.0;

    let e_au = -0.5 * z_net * z_net / (nu * nu);
    let r_max = rydberg_r_max(nu, z_net);
    let x_max_raw = r_max.sqrt();
    let r_floor = if alpha_d == 0.0 { 1.0e-5 } else { 0.15 };
    let x_min = (r_in / z_net).max(r_floor).sqrt();
    // Snap n_steps to a multiple of 4 above x_min so two states share identical nodes and exact Boole panels.
    let raw_steps = ((x_max_raw - x_min) / h).ceil().max(40.0) as usize;
    let n_steps = raw_steps.div_ceil(4) * 4;
    let hx = h;
    let h2 = hx * hx;

    let mut xs = Vec::with_capacity(n_steps + 1);
    let mut g = Vec::with_capacity(n_steps + 1);
    let mut gh = Vec::with_capacity(n_steps);
    let ll_term = 4.0 * (l * (l + 1)) as f64 + 0.75;
    let rc = if alpha_d > 0.0 { alpha_d.cbrt().max(1.0) } else { 1.0 };

    let eval_g = |x: f64| -> f64 {
        let r = x * x;
        let v_pol = if alpha_d > 0.0 {
            let cut = 1.0 - (-(r / rc).powi(6)).exp();
            -0.5 * alpha_d * cut / (r * r * r * r)
        } else {
            0.0
        };
        ll_term / r - 8.0 * z_net + 8.0 * r * (v_pol - e_au)
    };

    for i in 0..=n_steps {
        let x = x_min + hx * (i as f64);
        xs.push(x);
        g.push(eval_g(x));
        if i < n_steps {
            gh.push(eval_g(x + 0.5 * hx));
        }
    }

    let mut y = vec![0.0; n_steps + 1];
    y[n_steps] = 0.0;
    y[n_steps - 1] = 1.0e-100;

    let r_turn_in = (l * (l + 1)) as f64
        / (z_net + (z_net * z_net + 2.0 * e_au * (l * (l + 1)) as f64).max(0.0).sqrt());
    let x_turn_in = r_turn_in.max(r_in / z_net).sqrt();
    let mut peak_abs = 0.0f64;
    let mut stop_idx = 0usize;
    let mut in_barrier_decay = false;

    for i in (1..n_steps).rev() {
        let gp = g[i + 1];
        let g0 = g[i];
        let gm = g[i - 1];
        let ghp = gh[i];
        let ghm = gh[i - 1];

        let c_m = 1.0 - h2 * (B1 * gm + BH * (ghp * (h2 * FDM * gm) + ghm * (0.5 + h2 * FD1 * gm)));
        if xs[i - 1] < x_turn_in && c_m <= 0.1 {
            stop_idx = i;
            for v in y.iter_mut().take(stop_idx) {
                *v = 0.0;
            }
            break;
        }
        let c_0 = 2.0 + h2 * (B0 * g0 + BH * (ghp + ghm) * (0.5 + h2 * FD0 * g0));
        let c_p = 1.0 - h2 * (B1 * gp + BH * (ghp * (0.5 + h2 * FD1 * gp) + ghm * (h2 * FDM * gp)));
        let mut yn = (c_0 * y[i] - c_p * y[i + 1]) / c_m;

        // Rescale to avoid floating-point overflow
        let ay = yn.abs();
        if ay > 1.0e100 {
            let sc = 1.0e-100;
            yn *= sc;
            for v in y.iter_mut().skip(i) {
                *v *= sc;
            }
            peak_abs *= sc;
        }
        y[i - 1] = yn;
        if xs[i - 1] > x_turn_in {
            peak_abs = peak_abs.max(yn.abs());
        } else if gm > 0.0 {
            // Inside the classically forbidden centrifugal barrier (g > 0), stop at the first
            // turnaround (local minimum of |y|) or barrier zero-crossing before the irregular r^-l
            // solution grows exponentially.
            if in_barrier_decay && (yn.abs() > y[i].abs() || yn * y[i] < 0.0) {
                stop_idx = i;
                for v in y.iter_mut().take(stop_idx) {
                    *v = 0.0;
                }
                break;
            }
            if yn.abs() < y[i].abs() {
                in_barrier_decay = true;
            } else if peak_abs > 0.0 && yn.abs() > 1.2 * peak_abs {
                stop_idx = i;
                for v in y.iter_mut().take(stop_idx) {
                    *v = 0.0;
                }
                break;
            }
        }
    }

    // 6th-order composite Boole normalization: int u(r)^2 dr = int 2 * x^2 * y(x)^2 dx = 1
    let norm2 = boole_integral(0, n_steps, hx, |i| {
        if i < stop_idx {
            0.0
        } else {
            2.0 * xs[i] * xs[i] * y[i] * y[i]
        }
    });
    let inv_norm = if norm2 > 0.0 { 1.0 / norm2.sqrt() } else { 1.0 };

    // Fix sign so outermost significant lobe is positive
    let mut sign = 1.0;
    for i in (stop_idx..n_steps).rev() {
        if y[i].abs() * inv_norm > 1.0e-4 {
            if y[i] < 0.0 {
                sign = -1.0;
            }
            break;
        }
    }
    let fac = sign * inv_norm;
    for v in &mut y {
        *v *= fac;
    }
    (xs, y)
}

/// Composite 6th-order Boole's rule on `[i0..=i1]` (falling back to Simpson on any 1-3 step tail).
#[inline]
fn boole_integral(i0: usize, i1: usize, h: f64, f: impl Fn(usize) -> f64) -> f64 {
    if i1 <= i0 {
        return 0.0;
    }
    let m = i1 - i0;
    let m4 = (m / 4) * 4;
    let mut tot = 0.0;
    if m4 > 0 {
        let mut p = i0;
        let p_end = i0 + m4;
        let mut s = 7.0 * (f(i0) + f(p_end));
        while p < p_end {
            s += 32.0 * f(p + 1) + 12.0 * f(p + 2) + 32.0 * f(p + 3);
            p += 4;
            if p < p_end {
                s += 14.0 * f(p);
            }
        }
        tot += s * (2.0 * h / 45.0);
    }
    if i0 + m4 < i1 {
        tot += simpson_integral(i0 + m4, i1, h, f);
    }
    tot
}

/// Composite Simpson's rule (with trapezoidal end-panel if interval count is odd) on `[i0..=i1]`.
#[inline]
fn simpson_integral(i0: usize, i1: usize, h: f64, f: impl Fn(usize) -> f64) -> f64 {
    if i1 <= i0 {
        return 0.0;
    }
    let m = i1 - i0;
    if m == 1 {
        return 0.5 * h * (f(i0) + f(i1));
    }
    let m_even = if m.is_multiple_of(2) { m } else { m - 1 };
    let i_end = i0 + m_even;
    let mut s = f(i0) + f(i_end);
    for idx in (i0 + 1)..i_end {
        let w = if (idx - i0).is_multiple_of(2) { 2.0 } else { 4.0 };
        s += w * f(idx);
    }
    let mut tot = s * (h / 3.0);
    if i_end < i1 {
        tot += 0.5 * h * (f(i_end) + f(i1));
    }
    tot
}

/// Integrate the neutral (`z_net = 1`) Rydberg radial wavefunction `u(r)` on `x = sqrt(r)`.
pub fn integrate_rydberg_wf_sqrt(
    nu: f64,
    l: usize,
    alpha_d: f64,
    r_in: f64,
    h: f64,
) -> (Vec<f64>, Vec<f64>) {
    integrate_rydberg_wf_sqrt_znet(nu, l, alpha_d, r_in, h, 1.0)
}

/// Evaluate radial multipole integral `<nu1 l1 | r^k | nu2 l2>` in atomic units (`a0^k`)
/// for asymptotic core charge `z_net` on an exact shared `x = sqrt(r)` grid with Simpson
/// quadrature (zero interpolation error) and Weisheit/Hameed core-polarization dipole screening
/// for `k = 1`.
pub fn radial_rk_rydberg_znet(
    nu1: f64,
    l1: usize,
    nu2: f64,
    l2: usize,
    k: usize,
    alpha_d: f64,
    z_net: f64,
) -> f64 {
    let r_in = if alpha_d > 0.0 { 0.5 * alpha_d.cbrt().clamp(0.6, 2.0) } else { 1.0e-5 };
    let h = 0.012 / z_net.sqrt();
    let (x1, y1) = integrate_rydberg_wf_sqrt_znet(nu1, l1, alpha_d, r_in, h, z_net);
    let (x2, y2) = integrate_rydberg_wf_sqrt_znet(nu2, l2, alpha_d, r_in, h, z_net);

    let n_common = x1.len().min(x2.len());
    if n_common < 2 {
        return 0.0;
    }
    let rc = if alpha_d > 0.0 { alpha_d.cbrt().max(1.0) } else { 1.0 };
    boole_integral(0, n_common - 1, h, |i| {
        let ya = y1[i];
        let yb = y2[i];
        if ya == 0.0 || yb == 0.0 {
            return 0.0;
        }
        let x = x1[i];
        let r = x * x;
        let op = if k == 1 && alpha_d > 0.0 {
            let cut = 1.0 - (-(r / rc).powi(3)).exp();
            r * (1.0 - alpha_d * cut / (r * r * r))
        } else {
            r.powi(k as i32)
        };
        2.0 * r * op * ya * yb
    })
}

/// Reusable single-orbital Numerov wavefunction cache for fast Rydberg radial integrals.
///
/// Integrates each unique `(nu, l)` wavefunction **once** on the shared uniform `x = sqrt(r)`
/// grid anchored at `x_min`, then evaluates `<nu1 l1 | r^k | nu2 l2>` (`k = 0, 1, 2, 3`) via a
/// zero-allocation Boole inner product matching [`radial_rk_rydberg_znet`] to machine precision.
#[derive(Debug, Clone)]
pub struct RydbergRadialCache {
    alpha_d: f64,
    z_net: f64,
    r_in: f64,
    h: f64,
    rc: f64,
    x_min: f64,
    /// Precomputed `2 * r * op_k(r)` on the shared grid for `k = 0, 1, 2, 3`.
    op_grid: [Vec<f64>; 4],
    /// Cached normalized `y(x)` wavefunctions and first nonzero index `stop_idx` by `(nu_e7, l)`.
    wfs: HashMap<(i64, usize), (Vec<f64>, usize)>,
    /// Cached scalar radial integrals by `(min_orb, max_orb, k)`.
    rad_cache: HashMap<(i64, usize, i64, usize, u8), f64>,
}

impl RydbergRadialCache {
    /// Create a new single-orbital Numerov cache for `(alpha_d, z_net)`.
    pub fn new(alpha_d: f64, z_net: f64) -> Self {
        let r_in = if alpha_d > 0.0 { 0.5 * alpha_d.cbrt().clamp(0.6, 2.0) } else { 1.0e-5 };
        let h = 0.012 / z_net.sqrt();
        let rc = if alpha_d > 0.0 { alpha_d.cbrt().max(1.0) } else { 1.0 };
        let r_floor = if alpha_d == 0.0 { 1.0e-5 } else { 0.15 };
        let x_min = (r_in / z_net).max(r_floor).sqrt();
        Self {
            alpha_d,
            z_net,
            r_in,
            h,
            rc,
            x_min,
            op_grid: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            wfs: HashMap::with_capacity(512),
            rad_cache: HashMap::with_capacity(8192),
        }
    }

    fn ensure_op_grid(&mut self, len: usize) {
        let cur = self.op_grid[0].len();
        if cur >= len {
            return;
        }
        for k in 0..4 {
            self.op_grid[k].reserve(len - cur);
        }
        for i in cur..len {
            let x = self.x_min + self.h * (i as f64);
            let r = x * x;
            let op0 = 2.0 * r;
            let op1 = if self.alpha_d > 0.0 {
                let cut = 1.0 - (-(r / self.rc).powi(3)).exp();
                2.0 * r * r * (1.0 - self.alpha_d * cut / (r * r * r))
            } else {
                2.0 * r * r
            };
            let op2 = 2.0 * r * r * r;
            let op3 = op2 * r;
            self.op_grid[0].push(op0);
            self.op_grid[1].push(op1);
            self.op_grid[2].push(op2);
            self.op_grid[3].push(op3);
        }
    }

    fn ensure_wf(&mut self, nu: f64, l: usize) -> (i64, usize) {
        let key = ((nu * 1.0e7).round() as i64, l);
        if !self.wfs.contains_key(&key) {
            let (_, y) =
                integrate_rydberg_wf_sqrt_znet(nu, l, self.alpha_d, self.r_in, self.h, self.z_net);
            let len = y.len();
            let stop_idx = y.iter().position(|&v| v != 0.0).unwrap_or(len);
            self.ensure_op_grid(len);
            self.wfs.insert(key, (y, stop_idx));
        }
        key
    }

    /// Evaluate `<nu1 l1 | r^k | nu2 l2>` (`k = 0`: overlap, `1`: E1, `2`: E2, `3`: E3) using cached
    /// single-orbital wavefunctions.
    pub fn radial_rk(&mut self, nu1: f64, l1: usize, nu2: f64, l2: usize, k: usize) -> f64 {
        debug_assert!(k <= 3);
        let k1 = (nu1 * 1.0e7).round() as i64;
        let k2 = (nu2 * 1.0e7).round() as i64;
        let rkey = if (k1, l1) <= (k2, l2) {
            (k1, l1, k2, l2, k as u8)
        } else {
            (k2, l2, k1, l1, k as u8)
        };
        if let Some(&v) = self.rad_cache.get(&rkey) {
            return v;
        }
        let wf_key1 = self.ensure_wf(nu1, l1);
        let wf_key2 = self.ensure_wf(nu2, l2);

        let (y1, s1) = &self.wfs[&wf_key1];
        let (y2, s2) = &self.wfs[&wf_key2];
        let n_common = y1.len().min(y2.len());
        let val = if n_common < 2 {
            0.0
        } else {
            let i1 = n_common - 1;
            let op = &self.op_grid[k];
            let start = (*s1).max(*s2);
            let m4 = (i1 / 4) * 4;
            let mut tot = 0.0;
            if m4 > 0 {
                // Skip leading Boole panels that are identically zero before `start`.
                let mut p = (start / 4) * 4;
                let p_end = m4;
                if p < p_end {
                    let mut s = 0.0;
                    if p == 0 {
                        s += 7.0 * op[0] * y1[0] * y2[0];
                    } else {
                        s += 14.0 * op[p] * y1[p] * y2[p];
                    }
                    s += 7.0 * op[p_end] * y1[p_end] * y2[p_end];
                    while p < p_end {
                        s += 32.0 * op[p + 1] * y1[p + 1] * y2[p + 1]
                            + 12.0 * op[p + 2] * y1[p + 2] * y2[p + 2]
                            + 32.0 * op[p + 3] * y1[p + 3] * y2[p + 3];
                        p += 4;
                        if p < p_end {
                            s += 14.0 * op[p] * y1[p] * y2[p];
                        }
                    }
                    tot += s * (2.0 * self.h / 45.0);
                }
            }
            if m4 < i1 {
                tot += simpson_integral(m4, i1, self.h, |i| op[i] * y1[i] * y2[i]);
            }
            tot
        };
        self.rad_cache.insert(rkey, val);
        val
    }

    /// Evaluate the normalized 3D radial wavefunction `R_{nu,l}(r) = u_{nu,l}(r) / r` and its
    /// radial derivative `dR_{nu,l}/dr` (both in atomic units, `a0^{-3/2}` and `a0^{-5/2}`)
    /// at radius `r > 0` using 4-point cubic Lagrange interpolation on the cached `x = sqrt(r)` grid.
    pub fn eval_radial_and_deriv(&mut self, nu: f64, l: usize, r: f64) -> (f64, f64) {
        if r <= 0.0 || !r.is_finite() {
            return (0.0, 0.0);
        }
        let x = r.sqrt();
        if x < self.x_min {
            return (0.0, 0.0);
        }
        let wf_key = self.ensure_wf(nu, l);
        let (y, stop_idx) = &self.wfs[&wf_key];
        let n = y.len();
        if n < 4 {
            return (0.0, 0.0);
        }
        let pos = (x - self.x_min) / self.h;
        if pos >= (n - 1) as f64 || (pos as usize) < *stop_idx {
            return (0.0, 0.0);
        }
        let i_center = (pos.floor() as usize).clamp(1, n - 3);
        let i0 = i_center - 1;
        let t = pos - i0 as f64; // local coordinate in [1, 2] on nodes 0, 1, 2, 3

        let y0 = y[i0];
        let y1 = y[i0 + 1];
        let y2 = y[i0 + 2];
        let y3 = y[i0 + 3];

        // 4-point Lagrange basis on uniform nodes {0, 1, 2, 3}
        let l0 = -(t - 1.0) * (t - 2.0) * (t - 3.0) / 6.0;
        let l1 = t * (t - 2.0) * (t - 3.0) / 2.0;
        let l2 = -t * (t - 1.0) * (t - 3.0) / 2.0;
        let l3 = t * (t - 1.0) * (t - 2.0) / 6.0;
        let y_val = l0 * y0 + l1 * y1 + l2 * y2 + l3 * y3;

        let dl0 = -(3.0 * t * t - 12.0 * t + 11.0) / 6.0;
        let dl1 = (3.0 * t * t - 10.0 * t + 6.0) / 2.0;
        let dl2 = -(3.0 * t * t - 8.0 * t + 3.0) / 2.0;
        let dl3 = (3.0 * t * t - 6.0 * t + 2.0) / 6.0;
        let dy_dx = (dl0 * y0 + dl1 * y1 + dl2 * y2 + dl3 * y3) / self.h;

        // Recall int 2 r y(x)^2 dx = 1 with dr = 2 x dx => u(r) = x^(1/2) y(x),
        // R(r) = u(r) / r = y(x) / x^(3/2),
        // dR/dr = (1 / (2 x)) d/dx (x^(-3/2) y) = dy_dx / (2 x^(5/2)) - 3 y / (4 x^(7/2)).
        let x_half = x.sqrt();
        let x_32 = x * x_half;
        let x_52 = r * x_half;
        let x_72 = r * x_32;
        let r_val = y_val / x_32;
        let dr_dr = dy_dx / (2.0 * x_52) - 0.75 * y_val / x_72;
        (r_val, dr_dr)
    }
}

/// Evaluate radial multipole integral `<nu1 l1 | r^k | nu2 l2>` in atomic units (`a0^k`) for `z_net = 1`.
pub fn radial_rk_rydberg(nu1: f64, l1: usize, nu2: f64, l2: usize, k: usize, alpha_d: f64) -> f64 {
    radial_rk_rydberg_znet(nu1, l1, nu2, l2, k, alpha_d, 1.0)
}

/// Evaluate radial overlap integral `<nu1 l1 | nu2 l2>` in atomic units (`k = 0`)
/// used for multichannel MQDT magnetic-dipole matrix elements across hyperfine thresholds.
pub fn radial_overlap_rydberg(nu1: f64, l1: usize, nu2: f64, l2: usize, alpha_d: f64) -> f64 {
    radial_rk_rydberg(nu1, l1, nu2, l2, 0, alpha_d)
}

/// Evaluate dipole radial integral `<nu1 l1 | r | nu2 l2>` in `a0` for `z_net = 1`.
pub fn radial_e1_rydberg(nu1: f64, l1: usize, nu2: f64, l2: usize, alpha_d: f64) -> f64 {
    radial_rk_rydberg_znet(nu1, l1, nu2, l2, 1, alpha_d, 1.0)
}

/// Evaluate dipole radial integral `<nu1 l1 | r | nu2 l2>` in `a0` for arbitrary `z_net`.
pub fn radial_e1_rydberg_znet(
    nu1: f64,
    l1: usize,
    nu2: f64,
    l2: usize,
    alpha_d: f64,
    z_net: f64,
) -> f64 {
    radial_rk_rydberg_znet(nu1, l1, nu2, l2, 1, alpha_d, z_net)
}

/// Evaluate quadrupole radial integral `<nu1 l1 | r^2 | nu2 l2>` in `a0^2` for `z_net = 1`.
pub fn radial_e2_rydberg(nu1: f64, l1: usize, nu2: f64, l2: usize, alpha_d: f64) -> f64 {
    radial_rk_rydberg_znet(nu1, l1, nu2, l2, 2, alpha_d, 1.0)
}

/// Evaluate quadrupole radial integral `<nu1 l1 | r^2 | nu2 l2>` in `a0^2` for arbitrary `z_net`.
pub fn radial_e2_rydberg_znet(
    nu1: f64,
    l1: usize,
    nu2: f64,
    l2: usize,
    alpha_d: f64,
    z_net: f64,
) -> f64 {
    radial_rk_rydberg_znet(nu1, l1, nu2, l2, 2, alpha_d, z_net)
}

/// Exact inward Chawla-Numerov boundary triple `(u(r0), u'(r0), ext_l2)` normalized to unit
/// Euclidean boundary norm (`u^2 + u'^2 = 1`) at matching radius `r0` for the outer
/// Coulomb-plus-polarization potential `V_out(r) = -z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)`.
///
/// `ext_l2 = int_{r0}^{infinity} u(r)^2 dr` is the exact exterior `L^2` norm of the same
/// unit-normalized decaying solution, enabling exact Green's-function response derivatives
/// `d<rhs|(H-E)^-1|rhs>/dE = ||psi^(1)||_{L^2[0, inf)}^2` even across nodes `u(r0) = 0`.
pub fn outer_boundary_uv_norm_numerov_znet(
    e_au: f64,
    l: usize,
    r0: f64,
    alpha_d: f64,
    alpha_q_eff: f64,
    z_net: f64,
) -> (f64, f64, f64) {
    const B1: f64 = 1.0 / 60.0;
    const BH: f64 = 4.0 / 15.0;
    const B0: f64 = 13.0 / 30.0;
    const FD1: f64 = -19.0 / 384.0;
    const FD0: f64 = -17.0 / 192.0;
    const FDM: f64 = 5.0 / 384.0;

    let kappa = (-2.0 * e_au).max(1.0e-12).sqrt();
    let nu = z_net / kappa;
    let r_max = rydberg_r_max(nu, z_net).max(r0 + 80.0 / z_net);
    let x0 = r0.sqrt();
    let x_max = r_max.sqrt();
    // Keep both Coulomb-wavelength resolution (`0.012 / sqrt(z_net)`) and local exponential
    // decay resolution (`hx * 2 * x0 * kappa <= 0.08`) so Chawla-Numerov + O(h^8) Hermitian
    // derivative stay accurate to < 1e-12 across all bound energies.
    let hx_target = (0.012 / z_net.sqrt()).min(0.08 / (2.0 * x0 * kappa).max(1.0));
    let n = ((x_max - x0) / hx_target).ceil().max(60.0) as usize;
    let hx = (x_max - x0) / (n as f64);
    let h2 = hx * hx;
    let ll_term = 4.0 * (l * (l + 1)) as f64 + 0.75;

    let eval_g = |x: f64| -> f64 {
        let r = x * x;
        let r2 = r * r;
        let r4 = r2 * r2;
        let v_pol = -0.5 * alpha_d / r4 - 0.5 * alpha_q_eff / (r4 * r2);
        ll_term / r - 8.0 * z_net + 8.0 * r * (v_pol - e_au)
    };

    let chawla_step = |yp: f64, yc: f64, gp: f64, gc: f64, gm: f64, ghp: f64, ghm: f64| -> f64 {
        let c_m = 1.0 - h2 * (B1 * gm + BH * (ghp * (h2 * FDM * gm) + ghm * (0.5 + h2 * FD1 * gm)));
        let c_0 = 2.0 + h2 * (B0 * gc + BH * (ghp + ghm) * (0.5 + h2 * FD0 * gc));
        let c_p = 1.0 - h2 * (B1 * gp + BH * (ghp * (0.5 + h2 * FD1 * gp) + ghm * (h2 * FDM * gp)));
        (c_0 * yc - c_p * yp) / c_m
    };

    let mut yp = 0.0;
    let mut yc = 1.0e-50;
    let mut gp = eval_g(x_max);
    let mut gc = eval_g(x_max - hx);
    let mut ghp = eval_g(x_max - 0.5 * hx);
    let xc0 = x_max - hx;
    let mut norm_acc = 2.0 * xc0 * xc0 * yc * yc * hx;
    let (mut y_p2, mut y_p1, mut y_0) = (0.0, 0.0, 0.0);
    let (mut g_p2, mut g_p1) = (0.0, 0.0);

    for i in (1..n).rev() {
        let xm = x0 + hx * ((i - 1) as f64);
        let gm = eval_g(xm);
        let ghm = eval_g(xm + 0.5 * hx);
        let mut yn = chawla_step(yp, yc, gp, gc, gm, ghp, ghm);
        // Keep the final symmetric stencil (`x0 - 2h .. x0 + 2h`) on a single scale while
        // rescaling `norm_acc` quadratically (bounded inside [1e-200, 1e200]).
        if i > 2 {
            let ay = yn.abs();
            if ay > 1.0e50 {
                yn *= 1.0e-50;
                yc *= 1.0e-50;
                norm_acc *= 1.0e-100;
            } else if ay > 0.0 && ay < 1.0e-50 {
                yn *= 1.0e50;
                yc *= 1.0e50;
                norm_acc *= 1.0e100;
            }
        }
        let w_trap = if i == 1 { 0.5 } else { 1.0 };
        norm_acc += w_trap * 2.0 * xm * xm * yn * yn * hx;
        if i == 2 {
            y_p2 = yc;
            g_p2 = gc;
            y_p1 = yn;
            g_p1 = gm;
        } else if i == 1 {
            y_0 = yn;
        }
        yp = yc;
        yc = yn;
        gp = gc;
        gc = gm;
        ghp = ghm;
    }

    // Advance 2 interior steps past `x0` (`x0 - h`, `x0 - 2h`) and evaluate the exact O(h^8)
    // symmetric Hermitian derivative using `y''(x) = g(x) * y(x)`.
    let dy_dx0 = if x0 > 2.5 * hx {
        let g_m1 = eval_g(x0 - hx);
        let gh_m1 = eval_g(x0 - 0.5 * hx);
        let y_m1 = chawla_step(yp, yc, gp, gc, g_m1, ghp, gh_m1);
        yp = yc;
        yc = y_m1;
        gp = gc;
        gc = g_m1;
        ghp = gh_m1;

        let g_m2 = eval_g(x0 - 2.0 * hx);
        let gh_m2 = eval_g(x0 - 1.5 * hx);
        let y_m2 = chawla_step(yp, yc, gp, gc, g_m2, ghp, gh_m2);

        let d1 = (y_p1 - y_m1) / (2.0 * hx);
        let d3 = (y_p2 - y_m2) / (4.0 * hx);
        let d2 = (g_p1 * y_p1 - g_m1 * y_m1) / (2.0 * hx);
        let d4 = (g_p2 * y_p2 - g_m2 * y_m2) / (4.0 * hx);
        (-16.0 / 21.0) * d1 + (37.0 / 21.0) * d3
            - (296.0 / 315.0) * h2 * d2
            - (34.0 / 315.0) * h2 * d4
    } else {
        (y_p1 - y_0) / hx
    };
    // Euler-Maclaurin O(h^4) endpoint correction for `f(x) = 2 x^2 y(x)^2` at `x0` (`f'(x_max) = 0`).
    let df_dx0 = 4.0 * x0 * y_0 * (y_0 + x0 * dy_dx0);
    let norm_corr = (norm_acc + (h2 / 12.0) * df_dx0).max(0.0);
    // u(r) = sqrt(x) * y(x) => u'(r) = (0.5 / sqrt(x)) * (0.5 * y(x) / x + dy/dx).
    // Cancel the common factor sqrt(x0) before unit normalization, and divide `norm_corr` by
    // `x0 * norm^2` to recover `int_{r0}^inf (u(r) / ||(u(r0), u'(r0))||)^2 dr`.
    let u_raw = y_0;
    let up_raw = (0.5 / x0) * (0.5 * y_0 / x0 + dy_dx0);
    let norm = u_raw.hypot(up_raw);
    if norm > 0.0 {
        let ext_l2 = norm_corr / (x0 * norm * norm);
        (u_raw / norm, up_raw / norm, ext_l2)
    } else {
        (0.0, 1.0, 0.0)
    }
}

/// Exact inward Chawla-Numerov boundary pair `(u(r0), u'(r0))` normalized to unit Euclidean norm
/// (`u^2 + u'^2 = 1`) at matching radius `r0` for the outer Coulomb-plus-polarization potential
/// `V_out(r) = -z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)`.
///
/// Unlike a raw log-derivative `u'(r0)/u(r0)`, returning the unit-normalized pair remains smooth
/// and finite even when the decaying outer solution has a node `u(r0) = 0`.
pub fn outer_boundary_uv_numerov_znet(
    e_au: f64,
    l: usize,
    r0: f64,
    alpha_d: f64,
    alpha_q_eff: f64,
    z_net: f64,
) -> (f64, f64) {
    let (u, up, _) = outer_boundary_uv_norm_numerov_znet(e_au, l, r0, alpha_d, alpha_q_eff, z_net);
    (u, up)
}

/// Exact inward Numerov log-derivative `u'(r0) / u(r0)` at matching radius `r0` for the
/// outer Coulomb-plus-polarization potential `V_out(r) = -z_net/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)`.
pub fn outer_logderiv_numerov_znet(
    e_au: f64,
    l: usize,
    r0: f64,
    alpha_d: f64,
    alpha_q_eff: f64,
    z_net: f64,
) -> f64 {
    let (u, up) = outer_boundary_uv_numerov_znet(e_au, l, r0, alpha_d, alpha_q_eff, z_net);
    up / u
}

/// Exact inward Numerov log-derivative `u'(r0) / u(r0)` at matching radius `r0` for `z_net = 1`.
pub fn outer_logderiv_numerov(e_au: f64, l: usize, r0: f64, alpha_d: f64, alpha_q_eff: f64) -> f64 {
    outer_logderiv_numerov_znet(e_au, l, r0, alpha_d, alpha_q_eff, 1.0)
}

/// Evaluate the Milne-WKB local amplitude `w(r)` and derivative `w'(r)` for
/// `u''(r) + Q(r) u(r) = 0` in the pure attractive Coulomb potential `Q(r) = 2 E + 2 Z/r - l(l+1)/r^2`.
///
/// Exact to `O((2 Z r)^-2)` all the way down to threshold `E -> 0+`, yielding the exact
/// energy-normalized asymptotic envelope `u_en(r) = sqrt(2 / pi) * w(r) * sin(phi(r))`.
fn milne_coulomb_w_wp(e_au: f64, l: usize, z_net: f64, r: f64) -> (f64, f64) {
    let ll = (l * (l + 1)) as f64;
    let q_of = |rv: f64| -> f64 { 2.0 * e_au + 2.0 * z_net / rv - ll / (rv * rv) };
    let qp_of = |rv: f64| -> f64 { -2.0 * z_net / (rv * rv) + 2.0 * ll / (rv * rv * rv) };
    let qpp_of = |rv: f64| -> f64 { 4.0 * z_net / (rv * rv * rv) - 6.0 * ll / (rv * rv * rv * rv) };
    let w_of = |rv: f64| -> f64 {
        let q = q_of(rv).max(1.0e-30);
        let qp = qp_of(rv);
        let qpp = qpp_of(rv);
        // Second-order Milne-WKB correction: w^-2 = sqrt(Q) * [1 - (1/8) Q''/Q^2 + (5/32) Q'^2/Q^3]
        let corr = 1.0 - 0.125 * qpp / (q * q) + (5.0 / 32.0) * (qp * qp) / (q * q * q);
        let w_inv2 = q.sqrt() * corr.max(0.5);
        1.0 / w_inv2.sqrt()
    };
    let w0 = w_of(r);
    let dr = (1.0e-4 * r).max(1.0e-5);
    let wp0 = (w_of(r + dr) - w_of(r - dr)) / (2.0 * dr);
    (w0, wp0)
}

/// Outward Numerov integration of the pure-Coulomb regular continuum function `F_l(E, r)` on
/// `x = sqrt(r)` from `x = 0` to `x_ref = sqrt(r_ref)` to obtain the exact Milne-WKB Coulomb
/// phase `phi_f(r_ref)` (uniform in `E >= 0` with zero low-`k` breakdown).
fn regular_coulomb_phase_at_x(e_au: f64, l: usize, z_net: f64, x_ref: f64, hx: f64) -> f64 {
    let n_steps = (x_ref / hx).round().max(80.0) as usize;
    let h = x_ref / (n_steps as f64);
    let h2_12 = (h * h) / 12.0;
    let ll_term = 4.0 * (l * (l + 1)) as f64 + 0.75;

    let eval_g = |x: f64| -> f64 { ll_term / (x * x) - 8.0 * z_net - 8.0 * x * x * e_au };

    // Exact Frobenius series near r = x^2 -> 0:
    // u(r) = r^(l+1) * [1 - Z r/(l+1) + (Z^2 / ((l+1)(2l+3)) - E / (2l+3)) r^2 + ...]
    // y(x) = u(x^2) / sqrt(x) = x^(2l + 3/2) * [...]
    let series_y = |x: f64| -> f64 {
        let r = x * x;
        let lf = l as f64;
        let c1 = -z_net / (lf + 1.0);
        let c2 = (z_net * z_net / (lf + 1.0) - e_au) / (2.0 * lf + 3.0);
        let c3 = (-2.0 * z_net * c2 - 2.0 * e_au * c1) / (6.0 * lf + 12.0);
        x.powf(2.0 * lf + 1.5) * (1.0 + r * (c1 + r * (c2 + r * c3)))
    };

    let mut y_prev = series_y(h);
    let mut y_curr = series_y(2.0 * h);
    let mut g_prev = eval_g(h);
    let mut g_curr = eval_g(2.0 * h);

    // Keep last 5 points to compute accurate 4th-order backward derivative at x_ref
    let mut tail = [0.0; 5];
    for i in 2..n_steps {
        let xn = h * ((i + 1) as f64);
        let g_next = eval_g(xn);
        let mut y_next = ((2.0 + 10.0 * h2_12 * g_curr) * y_curr - (1.0 - h2_12 * g_prev) * y_prev)
            / (1.0 - h2_12 * g_next);
        let ay = y_next.abs();
        if ay > 1.0e80 {
            let sc = 1.0e-80;
            y_next *= sc;
            y_curr *= sc;
            for v in &mut tail {
                *v *= sc;
            }
        } else if ay > 0.0 && ay < 1.0e-80 {
            let sc = 1.0e80;
            y_next *= sc;
            y_curr *= sc;
            for v in &mut tail {
                *v *= sc;
            }
        }
        y_prev = y_curr;
        y_curr = y_next;
        g_prev = g_curr;
        g_curr = g_next;
        if i + 1 >= n_steps - 4 {
            tail[(i + 1) - (n_steps - 4)] = y_curr;
        }
    }

    let r_ref = x_ref * x_ref;
    let y0 = tail[4];
    let dy_dx = (3.0 * tail[0] - 16.0 * tail[1] + 36.0 * tail[2] - 48.0 * tail[3] + 25.0 * tail[4])
        / (12.0 * h);
    // u(r) = sqrt(x) y(x),  du/dr = (1 / (2 x)) * (y / (2 sqrt(x)) + sqrt(x) dy/dx)
    let sx = x_ref.sqrt();
    let u0 = sx * y0;
    let du_dr = (0.5 / x_ref) * (0.5 * y0 / sx + sx * dy_dx);
    let (w, wp) = milne_coulomb_w_wp(e_au, l, z_net, r_ref);
    // Since u = A w sin(phi) and du/dr = A (w' sin(phi) + (1/w) cos(phi)):
    // sin_part = u / w,  cos_part = w * du/dr - w' * u
    (u0 / w).atan2(w * du_dr - wp * u0)
}

/// Signed energy-normalized bound-free radial dipole matrix element `<E, l' | r | nu, l0>`
/// (in `a0 / E_h^(1/2)`, where `<E' | E> = delta(E' - E)`).
///
/// Computes the exact Milne-WKB normalized, quantum-defect-shifted (`pi * delta_p`) continuum
/// radial wavefunction on the identical `x = sqrt(r)` Numerov grid as the bound Rydberg state,
/// capturing alkali Cooper minima and core polarization `alpha_d` without hydrogenic approximations.
#[allow(clippy::too_many_arguments)]
pub fn bound_free_radial_dipole(
    nu: f64,
    l0: usize,
    alpha_d: f64,
    r_in: f64,
    z_net: f64,
    e_cont_au: f64,
    lp: usize,
    delta_p: f64,
) -> f64 {
    // Choose x-step resolving both the bound oscillations and continuum wavenumber k = sqrt(2 E)
    let k_cont = (2.0 * e_cont_au.max(0.0)).sqrt();
    let r_bound_max = ((2.0 * nu * (nu + 15.0)) / z_net).max(80.0 / z_net);
    let x_bound_max = r_bound_max.sqrt();
    // Phase step at x_bound_max: d(kr) = 2 k x dx <= 0.12 rad => dx <= 0.06 / (k x)
    let hx_cont =
        if k_cont > 1.0e-6 { (0.06 / (k_cont * x_bound_max)).clamp(0.002, 0.015) } else { 0.015 };
    let hx = hx_cont.min(if nu > 60.0 { 0.015 } else { 0.012 });

    let (xs_b, yb) = integrate_rydberg_wf_sqrt_znet(nu, l0, alpha_d, r_in, hx, z_net);
    let n_b = xs_b.len();
    let x_min = xs_b[0];
    let x_b_end = xs_b[n_b - 1];

    // Extend grid out to asymptotic Milne matching point r_ref >= max(r_bound_max, 250 / z_net)
    let x_ref_min = (250.0 / z_net).sqrt().max(x_b_end);
    let n_ext = ((x_ref_min - x_min) / hx).ceil() as usize;
    let x_ref = x_min + hx * (n_ext as f64);

    // Exact pure-Coulomb regular phase at x_ref, shifted by short-range quantum defect pi * delta_p
    let phi_coul = regular_coulomb_phase_at_x(e_cont_au, lp, z_net, x_ref, hx);
    let phi_0 = phi_coul + std::f64::consts::PI * delta_p;

    let ll_term = 4.0 * (lp * (lp + 1)) as f64 + 0.75;
    let rc = if alpha_d > 0.0 { alpha_d.cbrt().max(1.0) } else { 1.0 };
    let eval_g = |x: f64| -> f64 {
        let r = x * x;
        let v_pol = if alpha_d > 0.0 {
            let cut = 1.0 - (-(r / rc).powi(6)).exp();
            -0.5 * alpha_d * cut / (r * r * r * r)
        } else {
            0.0
        };
        ll_term / (x * x) - 8.0 * z_net + 8.0 * r * (v_pol - e_cont_au)
    };

    // Initialize two asymptotic points y(x_ref) and y(x_ref - hx) from exact Milne-WKB envelope
    let pref = (2.0 / std::f64::consts::PI).sqrt();
    let r_ref = x_ref * x_ref;
    let (w_ref, wp_ref) = milne_coulomb_w_wp(e_cont_au, lp, z_net, r_ref);
    let u_ref = pref * w_ref * phi_0.sin();

    // Advance phase backward by dr = r(x_ref - hx) - r(x_ref) using 2nd-order Taylor in phi'(r) = 1/w^2
    let x_prev = x_ref - hx;
    let r_prev = x_prev * x_prev;
    let dr = r_prev - r_ref; // negative
    let (w_prev, _) = milne_coulomb_w_wp(e_cont_au, lp, z_net, r_prev);
    let dphi = 0.5 * dr * (1.0 / (w_ref * w_ref) + 1.0 / (w_prev * w_prev));
    let _ = wp_ref;
    let u_prev = pref * w_prev * (phi_0 + dphi).sin();

    let mut yc = vec![0.0; n_ext + 1];
    yc[n_ext] = u_ref / x_ref.sqrt();
    yc[n_ext - 1] = u_prev / x_prev.sqrt();

    let h2_12 = (hx * hx) / 12.0;
    let mut g_p = eval_g(x_ref);
    let mut g_c = eval_g(x_prev);

    let r_turn_in = (lp * (lp + 1)) as f64
        / (z_net + (z_net * z_net + 2.0 * e_cont_au * (lp * (lp + 1)) as f64).max(0.0).sqrt());
    let x_turn_in = r_turn_in.max(r_in / z_net).sqrt();
    let mut peak_abs = yc[n_ext].abs().max(yc[n_ext - 1].abs());
    let mut stop_idx = 0usize;

    for i in (1..n_ext).rev() {
        let xm = x_min + hx * ((i - 1) as f64);
        let g_m = eval_g(xm);
        let yn = ((2.0 + 10.0 * h2_12 * g_c) * yc[i] - (1.0 - h2_12 * g_p) * yc[i + 1])
            / (1.0 - h2_12 * g_m);
        yc[i - 1] = yn;
        g_p = g_c;
        g_c = g_m;
        if xm > x_turn_in {
            peak_abs = peak_abs.max(yn.abs());
        } else if peak_abs > 0.0 && yn.abs() > 1.25 * peak_abs && g_m > 0.0 {
            stop_idx = i;
            for v in yc.iter_mut().take(stop_idx) {
                *v = 0.0;
            }
            break;
        }
    }

    // Radial dipole integral: int u_c(r) r u_b(r) dr = int 2 x^4 y_c(x) y_b(x) dx
    simpson_integral(stop_idx, n_b - 1, hx, |i| {
        let x = xs_b[i];
        let x2 = x * x;
        2.0 * x2 * x2 * yc[i] * yb[i]
    })
}

/// Squared energy-normalized bound-free radial dipole matrix element `|<E, l' | r | nu, l0>|^2`
/// (in `a0^2 / E_h`, where `<E' | E> = delta(E' - E)`).
#[allow(clippy::too_many_arguments)]
pub fn bound_free_radial_dipole_sq(
    nu: f64,
    l0: usize,
    alpha_d: f64,
    r_in: f64,
    z_net: f64,
    e_cont_au: f64,
    lp: usize,
    delta_p: f64,
) -> f64 {
    let rad_me = bound_free_radial_dipole(nu, l0, alpha_d, r_in, z_net, e_cont_au, lp, delta_p);
    rad_me * rad_me
}

#[cfg(test)]
#[path = "unit_tests/numerov.rs"]
mod tests;
