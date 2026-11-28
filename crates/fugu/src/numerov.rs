//! Exact `x = sqrt(r)` Numerov Rydberg radial integrator, dipole and quadrupole
//! radial matrix elements, diamagnetic `<r^2>`, and outer core-polarization matching.

/// Integrate the Rydberg radial wavefunction `u(r)` on `x = sqrt(r)` inward for asymptotic core
/// charge `z_net` (`1.0` neutral, `2.0` singly charged ion) via 4th-order Numerov.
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
    let e_au = -0.5 * z_net * z_net / (nu * nu);
    let r_max = ((2.0 * nu * (nu + 15.0)) / z_net).max(80.0 / z_net);
    let x_max = r_max.sqrt();
    let x_min = (r_in / z_net).max(0.15).sqrt();
    let n_steps = ((x_max - x_min) / h).ceil().max(40.0) as usize;
    let hx = (x_max - x_min) / (n_steps as f64);
    let h2_12 = (hx * hx) / 12.0;

    let mut xs = Vec::with_capacity(n_steps + 1);
    let mut g = Vec::with_capacity(n_steps + 1);
    let ll_term = 4.0 * (l * (l + 1)) as f64 + 0.75;
    let rc = if alpha_d > 0.0 { alpha_d.cbrt().max(1.0) } else { 1.0 };

    for i in 0..=n_steps {
        let x = x_min + hx * (i as f64);
        let r = x * x;
        let v_pol = if alpha_d > 0.0 {
            let cut = 1.0 - (-(r / rc).powi(6)).exp();
            -0.5 * alpha_d * cut / (r * r * r * r)
        } else {
            0.0
        };
        let gi = ll_term / (x * x) - 8.0 * z_net + 8.0 * r * (v_pol - e_au);
        xs.push(x);
        g.push(gi);
    }

    let mut y = vec![0.0; n_steps + 1];
    y[n_steps] = 0.0;
    y[n_steps - 1] = 1.0e-100;

    let r_turn_in = (l * (l + 1)) as f64
        / (z_net + (z_net * z_net + 2.0 * e_au * (l * (l + 1)) as f64).max(0.0).sqrt());
    let x_turn_in = r_turn_in.max(r_in / z_net).sqrt();
    let mut peak_abs = 0.0f64;
    let mut stop_idx = 0usize;

    for i in (1..n_steps).rev() {
        let c_m = 1.0 - h2_12 * g[i - 1];
        let c_0 = 2.0 + 10.0 * h2_12 * g[i];
        let c_p = 1.0 - h2_12 * g[i + 1];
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
        } else if peak_abs > 0.0 && yn.abs() > 1.2 * peak_abs && g[i - 1] > 0.0 {
            // Stop at inner classically forbidden divergence (standard Coulomb-approximation cutoff)
            stop_idx = i;
            for v in y.iter_mut().take(stop_idx) {
                *v = 0.0;
            }
            break;
        }
    }

    // Normalize: int u(r)^2 dr = int 2 * x^2 * y(x)^2 dx = 1
    let mut norm2 = 0.0;
    for i in stop_idx..=n_steps {
        let wt = if i == stop_idx || i == n_steps { 0.5 } else { 1.0 };
        norm2 += wt * 2.0 * xs[i] * xs[i] * y[i] * y[i] * hx;
    }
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
/// for asymptotic core charge `z_net`.
pub fn radial_rk_rydberg_znet(
    nu1: f64,
    l1: usize,
    nu2: f64,
    l2: usize,
    k: usize,
    alpha_d: f64,
    z_net: f64,
) -> f64 {
    let r_in = 0.8;
    let h = 0.025 / z_net.sqrt();
    let (x1, y1) = integrate_rydberg_wf_sqrt_znet(nu1, l1, alpha_d, r_in, h, z_net);
    let (x2, y2) = integrate_rydberg_wf_sqrt_znet(nu2, l2, alpha_d, r_in, h, z_net);

    // Integrate on the shorter (inner) grid using linear interpolation on the longer grid
    let (xs_a, ys_a, xs_b, ys_b) =
        if x1.len() <= x2.len() { (&x1, &y1, &x2, &y2) } else { (&x2, &y2, &x1, &y1) };
    let hx_a = xs_a[1] - xs_a[0];
    let hx_b = xs_b[1] - xs_b[0];
    let x0_b = xs_b[0];
    let nb = xs_b.len();

    let mut total = 0.0;
    for i in 0..xs_a.len() {
        let xa = xs_a[i];
        let ya = ys_a[i];
        if ya == 0.0 {
            continue;
        }
        let pos = (xa - x0_b) / hx_b;
        if pos < 0.0 || pos >= (nb - 1) as f64 {
            continue;
        }
        let j = pos.floor() as usize;
        let t = pos - (j as f64);
        let yb = ys_b[j] * (1.0 - t) + ys_b[j + 1] * t;
        let r_pow = (xa * xa).powi(k as i32);
        let wt = if i == 0 || i + 1 == xs_a.len() { 0.5 } else { 1.0 };
        total += wt * 2.0 * xa * xa * r_pow * ya * yb * hx_a;
    }
    total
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

/// Exact inward Numerov log-derivative `u'(r0) / u(r0)` at matching radius `r0` for the
/// outer Coulomb-plus-polarization potential `V_out(r) = -1/r - alpha_d/(2 r^4) - alpha_q/(2 r^6)`.
pub fn outer_logderiv_numerov(e_au: f64, l: usize, r0: f64, alpha_d: f64, alpha_q_eff: f64) -> f64 {
    let nu = 1.0 / (-2.0 * e_au).max(1.0e-12).sqrt();
    let r_max = (2.0 * nu * (nu + 15.0) + 40.0).max(r0 + 80.0);
    let x0 = r0.sqrt();
    let x_max = r_max.sqrt();
    let hx_target = 0.012;
    let n = ((x_max - x0) / hx_target).ceil().max(60.0) as usize;
    let hx = (x_max - x0) / (n as f64);
    let h2_12 = (hx * hx) / 12.0;
    let ll_term = 4.0 * (l * (l + 1)) as f64 + 0.75;

    let eval_g = |x: f64| -> f64 {
        let r = x * x;
        let r2 = r * r;
        let r4 = r2 * r2;
        let v_pol = -0.5 * alpha_d / r4 - 0.5 * alpha_q_eff / (r4 * r2);
        ll_term / r - 8.0 + 8.0 * r * (v_pol - e_au)
    };

    let mut yp = 0.0;
    let mut yc = 1.0e-100;
    let mut y_hist = [0.0; 5];
    let mut gp = eval_g(x_max);
    let mut gc = eval_g(x_max - hx);

    for i in (1..n).rev() {
        let xm = x0 + hx * ((i - 1) as f64);
        let gm = eval_g(xm);
        let mut yn =
            ((2.0 + 10.0 * h2_12 * gc) * yc - (1.0 - h2_12 * gp) * yp) / (1.0 - h2_12 * gm);
        let ay = yn.abs();
        if ay > 1.0e100 {
            yn *= 1.0e-100;
            yc *= 1.0e-100;
        } else if ay > 0.0 && ay < 1.0e-100 {
            yn *= 1.0e100;
            yc *= 1.0e100;
        }
        if i <= 4 {
            y_hist[i - 1] = yn;
            if i == 4 {
                y_hist[4] = yc;
            }
        }
        yp = yc;
        yc = yn;
        gp = gc;
        gc = gm;
    }

    let dy_dx0 = (-25.0 * y_hist[0] + 48.0 * y_hist[1] - 36.0 * y_hist[2] + 16.0 * y_hist[3]
        - 3.0 * y_hist[4])
        / (12.0 * hx);
    (0.5 / x0) * (0.5 / x0 + dy_dx0 / y_hist[0])
}
