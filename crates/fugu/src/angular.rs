//! Exact Racah-Wigner angular momentum algebra (3j, 6j, spherical tensors, E1/E2 couplings, Lande g).

use crate::constants::G_S;

fn ln_fact(n: i32) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    // Exact sum for small n avoids Stirling error completely
    if n < 170 {
        let mut s = 0.0;
        for k in 2..=n {
            s += (k as f64).ln();
        }
        s
    } else {
        let x = (n + 1) as f64;
        0.5 * (2.0 * std::f64::consts::PI / x).ln() + x * (x.ln() - 1.0) + 1.0 / (12.0 * x)
    }
}

fn tri_log(a2: i32, b2: i32, c2: i32) -> Option<f64> {
    if (a2 + b2 + c2) % 2 != 0 {
        return None;
    }
    let x1 = (a2 + b2 - c2) / 2;
    let x2 = (a2 - b2 + c2) / 2;
    let x3 = (-a2 + b2 + c2) / 2;
    if x1 < 0 || x2 < 0 || x3 < 0 {
        return None;
    }
    let s = (a2 + b2 + c2) / 2 + 1;
    Some(0.5 * (ln_fact(x1) + ln_fact(x2) + ln_fact(x3) - ln_fact(s)))
}

/// Exact Wigner 3j symbol `(j1 j2 j3; m1 m2 m3)`.
pub fn wigner3j(j1: f64, j2: f64, j3: f64, m1: f64, m2: f64, m3: f64) -> f64 {
    let j1_2 = (2.0 * j1).round() as i32;
    let j2_2 = (2.0 * j2).round() as i32;
    let j3_2 = (2.0 * j3).round() as i32;
    let m1_2 = (2.0 * m1).round() as i32;
    let m2_2 = (2.0 * m2).round() as i32;
    let m3_2 = (2.0 * m3).round() as i32;

    if m1_2 + m2_2 + m3_2 != 0 {
        return 0.0;
    }
    if m1_2.abs() > j1_2 || m2_2.abs() > j2_2 || m3_2.abs() > j3_2 {
        return 0.0;
    }
    if (j1_2 + m1_2) % 2 != 0 || (j2_2 + m2_2) % 2 != 0 || (j3_2 + m3_2) % 2 != 0 {
        return 0.0;
    }
    let Some(tl) = tri_log(j1_2, j2_2, j3_2) else {
        return 0.0;
    };

    let c1 = (j1_2 + j2_2 - j3_2) / 2;
    let c2 = (j1_2 - m1_2) / 2;
    let c3 = (j2_2 + m2_2) / 2;
    let c4 = (j3_2 - j2_2 + m1_2) / 2;
    let c5 = (j3_2 - j1_2 - m2_2) / 2;

    let t_min = 0.max(-c4).max(-c5);
    let t_max = c1.min(c2).min(c3);
    if t_min > t_max {
        return 0.0;
    }

    let pref = tl
        + 0.5
            * (ln_fact((j1_2 + m1_2) / 2)
                + ln_fact(c2)
                + ln_fact(c3)
                + ln_fact((j2_2 - m2_2) / 2)
                + ln_fact((j3_2 + m3_2) / 2)
                + ln_fact((j3_2 - m3_2) / 2));

    let mut total = 0.0;
    for t in t_min..=t_max {
        let denom = ln_fact(t)
            + ln_fact(c1 - t)
            + ln_fact(c2 - t)
            + ln_fact(c3 - t)
            + ln_fact(c4 + t)
            + ln_fact(c5 + t);
        let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
        total += sign * (pref - denom).exp();
    }
    let phase = if ((j1_2 - j2_2 - m3_2) / 2).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    phase * total
}

/// Exact Wigner 6j symbol `{j1 j2 j3; l1 l2 l3}`.
pub fn wigner6j(j1: f64, j2: f64, j3: f64, l1: f64, l2: f64, l3: f64) -> f64 {
    let a = (2.0 * j1).round() as i32;
    let b = (2.0 * j2).round() as i32;
    let c = (2.0 * j3).round() as i32;
    let d = (2.0 * l1).round() as i32;
    let e = (2.0 * l2).round() as i32;
    let f = (2.0 * l3).round() as i32;

    let (Some(t1), Some(t2), Some(t3), Some(t4)) =
        (tri_log(a, b, c), tri_log(a, e, f), tri_log(d, b, f), tri_log(d, e, c))
    else {
        return 0.0;
    };

    let s1 = (a + b + c) / 2;
    let s2 = (a + e + f) / 2;
    let s3 = (d + b + f) / 2;
    let s4 = (d + e + c) / 2;
    let p1 = (a + b + d + e) / 2;
    let p2 = (b + c + e + f) / 2;
    let p3 = (c + a + f + d) / 2;

    let t_min = s1.max(s2).max(s3).max(s4);
    let t_max = p1.min(p2).min(p3);
    if t_min > t_max {
        return 0.0;
    }

    let pref = t1 + t2 + t3 + t4;
    let mut total = 0.0;
    for t in t_min..=t_max {
        let log_term = pref + ln_fact(t + 1)
            - (ln_fact(t - s1)
                + ln_fact(t - s2)
                + ln_fact(t - s3)
                + ln_fact(t - s4)
                + ln_fact(p1 - t)
                + ln_fact(p2 - t)
                + ln_fact(p3 - t));
        let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
        total += sign * log_term.exp();
    }
    total
}

/// Reduced orbital spherical tensor element `<l1 || C^(k) || l2>`.
pub fn ck_l(l1: usize, l2: usize, k: usize) -> f64 {
    if !(l1 + l2 + k).is_multiple_of(2) {
        return 0.0;
    }
    let sign = if l1.is_multiple_of(2) { 1.0 } else { -1.0 };
    sign * (((2 * l1 + 1) * (2 * l2 + 1)) as f64).sqrt()
        * wigner3j(l1 as f64, k as f64, l2 as f64, 0.0, 0.0, 0.0)
}

/// Reduced spin-orbit coupled tensor element `<l1 j1 || C^(k) || l2 j2>` for spin `s = 1/2`.
pub fn ck_j(l1: usize, j1: f64, l2: usize, j2: f64, k: usize) -> f64 {
    let cl = ck_l(l1, l2, k);
    if cl == 0.0 {
        return 0.0;
    }
    let exp_p = (j1 + l2 as f64 + k as f64 + 0.5).round() as i32;
    let sign = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sign * ((2.0 * j1 + 1.0) * (2.0 * j2 + 1.0)).sqrt()
        * wigner6j(j1, k as f64, j2, l2 as f64, 0.5, l1 as f64)
        * cl
}

/// Spherical tensor matrix element `<l1 j1 m1 | C^(k)_q | l2 j2 m2>`.
#[allow(clippy::too_many_arguments)]
pub fn angular_ck_me(
    l1: usize,
    j1: f64,
    m1: f64,
    l2: usize,
    j2: f64,
    m2: f64,
    k: usize,
    q: i32,
) -> f64 {
    let exp_p = (j1 - m1).round() as i32;
    let sign = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sign * wigner3j(j1, k as f64, j2, -m1, q as f64, m2) * ck_j(l1, j1, l2, j2, k)
}

/// Electric-dipole angular matrix element `<l1 j1 m1 | C^(1)_q | l2 j2 m2>`.
pub fn angular_e1_me(l1: usize, j1: f64, m1: f64, l2: usize, j2: f64, m2: f64, q: i32) -> f64 {
    angular_ck_me(l1, j1, m1, l2, j2, m2, 1, q)
}

/// Electric-quadrupole angular matrix element `<l1 j1 m1 | C^(2)_q | l2 j2 m2>`.
pub fn angular_e2_me(l1: usize, j1: f64, m1: f64, l2: usize, j2: f64, m2: f64, q: i32) -> f64 {
    angular_ck_me(l1, j1, m1, l2, j2, m2, 2, q)
}

/// Fine-structure Lande `g_J` factor for an alkali `(l, s = 1/2, j)` level.
pub fn lande_gj(l: usize, j: f64) -> f64 {
    if j <= 0.0 {
        return 0.0;
    }
    let lf = l as f64;
    let sf = 0.5;
    let num = j * (j + 1.0) + sf * (sf + 1.0) - lf * (lf + 1.0);
    let den = 2.0 * j * (j + 1.0);
    1.0 + (G_S - 1.0) * (num / den)
}

/// Relativistic angular exchange coefficient `c_k(lv, jv; lc, jc)` for Dirac-Fock exchange.
pub fn c_rel_exchange(lv: usize, jv: f64, lc: usize, jc: f64, k: usize) -> f64 {
    let c = ck_j(lv, jv, lc, jc, k);
    (c * c) / (2.0 * jv + 1.0)
}

/// Matrix element `<l1 j1 m1 | sin^2(theta) | l2 j2 m2>` for the diamagnetic Zeeman operator
/// `H_dia = (1/8) B^2 r^2 sin^2(theta) = (1/8) B^2 r^2 * (2/3) * (1 - C^(2)_0)`.
pub fn angular_sin2_theta_me(l1: usize, j1: f64, m1: f64, l2: usize, j2: f64, m2: f64) -> f64 {
    if (m1 - m2).abs() > 1e-9 {
        return 0.0;
    }
    let delta = if l1 == l2 && (j1 - j2).abs() < 1e-9 { 1.0 } else { 0.0 };
    let c20 = angular_e2_me(l1, j1, m1, l2, j2, m2, 0);
    (2.0 / 3.0) * (delta - c20)
}

/// Exact Clebsch-Gordan coefficient `<j1 m1; j2 m2 | j m>`.
pub fn clebsch_gordan(j1: f64, m1: f64, j2: f64, m2: f64, j: f64, m: f64) -> f64 {
    if ((m1 + m2) - m).abs() > 1e-9 {
        return 0.0;
    }
    let exp_p = (j1 - j2 + m).round() as i32;
    let sign = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sign * (2.0 * j + 1.0).sqrt() * wigner3j(j1, j2, j, m1, m2, -m)
}

/// Exact Wigner small-d matrix element `d^(j)_{mp, m}(theta)` for integer rank `j`
/// in the standard Rose/Edmonds convention `<j mp | exp(-i theta J_y) | j m>`.
pub fn wigner_small_d(j: usize, mp: i32, m: i32, theta_rad: f64) -> f64 {
    let ji = j as i32;
    if mp.abs() > ji || m.abs() > ji {
        return 0.0;
    }
    let c = (0.5 * theta_rad).cos();
    let s = (0.5 * theta_rad).sin();
    let pref =
        (0.5 * (ln_fact(ji + mp) + ln_fact(ji - mp) + ln_fact(ji + m) + ln_fact(ji - m))).exp();
    let k_min = 0.max(m - mp);
    let k_max = (ji + m).min(ji - mp);
    let mut sum = 0.0;
    for k in k_min..=k_max {
        let log_den = ln_fact(ji + m - k) + ln_fact(k) + ln_fact(mp - m + k) + ln_fact(ji - mp - k);
        let sign = if (mp - m + k).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let c_pow = 2 * ji + m - mp - 2 * k;
        let s_pow = mp - m + 2 * k;
        sum += sign * c.powi(c_pow) * s.powi(s_pow) * (-log_den).exp();
    }
    pref * sum
}

/// Exact spherical-tensor multipole interaction coefficient `C^(k1, k2)_{q1, q2}(theta)`
/// for two atoms separated by `R_hat = (sin theta, 0, cos theta)` in the quantization frame `z`:
///
/// `V_{k1, k2}(R, theta) = (1 / R^(k1 + k2 + 1)) * sum_{q1, q2} C^(k1, k2)_{q1, q2}(theta)
///                        * [r1^k1 C^(k1)_{q1}(1)] * [r2^k2 C^(k2)_{q2}(2)]`.
///
/// Verified against exact Cartesian expansion of `1/|R + r2 - r1|` for `(k1, k2) in {(1,1), (1,2), (2,1), (2,2)}`.
pub fn multipole_angular_weight(k1: usize, k2: usize, q1: i32, q2: i32, theta_rad: f64) -> f64 {
    let k1i = k1 as i32;
    let k2i = k2 as i32;
    if q1.abs() > k1i || q2.abs() > k2i {
        return 0.0;
    }
    let k_min = k1i.min(k2i);
    let sgn_k2 = if k2.is_multiple_of(2) { 1.0 } else { -1.0 };
    let log_num = ln_fact(k1i + k2i);
    let mut total = 0.0;
    for qp in -k_min..=k_min {
        let log_den =
            0.5 * (ln_fact(k1i + qp) + ln_fact(k1i - qp) + ln_fact(k2i + qp) + ln_fact(k2i - qp));
        let f_q = sgn_k2 * (log_num - log_den).exp();
        total +=
            f_q * wigner_small_d(k1, q1, qp, theta_rad) * wigner_small_d(k2, q2, -qp, theta_rad);
    }
    total
}

/// Orthonormalized associated Legendre polynomial `Y_{l, m}` polar factor
/// `sqrt((2l + 1)/2 * (l - |m|)! / (l + |m|)!) * P_l^{|m|}(x)` such that
/// `int_{-1}^1 [polar_ylm(l, m, x)]^2 dx = 1`.
pub fn polar_ylm_norm(l: usize, m: i32, x: f64) -> f64 {
    let ma = m.unsigned_abs() as usize;
    if ma > l {
        return 0.0;
    }
    // Start with P_m^m(x) = (-1)^m (2m-1)!! (1 - x^2)^(m/2)
    let somx2 = (1.0 - x * x).max(0.0).sqrt();
    let mut pmm = 1.0;
    if ma > 0 {
        let mut fact = 1.0;
        for _ in 1..=ma {
            pmm *= -fact * somx2;
            fact += 2.0;
        }
    }
    let plm = if l == ma {
        pmm
    } else {
        let mut pmmp1 = x * (2 * ma + 1) as f64 * pmm;
        if l == ma + 1 {
            pmmp1
        } else {
            let mut pll = 0.0;
            for ll in (ma + 2)..=l {
                pll = (x * (2 * ll - 1) as f64 * pmmp1 - (ll + ma - 1) as f64 * pmm)
                    / ((ll - ma) as f64);
                pmm = pmmp1;
                pmmp1 = pll;
            }
            pll
        }
    };
    let norm = (0.5 * (0.5 * (2 * l + 1) as f64).ln()
        - (0.5 * (ln_fact((l + ma) as i32) - ln_fact((l - ma) as i32))))
    .exp();
    norm * plm
}

/// Azimuthally integrated polar probability density `Theta_{l, j, mj}(cos theta)` normalized so
/// `int_{-1}^1 Theta_{l, j, mj}(mu) dmu = 1`.
pub fn spin_orbit_polar_density(l: usize, j: f64, mj: f64, cos_theta: f64) -> f64 {
    let mut dens = 0.0;
    for ms in [-0.5_f64, 0.5_f64] {
        let ml = mj - ms;
        let ml_i = ml.round() as i32;
        if (ml - ml_i as f64).abs() > 1e-6 || ml_i.unsigned_abs() as usize > l {
            continue;
        }
        let cg = clebsch_gordan(l as f64, ml, 0.5, ms, j, mj);
        if cg.abs() > 1e-12 {
            let y = polar_ylm_norm(l, ml_i, cos_theta);
            dens += cg * cg * y * y;
        }
    }
    dens
}
