//! Exact Racah-Wigner angular momentum algebra (3j, 6j, 9j, spherical tensors,
//! E1/E2 couplings, Lande g, and LS -> jj -> FJ frame transformations).

use std::sync::OnceLock;

use colmat::Mat;

use crate::constants::G_S;

/// Sign factor `(-1)^n` for any signed integer `n`.
#[inline]
pub fn phase_i32(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Sign factor `(-1)^x` for an integer-valued `f64` exponent `x`.
#[inline]
pub fn phase_f(x: f64) -> f64 {
    phase_i32(x.round() as i32)
}

/// Statistical weight root `sqrt(2 j + 1)` (`[j]`).
#[inline]
pub fn hat(j: f64) -> f64 {
    (2.0 * j + 1.0).sqrt()
}

/// Orbital angular momentum `l` from Dirac quantum number `kappa`.
#[inline]
pub fn l_from_kappa(kappa: i32) -> usize {
    if kappa > 0 {
        kappa as usize
    } else {
        (-kappa - 1) as usize
    }
}

/// Total angular momentum `j = |kappa| - 1/2` from Dirac quantum number `kappa`.
#[inline]
pub fn j_from_kappa(kappa: i32) -> f64 {
    (kappa.unsigned_abs() as f64) - 0.5
}

/// Lower-component orbital angular momentum `l_bar = l(-kappa)`.
#[inline]
pub fn l_bar_from_kappa(kappa: i32) -> usize {
    l_from_kappa(-kappa)
}

/// Dirac quantum number `kappa` from `(l, j)`.
#[inline]
pub fn kappa_from_lj(l: usize, j: f64) -> i32 {
    if j > l as f64 {
        -((l + 1) as i32)
    } else {
        l as i32
    }
}

const FACT_35: [f64; 35] = {
    let mut tbl = [1.0_f64; 35];
    let mut k = 2;
    while k < 35 {
        tbl[k] = tbl[k - 1] * (k as f64);
        k += 1;
    }
    tbl
};

fn ln_fact_table() -> &'static [f64; 170] {
    static TBL: OnceLock<[f64; 170]> = OnceLock::new();
    TBL.get_or_init(|| {
        let mut tbl = [0.0_f64; 170];
        for k in 2..170 {
            tbl[k] = tbl[k - 1] + (k as f64).ln();
        }
        tbl
    })
}

fn ln_fact(n: i32) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    if n < 170 {
        return ln_fact_table()[n as usize];
    }
    let x = (n + 1) as f64;
    0.5 * (2.0 * std::f64::consts::PI / x).ln() + x * (x.ln() - 1.0) + 1.0 / (12.0 * x)
}

#[inline]
fn tri_valid(a2: i32, b2: i32, c2: i32) -> bool {
    if (a2 + b2 + c2) % 2 != 0 {
        return false;
    }
    let x1 = (a2 + b2 - c2) / 2;
    let x2 = (a2 - b2 + c2) / 2;
    let x3 = (-a2 + b2 + c2) / 2;
    x1 >= 0 && x2 >= 0 && x3 >= 0
}

#[inline]
fn tri_sq_small(a2: i32, b2: i32, c2: i32) -> f64 {
    let x1 = ((a2 + b2 - c2) / 2) as usize;
    let x2 = ((a2 - b2 + c2) / 2) as usize;
    let x3 = ((-a2 + b2 + c2) / 2) as usize;
    let s = ((a2 + b2 + c2) / 2 + 1) as usize;
    (FACT_35[x1] * FACT_35[x2]) * (FACT_35[x3] / FACT_35[s])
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
    if !tri_valid(j1_2, j2_2, j3_2) {
        return 0.0;
    }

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

    let s = ((j1_2 + j2_2 + j3_2) / 2 + 1) as usize;
    if s <= 25 {
        let pref_sq = tri_sq_small(j1_2, j2_2, j3_2)
            * (FACT_35[((j1_2 + m1_2) / 2) as usize] * FACT_35[c2 as usize] * FACT_35[c3 as usize])
            * (FACT_35[((j2_2 - m2_2) / 2) as usize]
                * FACT_35[((j3_2 + m3_2) / 2) as usize]
                * FACT_35[((j3_2 - m3_2) / 2) as usize]);
        let pref = pref_sq.sqrt();
        let mut total = 0.0;
        for t in t_min..=t_max {
            let denom = FACT_35[t as usize]
                * FACT_35[(c1 - t) as usize]
                * FACT_35[(c2 - t) as usize]
                * FACT_35[(c3 - t) as usize]
                * FACT_35[(c4 + t) as usize]
                * FACT_35[(c5 + t) as usize];
            let term = 1.0 / denom;
            if t % 2 == 0 {
                total += term;
            } else {
                total -= term;
            }
        }
        let phase = if ((j1_2 - j2_2 - m3_2) / 2).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        return phase * pref * total;
    }

    let Some(tl) = tri_log(j1_2, j2_2, j3_2) else {
        return 0.0;
    };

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
    wigner6j_2(a, b, c, d, e, f)
}

fn wigner6j_2(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) -> f64 {
    if !tri_valid(a, b, c) || !tri_valid(a, e, f) || !tri_valid(d, b, f) || !tri_valid(d, e, c) {
        return 0.0;
    }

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

    if t_max <= 30 {
        let pref = ((tri_sq_small(a, b, c) * tri_sq_small(a, e, f))
            * (tri_sq_small(d, b, f) * tri_sq_small(d, e, c)))
        .sqrt();
        let mut total = 0.0;
        for t in t_min..=t_max {
            let denom = FACT_35[(t - s1) as usize]
                * FACT_35[(t - s2) as usize]
                * FACT_35[(t - s3) as usize]
                * FACT_35[(t - s4) as usize]
                * FACT_35[(p1 - t) as usize]
                * FACT_35[(p2 - t) as usize]
                * FACT_35[(p3 - t) as usize];
            let term = FACT_35[(t + 1) as usize] / denom;
            if t % 2 == 0 {
                total += term;
            } else {
                total -= term;
            }
        }
        return pref * total;
    }

    let (Some(t1), Some(t2), Some(t3), Some(t4)) =
        (tri_log(a, b, c), tri_log(a, e, f), tri_log(d, b, f), tri_log(d, e, c))
    else {
        return 0.0;
    };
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

/// Phase from exchanging the arguments of a Clebsch–Gordan coefficient.
pub fn coupling_exchange_phase(a: f64, b: f64, c: f64) -> f64 {
    let exponent = (a + b - c).round() as i32;
    if exponent.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

/// Reduced tensor element `<(s l1) j1 || C^(k) || (s l2) j2>` for spin `s = 1/2`,
/// in the spin-first convention used by the electronic-structure solvers.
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

/// Exact Wigner 9j symbol `{j1 j2 j3; j4 j5 j6; j7 j8 j9}` via exact 6j summation.
#[allow(clippy::too_many_arguments)]
pub fn wigner9j(
    j1: f64,
    j2: f64,
    j3: f64,
    j4: f64,
    j5: f64,
    j6: f64,
    j7: f64,
    j8: f64,
    j9: f64,
) -> f64 {
    let a = (2.0 * j1).round() as i32;
    let b = (2.0 * j2).round() as i32;
    let c = (2.0 * j3).round() as i32;
    let d = (2.0 * j4).round() as i32;
    let e = (2.0 * j5).round() as i32;
    let f = (2.0 * j6).round() as i32;
    let g = (2.0 * j7).round() as i32;
    let h = (2.0 * j8).round() as i32;
    let i = (2.0 * j9).round() as i32;

    if !tri_valid(a, b, c)
        || !tri_valid(d, e, f)
        || !tri_valid(g, h, i)
        || !tri_valid(a, d, g)
        || !tri_valid(b, e, h)
        || !tri_valid(c, f, i)
    {
        return 0.0;
    }

    let x_min = (a - i).abs().max((d - h).abs()).max((b - f).abs());
    let x_max = (a + i).min(d + h).min(b + f);
    if x_min > x_max {
        return 0.0;
    }

    let mut total = 0.0;
    let mut x2 = if (x_min + a + i).rem_euclid(2) == 0 { x_min } else { x_min + 1 };
    while x2 <= x_max {
        let s1 = wigner6j_2(a, d, g, h, i, x2);
        if s1 != 0.0 {
            let s2 = wigner6j_2(b, e, h, d, x2, f);
            if s2 != 0.0 {
                let s3 = wigner6j_2(c, f, i, x2, a, b);
                if s3 != 0.0 {
                    let sign = if x2.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    total += sign * (x2 as f64 + 1.0) * s1 * s2 * s3;
                }
            }
        }
        x2 += 2;
    }
    total
}

/// Reduced LS-coupled tensor element `<l1 s j1 || C^(k) || l2 s j2>` for general spin `s`
/// (e.g. divalent `s = 0` singlet or `s = 1` triplet).
pub fn ck_lsj(l1: usize, s: f64, j1: f64, l2: usize, j2: f64, k: usize) -> f64 {
    let cl = ck_l(l1, l2, k);
    if cl == 0.0 {
        return 0.0;
    }
    let exp_p = (j1 + l2 as f64 + k as f64 + s).round() as i32;
    let sign = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sign * ((2.0 * j1 + 1.0) * (2.0 * j2 + 1.0)).sqrt()
        * wigner6j(j1, k as f64, j2, l2 as f64, s, l1 as f64)
        * cl
}

/// Spherical tensor matrix element `<l1 s j1 m1 | C^(k)_q | l2 s j2 m2>` in LS coupling.
#[allow(clippy::too_many_arguments)]
pub fn angular_ck_lsj(
    l1: usize,
    s: f64,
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
    sign * wigner3j(j1, k as f64, j2, -m1, q as f64, m2) * ck_lsj(l1, s, j1, l2, j2, k)
}

/// Matrix element `<l1 s j1 m1 | sin^2(theta) | l2 s j2 m2>` in LS coupling.
#[allow(clippy::too_many_arguments)]
pub fn angular_sin2_theta_lsj(
    l1: usize,
    s: f64,
    j1: f64,
    m1: f64,
    l2: usize,
    j2: f64,
    m2: f64,
) -> f64 {
    if (m1 - m2).abs() > 1e-9 {
        return 0.0;
    }
    let delta = if l1 == l2 && (j1 - j2).abs() < 1e-9 { 1.0 } else { 0.0 };
    let c20 = angular_ck_lsj(l1, s, j1, m1, l2, j2, m2, 2, 0);
    (2.0 / 3.0) * (delta - c20)
}

/// Pure LS-coupling Lande `g_J` factor for arbitrary `(L, S, J)`.
pub fn lande_gj_ls(l: usize, s: f64, j: f64) -> f64 {
    if j <= 0.0 {
        return 0.0;
    }
    let lf = l as f64;
    let num = j * (j + 1.0) + s * (s + 1.0) - lf * (lf + 1.0);
    let den = 2.0 * j * (j + 1.0);
    1.0 + (G_S - 1.0) * (num / den)
}

/// Reduced paramagnetic magnetic-moment matrix element `<L, S, J1 || L + g_s S || L, S, J2>`
/// in `LS` coupling (rank-1 spherical tensor, supporting `Delta J = 0, +-1`).
pub fn mu_red_lsj(l: usize, s: f64, j1: f64, j2: f64) -> f64 {
    if (j1 - j2).abs() > 1.0 + 1.0e-9 || (j1 + j2) < 1.0 - 1.0e-9 {
        return 0.0;
    }
    if (j1 - j2).abs() < 1.0e-9 {
        return lande_gj_ls(l, s, j1) * (j1 * (j1 + 1.0) * (2.0 * j1 + 1.0)).sqrt();
    }
    let lf = l as f64;
    let pref = ((2.0 * j1 + 1.0) * (2.0 * j2 + 1.0)).sqrt();
    let red_l = if l > 0 {
        let pl = (lf + s + j2 + 1.0).round() as i32;
        let sl = if pl.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        sl * pref * wigner6j(lf, j1, s, j2, lf, 1.0) * (lf * (lf + 1.0) * (2.0 * lf + 1.0)).sqrt()
    } else {
        0.0
    };
    let red_s = if s > 0.0 {
        let ps = (lf + s + j1 + 1.0).round() as i32;
        let ss = if ps.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        ss * pref * wigner6j(s, j1, lf, j2, s, 1.0) * (s * (s + 1.0) * (2.0 * s + 1.0)).sqrt()
    } else {
        0.0
    };
    red_l + G_S * red_s
}

/// Exact paramagnetic magnetic-moment matrix element
/// `<L, S, J1, m | L_z + g_s S_z | L, S, J2, m>` in `LS` coupling (supports `Delta J = 0, +-1`
/// Paschen-Back mixing; equals `lande_gj_ls(L, S, J) * m` when `J1 == J2`).
pub fn mu_z_matrix_elem_lsj(l: usize, s: f64, j1: f64, j2: f64, m: f64) -> f64 {
    if (j1 - j2).abs() > 1.0 + 1.0e-9 || m.abs() > j1 + 1.0e-9 || m.abs() > j2 + 1.0e-9 {
        return 0.0;
    }
    if (j1 - j2).abs() < 1.0e-9 {
        return lande_gj_ls(l, s, j1) * m;
    }
    let pm = (j1 - m).round() as i32;
    let sm = if pm.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sm * wigner3j(j1, 1.0, j2, -m, 0.0, m) * mu_red_lsj(l, s, j1, j2)
}

/// Exact `LS -> jj` frame transformation `<((l_c s_c) j_c, (l_r s_r) j_r) J | ((s_c s_r) S, (l_c l_r) L) J>`.
/// The exchange phases convert the spin-first bra of Peper et al. (PRX 15, 011009, Eq. A7).
#[allow(clippy::too_many_arguments)]
pub fn u_ls_to_jj(
    lc: f64,
    sc: f64,
    jc: f64,
    lr: f64,
    sr: f64,
    jr: f64,
    l_tot: f64,
    s_tot: f64,
    j_tot: f64,
) -> f64 {
    let pref =
        ((2.0 * s_tot + 1.0) * (2.0 * l_tot + 1.0) * (2.0 * jc + 1.0) * (2.0 * jr + 1.0)).sqrt();
    pref * coupling_exchange_phase(sc, lc, jc)
        * coupling_exchange_phase(sr, lr, jr)
        * wigner9j(sc, lc, jc, sr, lr, jr, s_tot, l_tot, j_tot)
}

/// Exact `jj -> FJ` nuclear-spin hyperfine frame transformation
/// `<((J_c I) F_c, j_r) F | ((J_c j_r) J, I) F>` (Peper et al. PRX 15, 011009, 2025, Eq. A13).
pub fn u_jj_to_fj(i_nuc: f64, jc: f64, fc: f64, jr: f64, f_tot: f64, j_tot: f64) -> f64 {
    let exp_p = (i_nuc + jr + fc + j_tot).round() as i32;
    let sign = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    let pref = ((2.0 * j_tot + 1.0) * (2.0 * fc + 1.0)).sqrt();
    sign * pref * wigner6j(i_nuc, jc, fc, jr, f_tot, j_tot)
}

/// Channel listing and frame-transformation matrix `(fj_channels, ls_channels, u_mat)`.
pub type FjFrameTransform = (Vec<(f64, f64)>, Vec<(usize, f64)>, Mat<f64>);

/// Build the exact orthogonal `LS -> jj -> FJ` frame transformation matrix `U_{iF, alpha}` for
/// an `s_{1/2}` ionic core (`l_c = 0, s_c = 1/2, j_c = 1/2`) with nuclear spin `i_nuc`,
/// Rydberg orbital angular momentum `lr`, and total angular momentum `f_tot`.
///
/// Returns `(fj_channels, ls_channels, u_mat)` where:
/// - `fj_channels` lists `(F_c, j_r)` pairs,
/// - `ls_channels` lists `(S, J)` pairs (`L = lr`),
/// - `u_mat` satisfies `u_mat^T * u_mat = I` to machine precision (`< 1e-14`).
pub fn u_ls_to_fj_matrix(lr: usize, i_nuc: f64, f_tot: f64) -> FjFrameTransform {
    let mut fj_chans = Vec::new();
    let fc_list = if i_nuc < 1.0e-9 { vec![0.5] } else { vec![i_nuc - 0.5, i_nuc + 0.5] };
    let jr_list = if lr == 0 { vec![0.5] } else { vec![lr as f64 - 0.5, lr as f64 + 0.5] };
    for fc in fc_list {
        for &jr in &jr_list {
            if (fc - jr).abs() - 1.0e-9 <= f_tot && f_tot <= fc + jr + 1.0e-9 {
                fj_chans.push((fc, jr));
            }
        }
    }

    let mut ls_chans = Vec::new();
    for s in [0usize, 1usize] {
        let j_lo = lr.abs_diff(s);
        let j_hi = lr + s;
        for ji in j_lo..=j_hi {
            let j = ji as f64;
            if (j - i_nuc).abs() - 1.0e-9 <= f_tot && f_tot <= j + i_nuc + 1.0e-9 {
                ls_chans.push((s, j));
            }
        }
    }

    let mut u = Mat::<f64>::zeros(fj_chans.len(), ls_chans.len());
    for (r, &(fc, jr)) in fj_chans.iter().enumerate() {
        for (c, &(s, j)) in ls_chans.iter().enumerate() {
            u[(r, c)] = u_jj_to_fj(i_nuc, 0.5, fc, jr, f_tot, j)
                * u_ls_to_jj(0.0, 0.5, 0.5, lr as f64, 0.5, jr, lr as f64, s as f64, j);
        }
    }
    (fj_chans, ls_chans, u)
}

/// Channel listing and `jj -> FJ` frame-transformation matrix `(fj_channels, jj_channels, u_mat)`.
pub type JjToFjFrameTransform = (Vec<(f64, f64)>, Vec<(f64, f64)>, Mat<f64>);

/// Build the exact orthogonal `jj -> FJ` frame transformation matrix `U_{iF, i}` for
/// an `s_{1/2}` ionic core (`j_c = 1/2`) with nuclear spin `i_nuc`, non-penetrating
/// Rydberg orbital angular momentum `lr`, and total angular momentum `f_tot`.
///
/// Appropriate for high-`L` (`L >= 4`, `G, H, I, ...`) where the centrifugal barrier
/// suppresses exchange below spin-orbit coupling (Kuroda et al. arXiv:2507.11487 Secs. V-VI).
///
/// Returns `(fj_channels, jj_channels, u_mat)` where:
/// - `fj_channels` lists `(F_c, j_r)` pairs,
/// - `jj_channels` lists `(j_r, J)` pairs (`J = j_c + j_r`),
/// - `u_mat` satisfies `u_mat^T * u_mat = I` to machine precision (`< 1e-14`).
pub fn u_jj_to_fj_matrix(lr: usize, i_nuc: f64, f_tot: f64) -> JjToFjFrameTransform {
    let mut fj_chans = Vec::new();
    let fc_list = if i_nuc < 1.0e-9 { vec![0.5] } else { vec![i_nuc - 0.5, i_nuc + 0.5] };
    let jr_list = if lr == 0 { vec![0.5] } else { vec![lr as f64 - 0.5, lr as f64 + 0.5] };
    for fc in fc_list {
        for &jr in &jr_list {
            if (fc - jr).abs() - 1.0e-9 <= f_tot && f_tot <= fc + jr + 1.0e-9 {
                fj_chans.push((fc, jr));
            }
        }
    }

    let mut jj_chans = Vec::new();
    for &jr in &jr_list {
        for j in [(jr - 0.5).max(0.0), jr + 0.5] {
            if (j - i_nuc).abs() - 1.0e-9 <= f_tot
                && f_tot <= j + i_nuc + 1.0e-9
                && !jj_chans.iter().any(|&(jr0, j0): &(f64, f64)| {
                    (jr0 - jr).abs() < 1.0e-9 && (j0 - j).abs() < 1.0e-9
                })
            {
                jj_chans.push((jr, j));
            }
        }
    }

    let mut u = Mat::<f64>::zeros(fj_chans.len(), jj_chans.len());
    for (r, &(fc, jr)) in fj_chans.iter().enumerate() {
        for (c, &(jr_c, j)) in jj_chans.iter().enumerate() {
            if (jr - jr_c).abs() < 1.0e-9 {
                u[(r, c)] = u_jj_to_fj(i_nuc, 0.5, fc, jr, f_tot, j);
            }
        }
    }
    (fj_chans, jj_chans, u)
}

/// Reduced electric multipole tensor `<(F_c1, (l1 s) j_r1) F1 || C^(k) || (F_c2, (l2 s) j_r2) F2>`
/// in the `FJ` fragmentation basis for an operator acting solely on the Rydberg electron.
#[allow(clippy::too_many_arguments)]
pub fn ck_fj(
    fc1: f64,
    l1: usize,
    jr1: f64,
    f1: f64,
    fc2: f64,
    l2: usize,
    jr2: f64,
    f2: f64,
    k: usize,
) -> f64 {
    if (fc1 - fc2).abs() > 1.0e-9 {
        return 0.0;
    }
    // Convert the electronic tensor on both legs to the orbital-first FJ convention.
    let cj = coupling_exchange_phase(l1 as f64, 0.5, jr1)
        * coupling_exchange_phase(l2 as f64, 0.5, jr2)
        * ck_j(l1, jr1, l2, jr2, k);
    if cj == 0.0 {
        return 0.0;
    }
    let exp_p = (fc1 + jr2 + f1 + k as f64).round() as i32;
    let sign = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sign * ((2.0 * f1 + 1.0) * (2.0 * f2 + 1.0)).sqrt()
        * wigner6j(jr1, f1, fc1, f2, jr2, k as f64)
        * cj
}

/// Electric multipole matrix element `<(F_c1, l1 j_r1) F1 m1 | C^(k)_q | (F_c2, l2 j_r2) F2 m2>`
/// in the `FJ` basis.
#[allow(clippy::too_many_arguments)]
pub fn angular_ck_fj(
    fc1: f64,
    l1: usize,
    jr1: f64,
    f1: f64,
    m1: f64,
    fc2: f64,
    l2: usize,
    jr2: f64,
    f2: f64,
    m2: f64,
    k: usize,
    q: i32,
) -> f64 {
    let exp_p = (f1 - m1).round() as i32;
    let sign = if exp_p.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sign * wigner3j(f1, k as f64, f2, -m1, q as f64, m2)
        * ck_fj(fc1, l1, jr1, f1, fc2, l2, jr2, f2, k)
}

/// Matrix element `<(F_c1, l1 j_r1) F1 m1 | sin^2(theta) | (F_c2, l2 j_r2) F2 m2>` in the `FJ` basis.
#[allow(clippy::too_many_arguments)]
pub fn angular_sin2_theta_fj(
    fc1: f64,
    l1: usize,
    jr1: f64,
    f1: f64,
    m1: f64,
    fc2: f64,
    l2: usize,
    jr2: f64,
    f2: f64,
    m2: f64,
) -> f64 {
    if (m1 - m2).abs() > 1.0e-9 || (fc1 - fc2).abs() > 1.0e-9 {
        return 0.0;
    }
    let delta =
        if l1 == l2 && (jr1 - jr2).abs() < 1.0e-9 && (f1 - f2).abs() < 1.0e-9 { 1.0 } else { 0.0 };
    let c20 = angular_ck_fj(fc1, l1, jr1, f1, m1, fc2, l2, jr2, f2, m2, 2, 0);
    (2.0 / 3.0) * (delta - c20)
}

// Reduced Rydberg electron moment in the (l_r s_r) j_r order of the frame transform.
fn mu_red_rydberg_fj(lr: usize, jr1: f64, jr2: f64) -> f64 {
    let lf = lr as f64;
    let red_l = if lr > 0 {
        let pl = (lf + 0.5 + jr2 + 1.0).round() as i32;
        let sl = if pl.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        sl * ((2.0 * jr1 + 1.0) * (2.0 * jr2 + 1.0)).sqrt()
            * wigner6j(lf, jr1, 0.5, jr2, lf, 1.0)
            * (lf * (lf + 1.0) * (2.0 * lf + 1.0)).sqrt()
    } else {
        0.0
    };
    let ps = (lf + 0.5 + jr1 + 1.0).round() as i32;
    let ss = if ps.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    let red_s = ss
        * ((2.0 * jr1 + 1.0) * (2.0 * jr2 + 1.0)).sqrt()
        * wigner6j(0.5, jr1, lf, jr2, 0.5, 1.0)
        * (0.5 * 1.5 * 2.0_f64).sqrt();
    red_l + G_S * red_s
}

/// Reduced paramagnetic Lande `g_F` channel matrix element
/// `<(J_c I) F_c1, (l_r s_r) j_r1; F || g_s J_c + l_r + g_s s_r || (J_c I) F_c2, (l_r s_r) j_r2; F> / sqrt(F(F+1)(2F+1))`
/// for an `s_{1/2}` ionic core (`l_c = 0, j_c = 1/2`).
#[allow(clippy::too_many_arguments)]
pub fn g_f_matrix_elem_fj(
    i_nuc: f64,
    jc: f64,
    lr: usize,
    fc1: f64,
    jr1: f64,
    fc2: f64,
    jr2: f64,
    f_tot: f64,
) -> f64 {
    if f_tot <= 0.0 {
        return 0.0;
    }
    let norm = (f_tot * (f_tot + 1.0) * (2.0 * f_tot + 1.0)).sqrt();
    let mut tot = 0.0;

    // 1. Core electronic spin g_s * J_c (diagonal in j_r)
    if (jr1 - jr2).abs() < 1.0e-9 {
        let red_jc = (jc * (jc + 1.0) * (2.0 * jc + 1.0)).sqrt();
        let p_fc = (jc + i_nuc + fc2 + 1.0).round() as i32;
        let s_fc = if p_fc.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let red_fc = s_fc
            * ((2.0 * fc1 + 1.0) * (2.0 * fc2 + 1.0)).sqrt()
            * wigner6j(jc, fc1, i_nuc, fc2, jc, 1.0)
            * red_jc;

        let p_f = (fc1 + jr1 + f_tot + 1.0).round() as i32;
        let s_f = if p_f.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let red_f = s_f * (2.0 * f_tot + 1.0) * wigner6j(fc1, f_tot, jr1, f_tot, fc2, 1.0) * red_fc;
        tot += G_S * red_f;
    }

    // 2. Rydberg electron l_r + g_s * s_r (diagonal in F_c)
    if (fc1 - fc2).abs() < 1.0e-9 {
        let red_jr = mu_red_rydberg_fj(lr, jr1, jr2);

        let pf = (fc1 + jr2 + f_tot + 1.0).round() as i32;
        let sf = if pf.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let red_f = sf * (2.0 * f_tot + 1.0) * wigner6j(jr1, f_tot, fc1, f_tot, jr2, 1.0) * red_jr;
        tot += red_f;
    }

    tot / norm
}

/// Reduced paramagnetic magnetic-moment channel matrix element
/// `<(J_c I) F_c1, (l_r s_r) j_r1; F1 || g_s J_c + l_r + g_s s_r || (J_c I) F_c2, (l_r s_r) j_r2; F2>`
/// in the `FJ` basis (rank-1 spherical tensor, supporting `Delta F = 0, +-1`).
#[allow(clippy::too_many_arguments)]
pub fn mu_red_fj(
    i_nuc: f64,
    jc: f64,
    lr: usize,
    fc1: f64,
    jr1: f64,
    f1: f64,
    fc2: f64,
    jr2: f64,
    f2: f64,
) -> f64 {
    if (f1 - f2).abs() > 1.0 + 1.0e-9 || (f1 + f2) < 1.0 - 1.0e-9 {
        return 0.0;
    }
    let pref_f = ((2.0 * f1 + 1.0) * (2.0 * f2 + 1.0)).sqrt();
    let mut red_tot = 0.0;

    // 1. Core electronic spin g_s * J_c (diagonal in j_r)
    if (jr1 - jr2).abs() < 1.0e-9 {
        let red_jc = (jc * (jc + 1.0) * (2.0 * jc + 1.0)).sqrt();
        let p_fc = (jc + i_nuc + fc2 + 1.0).round() as i32;
        let s_fc = if p_fc.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        let red_fc = s_fc
            * ((2.0 * fc1 + 1.0) * (2.0 * fc2 + 1.0)).sqrt()
            * wigner6j(jc, fc1, i_nuc, fc2, jc, 1.0)
            * red_jc;

        let p_f = (fc1 + jr1 + f2 + 1.0).round() as i32;
        let s_f = if p_f.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        red_tot += G_S * s_f * pref_f * wigner6j(fc1, f1, jr1, f2, fc2, 1.0) * red_fc;
    }

    // 2. Rydberg electron l_r + g_s * s_r (diagonal in F_c)
    if (fc1 - fc2).abs() < 1.0e-9 {
        let red_jr = mu_red_rydberg_fj(lr, jr1, jr2);

        let pf = (fc1 + jr2 + f1 + 1.0).round() as i32;
        let sf = if pf.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
        red_tot += sf * pref_f * wigner6j(jr1, f1, fc1, f2, jr2, 1.0) * red_jr;
    }

    red_tot
}

/// Exact paramagnetic magnetic-moment channel matrix element
/// `<(J_c I) F_c1, (l_r s_r) j_r1; F1 m | g_s J_{c,z} + l_{r,z} + g_s s_{r,z} | (J_c I) F_c2, (l_r s_r) j_r2; F2 m>`
/// in the `FJ` basis (supports `Delta F = 0, +-1` hyperfine Paschen-Back mixing; equals
/// `g_f_matrix_elem_fj(...) * m` when `F1 == F2`).
#[allow(clippy::too_many_arguments)]
pub fn mu_z_matrix_elem_fj(
    i_nuc: f64,
    jc: f64,
    lr: usize,
    fc1: f64,
    jr1: f64,
    f1: f64,
    fc2: f64,
    jr2: f64,
    f2: f64,
    m_f: f64,
) -> f64 {
    if (f1 - f2).abs() > 1.0 + 1.0e-9 || m_f.abs() > f1 + 1.0e-9 || m_f.abs() > f2 + 1.0e-9 {
        return 0.0;
    }
    if (f1 - f2).abs() < 1.0e-9 {
        return g_f_matrix_elem_fj(i_nuc, jc, lr, fc1, jr1, fc2, jr2, f1) * m_f;
    }
    let pm = (f1 - m_f).round() as i32;
    let sm = if pm.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    sm * wigner3j(f1, 1.0, f2, -m_f, 0.0, m_f)
        * mu_red_fj(i_nuc, jc, lr, fc1, jr1, f1, fc2, jr2, f2)
}

#[cfg(test)]
#[path = "unit_tests/angular.rs"]
mod tests;
