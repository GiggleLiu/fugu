//! Two-parameter spherical Fermi nuclear charge distribution, experimental nuclear
//! rms charge radii (Angeli & Marinova 2013), exact nuclear electrostatic potential,
//! and exact spherical density convolution for finite-nucleus QED radiative potentials.

use std::f64::consts::PI;

use crate::constants::A0_M;

/// One femtometer expressed in Bohr radii (`1e-15 m / a0`).
pub const FM_TO_BOHR: f64 = 1.0e-15 / A0_M;

/// Default 90%-10% nuclear skin thickness `t = 2.3 fm` (`a = t / (4 ln 3)`).
pub const DEFAULT_FERMI_SKIN_FM: f64 = 2.3;

/// Spherical nuclear charge model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NuclearModel {
    /// Point-like Coulomb nucleus `-Z / r`.
    Point,
    /// Two-parameter Fermi charge distribution `rho(r) = rho_0 / (1 + exp((r - b) / a))`
    /// normalized so `4 pi int_0^inf r^2 rho(r) dr = Z`.
    Fermi {
        /// Half-density radius `b` in Bohr radii.
        b_bohr: f64,
        /// Surface diffuseness `a` in Bohr radii (`t = 4 a ln 3`).
        a_bohr: f64,
        /// Central charge density `rho_0` in `e / a0^3`.
        rho0: f64,
        /// Charge root-mean-square radius `r_rms` in fm.
        r_rms_fm: f64,
    },
}

/// Experimental nuclear rms charge radius `r_rms` in fm from Angeli & Marinova (2013)
/// (At. Data Nucl. Data Tables 99, 69-95; IAEA NDS published 2013 column),
/// falling back to the standard empirical formula `0.836 A^{1/3} + 0.57 fm` when unlisted.
pub fn default_r_rms_fm(z: u32, mass_number_a: Option<u32>) -> f64 {
    match (z, mass_number_a) {
        (1, None | Some(1)) => 0.8783,
        (2, None | Some(4)) => 1.6755,
        (3, Some(6)) => 2.5890,
        (3, None | Some(7)) => 2.4440,
        (4, None | Some(9)) => 2.5190,
        (11, None | Some(23)) => 2.9936,
        (12, None | Some(24)) => 3.0570,
        (19, Some(40)) => 3.4381,
        (19, Some(41)) => 3.4518,
        (19, None | Some(39)) => 3.4349,
        (20, Some(48)) => 3.4771,
        (20, None | Some(40)) => 3.4776,
        (30, None | Some(64)) => 3.9283,
        (37, Some(85)) => 4.2036,
        (37, None | Some(87)) => 4.1989,
        (38, Some(87)) => 4.2249,
        (38, None | Some(88)) => 4.2240,
        (48, None | Some(114)) => 4.6087,
        (55, None | Some(133)) => 4.8041,
        (56, Some(137)) => 4.8314,
        (56, None | Some(138)) => 4.8378,
        (70, Some(171)) => 5.2906,
        (70, Some(173)) => 5.3046,
        (70, None | Some(174)) => 5.3108,
        (79, None | Some(197)) => 5.4371,
        (80, None | Some(200)) => 5.4551,
        (87, Some(210)) => 5.5818,
        (87, Some(212)) => 5.5915,
        (87, Some(221)) => 5.6790,
        (87, None | Some(223)) => 5.6951,
        (88, None | Some(226)) => 5.7211,
        (92, None | Some(238)) => 5.8571,
        _ => {
            let a = mass_number_a.unwrap_or_else(|| default_mass_number(z)) as f64;
            0.836 * a.cbrt() + 0.57
        }
    }
}

/// Published 1-sigma experimental uncertainty on `r_rms` in fm from Angeli & Marinova (2013)
/// for isotopes tabulated in [`default_r_rms_fm`], or `None` when using the empirical fallback.
pub fn default_r_rms_unc_fm(z: u32, mass_number_a: Option<u32>) -> Option<f64> {
    match (z, mass_number_a) {
        (1, None | Some(1)) => Some(0.0086),
        (2, None | Some(4)) => Some(0.0028),
        (3, Some(6)) => Some(0.0390),
        (3, None | Some(7)) => Some(0.0420),
        (4, None | Some(9)) => Some(0.0120),
        (11, None | Some(23)) => Some(0.0021),
        (12, None | Some(24)) => Some(0.0016),
        (19, Some(40)) => Some(0.0028),
        (19, Some(41)) => Some(0.0055),
        (19, None | Some(39)) => Some(0.0019),
        (20, Some(48)) => Some(0.0020),
        (20, None | Some(40)) => Some(0.0019),
        (30, None | Some(64)) => Some(0.0015),
        (37, Some(85)) => Some(0.0024),
        (37, None | Some(87)) => Some(0.0021),
        (38, Some(87)) => Some(0.0019),
        (38, None | Some(88)) => Some(0.0018),
        (48, None | Some(114)) => Some(0.0023),
        (55, None | Some(133)) => Some(0.0046),
        (56, Some(137)) => Some(0.0047),
        (56, None | Some(138)) => Some(0.0046),
        (70, Some(171)) => Some(0.0057),
        (70, Some(173)) => Some(0.0059),
        (70, None | Some(174)) => Some(0.0060),
        (79, None | Some(197)) => Some(0.0038),
        (80, None | Some(200)) => Some(0.0031),
        (87, Some(210)) => Some(0.0176),
        (87, Some(212)) => Some(0.0177),
        (87, Some(221)) => Some(0.0177),
        (87, None | Some(223)) => Some(0.0178),
        (88, None | Some(226)) => Some(0.0288),
        (92, None | Some(238)) => Some(0.0033),
        _ => None,
    }
}

/// Standard dominant isotope mass number `A` for nuclear charge radius defaults.
pub fn default_mass_number(z: u32) -> u32 {
    match z {
        1 => 1,
        2 => 4,
        3 => 7,
        4 => 9,
        11 => 23,
        12 => 24,
        19 => 39,
        20 => 40,
        30 => 64,
        37 => 87,
        38 => 88,
        48 => 114,
        55 => 133,
        56 => 138,
        70 => 174,
        79 => 197,
        80 => 200,
        87 => 223,
        88 => 226,
        92 => 238,
        _ => (2.0 * (z as f64) + 0.015 * (z as f64).powf(5.0 / 3.0)).round() as u32,
    }
}

/// General `n`-point Gauss-Legendre nodes and weights on `[-1, 1]` computed dynamically to full `f64` precision.
pub fn gauss_legendre_nodes_weights(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut x = vec![0.0; n];
    let mut w = vec![0.0; n];
    let m = n.div_ceil(2);
    let nf = n as f64;
    for i in 0..m {
        let mut z = (PI * ((i as f64) + 0.75) / (nf + 0.5)).cos();
        let mut pp = 0.0;
        for _ in 0..40 {
            let mut p1 = 1.0;
            let mut p2 = 0.0;
            for j in 1..=n {
                let jf = j as f64;
                let p3 = p2;
                p2 = p1;
                p1 = ((2.0 * jf - 1.0) * z * p2 - (jf - 1.0) * p3) / jf;
            }
            pp = nf * (z * p1 - p2) / (z * z - 1.0);
            let dz = p1 / pp;
            z -= dz;
            if dz.abs() < 1.0e-15 {
                break;
            }
        }
        x[i] = -z;
        x[n - 1 - i] = z;
        let wi = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wi;
        w[n - 1 - i] = wi;
    }
    (x, w)
}

#[inline]
fn fermi_profile(r: f64, b: f64, a: f64) -> f64 {
    let u = (r - b) / a;
    if u > 60.0 {
        0.0
    } else if u < -60.0 {
        1.0
    } else {
        1.0 / (1.0 + u.exp())
    }
}

/// Compute `I_k = int_0^r_cut r^k / (1 + exp((r - b)/a)) dr` accurately on two panels
/// splitting right at the half-density radius `b` (or at `a` when `b <= 0`).
fn fermi_moment_integral(b: f64, a: f64, k: i32, gl_x: &[f64], gl_w: &[f64]) -> f64 {
    let r_cut = b.max(0.0) + 28.0 * a;
    let r_mid = if b > 0.5 * a { b } else { 2.0 * a };
    let panels = [(0.0, r_mid), (r_mid, r_cut)];
    let mut acc = 0.0;
    for (lo, hi) in panels {
        let half = 0.5 * (hi - lo);
        let mid = 0.5 * (hi + lo);
        for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
            let r = mid + half * xi;
            let f = fermi_profile(r, b, a);
            acc += half * wi * r.powi(k) * f;
        }
    }
    acc
}

impl NuclearModel {
    /// Construct a two-parameter Fermi nucleus matching charge `z`, `r_rms_fm`, and
    /// diffuseness `a_fm` (usually `2.3 / (4 ln 3) = 0.52338755 fm`, or `0.50 fm` for Kozhedub 2008).
    pub fn fermi_with_diffuseness(z: u32, r_rms_fm: f64, a_fm: f64) -> Self {
        let a_bohr = a_fm * FM_TO_BOHR;
        let r_rms_bohr = r_rms_fm * FM_TO_BOHR;
        let target_r2 = r_rms_bohr * r_rms_bohr;
        let (gl_x, gl_w) = gauss_legendre_nodes_weights(48);

        let eval_r2 = |b: f64| -> f64 {
            let i2 = fermi_moment_integral(b, a_bohr, 2, &gl_x, &gl_w);
            let i4 = fermi_moment_integral(b, a_bohr, 4, &gl_x, &gl_w);
            i4 / i2
        };

        // For light nuclei where `r_rms` is small relative to `t = 2.3 fm`, scale diffuseness gently
        // only if `b = 0` already exceeds `r_rms^2`.
        let mut a_eff = a_bohr;
        if eval_r2(0.0) > target_r2 {
            // Exact limit for b = 0: <r^2> = 12 * (7/8 zeta(5) / (3/4 zeta(3))) * a^2 = 12.143... a^2
            a_eff = 0.22 * r_rms_bohr;
        }

        let eval_r2_eff = |b: f64| -> f64 {
            let i2 = fermi_moment_integral(b, a_eff, 2, &gl_x, &gl_w);
            let i4 = fermi_moment_integral(b, a_eff, 4, &gl_x, &gl_w);
            i4 / i2
        };

        let mut lo = 0.0_f64;
        assert!(
            r_rms_fm.is_finite() && r_rms_fm > 0.0,
            "nuclear r_rms_fm must be positive and finite, got {r_rms_fm}"
        );
        let mut hi = 2.0 * r_rms_bohr;
        while eval_r2_eff(hi) < target_r2 {
            hi *= 1.5;
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            if eval_r2_eff(mid) < target_r2 {
                lo = mid;
            } else {
                hi = mid;
            }
            if (hi - lo) <= 1.0e-15 * r_rms_bohr.max(1.0e-12) {
                break;
            }
        }
        let b_bohr = 0.5 * (lo + hi);
        let i2 = fermi_moment_integral(b_bohr, a_eff, 2, &gl_x, &gl_w);
        let rho0 = (z as f64) / (4.0 * PI * i2);
        let r_rms_out = eval_r2_eff(b_bohr).sqrt() / FM_TO_BOHR;

        NuclearModel::Fermi { b_bohr, a_bohr: a_eff, rho0, r_rms_fm: r_rms_out }
    }

    /// Construct a Fermi nucleus from explicit `(b_fm, a_fm)` parameters (e.g. Kozhedub et al. 2008).
    pub fn fermi_explicit(z: u32, b_fm: f64, a_fm: f64) -> Self {
        let b_bohr = b_fm * FM_TO_BOHR;
        let a_bohr = a_fm * FM_TO_BOHR;
        let (gl_x, gl_w) = gauss_legendre_nodes_weights(48);
        let i2 = fermi_moment_integral(b_bohr, a_bohr, 2, &gl_x, &gl_w);
        let i4 = fermi_moment_integral(b_bohr, a_bohr, 4, &gl_x, &gl_w);
        let rho0 = (z as f64) / (4.0 * PI * i2);
        let r_rms_fm = (i4 / i2).sqrt() / FM_TO_BOHR;
        NuclearModel::Fermi { b_bohr, a_bohr, rho0, r_rms_fm }
    }

    /// Standard two-parameter Fermi nucleus using Angeli & Marinova (2013) `r_rms` and `t = 2.3 fm`.
    pub fn standard_fermi(z: u32, mass_number_a: Option<u32>) -> Self {
        let r_rms_fm = default_r_rms_fm(z, mass_number_a);
        let a_fm = DEFAULT_FERMI_SKIN_FM / (4.0 * 3.0_f64.ln());
        Self::fermi_with_diffuseness(z, r_rms_fm, a_fm)
    }

    /// Nuclear charge density `rho(r)` in `e / a0^3` (`4 pi int r^2 rho dr = Z`).
    #[inline]
    pub fn rho(&self, r: f64) -> f64 {
        match *self {
            NuclearModel::Point => 0.0,
            NuclearModel::Fermi { b_bohr, a_bohr, rho0, .. } => {
                rho0 * fermi_profile(r, b_bohr, a_bohr)
            }
        }
    }

    /// Characteristic nuclear radius scale in Bohr radii (used for radial knot placement).
    pub fn radius_scale_bohr(&self) -> f64 {
        match *self {
            NuclearModel::Point => 1.0e-5,
            NuclearModel::Fermi { b_bohr, a_bohr, .. } => b_bohr.max(2.0 * a_bohr),
        }
    }

    /// Outer cutoff radius beyond which `rho(r) < 1e-16 * rho_0`.
    pub fn support_cutoff_bohr(&self) -> f64 {
        match *self {
            NuclearModel::Point => 0.0,
            NuclearModel::Fermi { b_bohr, a_bohr, .. } => b_bohr + 36.0 * a_bohr,
        }
    }

    /// Exact electron potential energy `V_N(r)` in Hartrees:
    /// `V_N(r) = -4 pi [ (1/r) int_0^r s^2 rho(s) ds + int_r^inf s rho(s) ds ]`.
    /// For `r = 0`, evaluates the finite limit `-4 pi int_0^inf s rho(s) ds`.
    pub fn potential_au(&self, z: u32, r: f64) -> f64 {
        match *self {
            NuclearModel::Point => -(z as f64) / r,
            NuclearModel::Fermi { b_bohr, a_bohr, rho0, .. } => {
                let r_cut = b_bohr + 36.0 * a_bohr;
                if r >= r_cut {
                    return -(z as f64) / r;
                }
                let (gl_x, gl_w) = gauss_legendre_nodes_weights(32);
                let mut inner_s2 = 0.0;
                let mut outer_s1 = 0.0;

                // Split [0, r] and [r, r_cut] cleanly, also splitting at b_bohr if inside
                let mut add_inner = |lo: f64, hi: f64| {
                    if hi <= lo {
                        return;
                    }
                    let half = 0.5 * (hi - lo);
                    let mid = 0.5 * (hi + lo);
                    for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                        let s = mid + half * xi;
                        inner_s2 += half * wi * s * s * fermi_profile(s, b_bohr, a_bohr);
                    }
                };
                let mut add_outer = |lo: f64, hi: f64| {
                    if hi <= lo {
                        return;
                    }
                    let half = 0.5 * (hi - lo);
                    let mid = 0.5 * (hi + lo);
                    for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                        let s = mid + half * xi;
                        outer_s1 += half * wi * s * fermi_profile(s, b_bohr, a_bohr);
                    }
                };

                if r > 0.0 {
                    if b_bohr > 0.0 && b_bohr < r {
                        add_inner(0.0, b_bohr);
                        add_inner(b_bohr, r);
                    } else {
                        add_inner(0.0, r);
                    }
                }
                if b_bohr > r && b_bohr < r_cut {
                    add_outer(r, b_bohr);
                    add_outer(b_bohr, r_cut);
                } else {
                    add_outer(r, r_cut);
                }

                let inner_term = if r > 0.0 { inner_s2 / r } else { 0.0 };
                -4.0 * PI * rho0 * (inner_term + outer_s1)
            }
        }
    }

    /// Evaluate `V_N(r)` across an arbitrary array of sorted radial points in one pass.
    pub fn potential_on_grid(&self, z: u32, r_grid: &[f64]) -> Vec<f64> {
        r_grid.iter().map(|&r| self.potential_au(z, r)).collect()
    }

    /// Exact spherical convolution of a point-source scalar kernel `v_point(u)` with the
    /// nuclear charge density `rho(s)` normalized to `Z`:
    ///
    /// `F[v](r) = (2 pi / (Z r)) int_0^r_cut s rho(s) [ int_{|r-s|}^{r+s} u v_point(u) du ] ds`
    ///
    /// For `r = 0`, returns `(4 pi / Z) int_0^r_cut s^2 rho(s) v_point(s) ds`.
    /// For `NuclearModel::Point`, returns `v_point(r)` directly.
    pub fn convolve_scalar<F>(&self, z: u32, r: f64, v_point: F) -> f64
    where
        F: Fn(f64) -> f64,
    {
        let NuclearModel::Fermi { b_bohr, a_bohr, rho0, .. } = *self else {
            return v_point(r);
        };
        let r_cut = b_bohr + 28.0 * a_bohr;
        let zf = z as f64;
        // Far outside the nucleus (`r >> r_cut`), if the kernel varies smoothly across the nucleus
        // wait: QED kernels decay exponentially on the Compton scale `alpha/2 ~ 3.6e-3 a0`, which
        // can be comparable to `r_cut` at high Z, so only shortcut when `r > r_cut + 20 * 0.004`
        // AND even better, evaluate exact 2D quadrature whenever `r < 20.0 * r_cut`!
        if r == 0.0 {
            let (gl_x, gl_w) = gauss_legendre_nodes_weights(32);
            let mut acc = 0.0;
            let panels = if b_bohr > 0.0 {
                vec![(0.0, b_bohr), (b_bohr, r_cut)]
            } else {
                vec![(0.0, r_cut)]
            };
            for (lo, hi) in panels {
                let half = 0.5 * (hi - lo);
                let mid = 0.5 * (hi + lo);
                for (&xi, &wi) in gl_x.iter().zip(gl_w.iter()) {
                    let s = mid + half * xi;
                    acc += half * wi * s * s * fermi_profile(s, b_bohr, a_bohr) * v_point(s);
                }
            }
            return (4.0 * PI * rho0 / zf) * acc;
        }

        // Split outer s-integral at b_bohr, b_bohr + 6*a_bohr, and at r (if r < r_cut) so |r - s|
        // and the Fermi skin knee have zero quadrature degradation
        let mut s_breaks = vec![0.0, r_cut];
        if b_bohr > 0.0 && b_bohr < r_cut {
            s_breaks.push(b_bohr);
        }
        let skin_knee = b_bohr + 6.0 * a_bohr;
        if skin_knee < r_cut {
            s_breaks.push(skin_knee);
        }
        if r > 0.0 && r < r_cut {
            s_breaks.push(r);
        }
        s_breaks.sort_by(|a, b| a.total_cmp(b));
        s_breaks.dedup_by(|a, b| (*a - *b).abs() < 1.0e-15 * r_cut.max(1.0));

        let (sx, sw) = gauss_legendre_nodes_weights(28);
        let (ux, uw) = gauss_legendre_nodes_weights(20);

        let mut total = 0.0;
        for win in s_breaks.windows(2) {
            let s_lo = win[0];
            let s_hi = win[1];
            if s_hi <= s_lo {
                continue;
            }
            let s_half = 0.5 * (s_hi - s_lo);
            let s_mid = 0.5 * (s_hi + s_lo);
            for (&xi_s, &wi_s) in sx.iter().zip(sw.iter()) {
                let s = s_mid + s_half * xi_s;
                let prof = fermi_profile(s, b_bohr, a_bohr);
                if prof < 1.0e-16 {
                    continue;
                }
                let u_lo = (r - s).abs();
                let u_hi = r + s;
                let u_half = 0.5 * (u_hi - u_lo);
                let u_mid = 0.5 * (u_hi + u_lo);
                let mut inner = 0.0;
                for (&xi_u, &wi_u) in ux.iter().zip(uw.iter()) {
                    let u = u_mid + u_half * xi_u;
                    inner += u_half * wi_u * u * v_point(u);
                }
                total += s_half * wi_s * s * prof * inner;
            }
        }
        (2.0 * PI * rho0 / (zf * r)) * total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kozhedub_u238_fermi_parameters_and_potential_match_exact_limits() {
        // Kozhedub et al. (2008) spherical 238U: r_rms = 5.8569 fm, a = 0.50 fm => b = 7.1704 fm
        let nuc = NuclearModel::fermi_with_diffuseness(92, 5.8569, 0.50);
        let NuclearModel::Fermi { b_bohr, r_rms_fm, .. } = nuc else {
            panic!("expected Fermi");
        };
        let b_fm = b_bohr / FM_TO_BOHR;
        assert!(
            (b_fm - 7.1704).abs() < 2.0e-3,
            "238U Fermi half-density radius b = {b_fm:.5} fm (expected ~7.1704 fm)"
        );
        assert!((r_rms_fm - 5.8569).abs() < 1.0e-6);

        // Far outside nucleus: r * V_N(r) -> -Z
        let r_far = 1.0e-2;
        let rv_far = r_far * nuc.potential_au(92, r_far);
        assert!((rv_far + 92.0).abs() < 1.0e-11, "r*V_N(r_far) = {rv_far}");

        // Convolution of -Z/u reproduces V_N(r) identically
        for &r_test in &[0.0, 0.5 * b_bohr, b_bohr, 2.0 * b_bohr, 1.0e-3] {
            let v_direct = nuc.potential_au(92, r_test);
            let v_conv = nuc.convolve_scalar(92, r_test, |u| -92.0 / u);
            let rel = (v_direct - v_conv).abs() / v_direct.abs();
            assert!(
                rel < 1.0e-10,
                "convolution mismatch at r={r_test:.3e}: direct={v_direct:.12e} conv={v_conv:.12e} rel={rel:.2e}"
            );
        }
    }

    #[test]
    fn nucleus_point_light_fallback_explicit_and_unlisted_isotopes() {
        // Point nucleus exact -Z/r
        assert!((NuclearModel::Point.potential_au(19, 0.25) + 76.0).abs() < 1.0e-14);

        // Light nucleus (1H, r_rms = 0.8783 fm < default t = 2.3 fm) triggers small-a fallback cleanly
        let h1 = NuclearModel::standard_fermi(1, Some(1));
        let NuclearModel::Fermi { r_rms_fm, a_bohr, .. } = h1 else {
            panic!("expected Fermi");
        };
        assert!((r_rms_fm - 0.8783).abs() < 1.0e-4, "1H r_rms={r_rms_fm}");
        assert!(a_bohr > 0.0 && h1.potential_au(1, 0.0) < 0.0);

        // Explicit (b_fm, a_fm) constructor recovers Kozhedub U-238 r_rms
        let u_exp = NuclearModel::fermi_explicit(92, 7.1704, 0.50);
        let NuclearModel::Fermi { r_rms_fm: r_u, .. } = u_exp else {
            panic!("expected Fermi");
        };
        assert!((r_u - 5.8569).abs() < 2.0e-3, "explicit U-238 r_rms={r_u}");

        // Tabulated dominant & reference isotopes vs explicit unlisted isotope fallback (135Cs)
        assert!((default_r_rms_fm(20, Some(40)) - 3.4776).abs() < 1.0e-12);
        assert!((default_r_rms_fm(20, Some(48)) - 3.4771).abs() < 1.0e-12);
        assert!((default_r_rms_fm(80, Some(200)) - 5.4551).abs() < 1.0e-12);
        assert!((default_r_rms_fm(87, Some(212)) - 5.5915).abs() < 1.0e-12);
        assert!((default_r_rms_fm(87, Some(223)) - 5.6951).abs() < 1.0e-12);
        assert!((default_r_rms_fm(88, Some(226)) - 5.7211).abs() < 1.0e-12);
        assert_eq!(default_r_rms_unc_fm(20, Some(48)), Some(0.0020));
        assert_eq!(default_r_rms_unc_fm(87, Some(212)), Some(0.0177));
        assert_eq!(default_r_rms_unc_fm(87, Some(223)), Some(0.0178));
        assert_eq!(default_r_rms_unc_fm(88, Some(226)), Some(0.0288));
        assert_eq!(default_r_rms_unc_fm(55, Some(135)), None);
        let cs135 = default_r_rms_fm(55, Some(135));
        let cs135_expected = 0.836 * 135.0_f64.cbrt() + 0.57;
        assert!((cs135 - cs135_expected).abs() < 1.0e-12);
    }
}
