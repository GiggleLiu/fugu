//! Flambaum-Ginges (PRA 72, 052115, 2005) and Ginges-Berengut (PRA 93, 052509, 2016)
//! QED radiative potential for heavy relativistic atoms:
//! - Uehling vacuum polarization `V_Ueh`
//! - Wichmann-Kroll vacuum polarization `V_WK`
//! - Magnetic self-energy form factor `V_mag` (off-diagonal Dirac matrix `[[0, 1], [1, 0]]`)
//! - High-frequency electric self-energy `V_high`
//! - Low-frequency electric self-energy `V_low`
//!
//! All potentials are electron potential energies in Hartree atomic units (`E_h`) added directly
//! to the four-component Dirac Hamiltonian `h_kappa`.

use std::f64::consts::PI;

use crate::par::*;
use colmat::Mat;

use crate::constants::{ALPHA_FS, C_AU};
use crate::dcb::bspline::{BSplineGrid, DkbChannelBasis};
use crate::dcb::nucleus::{gauss_legendre_nodes_weights, NuclearModel};

/// Version of the Flambaum-Ginges electric self-energy fit parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum QedModel {
    /// Original Flambaum & Ginges, PRA 72, 052115 (2005).
    FlambaumGinges2005,
    /// Updated Ginges & Berengut, PRA 93, 052509 (2016) (`l`-dependent electric `A_l` and
    /// `V_elec = 0` for `l > 2`).
    GingesBerengut2016,
}

/// Switches selecting individual QED radiative potential components.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct QedConfig {
    pub model: QedModel,
    pub uehling: bool,
    pub wichmann_kroll: bool,
    pub magnetic: bool,
    pub electric_high: bool,
    pub electric_low: bool,
    /// Convolve point-source kernels with the finite nuclear density `rho(r)` when `NuclearModel::Fermi`.
    pub finite_nucleus_convolution: bool,
}

impl Default for QedConfig {
    fn default() -> Self {
        Self {
            model: QedModel::FlambaumGinges2005,
            uehling: true,
            wichmann_kroll: true,
            magnetic: true,
            electric_high: true,
            electric_low: true,
            finite_nucleus_convolution: true,
        }
    }
}

impl QedConfig {
    /// All QED terms disabled.
    pub fn none() -> Self {
        Self {
            model: QedModel::FlambaumGinges2005,
            uehling: false,
            wichmann_kroll: false,
            magnetic: false,
            electric_high: false,
            electric_low: false,
            finite_nucleus_convolution: false,
        }
    }

    /// Uehling vacuum polarization only (for isolated Uehling benchmarks).
    pub fn uehling_only(finite_nuc: bool) -> Self {
        Self {
            uehling: true,
            wichmann_kroll: false,
            magnetic: false,
            electric_high: false,
            electric_low: false,
            finite_nucleus_convolution: finite_nuc,
            ..Self::default()
        }
    }

    /// Self-energy only (`V_mag + V_high + V_low`) under the requested model version.
    pub fn self_energy_only(model: QedModel, finite_nuc: bool) -> Self {
        Self {
            model,
            uehling: false,
            wichmann_kroll: false,
            magnetic: true,
            electric_high: true,
            electric_low: true,
            finite_nucleus_convolution: finite_nuc,
        }
    }

    /// True if any radiative component is enabled.
    pub fn any_enabled(&self) -> bool {
        self.uehling
            || self.wichmann_kroll
            || self.magnetic
            || self.electric_high
            || self.electric_low
    }
}

/// Flambaum-Ginges `A(Z)` high-frequency electric scaling coefficient.
pub fn fg_a_coeff(z: u32, l: usize, model: QedModel) -> f64 {
    let x = ((z as f64) - 80.0) * ALPHA_FS;
    let a_sp = 1.071 - 1.976 * x * x - 2.128 * x.powi(3) + 0.169 * x.powi(4);
    match model {
        QedModel::FlambaumGinges2005 => a_sp,
        QedModel::GingesBerengut2016 => match l {
            // Ginges & Berengut (2016) PRA 93, 052509 [arXiv:1603.09116] Eq. (7):
            // A_l(Z) = a_sp for l = 0, 1; A_d(Z) = 0 for l = 2; 0 for l > 2.
            0 | 1 => a_sp,
            _ => 0.0,
        },
    }
}

/// Flambaum-Ginges `B(Z)` low-frequency electric scaling coefficient.
pub fn fg_b_coeff(z: u32, l: usize, model: QedModel) -> f64 {
    let za = (z as f64) * ALPHA_FS;
    let b_sp = 0.074 + 0.35 * za;
    match model {
        QedModel::FlambaumGinges2005 => b_sp,
        QedModel::GingesBerengut2016 => match l {
            // Ginges & Berengut (2016) PRA 93, 052509 [arXiv:1603.09116] Eq. (7):
            // B_l(Z) = 0.074 + 0.35*Z*alpha (l=0,1); 0.056 + 0.050*Z*alpha + 0.195*(Z*alpha)^2 (l=2).
            0 | 1 => b_sp,
            2 => 0.056 + 0.050 * za + 0.195 * za * za,
            _ => 0.0,
        },
    }
}

/// Point-source Uehling vacuum polarization potential `V_U(r)` in Hartrees:
/// `V_U(r) = -(2 alpha Z / (3 pi r)) int_1^inf exp(-2 c r t) (sqrt(t^2 - 1) / t^2) (1 + 1/(2 t^2)) dt`.
pub fn uehling_point_au(z: u32, r: f64) -> f64 {
    let lambda = 2.0 * C_AU * r;
    if lambda > 700.0 {
        return 0.0;
    }
    let u_max = (700.0 / lambda.max(1.0e-12)).max(2.0).acosh().min(18.0);
    // Split at u_mid where exponent grows noticeably for accurate quadrature across all r
    let u_mid = (1.0 + 4.0 / lambda.max(1.0e-3)).acosh().min(0.5 * u_max).max(0.2);
    let panels = [(0.0, u_mid), (u_mid, u_max)];
    let (gx, gw) = gauss_legendre_nodes_weights(24);
    let mut integral = 0.0;
    for (lo, hi) in panels {
        if hi <= lo {
            continue;
        }
        let half = 0.5 * (hi - lo);
        let mid = 0.5 * (hi + lo);
        for (&xi, &wi) in gx.iter().zip(gw.iter()) {
            let u = mid + half * xi;
            let ch = u.cosh();
            let sh = u.sinh();
            let arg = -lambda * ch;
            if arg < -700.0 {
                continue;
            }
            let inv_ch2 = 1.0 / (ch * ch);
            let f = arg.exp() * (sh * sh) * inv_ch2 * (1.0 + 0.5 * inv_ch2);
            integral += half * wi * f;
        }
    }
    -(2.0 * ALPHA_FS * (z as f64) / (3.0 * PI * r)) * integral
}

/// Point-source Wichmann-Kroll potential `V_WK^{FG}(r)` in Hartrees (including the fitted `2/3` factor).
pub fn wichmann_kroll_point_au(z: u32, r: f64) -> f64 {
    let za = (z as f64) * ALPHA_FS;
    let x = 1.62 * r * C_AU;
    let denom = 1.0 + x.powi(4);
    (2.0 / 3.0) * (2.0 * ALPHA_FS * (z as f64) / (3.0 * PI * r)) * (0.092 * za * za / denom)
}

/// Point-source high-frequency electric self-energy `V_high(r)` in Hartrees:
/// `V_high(r) = +(alpha Z A / (pi (r + r_A))) int_1^inf exp(-2 c r t) h(t) / sqrt(t^2 - 1) dt`.
pub fn electric_high_point_au(z: u32, a_coeff: f64, r: f64) -> f64 {
    if a_coeff == 0.0 {
        return 0.0;
    }
    let lambda = 2.0 * C_AU * r;
    if lambda > 700.0 {
        return 0.0;
    }
    let za = (z as f64) * ALPHA_FS;
    let r_a = 0.07 * (z as f64) * (z as f64) * ALPHA_FS.powi(3);
    let log_z_term = 4.0 * (1.0 / za + 0.5).ln();

    // Under t = cosh(u), dt / sqrt(t^2 - 1) = du, and ln(t^2 - 1) = 2 ln(sinh(u)).
    // On [0, u1], substitute u = s^2 (du = 2 s ds) so s * ln(sinh(s^2)) is smooth at s = 0.
    let u_max = (700.0 / lambda.max(1.0e-12)).max(2.0).acosh().min(18.0);
    let u1 = (1.0 + 3.0 / lambda.max(1.0e-3)).acosh().min(0.4 * u_max).clamp(0.15, 1.5);
    let (gx, gw) = gauss_legendre_nodes_weights(28);

    let eval_h = |u: f64| -> f64 {
        let ch = u.cosh();
        let sh = u.sinh();
        let inv_ch2 = 1.0 / (ch * ch);
        let ln_t2m1 = 2.0 * sh.ln();
        (1.0 - 0.5 * inv_ch2) * (ln_t2m1 + log_z_term) - 1.5 + inv_ch2
    };

    let mut integral = 0.0;
    // Panel 1: u in [0, u1] via s = sqrt(u) in [0, sqrt(u1)]
    let s1 = u1.sqrt();
    let half_s = 0.5 * s1;
    let mid_s = 0.5 * s1;
    for (&xi, &wi) in gx.iter().zip(gw.iter()) {
        let s = mid_s + half_s * xi;
        let u = s * s;
        let arg = -lambda * u.cosh();
        if arg < -700.0 {
            continue;
        }
        integral += half_s * wi * (2.0 * s) * arg.exp() * eval_h(u);
    }

    // Panel 2: u in [u1, u_max]
    if u_max > u1 {
        let half_u = 0.5 * (u_max - u1);
        let mid_u = 0.5 * (u_max + u1);
        for (&xi, &wi) in gx.iter().zip(gw.iter()) {
            let u = mid_u + half_u * xi;
            let arg = -lambda * u.cosh();
            if arg < -700.0 {
                continue;
            }
            integral += half_u * wi * arg.exp() * eval_h(u);
        }
    }

    (ALPHA_FS * (z as f64) * a_coeff / (PI * (r + r_a))) * integral
}

/// Point-source low-frequency electric self-energy `V_low(r) = +B Z^4 alpha^3 exp(-Z r)` in Hartrees.
pub fn electric_low_point_au(z: u32, b_coeff: f64, r: f64) -> f64 {
    if b_coeff == 0.0 {
        return 0.0;
    }
    let zf = z as f64;
    let arg = -zf * r;
    if arg < -700.0 {
        return 0.0;
    }
    b_coeff * zf.powi(4) * ALPHA_FS.powi(3) * arg.exp()
}

/// Point-source magnetic scalar helper `M(r) = (Z / r) [1 - int_1^inf exp(-2 c r t)/(t^2 sqrt(t^2-1)) dt]`
/// and its exact radial derivative `M'(r)`.
///
/// Using `t = cosh(u)`, `int_0^inf du / cosh^2(u) = 1`, so
/// `M(r) = (Z / r) int_0^inf (-expm1(-2 c r cosh u)) / cosh^2(u) du` (cancellation-free as `r -> 0`).
pub fn magnetic_m_and_dm_point(z: u32, r: f64) -> (f64, f64) {
    let zf = z as f64;
    let lambda = 2.0 * C_AU * r;
    if lambda > 700.0 {
        return (zf / r, -zf / (r * r));
    }
    let (gx, gw) = gauss_legendre_nodes_weights(32);
    // Split u in [0, 22] at u_mid = 2.0 so both small-u and tail are resolved to 1e-15
    let panels = [(0.0, 2.0), (2.0, 10.0), (10.0, 24.0)];
    let mut i_m = 0.0;
    let mut i_dm = 0.0;
    for (lo, hi) in panels {
        let half = 0.5 * (hi - lo);
        let mid = 0.5 * (hi + lo);
        for (&xi, &wi) in gx.iter().zip(gw.iter()) {
            let u = mid + half * xi;
            let ch = u.cosh();
            let arg = -lambda * ch;
            let one_minus_e = if arg < -700.0 { 1.0 } else { -arg.exp_m1() };
            let e_val = if arg < -700.0 { 0.0 } else { arg.exp() };
            i_m += half * wi * one_minus_e / (ch * ch);
            i_dm += half * wi * e_val / ch;
        }
    }
    let m_val = (zf / r) * i_m;
    let dm_val = -m_val / r + (2.0 * C_AU * zf / r) * i_dm;
    (m_val, dm_val)
}

/// Radial off-diagonal magnetic self-energy factor `v_mag(r) = (alpha^2 / (4 pi)) M'(r)` in Hartrees,
/// entering the radial Dirac Hamiltonian as `v_mag(r) * [[0, 1], [1, 0]]`.
pub fn magnetic_v_offdiag_au(z: u32, nuclear: NuclearModel, finite_conv: bool, r: f64) -> f64 {
    let dm_dr = if finite_conv && matches!(nuclear, NuclearModel::Fermi { .. }) {
        let r_cut = nuclear.support_cutoff_bohr();
        // Far outside the nucleus where M(r) -> Z/r - exponential tail, convolution reduces smoothly
        // to the point-source derivative once r > 15 * r_cut and 2 c (r - r_cut) > 35.
        if r > 15.0 * r_cut && 2.0 * C_AU * (r - r_cut) > 35.0 {
            magnetic_m_and_dm_point(z, r).1
        } else {
            // Exact central 4-point derivative of convolved F[M](r)
            let h = (1.0e-3 * r).max(1.0e-3 * nuclear.radius_scale_bohr()).min(0.2 * r);
            let f_m = |rp: f64| nuclear.convolve_scalar(z, rp, |u| magnetic_m_and_dm_point(z, u).0);
            if r > 2.5 * h {
                (f_m(r - 2.0 * h) - 8.0 * f_m(r - h) + 8.0 * f_m(r + h) - f_m(r + 2.0 * h))
                    / (12.0 * h)
            } else {
                // Near r -> 0, F[M](r) is even in r so M'(r) = (F[M](r+h) - F[M](|r-h|)) / (2 h)
                (f_m(r + h) - f_m((r - h).abs())) / (2.0 * h)
            }
        }
    } else {
        magnetic_m_and_dm_point(z, r).1
    };
    (ALPHA_FS * ALPHA_FS / (4.0 * PI)) * dm_dr
}

/// Precomputed radiative potential arrays on a `BSplineGrid` for fast assembly across all channels.
#[derive(Debug, Clone)]
pub struct QedPotentialsOnGrid {
    pub z: u32,
    pub cfg: QedConfig,
    /// `l`-independent scalar terms (`V_Ueh + V_WK`).
    pub v_vp_scalar: Vec<f64>,
    /// `l`-independent magnetic off-diagonal term `alpha^2 M'(r) / (4 pi)`.
    pub v_mag_offdiag: Vec<f64>,
    /// Point/convolved unit-coefficient `V_high` (multiplied by `fg_a_coeff(z, l, model)` per channel).
    pub v_high_unit: Vec<f64>,
    /// Point/convolved unit-coefficient `V_low` (multiplied by `fg_b_coeff(z, l, model)` per channel).
    pub v_low_unit: Vec<f64>,
}

/// Exact spherical Fermi convolution of a Yukawa-type kernel `v(u) = int w(t) exp(-2 c u t) / u dt`
/// reduces the inner `u`-integral analytically to `(exp(-lambda |r-s|) - exp(-lambda (r+s))) / lambda`.
/// Here we also provide a fast 1D-tabulated spherical convolution for arbitrary `v_point(u)` so
/// evaluating finite-nucleus QED across hundreds of grid points takes milliseconds instead of seconds.
fn build_convolved_on_grid<F>(
    z: u32,
    nuclear: NuclearModel,
    r_grid: &[f64],
    r_conv_limit: f64,
    v_point: F,
) -> Vec<f64>
where
    F: Fn(f64) -> f64 + Sync,
{
    let NuclearModel::Fermi { b_bohr, a_bohr, rho0, .. } = nuclear else {
        return r_grid.par_iter().map(|&r| v_point(r)).collect();
    };
    let r_cut = b_bohr + 22.0 * a_bohr;
    // Tabulate u * v_point(u) on a fine log-spaced grid spanning [1e-10, r_conv_limit + r_cut]
    // so the 2D convolution does O(1) cubic/linear table lookups instead of nested 2D t-integrals!
    let u_max = r_conv_limit + r_cut * 1.05;
    let u_min = (1.0e-5 * b_bohr.max(a_bohr)).min(1.0e-9);
    let n_tab = 320usize;
    let ln_lo = u_min.ln();
    let ln_hi = u_max.ln();
    let d_ln = (ln_hi - ln_lo) / ((n_tab - 1) as f64);
    let uv_tab: Vec<f64> = (0..n_tab)
        .into_par_iter()
        .map(|i| {
            let u = (ln_lo + (i as f64) * d_ln).exp();
            u * v_point(u)
        })
        .collect();

    let eval_uv = |u: f64| -> f64 {
        if u <= u_min {
            return if u <= 0.0 { 0.0 } else { u * v_point(u) };
        }
        let pos = (u.ln() - ln_lo) / d_ln;
        let idx = (pos as usize).min(n_tab - 2);
        let t = (pos - (idx as f64)).clamp(0.0, 1.0);
        // 4-point local cubic interpolation in ln(u) when away from endpoints
        if idx >= 1 && idx + 2 < n_tab {
            let y0 = uv_tab[idx - 1];
            let y1 = uv_tab[idx];
            let y2 = uv_tab[idx + 1];
            let y3 = uv_tab[idx + 2];
            let a0 = -y0 / 6.0 + 0.5 * y1 - 0.5 * y2 + y3 / 6.0;
            let a1 = 0.5 * y0 - y1 + 0.5 * y2;
            let a2 = -y0 / 3.0 - 0.5 * y1 + y2 - y3 / 6.0;
            let a3 = y1;
            ((a0 * t + a1) * t + a2) * t + a3
        } else {
            uv_tab[idx] * (1.0 - t) + uv_tab[idx + 1] * t
        }
    };

    let (sx, sw) = gauss_legendre_nodes_weights(20);
    let (ux, uw) = gauss_legendre_nodes_weights(16);
    let zf = z as f64;
    let fermi_f = |s: f64| -> f64 {
        let arg = (s - b_bohr) / a_bohr;
        if arg > 60.0 {
            0.0
        } else if arg < -60.0 {
            1.0
        } else {
            1.0 / (1.0 + arg.exp())
        }
    };

    r_grid
        .par_iter()
        .map(|&r| {
            if r >= r_conv_limit {
                return v_point(r);
            }
            if r <= 0.0 {
                return nuclear.convolve_scalar(z, 0.0, &v_point);
            }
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
                    let prof = fermi_f(s);
                    if prof < 1.0e-15 {
                        continue;
                    }
                    let u_lo = (r - s).abs();
                    let u_hi = r + s;
                    let u_half = 0.5 * (u_hi - u_lo);
                    let u_mid = 0.5 * (u_hi + u_lo);
                    let mut inner = 0.0;
                    for (&xi_u, &wi_u) in ux.iter().zip(uw.iter()) {
                        let u = u_mid + u_half * xi_u;
                        inner += u_half * wi_u * eval_uv(u);
                    }
                    total += s_half * wi_s * s * prof * inner;
                }
            }
            (2.0 * PI * rho0 / (zf * r)) * total
        })
        .collect()
}

/// Fast finite-nucleus magnetic radial factor `(alpha^2 / (4 pi)) d/dr F[M](r)` across `r_grid`
/// using the exact same tabulated spherical convolution.
fn build_magnetic_on_grid(
    z: u32,
    nuclear: NuclearModel,
    use_conv: bool,
    r_grid: &[f64],
    r_conv_limit: f64,
) -> Vec<f64> {
    let pref = ALPHA_FS * ALPHA_FS / (4.0 * PI);
    if !use_conv || !matches!(nuclear, NuclearModel::Fermi { .. }) {
        return r_grid.par_iter().map(|&r| pref * magnetic_m_and_dm_point(z, r).1).collect();
    }
    let scale_r = nuclear.radius_scale_bohr();
    // Build shifted evaluation points (r-2h, r-h, r+h, r+2h) for points inside r_conv_limit
    let mut query_r = Vec::new();
    let mut query_meta: Vec<(usize, f64, bool)> = Vec::new();
    for (iq, &r) in r_grid.iter().enumerate() {
        if r < r_conv_limit {
            let h = (2.0e-3 * r).max(1.0e-3 * scale_r).min(0.2 * r);
            if r > 2.5 * h {
                query_meta.push((iq, h, true));
                query_r.push(r - 2.0 * h);
                query_r.push(r - h);
                query_r.push(r + h);
                query_r.push(r + 2.0 * h);
            } else {
                query_meta.push((iq, h, false));
                query_r.push((r - h).abs());
                query_r.push(r + h);
            }
        }
    }
    let conv_vals = build_convolved_on_grid(z, nuclear, &query_r, r_conv_limit * 1.2, |u| {
        magnetic_m_and_dm_point(z, u).0
    });

    let mut out: Vec<f64> = r_grid
        .par_iter()
        .map(|&r| if r >= r_conv_limit { pref * magnetic_m_and_dm_point(z, r).1 } else { 0.0 })
        .collect();
    let mut ptr = 0usize;
    for (iq, h, four_pt) in query_meta {
        let dm = if four_pt {
            let d = (conv_vals[ptr] - 8.0 * conv_vals[ptr + 1] + 8.0 * conv_vals[ptr + 2]
                - conv_vals[ptr + 3])
                / (12.0 * h);
            ptr += 4;
            d
        } else {
            let d = (conv_vals[ptr + 1] - conv_vals[ptr]) / (2.0 * h);
            ptr += 2;
            d
        };
        out[iq] = pref * dm;
    }
    out
}

impl QedPotentialsOnGrid {
    /// Evaluate all enabled radiative potential components on every quadrature node of `grid`.
    pub fn build(z: u32, nuclear: NuclearModel, cfg: QedConfig, grid: &BSplineGrid) -> Self {
        let nq = grid.n_quad();
        let mut v_vp_scalar = vec![0.0; nq];
        let mut v_mag_offdiag = vec![0.0; nq];
        let mut v_high_unit = vec![0.0; nq];
        let mut v_low_unit = vec![0.0; nq];

        if !cfg.any_enabled() {
            return Self { z, cfg, v_vp_scalar, v_mag_offdiag, v_high_unit, v_low_unit };
        }

        let use_conv =
            cfg.finite_nucleus_convolution && matches!(nuclear, NuclearModel::Fermi { .. });
        let nuc_eff = if use_conv { nuclear } else { NuclearModel::Point };
        let r_cut = nuclear.support_cutoff_bohr();
        let r_conv_limit = (12.0 * r_cut).max(r_cut + 8.0 * ALPHA_FS);

        if cfg.uehling {
            let vu = build_convolved_on_grid(z, nuc_eff, &grid.r, r_conv_limit, |u| {
                uehling_point_au(z, u)
            });
            for iq in 0..nq {
                v_vp_scalar[iq] += vu[iq];
            }
        }
        if cfg.wichmann_kroll {
            let vwk = build_convolved_on_grid(z, nuc_eff, &grid.r, r_conv_limit, |u| {
                wichmann_kroll_point_au(z, u)
            });
            for iq in 0..nq {
                v_vp_scalar[iq] += vwk[iq];
            }
        }
        if cfg.electric_high {
            v_high_unit = build_convolved_on_grid(z, nuc_eff, &grid.r, r_conv_limit, |u| {
                electric_high_point_au(z, 1.0, u)
            });
        }
        if cfg.electric_low {
            v_low_unit = build_convolved_on_grid(z, nuc_eff, &grid.r, r_conv_limit, |u| {
                electric_low_point_au(z, 1.0, u)
            });
        }
        if cfg.magnetic {
            v_mag_offdiag = build_magnetic_on_grid(z, nuclear, use_conv, &grid.r, r_conv_limit);
        }

        Self { z, cfg, v_vp_scalar, v_mag_offdiag, v_high_unit, v_low_unit }
    }

    /// Assemble the complete QED radiative potential matrix in the DKB basis of channel `basis`.
    pub fn build_channel_matrix(&self, grid: &BSplineGrid, basis: &DkbChannelBasis) -> Mat<f64> {
        let n = basis.n_dim;
        if !self.cfg.any_enabled() {
            return Mat::<f64>::zeros(n, n);
        }
        let nq = grid.n_quad();
        let a_c = fg_a_coeff(self.z, basis.l, self.cfg.model);
        let b_c = fg_b_coeff(self.z, basis.l, self.cfg.model);

        let mut v_scal = vec![0.0; nq];
        for (iq, slot) in v_scal.iter_mut().enumerate() {
            *slot = self.v_vp_scalar[iq] + a_c * self.v_high_unit[iq] + b_c * self.v_low_unit[iq];
        }
        let mut mat = basis.build_local_potential(grid, &v_scal);
        if self.cfg.magnetic {
            mat += basis.build_offdiag_potential(grid, &self.v_mag_offdiag);
        }
        mat
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dcb::bspline::solve_one_electron_dirac;

    #[test]
    fn flambaum_ginges_hydrogenic_z11_n2_matches_published_f_values() {
        // Ginges & Berengut (2016) Table I / Flambaum & Ginges (2005):
        // Z = 11, n = 2 point-Dirac self-energy F = (delta E_SE) / ((alpha/pi) * (Z alpha)^4 * c^2 / n^3)
        // Published radiative-potential values: 2s = +4.7878, 2p1/2 = -0.0796, 2p3/2 = +0.1656
        let z = 11u32;
        let tiny_nuc = NuclearModel::fermi_with_diffuseness(z, 0.02, 0.004);
        let grid = BSplineGrid::new_sinh(4.0, 56, 8, 12, 0.3 * tiny_nuc.radius_scale_bohr());
        let qed_cfg = QedConfig::self_energy_only(QedModel::FlambaumGinges2005, false);
        let qed = QedPotentialsOnGrid::build(z, NuclearModel::Point, qed_cfg, &grid);

        let za = (z as f64) * ALPHA_FS;
        let scale = (ALPHA_FS / PI) * za.powi(4) * (C_AU * C_AU) / 8.0; // n = 2 -> n^3 = 8

        let eval_f = |kappa: i32, idx: usize| -> f64 {
            let (basis, states) = solve_one_electron_dirac(z, tiny_nuc, kappa, &grid);
            let h_qed = qed.build_channel_matrix(&grid, &basis);
            let c = crate::linalg::col_from_slice(&states[idx].coeffs);
            let de = crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&h_qed, &c).as_ref());
            de / scale
        };

        let f_2s = eval_f(-1, 1);
        let f_2p1 = eval_f(1, 0);
        let f_2p3 = eval_f(-2, 0);

        assert!((f_2s - 4.7878).abs() < 5.0e-3, "Z=11 2s F = {f_2s:.6} (published FG: 4.7878)");
        assert!(
            (f_2p1 - (-0.0796)).abs() < 2.0e-3,
            "Z=11 2p1/2 F = {f_2p1:.6} (published FG: -0.0796)"
        );
        assert!(
            (f_2p3 - 0.1656).abs() < 2.0e-3,
            "Z=11 2p3/2 F = {f_2p3:.6} (published FG: +0.1656)"
        );
    }

    #[test]
    fn qed_wichmann_kroll_gb2016_and_magnetic_form_factor_behave_physically() {
        // 1. Wichmann-Kroll potential is positive (repulsive) and scales as (Z alpha)^3 relative to -Z/r
        let wk_cs = wichmann_kroll_point_au(55, 1.0e-3);
        let wk_u = wichmann_kroll_point_au(92, 1.0e-3);
        assert!(wk_cs > 0.0 && wk_u > wk_cs, "WK potential: Cs={wk_cs:.3e} U={wk_u:.3e}");

        // 2. Ginges-Berengut (2016) Eq. (7): A_d = 0, B_d = 0.056 + 0.050*Za + 0.195*(Za)^2, and 0 for l >= 3
        let za_cs = 55.0 * ALPHA_FS;
        assert_eq!(fg_a_coeff(55, 2, QedModel::GingesBerengut2016), 0.0);
        assert_eq!(fg_a_coeff(55, 3, QedModel::GingesBerengut2016), 0.0);
        assert!(
            (fg_b_coeff(55, 2, QedModel::GingesBerengut2016)
                - (0.056 + 0.050 * za_cs + 0.195 * za_cs * za_cs))
                .abs()
                < 1.0e-14
        );
        assert_eq!(fg_b_coeff(55, 3, QedModel::GingesBerengut2016), 0.0);

        // 2b. Hydrogenic Z=11 (Na^10+) 3d3/2 and 3d5/2 F(Z*alpha) self-energy values against
        //     Ginges & Berengut (2016) PRA 93, 052509 Table I (FGRP: -0.0416 and +0.0419).
        let tiny_na = NuclearModel::fermi_with_diffuseness(11, 0.02, 0.004);
        let grid_na = BSplineGrid::new_sinh(8.0, 56, 8, 12, 0.3 * tiny_na.radius_scale_bohr());
        let qed_se_gb = QedConfig::self_energy_only(QedModel::GingesBerengut2016, false);
        let pot_na = QedPotentialsOnGrid::build(11, NuclearModel::Point, qed_se_gb, &grid_na);
        let scale_3d = (ALPHA_FS / PI) * (11.0 * ALPHA_FS).powi(4) * (C_AU * C_AU) / 27.0;
        let eval_f_3d = |kappa: i32| -> f64 {
            let (basis, states) = solve_one_electron_dirac(11, tiny_na, kappa, &grid_na);
            let h_qed = pot_na.build_channel_matrix(&grid_na, &basis);
            let c = crate::linalg::col_from_slice(&states[0].coeffs);
            let de = crate::linalg::dot(c.as_ref(), crate::linalg::matvec(&h_qed, &c).as_ref());
            de / scale_3d
        };
        let f_3d3 = eval_f_3d(2);
        let f_3d5 = eval_f_3d(-3);
        assert!(
            (f_3d3 - (-0.0416)).abs() < 2.0e-3,
            "Z=11 3d3/2 GB2016 F = {f_3d3:.6} (published Table I FGRP: -0.0416)"
        );
        assert!(
            (f_3d5 - 0.0419).abs() < 2.0e-3,
            "Z=11 3d5/2 GB2016 F = {f_3d5:.6} (published Table I FGRP: +0.0419)"
        );

        // 3. Magnetic form factor has correct sign and finite-nucleus GB2016 grid build works
        let nuc = NuclearModel::standard_fermi(55, Some(133));
        let vm = magnetic_v_offdiag_au(55, nuc, true, 1.0e-2);
        assert!(vm.is_finite() && vm < 0.0, "V_mag(Z=55, r=1e-2) = {vm:.3e}");
        let grid = BSplineGrid::new_sinh(10.0, 12, 7, 9, 0.4 * nuc.radius_scale_bohr());
        let qed_cfg_gb = QedConfig { model: QedModel::GingesBerengut2016, ..QedConfig::default() };
        let qed_gb = QedPotentialsOnGrid::build(55, nuc, qed_cfg_gb, &grid);
        assert!(qed_gb.v_vp_scalar.iter().any(|&x| x != 0.0));
        assert!(qed_gb.v_mag_offdiag.iter().any(|&x| x < 0.0));
        assert!(qed_gb.v_high_unit.iter().any(|&x| x != 0.0));
        assert!(qed_gb.v_low_unit.iter().any(|&x| x != 0.0));
    }
}
