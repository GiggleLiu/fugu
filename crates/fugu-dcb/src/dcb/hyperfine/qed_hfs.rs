//! First-principles four-component radiative QED corrections to the magnetic-dipole
//! hyperfine interaction:
//! 1. Exact Pauli anomalous magnetic moment interaction
//!    `H_anom = +a_e (alpha / 2) beta Sigma . B_nuc(r)`
//!    in the exact radial units of [`super::operator::reduced_m1`], reproducing
//!    `+a_e` for `S1/2`, `+a_e / (2 kappa)` for all `l >= 1` (`P1/2, P3/2, D3/2, D5/2`),
//!    and `+a_e` for off-diagonal `S1/2 <-> D3/2` spin-dipole elements in the
//!    nonrelativistic limit with zero species-specific parameters.
//! 2. Finite-source magnetic-loop Uehling vacuum-polarization modification of the nuclear
//!    magnetic-dipole vector potential `A_nuc(r) = (mu x rhat) [F(r)/r^2 + delta f_Ueh^M1(r)]`,
//!    using the exact Yukawa-dipole convolution of `F'(r')` (Hasted et al., arXiv:2409.17979
//!    Eq. 12) with overflow-safe closed form for `UniformBall` and stabilized quadrature for
//!    `SingleParticleShell` and `FermiChargeLike`.
//!
//! Note: electric-loop Uehling VP (`V_Ueh`), Wichmann-Kroll (`V_WK`), and Flambaum-Ginges
//! orbital-energy SE potentials are already applied inside `DiracFockAtom::solve` when
//! `cfg.qed_in_scf` is enabled, so they must NOT be added a second time here.

use std::f64::consts::PI;

use super::operator::{radial_weights, NuclearMagnetizationModel};
use crate::angular::{ck_l, wigner6j, wigner9j};
use crate::constants::{ALPHA_FS, C_AU, G_S};
use crate::dcb::all_order::ActiveOrb;
use crate::dcb::breit::spinor_phase_sl;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, BSplineGrid};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::nucleus::{gauss_legendre_nodes_weights, NuclearModel};

/// CODATA electron magnetic moment anomaly `a_e = (g_s - 2) / 2`, derived from `constants::G_S`.
pub const ELECTRON_ANOMALY_AE: f64 = 0.5 * (G_S - 2.0);

/// Overflow-safe, cancellation-free closed-form Yukawa dipole field `-Phi_m'(r)` for a
/// uniformly magnetized sphere of radius `r_mag` and Yukawa mass `m = 2 c t`.
///
/// Every exponential argument is strictly `<= 0.0`, avoiding `cosh`/`sinh` overflow at high `t`.
#[inline]
fn yukawa_dipole_uniform_ball(r: f64, r_mag: f64, m: f64) -> f64 {
    if r <= 0.0 || r_mag <= 0.0 {
        return 0.0;
    }
    let x = m * r;
    let y = m * r_mag;
    let r_mag3 = r_mag * r_mag * r_mag;
    if r < r_mag {
        if x < 1.0e-2 {
            let x2 = x * x;
            let series = 1.0 + x2 * (0.1 + x2 * (1.0 / 280.0 + x2 / 15120.0));
            let arg = -y;
            if arg < -700.0 {
                return 0.0;
            }
            (r / r_mag3) * (1.0 + y) * arg.exp() * series
        } else {
            let a1 = -(y - x);
            let a2 = -(y + x);
            let e1 = if a1 > -700.0 { a1.exp() } else { 0.0 };
            let e2 = if a2 > -700.0 { a2.exp() } else { 0.0 };
            (3.0 / (r_mag3 * m * x * x)) * (1.0 + y) * 0.5 * ((x - 1.0) * e1 + (x + 1.0) * e2)
        }
    } else if y < 1.0e-2 {
        let arg = -x;
        if arg < -700.0 {
            return 0.0;
        }
        let y2 = y * y;
        let series = 1.0 + y2 * (0.1 + y2 * (1.0 / 280.0 + y2 / 15120.0));
        (1.0 + x) * arg.exp() / (r * r) * series
    } else {
        let a1 = -(x - y);
        let a2 = -(x + y);
        let e1 = if a1 > -700.0 { a1.exp() } else { 0.0 };
        let e2 = if a2 > -700.0 { a2.exp() } else { 0.0 };
        (3.0 / (r * r * y * y * y)) * (1.0 + x) * 0.5 * ((y - 1.0) * e1 + (y + 1.0) * e2)
    }
}

/// Stabilized Yukawa-dipole kernel `K_m(r, r')` satisfying `-Phi_m'(r) = int_0^inf F'(r') K_m(r, r') dr'`.
#[inline]
fn yukawa_dipole_kernel(r: f64, rp: f64, m: f64) -> f64 {
    let x = m * r;
    let xp = m * rp;
    let inv_r2 = 1.0 / (r * r);
    if rp < r {
        if xp < 1.0e-2 {
            let arg = -x;
            if arg < -700.0 {
                return 0.0;
            }
            let xp2 = xp * xp;
            let sinhc = 1.0 + xp2 * (1.0 / 6.0 + xp2 * (1.0 / 120.0 + xp2 / 5040.0));
            (1.0 + x) * arg.exp() * inv_r2 * sinhc
        } else {
            let a1 = -(x - xp);
            let a2 = -(x + xp);
            let e1 = if a1 > -700.0 { a1.exp() } else { 0.0 };
            let e2 = if a2 > -700.0 { a2.exp() } else { 0.0 };
            (1.0 + x) * inv_r2 * (e1 - e2) / (2.0 * xp)
        }
    } else if x < 1.0e-2 {
        let arg = -xp;
        if arg < -700.0 {
            return 0.0;
        }
        let x2 = x * x;
        let series = 1.0 + x2 * (0.1 + x2 * (1.0 / 280.0 + x2 / 15120.0));
        -arg.exp() * inv_r2 * (x * x * x / (3.0 * xp)) * series
    } else {
        let a1 = -(xp - x);
        let a2 = -(xp + x);
        let e1 = if a1 > -700.0 { a1.exp() } else { 0.0 };
        let e2 = if a2 > -700.0 { a2.exp() } else { 0.0 };
        -inv_r2 * 0.5 * ((x - 1.0) * e1 + (x + 1.0) * e2) / xp
    }
}

/// Stabilized split-panel source specification for finite-source magnetic Uehling.
/// Splitting the source integral at `r' = r` removes the exact `1/r^2` jump discontinuity of
/// `K_m(r, r')` so Gauss-Legendre quadrature achieves full spectral precision for all `r`.
enum MagneticSource {
    SingleParticleShell { r_mag: f64, c_ln: f64 },
    FermiChargeLike { b_bohr: f64, cutoff: f64, z: u32 },
}

impl MagneticSource {
    fn from_model(
        model: NuclearMagnetizationModel,
        nuclear: &NuclearModel,
        z: u32,
    ) -> Option<Self> {
        match model {
            NuclearMagnetizationModel::SingleParticleShell { r_mag_bohr, c_ln, .. }
                if r_mag_bohr > 0.0 =>
            {
                Some(Self::SingleParticleShell { r_mag: r_mag_bohr, c_ln })
            }
            NuclearMagnetizationModel::FermiChargeLike => {
                let NuclearModel::Fermi { b_bohr, .. } = *nuclear else {
                    return None;
                };
                Some(Self::FermiChargeLike { b_bohr, cutoff: nuclear.support_cutoff_bohr(), z })
            }
            _ => None,
        }
    }

    fn r_cutoff(&self) -> f64 {
        match *self {
            Self::SingleParticleShell { r_mag, .. } => r_mag,
            Self::FermiChargeLike { cutoff, .. } => cutoff,
        }
    }

    /// Build quadrature nodes `(r', w' * F'(r'))` split smoothly at `r` (when `0 < r < r_cutoff`).
    fn build_quad_for_r(
        &self,
        r: f64,
        nuclear: &NuclearModel,
        gx: &[f64],
        gw: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        match *self {
            Self::SingleParticleShell { r_mag, c_ln } => {
                let inv_r3 = r_mag.powi(-3);
                // Map r' = r_mag * u^2 so r'^2 ln(r'/r_mag) is smooth at u = 0, and cluster
                // geometric sub-panels around u_split to resolve high-mass exp(-m |r - r'|)
                // boundary layers inside the nucleus without aliasing.
                let mut edges = vec![0.0, 1.0];
                if r > 0.0 && r < r_mag {
                    let u_split = (r / r_mag).sqrt();
                    edges.push(u_split);
                    let left_w = u_split;
                    let right_w = 1.0 - u_split;
                    for &f in &[1.0e-4, 1.0e-3, 1.0e-2, 0.05, 0.25] {
                        let a = u_split - f * left_w;
                        if a > 0.0 {
                            edges.push(a);
                        }
                        let b = u_split + f * right_w;
                        if b < 1.0 {
                            edges.push(b);
                        }
                    }
                } else {
                    for &f in &[0.05, 0.25, 0.75, 0.95, 0.99, 0.999] {
                        edges.push(f);
                    }
                }
                edges.sort_by(f64::total_cmp);
                edges.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-15);
                let mut r_src = Vec::with_capacity((edges.len() - 1) * gx.len());
                let mut wf_src = Vec::with_capacity((edges.len() - 1) * gx.len());
                for pair in edges.windows(2) {
                    let (lo, hi) = (pair[0], pair[1]);
                    if hi <= lo {
                        continue;
                    }
                    let half = 0.5 * (hi - lo);
                    let mid = 0.5 * (hi + lo);
                    for (&xi, &wi) in gx.iter().zip(gw.iter()) {
                        let u = mid + half * xi;
                        let du = half * wi;
                        let rp = r_mag * u * u;
                        let drp = 2.0 * r_mag * u * du;
                        let fp = 3.0 * rp * rp * inv_r3 * (1.0 - c_ln * (1.0 / 3.0 + (u * u).ln()));
                        r_src.push(rp);
                        wf_src.push(drp * fp);
                    }
                }
                (r_src, wf_src)
            }
            Self::FermiChargeLike { b_bohr, cutoff, z } => {
                let scale = 4.0 * PI / f64::from(z);
                let mut edges = vec![0.0, cutoff];
                if b_bohr > 0.0 && b_bohr < cutoff {
                    edges.push(b_bohr);
                }
                if r > 0.0 && r < cutoff {
                    edges.push(r);
                    let left_w = r;
                    let right_w = cutoff - r;
                    for &f in &[1.0e-3, 1.0e-2, 0.05, 0.25] {
                        let a = r - f * left_w;
                        if a > 0.0 {
                            edges.push(a);
                        }
                        let b = r + f * right_w;
                        if b < cutoff {
                            edges.push(b);
                        }
                    }
                }
                edges.sort_by(f64::total_cmp);
                edges.dedup_by(|a, b| (*a - *b).abs() <= 1.0e-15);
                let mut r_src = Vec::with_capacity((edges.len() - 1) * gx.len());
                let mut wf_src = Vec::with_capacity((edges.len() - 1) * gx.len());
                for pair in edges.windows(2) {
                    let (lo, hi) = (pair[0], pair[1]);
                    if hi <= lo {
                        continue;
                    }
                    let half = 0.5 * (hi - lo);
                    let mid = 0.5 * (hi + lo);
                    for (&xi, &wi) in gx.iter().zip(gw.iter()) {
                        let rp = mid + half * xi;
                        let drp = half * wi;
                        let fp = scale * rp * rp * nuclear.rho(rp);
                        r_src.push(rp);
                        wf_src.push(drp * fp);
                    }
                }
                (r_src, wf_src)
            }
        }
    }
}

/// Exact finite-source magnetic-loop Uehling radial weight `delta f_Ueh^M1(r)`
/// (same units as `radial_weights`: `1 / a0^2`), replacing `F(r)/r^2` in `reduced_m1`.
pub(super) fn uehling_m1_finite_source_weights(
    df: &DiracFockAtom,
    model: NuclearMagnetizationModel,
) -> Vec<f64> {
    let grid = &df.grid;
    let pref = 2.0 * ALPHA_FS / (3.0 * PI);
    let (gx, gw) = gauss_legendre_nodes_weights(24);
    let (sgx, sgw) = gauss_legendre_nodes_weights(16);
    let mag_src = MagneticSource::from_model(model, &df.cfg.nuclear, df.cfg.z);
    let r_cut = match model {
        NuclearMagnetizationModel::UniformBall { r_mag_bohr } => r_mag_bohr,
        NuclearMagnetizationModel::Point => 0.0,
        _ => mag_src.as_ref().map_or(0.0, MagneticSource::r_cutoff),
    };
    grid.r
        .iter()
        .map(|&r| {
            if r <= 0.0 {
                return 0.0;
            }
            match model {
                NuclearMagnetizationModel::Point => uehling_m1_kernel(r) / (r * r),
                NuclearMagnetizationModel::UniformBall { r_mag_bohr } => {
                    if r_mag_bohr <= 0.0 {
                        return uehling_m1_kernel(r) / (r * r);
                    }
                    // Exponential decay is governed by max(0, r - r_mag); for r < r_mag,
                    // interior peak scales with 1/(2 c r_mag) so resolve u from 0 upward.
                    let d_eff = (r - r_mag_bohr).max(0.0);
                    let lambda_dec = 2.0 * C_AU * d_eff;
                    if lambda_dec > 700.0 {
                        return 0.0;
                    }
                    let lambda_ref = 2.0 * C_AU * r.max(r_mag_bohr);
                    let u_max = if lambda_dec > 1.0e-12 {
                        (700.0 / lambda_dec).max(2.0).acosh().min(18.0)
                    } else {
                        (700.0 / (2.0 * C_AU * (r_mag_bohr - r).max(1.0e-12)))
                            .max(2.0)
                            .acosh()
                            .min(18.0)
                    };
                    let u_mid =
                        (1.0 + 4.0 / lambda_ref.max(1.0e-3)).acosh().min(0.5 * u_max).max(0.2);
                    let mut integral = 0.0;
                    for (lo, hi) in [(0.0, u_mid), (u_mid, u_max)] {
                        if hi <= lo {
                            continue;
                        }
                        let half = 0.5 * (hi - lo);
                        let mid = 0.5 * (hi + lo);
                        for (&xi, &wi) in gx.iter().zip(gw.iter()) {
                            let u = mid + half * xi;
                            let ch = u.cosh();
                            let sh = u.sinh();
                            let inv_ch2 = 1.0 / (ch * ch);
                            let m = 2.0 * C_AU * ch;
                            let field = yukawa_dipole_uniform_ball(r, r_mag_bohr, m);
                            if field != 0.0 {
                                integral +=
                                    half * wi * field * (sh * sh) * inv_ch2 * (1.0 + 0.5 * inv_ch2);
                            }
                        }
                    }
                    pref * integral
                }
                NuclearMagnetizationModel::SingleParticleShell { .. }
                | NuclearMagnetizationModel::FermiChargeLike => {
                    let Some(ref src) = mag_src else {
                        return uehling_m1_kernel(r) / (r * r);
                    };
                    let d_eff = (r - r_cut).max(0.0);
                    let lambda_dec = 2.0 * C_AU * d_eff;
                    if lambda_dec > 700.0 {
                        return 0.0;
                    }
                    let (r_src, wf_src) = src.build_quad_for_r(r, &df.cfg.nuclear, &sgx, &sgw);
                    let lambda_ref = 2.0 * C_AU * r.max(r_cut);
                    let u_max = if lambda_dec > 1.0e-12 {
                        (700.0 / lambda_dec).max(2.0).acosh().min(18.0)
                    } else {
                        18.0
                    };
                    let u_mid =
                        (1.0 + 4.0 / lambda_ref.max(1.0e-3)).acosh().min(0.5 * u_max).max(0.2);
                    let u_high = 0.5 * (u_mid + u_max);
                    let panels: &[(f64, f64)] = if lambda_dec <= 1.0e-12 && u_high > u_mid {
                        &[(0.0, u_mid), (u_mid, u_high), (u_high, u_max)]
                    } else {
                        &[(0.0, u_mid), (u_mid, u_max)]
                    };
                    let mut integral = 0.0;
                    for &(lo, hi) in panels {
                        if hi <= lo {
                            continue;
                        }
                        let half = 0.5 * (hi - lo);
                        let mid = 0.5 * (hi + lo);
                        for (&xi, &wi) in gx.iter().zip(gw.iter()) {
                            let u = mid + half * xi;
                            let ch = u.cosh();
                            let sh = u.sinh();
                            let inv_ch2 = 1.0 / (ch * ch);
                            let m = 2.0 * C_AU * ch;
                            let mut field = 0.0;
                            for (&rp, &wf) in r_src.iter().zip(&wf_src) {
                                field += wf * yukawa_dipole_kernel(r, rp, m);
                            }
                            if field != 0.0 {
                                integral +=
                                    half * wi * field * (sh * sh) * inv_ch2 * (1.0 + 0.5 * inv_ch2);
                            }
                        }
                    }
                    pref * integral
                }
            }
        })
        .collect()
}

/// Exact coordinate-space magnetic-dipole Uehling vacuum-polarization weight for `r > R_mag`
/// (point-dipole limit). Kept public for analytical limit tests.
pub fn uehling_m1_kernel(r: f64) -> f64 {
    if r <= 0.0 {
        return 0.0;
    }
    let lambda = 2.0 * C_AU * r;
    if lambda > 700.0 {
        return 0.0;
    }
    let u_max = (700.0 / lambda.max(1.0e-12)).max(2.0).acosh().min(18.0);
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
            let f = arg.exp() * (1.0 + lambda * ch) * (sh * sh) * inv_ch2 * (1.0 + 0.5 * inv_ch2);
            integral += half * wi * f;
        }
    }
    (2.0 * ALPHA_FS / (3.0 * PI)) * integral
}

/// Reduced matrix element `<s l_a j_a || sigma^(1) || s l_b j_b>` in the spin-first convention
/// matching [`super::operator::m1_angular`].
pub fn sigma_angular(kappa_a: i32, kappa_b: i32) -> f64 {
    let la = l_from_kappa(kappa_a);
    let lb = l_from_kappa(kappa_b);
    if la != lb {
        return 0.0;
    }
    let ja = j_from_kappa(kappa_a);
    let jb = j_from_kappa(kappa_b);
    let phase_exp = (la as f64 + 0.5 + ja + 1.0).round() as i64;
    let ph = if phase_exp.rem_euclid(2) == 0 { 1.0 } else { -1.0 };
    spinor_phase_sl(kappa_a)
        * spinor_phase_sl(kappa_b)
        * ph
        * ((2.0 * ja + 1.0) * (2.0 * jb + 1.0)).sqrt()
        * wigner6j(0.5, ja, la as f64, jb, 0.5, 1.0)
        * 6.0_f64.sqrt()
}

/// Reduced matrix element of `3 rhat (rhat . sigma) - sigma = -sqrt(10) [C^(2) x sigma^(1)]^(1)`
/// in the spin-first convention matching [`super::operator::m1_angular`].
pub fn dipole_sigma_angular(kappa_a: i32, kappa_b: i32) -> f64 {
    let la = l_from_kappa(kappa_a);
    let lb = l_from_kappa(kappa_b);
    let c2 = ck_l(la, lb, 2);
    if c2 == 0.0 {
        return 0.0;
    }
    let ja = j_from_kappa(kappa_a);
    let jb = j_from_kappa(kappa_b);
    -spinor_phase_sl(kappa_a)
        * spinor_phase_sl(kappa_b)
        * (30.0_f64).sqrt()
        * ((2.0 * ja + 1.0) * (2.0 * jb + 1.0)).sqrt()
        * wigner9j(la as f64, lb as f64, 2.0, 0.5, 0.5, 1.0, ja, jb, 1.0)
        * c2
        * 6.0_f64.sqrt()
}

/// Evaluate `(w_contact(r), w_dipole(r))` at a single radius `r` for a finite magnetization model.
fn b_nuc_weight_at(model: NuclearMagnetizationModel, r: f64) -> (f64, f64) {
    if r <= 0.0 {
        return (0.0, 0.0);
    }
    match model {
        NuclearMagnetizationModel::UniformBall { r_mag_bohr } => {
            if r < r_mag_bohr {
                (3.0 * r_mag_bohr.powi(-3), 0.0)
            } else {
                (0.0, r.powi(-3))
            }
        }
        NuclearMagnetizationModel::SingleParticleShell { r_mag_bohr, c_ln, .. } => {
            if r >= r_mag_bohr {
                (0.0, r.powi(-3))
            } else {
                let inv_r3 = r_mag_bohr.powi(-3);
                let x = r / r_mag_bohr;
                let fp_r2 = (3.0 - c_ln - 3.0 * c_ln * x.ln()) * inv_r3;
                let f_r3 = (1.0 - c_ln * x.ln()) * inv_r3;
                (fp_r2, f_r3 - fp_r2 / 3.0)
            }
        }
        NuclearMagnetizationModel::FermiChargeLike | NuclearMagnetizationModel::Point => {
            unreachable!("pointwise b_nuc_weight_at only called for piecewise-analytic models")
        }
    }
}

/// Evaluate smooth Lagrange interpolant through nodes `xs[..]` with values `ys[..]` at `x`.
#[inline]
fn lagrange_eval(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let m = xs.len();
    let mut sum = 0.0;
    for i in 0..m {
        let xi = xs[i];
        let mut li = 1.0;
        for (j, &xj) in xs.iter().enumerate() {
            if j != i {
                li *= (x - xj) / (xi - xj);
            }
        }
        sum += ys[i] * li;
    }
    sum
}

/// Exact split-span quadrature specification when `r_mag_bohr` lies inside a knot span.
struct SplitSpanPanel {
    span_idx: usize,
    r_sub: Vec<f64>,
    w_sub: Vec<f64>,
    wc_sub: Vec<f64>,
    wd_sub: Vec<f64>,
    // Lagrange basis matrix `L[sub_pt, node]` interpolating from span `span_idx`'s nodes to `r_sub`.
    interp: Vec<f64>,
    n_nodes: usize,
}

fn build_split_span_panel(
    grid: &BSplineGrid,
    model: NuclearMagnetizationModel,
    r_mag_bohr: f64,
) -> Option<SplitSpanPanel> {
    if r_mag_bohr <= 0.0 || r_mag_bohr >= grid.r_max {
        return None;
    }
    let e = (0..grid.n_spans)
        .find(|&e| grid.edges[e] <= r_mag_bohr && r_mag_bohr < grid.edges[e + 1])?;
    let n_g = grid.n_gauss;
    let lo = grid.edges[e];
    let hi = grid.edges[e + 1];
    let xs = &grid.r[e * n_g..(e + 1) * n_g];
    let (gx, gw) = gauss_legendre_nodes_weights(n_g.max(16));
    let mut r_sub = Vec::with_capacity(2 * gx.len());
    let mut w_sub = Vec::with_capacity(2 * gx.len());
    let mut wc_sub = Vec::with_capacity(2 * gx.len());
    let mut wd_sub = Vec::with_capacity(2 * gx.len());
    for (a, b, inside) in [(lo, r_mag_bohr, true), (r_mag_bohr, hi, false)] {
        if b <= a {
            continue;
        }
        let half = 0.5 * (b - a);
        let mid = 0.5 * (a + b);
        for (&xi, &wi) in gx.iter().zip(gw.iter()) {
            let r = mid + half * xi;
            let (wc, wd) = match model {
                NuclearMagnetizationModel::UniformBall { r_mag_bohr } => {
                    if inside {
                        (3.0 * r_mag_bohr.powi(-3), 0.0)
                    } else {
                        (0.0, r.powi(-3))
                    }
                }
                NuclearMagnetizationModel::SingleParticleShell { r_mag_bohr, c_ln, .. } => {
                    if inside {
                        let inv_r3 = r_mag_bohr.powi(-3);
                        let x = r / r_mag_bohr;
                        let fp_r2 = (3.0 - c_ln - 3.0 * c_ln * x.ln()) * inv_r3;
                        let f_r3 = (1.0 - c_ln * x.ln()) * inv_r3;
                        (fp_r2, f_r3 - fp_r2 / 3.0)
                    } else {
                        (0.0, r.powi(-3))
                    }
                }
                _ => unreachable!(),
            };
            r_sub.push(r);
            w_sub.push(half * wi);
            wc_sub.push(wc);
            wd_sub.push(wd);
        }
    }
    let mut interp = vec![0.0; r_sub.len() * n_g];
    let mut unit = vec![0.0; n_g];
    for j in 0..n_g {
        unit[j] = 1.0;
        for (i, &r) in r_sub.iter().enumerate() {
            interp[i * n_g + j] = lagrange_eval(xs, &unit, r);
        }
        unit[j] = 0.0;
    }
    Some(SplitSpanPanel { span_idx: e, r_sub, w_sub, wc_sub, wd_sub, interp, n_nodes: n_g })
}

/// Radial weights `(w_contact(r), w_dipole(r))` for `B_nuc(r) = (2/3) mu w_contact(r) + [3 rhat(mu.rhat) - mu] w_dipole(r)`
/// where `w_contact(r) = F'(r)/r^2` and `w_dipole(r) = F(r)/r^3 - F'(r)/(3 r^2)`.
pub(super) fn b_nuc_weights(
    df: &DiracFockAtom,
    model: NuclearMagnetizationModel,
) -> (Vec<f64>, Vec<f64>) {
    let grid = &df.grid;
    let n = grid.r.len();
    let mut wc = vec![0.0; n];
    let mut wd = vec![0.0; n];
    match model {
        NuclearMagnetizationModel::UniformBall { .. }
        | NuclearMagnetizationModel::SingleParticleShell { .. } => {
            for (i, &r) in grid.r.iter().enumerate() {
                let (c, d) = b_nuc_weight_at(model, r);
                wc[i] = c;
                wd[i] = d;
            }
        }
        NuclearMagnetizationModel::FermiChargeLike => {
            // Compute F(r) via radial_weights * r^2 and differentiate numerically on the grid.
            let fw = radial_weights(df, model);
            for i in 0..n {
                let r = grid.r[i];
                if r <= 0.0 {
                    continue;
                }
                let f_r3 = fw[i] / r;
                let fp = if i == 0 {
                    if n > 1 {
                        (fw[1] * grid.r[1] * grid.r[1] - fw[0] * r * r) / (grid.r[1] - r)
                    } else {
                        0.0
                    }
                } else if i + 1 == n {
                    (fw[i] * r * r - fw[i - 1] * grid.r[i - 1] * grid.r[i - 1])
                        / (r - grid.r[i - 1])
                } else {
                    (fw[i + 1] * grid.r[i + 1] * grid.r[i + 1]
                        - fw[i - 1] * grid.r[i - 1] * grid.r[i - 1])
                        / (grid.r[i + 1] - grid.r[i - 1])
                };
                let fp_r2 = fp / (r * r);
                wc[i] = fp_r2;
                wd[i] = f_r3 - fp_r2 / 3.0;
            }
        }
        NuclearMagnetizationModel::Point => {
            panic!("add_radiative_m1_hfs_on_orbs requires a finite NuclearMagnetizationModel")
        }
    }
    (wc, wd)
}

/// Evaluate exact contact normalization `int_0^inf w_contact(r) r^2 dr` using the same
/// split-span quadrature as [`add_radiative_m1_hfs_on_orbs`].
#[cfg(test)]
pub(super) fn contact_normalization(df: &DiracFockAtom, model: NuclearMagnetizationModel) -> f64 {
    let grid = &df.grid;
    let r_mag = match model {
        NuclearMagnetizationModel::UniformBall { r_mag_bohr }
        | NuclearMagnetizationModel::SingleParticleShell { r_mag_bohr, .. } => r_mag_bohr,
        NuclearMagnetizationModel::FermiChargeLike => 0.0,
        NuclearMagnetizationModel::Point => {
            panic!("contact_normalization requires a finite NuclearMagnetizationModel")
        }
    };
    let (wc, _) = b_nuc_weights(df, model);
    let split = build_split_span_panel(grid, model, r_mag);
    let skip_lo = split.as_ref().map(|s| s.span_idx * s.n_nodes);
    let skip_hi = split.as_ref().map(|s| (s.span_idx + 1) * s.n_nodes);
    let mut sum = 0.0;
    for i in 0..grid.r.len() {
        if let (Some(lo), Some(hi)) = (skip_lo, skip_hi) {
            if i >= lo && i < hi {
                continue;
            }
        }
        let r = grid.r[i];
        sum += grid.w[i] * wc[i] * r * r;
    }
    if let Some(s) = split {
        for (i, &r) in s.r_sub.iter().enumerate() {
            sum += s.w_sub[i] * s.wc_sub[i] * r * r;
        }
    }
    sum
}

/// Add the 4c Pauli anomalous magnetic moment (`a_e`) and exact finite-source magnetic-loop
/// Uehling VP radiative corrections to an existing bare reduced `M1_hfs` matrix on `orbs`.
///
/// Panics if `include_anom_ae` is true with `NuclearMagnetizationModel::Point` (whose
/// Dirac-delta contact term cannot be sampled on a radial grid). For piecewise-analytic
/// finite magnetization models (`UniformBall`, `SingleParticleShell`), the knot span
/// containing `r_mag_bohr` is split at the nuclear boundary so the contact normalization
/// integrates cleanly without boundary aliasing.
pub fn add_radiative_m1_hfs_on_orbs(
    df: &DiracFockAtom,
    orbs: &[ActiveOrb],
    model: NuclearMagnetizationModel,
    include_anom_ae: bool,
    include_uehling_m1: bool,
    matrix: &mut [f64],
) {
    let n = orbs.len();
    debug_assert_eq!(matrix.len(), n * n);
    if !include_anom_ae && !include_uehling_m1 {
        return;
    }
    if include_anom_ae {
        assert!(
            !matches!(model, NuclearMagnetizationModel::Point),
            "Pauli anomalous M1 HFS requires a finite NuclearMagnetizationModel"
        );
    }
    let w = &df.grid.w;
    let ueh_fw: Option<Vec<f64>> =
        include_uehling_m1.then(|| uehling_m1_finite_source_weights(df, model));
    let (wc, wd, split) = if include_anom_ae {
        let (wc, wd) = b_nuc_weights(df, model);
        let r_mag = match model {
            NuclearMagnetizationModel::UniformBall { r_mag_bohr }
            | NuclearMagnetizationModel::SingleParticleShell { r_mag_bohr, .. } => {
                assert!(r_mag_bohr > 0.0, "finite magnetization radius must be positive");
                r_mag_bohr
            }
            NuclearMagnetizationModel::FermiChargeLike => 0.0,
            NuclearMagnetizationModel::Point => unreachable!(),
        };
        let split = build_split_span_panel(&df.grid, model, r_mag);
        (wc, wd, split)
    } else {
        (Vec::new(), Vec::new(), None)
    };
    let skip_lo = split.as_ref().map(|s| s.span_idx * s.n_nodes);
    let skip_hi = split.as_ref().map(|s| (s.span_idx + 1) * s.n_nodes);
    // Pre-interpolate orbital P, Q onto split-span sub-panel nodes once (if split is active).
    let interp_pq = split.as_ref().map(|s| {
        let lo = s.span_idx * s.n_nodes;
        let hi = lo + s.n_nodes;
        let ns = s.r_sub.len();
        let mut ps = Vec::with_capacity(n);
        let mut qs = Vec::with_capacity(n);
        for orb in orbs {
            let p_nodes = &orb.p[lo..hi];
            let q_nodes = &orb.q[lo..hi];
            let mut p_sub = vec![0.0; ns];
            let mut q_sub = vec![0.0; ns];
            for i in 0..ns {
                let row = &s.interp[i * s.n_nodes..(i + 1) * s.n_nodes];
                let mut sp = 0.0;
                let mut sq = 0.0;
                for j in 0..s.n_nodes {
                    sp += row[j] * p_nodes[j];
                    sq += row[j] * q_nodes[j];
                }
                p_sub[i] = sp;
                q_sub[i] = sq;
            }
            ps.push(p_sub);
            qs.push(q_sub);
        }
        (ps, qs)
    });
    // Positive sign verified analytically and against 1H 1S1/2 (+a_e), 2P1/2 (+a_e/2),
    // 2P3/2 (-a_e/4), and off-diagonal 1S1/2-3D3/2 (+a_e).
    let anom_pref = ELECTRON_ANOMALY_AE * (0.5 * ALPHA_FS);
    let two_thirds = 2.0 / 3.0;

    for (ia, oa) in orbs.iter().enumerate() {
        for (ib, ob) in orbs.iter().enumerate() {
            let mut delta = 0.0;
            if let Some(ref ufw) = ueh_fw {
                let ang = super::operator::m1_angular(oa.kappa, ob.kappa);
                if ang != 0.0 {
                    let rad: f64 = ufw
                        .iter()
                        .enumerate()
                        .map(|(i, &f)| w[i] * f * (oa.p[i] * ob.q[i] + oa.q[i] * ob.p[i]))
                        .sum();
                    delta += ang * rad;
                }
            }
            if include_anom_ae {
                let sp_p = sigma_angular(oa.kappa, ob.kappa);
                let sp_q = sigma_angular(-oa.kappa, -ob.kappa);
                let dp_p = dipole_sigma_angular(oa.kappa, ob.kappa);
                let dp_q = dipole_sigma_angular(-oa.kappa, -ob.kappa);
                if sp_p != 0.0 || sp_q != 0.0 || dp_p != 0.0 || dp_q != 0.0 {
                    let mut c_p = 0.0;
                    let mut c_q = 0.0;
                    let mut d_p = 0.0;
                    let mut d_q = 0.0;
                    for i in 0..w.len() {
                        if let (Some(lo), Some(hi)) = (skip_lo, skip_hi) {
                            if i >= lo && i < hi {
                                continue;
                            }
                        }
                        let wi = w[i];
                        let pp = oa.p[i] * ob.p[i];
                        let qq = oa.q[i] * ob.q[i];
                        let wci = wc[i];
                        let wdi = wd[i];
                        if wci != 0.0 {
                            c_p += wi * wci * pp;
                            c_q += wi * wci * qq;
                        }
                        if wdi != 0.0 {
                            d_p += wi * wdi * pp;
                            d_q += wi * wdi * qq;
                        }
                    }
                    if let (Some(s), Some((ps, qs))) = (split.as_ref(), interp_pq.as_ref()) {
                        let pa = &ps[ia];
                        let pb = &ps[ib];
                        let qa = &qs[ia];
                        let qb = &qs[ib];
                        for i in 0..s.r_sub.len() {
                            let wi = s.w_sub[i];
                            let pp = pa[i] * pb[i];
                            let qq = qa[i] * qb[i];
                            let wci = s.wc_sub[i];
                            let wdi = s.wd_sub[i];
                            if wci != 0.0 {
                                c_p += wi * wci * pp;
                                c_q += wi * wci * qq;
                            }
                            if wdi != 0.0 {
                                d_p += wi * wdi * pp;
                                d_q += wi * wdi * qq;
                            }
                        }
                    }
                    // beta = diag(+1, -1) on (P, Q)
                    let term_c = two_thirds * (sp_p * c_p - sp_q * c_q);
                    let term_d = dp_p * d_p - dp_q * d_q;
                    delta += anom_pref * (term_c + term_d);
                }
            }
            matrix[ia * n + ib] += delta;
        }
    }
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/hyperfine/qed_hfs.rs"]
mod tests;
