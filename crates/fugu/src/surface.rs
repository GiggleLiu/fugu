//! Planar atom-surface Casimir-Polder Green's tensors and retarded QED Lifshitz potentials.
//!
//! Unifies two physical regimes for neutral atoms and Rydberg arrays near dielectric or
//! metallic chip surfaces (Wylie & Sipe, *PRA* 30, 1185 (1984); *PRA* 32, 2030 (1985);
//! Buhmann, *Dispersion Forces I* (2012); Weber et al., *JPB* 50, 133001 (2017)):
//!
//! 1. **Exact retarded QED Casimir-Polder Lifshitz integral** `U_CP(z)` over imaginary
//!    frequencies `i xi` and reflection coefficients `(r_p, r_s)` for dispersive dielectric
//!    and Drude-metal substrates (`PerfectConductor`, `GoldDrude`, `FusedSilica`, `Sapphire`,
//!    `SiliconNitride`, or arbitrary static permittivity `eps_s`), smoothly bridging the
//!    non-retarded van der Waals limit `-C_3 / z^3` (`z << lambda / 2pi`) and the retarded
//!    Casimir-Polder limit `-C_4 / z^4` (`z >> lambda / 2pi`).
//! 2. **Non-retarded 3D operator-level planar surface Hamiltonian & image-dipole pair Green's
//!    tensor** for Rydberg atoms (`H_surf = -(beta_0 / 24 z^3) r^2 [2 + sum_q C^(2)_q(n_hat)^* C^(2)_q(r_hat)]`
//!    and reflected two-atom image coupling `V_img(r_1, r_2; n_hat, beta_0)`), preserving exact
//!    `SO(3)` rotational invariance alongside arbitrary non-collinear `(E, B, R)` fields in
//!    [`crate::pair_3d`].

use std::f64::consts::PI;

use anyhow::{bail, Result};
use colmat::Mat;
use serde::{Deserialize, Serialize};

use crate::alkali::AlkaliAtom;
use crate::constants::{A0_UM, ALPHA_FS, HA_TO_CM, HA_TO_GHZ, HA_TO_MHZ};
use crate::divalent::DivalentAtom;
use crate::linalg::symmetric_eigen;

/// Speed of light in Hartree atomic units (`c = 1 / alpha_fs ~= 137.035999`).
const C_AU: f64 = 1.0 / ALPHA_FS;
/// Hartree energy in eV.
const HA_TO_EV: f64 = 27.211_386_245_988;
/// Conversion factor from `E_h a0^3` to `kHz um^3`.
pub const C3_AU_TO_KHZ_UM3: f64 = (HA_TO_MHZ * 1.0e3) * A0_UM * A0_UM * A0_UM;
/// Conversion factor from `E_h a0^4` to `kHz um^4`.
pub const C4_AU_TO_KHZ_UM4: f64 = C3_AU_TO_KHZ_UM3 * A0_UM;

/// Planar surface geometry attached to a 3D single-atom or two-atom Rydberg calculation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PlanarSurfaceGeometry {
    /// Height `z` of atom 1 above the planar surface in micrometers (`> 0`).
    pub z_um: f64,
    /// Unit outward normal vector `n_hat = (n_x, n_y, n_z)` pointing from the surface into vacuum.
    pub normal: [f64; 3],
    /// Electrostatic image reflection factor `beta_0 = (eps_s - 1) / (eps_s + 1) in (0, 1]`
    /// (`1.0` for an ideal metal / perfect conductor).
    pub beta_0: f64,
}

impl PlanarSurfaceGeometry {
    /// Construct a horizontal planar surface (`n_hat = +z`) at distance `z_um` below atom 1.
    pub fn horizontal(z_um: f64, beta_0: f64) -> Self {
        Self { z_um, normal: [0.0, 0.0, 1.0], beta_0: beta_0.clamp(0.0, 1.0) }
    }

    /// Return the normalized unit surface normal `n_hat`.
    pub fn unit_normal(&self) -> [f64; 3] {
        let norm =
            (self.normal[0].powi(2) + self.normal[1].powi(2) + self.normal[2].powi(2)).sqrt();
        if norm < 1.0e-15 {
            [0.0, 0.0, 1.0]
        } else {
            [self.normal[0] / norm, self.normal[1] / norm, self.normal[2] / norm]
        }
    }

    /// Rotate the surface normal by a 3x3 orthogonal rotation matrix `rot`.
    pub fn rotate(&self, rot: &[[f64; 3]; 3]) -> Self {
        let n = self.unit_normal();
        let n_rot = [
            rot[0][0] * n[0] + rot[0][1] * n[1] + rot[0][2] * n[2],
            rot[1][0] * n[0] + rot[1][1] * n[1] + rot[1][2] * n[2],
            rot[2][0] * n[0] + rot[2][1] * n[1] + rot[2][2] * n[2],
        ];
        Self { z_um: self.z_um, normal: n_rot, beta_0: self.beta_0 }
    }
}

/// Dispersive or static substrate material for planar Casimir-Polder calculations.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub enum SurfaceMaterial {
    /// Ideal metallic mirror (`eps -> inf`, `r_p = +1`, `r_s = -1`, `beta_0 = 1`).
    PerfectConductor,
    /// Gold Drude plasma model (`omega_p = 9.0 eV`, `gamma = 0.035 eV`).
    GoldDrude,
    /// Fused silica (`SiO_2`, Ninham-Parsegian two-oscillator model, `eps(0) = 3.81`).
    FusedSilica,
    /// Sapphire (`Al_2O_3`, two-oscillator model, `eps(0) = 9.40`).
    Sapphire,
    /// Silicon nitride (`Si_3N_4`, two-oscillator model, `eps(0) = 7.50`).
    SiliconNitride,
    /// Frequency-independent static dielectric with permittivity `eps_s > 1`.
    StaticDielectric { eps_s: f64 },
}

impl SurfaceMaterial {
    /// Parse a user-friendly material name (`"pec"`, `"gold"`, `"silica"`, `"sapphire"`, `"sin"`,
    /// or `"eps=3.8"`).
    pub fn parse(name: &str) -> Result<Self> {
        let low = name.trim().to_ascii_lowercase();
        if let Some(rest) = low.strip_prefix("eps=") {
            let eps_s: f64 = rest.parse()?;
            if eps_s < 1.0 {
                bail!("dielectric permittivity eps_s ({eps_s}) must be >= 1.0");
            }
            return Ok(Self::StaticDielectric { eps_s });
        }
        match low.as_str() {
            "pec" | "conductor" | "metal" | "ideal" => Ok(Self::PerfectConductor),
            "gold" | "au" => Ok(Self::GoldDrude),
            "silica" | "sio2" | "fused-silica" | "fused_silica" | "glass" => Ok(Self::FusedSilica),
            "sapphire" | "al2o3" => Ok(Self::Sapphire),
            "sin" | "si3n4" | "silicon-nitride" | "silicon_nitride" => Ok(Self::SiliconNitride),
            _ => bail!(
                "unknown surface material `{name}` (supported: pec, gold, silica, sapphire, sin, eps=<val>)"
            ),
        }
    }

    pub fn label(&self) -> String {
        match *self {
            Self::PerfectConductor => "PerfectConductor".to_string(),
            Self::GoldDrude => "Gold(Drude)".to_string(),
            Self::FusedSilica => "FusedSilica(SiO2)".to_string(),
            Self::Sapphire => "Sapphire(Al2O3)".to_string(),
            Self::SiliconNitride => "SiliconNitride(Si3N4)".to_string(),
            Self::StaticDielectric { eps_s } => format!("Dielectric(eps={eps_s:.3})"),
        }
    }

    /// Static electrostatic image reflection factor `beta_0 = (eps(0) - 1) / (eps(0) + 1)`.
    pub fn beta_static(&self) -> f64 {
        match *self {
            Self::PerfectConductor | Self::GoldDrude => 1.0,
            Self::FusedSilica => (3.81 - 1.0) / (3.81 + 1.0),
            Self::Sapphire => (9.40 - 1.0) / (9.40 + 1.0),
            Self::SiliconNitride => (7.50 - 1.0) / (7.50 + 1.0),
            Self::StaticDielectric { eps_s } => {
                if eps_s.is_infinite() {
                    1.0
                } else {
                    (eps_s - 1.0) / (eps_s + 1.0)
                }
            }
        }
    }

    /// Dielectric permittivity `eps(i xi)` at imaginary frequency `xi_au` in Hartrees
    /// (`f64::INFINITY` for `PerfectConductor`).
    #[inline]
    pub fn eps_imag_freq(&self, xi_au: f64) -> f64 {
        match *self {
            Self::PerfectConductor => f64::INFINITY,
            Self::GoldDrude => {
                let wp = 9.0 / HA_TO_EV;
                let gam = 0.035 / HA_TO_EV;
                let x = xi_au.max(1.0e-12);
                1.0 + (wp * wp) / (x * (x + gam))
            }
            Self::FusedSilica => {
                let w_ir = 0.11 / HA_TO_EV;
                let w_uv = 13.4 / HA_TO_EV;
                1.0 + 1.69 / (1.0 + (xi_au / w_ir).powi(2)) + 1.12 / (1.0 + (xi_au / w_uv).powi(2))
            }
            Self::Sapphire => {
                let w_ir = 0.08 / HA_TO_EV;
                let w_uv = 13.0 / HA_TO_EV;
                1.0 + 6.32 / (1.0 + (xi_au / w_ir).powi(2)) + 2.08 / (1.0 + (xi_au / w_uv).powi(2))
            }
            Self::SiliconNitride => {
                let w_ir = 0.11 / HA_TO_EV;
                let w_uv = 11.0 / HA_TO_EV;
                1.0 + 3.50 / (1.0 + (xi_au / w_ir).powi(2)) + 3.00 / (1.0 + (xi_au / w_uv).powi(2))
            }
            Self::StaticDielectric { eps_s } => eps_s,
        }
    }

    /// Fresnel reflection coefficients `(r_p, r_s)` at imaginary frequency `xi_au` and
    /// dimensionless normal wavevector parameter `t = kappa * c / xi >= 1`.
    #[inline]
    pub fn fresnel_rp_rs(&self, xi_au: f64, t: f64) -> (f64, f64) {
        let eps = self.eps_imag_freq(xi_au);
        if !eps.is_finite() || eps > 1.0e14 {
            return (1.0, -1.0);
        }
        let s = (eps - 1.0 + t * t).max(0.0).sqrt();
        let rp = (eps * t - s) / (eps * t + s);
        let rs = (t - s) / (t + s);
        (rp, rs)
    }
}

/// Dipole transition oscillator `(de_au, weight_au)` contributing `weight_au * de_au / (de_au^2 + xi^2)`
/// to the isotropic imaginary-frequency dynamic polarizability `alpha(i xi)`.
///
/// For an atomic state with total angular momentum `J`, each transition `|0> -> |k>` carries
/// `weight_au = (2 / (3 * (2J + 1))) * |<k || d || 0>|^2`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DipoleOscillator {
    pub de_au: f64,
    pub weight_au: f64,
}

/// Evaluate isotropic imaginary-frequency polarizability `alpha(i xi)` in `a0^3`.
#[inline]
pub fn eval_alpha_imag_freq(
    oscillators: &[DipoleOscillator],
    alpha_core_au: f64,
    omega_core_au: f64,
    xi_au: f64,
) -> f64 {
    let xi2 = xi_au * xi_au;
    let mut sum = 0.0;
    for o in oscillators {
        let de = o.de_au;
        sum += o.weight_au * de / (de * de + xi2);
    }
    if alpha_core_au > 0.0 {
        let wc = omega_core_au.max(0.1);
        sum += alpha_core_au / (1.0 + xi2 / (wc * wc));
    }
    sum
}

/// Exact `n`-point Gauss-Legendre nodes and weights on `[-1, 1]` via Golub-Welsch.
fn gauss_legendre(n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut j = Mat::<f64>::zeros(n, n);
    for k in 1..n {
        let kf = k as f64;
        let b = kf / (4.0 * kf * kf - 1.0).sqrt();
        j[(k - 1, k)] = b;
        j[(k, k - 1)] = b;
    }
    let (evals, evecs) = symmetric_eigen(&j);
    let weights: Vec<f64> = (0..n).map(|k| 2.0 * evecs[(0, k)] * evecs[(0, k)]).collect();
    (evals, weights)
}

/// One point along a planar Casimir-Polder potential curve `U_CP(z)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CasimirPolderPoint {
    pub z_um: f64,
    pub z_a0: f64,
    /// Full retarded QED Casimir-Polder potential `U_CP(z)` in `kHz` (negative = attractive).
    pub u_cp_khz: f64,
    /// Full retarded QED Casimir-Polder potential `U_CP(z)` in `MHz`.
    pub u_cp_mhz: f64,
    /// Non-retarded van der Waals asymptote `-C_3 / z^3` in `kHz`.
    pub u_vdw_khz: f64,
    /// Retarded Casimir-Polder asymptote `-C_4 / z^4` in `kHz`.
    pub u_ret_khz: f64,
    /// Effective local power-law exponent `-d ln|U_CP| / d ln z` (`3` short-range, `4` retarded).
    pub eff_exponent: f64,
}

/// Complete planar atom-surface Casimir-Polder calculation result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CasimirPolderResult {
    pub species: String,
    pub state: String,
    pub material: String,
    pub alpha0_au: f64,
    /// Non-retarded van der Waals coefficient `C_3` in atomic units (`E_h a0^3`).
    pub c3_au: f64,
    /// Non-retarded van der Waals coefficient `C_3` in `kHz um^3`.
    pub c3_khz_um3: f64,
    /// Retarded Casimir-Polder coefficient `C_4` in atomic units (`E_h a0^4`).
    pub c4_au: f64,
    /// Retarded Casimir-Polder coefficient `C_4` in `kHz um^4`.
    pub c4_khz_um4: f64,
    /// Crossover distance `z_cross = C_4 / C_3` in micrometers.
    pub crossover_um: f64,
    pub curve: Vec<CasimirPolderPoint>,
}

/// Evaluate the exact retarded QED Casimir-Polder Lifshitz potential `U_CP(z)` in Hartrees
/// at distance `z_a0` (in Bohr) above a planar `material` using a stiffness-free transformed
/// Wick quadrature `(xi, y = 2 xi (t - 1) z / c)`.
pub fn eval_casimir_polder_au(
    oscillators: &[DipoleOscillator],
    alpha_core_au: f64,
    omega_core_au: f64,
    material: SurfaceMaterial,
    z_a0: f64,
) -> f64 {
    if z_a0 <= 0.0 {
        return 0.0;
    }
    let (xg, wg) = gauss_legendre(48);
    let (yg, wy) = gauss_legendre(36);

    // Choose xi scale matched to BOTH the atomic transition scale and the retardation scale c/(2z)
    let w_ret = C_AU / (2.0 * z_a0);
    let w_atom = oscillators
        .iter()
        .max_by(|a, b| a.weight_au.abs().total_cmp(&b.weight_au.abs()))
        .map(|o| o.de_au.abs())
        .unwrap_or(0.08)
        .max(1.0e-4);
    let s_xi = (w_ret * w_atom).sqrt().clamp(1.0e-5, 2.0);
    // Map y in [0, inf) via y = 3.0 * (1 + u) / (1 - u) for smooth e^{-y} quadrature
    let s_y = 3.0_f64;

    let mut total = 0.0_f64;
    for (&u_x, &w_x) in xg.iter().zip(wg.iter()) {
        let one_m = (1.0 - u_x).max(1.0e-12);
        let xi = s_xi * (1.0 + u_x) / one_m;
        let dxi = 2.0 * s_xi / (one_m * one_m) * w_x;
        let x_ret = 2.0 * xi * z_a0 / C_AU;
        if x_ret > 700.0 {
            continue;
        }
        let alpha = eval_alpha_imag_freq(oscillators, alpha_core_au, omega_core_au, xi);
        if alpha.abs() < 1.0e-18 {
            continue;
        }
        let exp_x = (-x_ret).exp();
        let inv_x_ret = C_AU / (2.0 * xi * z_a0);

        let mut inner = 0.0_f64;
        for (&u_y, &w_y) in yg.iter().zip(wy.iter()) {
            let ym = (1.0 - u_y).max(1.0e-12);
            let y = s_y * (1.0 + u_y) / ym;
            if y > 700.0 {
                continue;
            }
            let dy = 2.0 * s_y / (ym * ym) * w_y;
            let t = 1.0 + y * inv_x_ret;
            let (rp, rs) = material.fresnel_rp_rs(xi, t);
            let kern = (2.0 * t * t - 1.0) * rp - rs;
            inner += (-y).exp() * kern * dy;
        }
        total += xi * xi * alpha * exp_x * inner * dxi;
    }

    -total / (4.0 * PI * C_AU * C_AU * z_a0)
}

/// Compute exact non-retarded `C_3` (in `E_h a0^3`) and exact retarded `C_4` (in `E_h a0^4`)
/// coefficients for a planar `material`.
pub fn compute_c3_c4_au(
    oscillators: &[DipoleOscillator],
    alpha_core_au: f64,
    omega_core_au: f64,
    material: SurfaceMaterial,
) -> (f64, f64) {
    // C_3 = (1 / (4 pi)) * int_0^inf dxi alpha(i xi) * (eps(i xi) - 1) / (eps(i xi) + 1)
    let (xg, wg) = gauss_legendre(64);
    let w_atom = oscillators
        .iter()
        .max_by(|a, b| a.weight_au.abs().total_cmp(&b.weight_au.abs()))
        .map(|o| o.de_au.abs())
        .unwrap_or(0.1)
        .max(1.0e-4);
    let s_xi = w_atom.clamp(1.0e-3, 1.0);
    let mut c3_int = 0.0_f64;
    for (&u_x, &w_x) in xg.iter().zip(wg.iter()) {
        let one_m = (1.0 - u_x).max(1.0e-12);
        let xi = s_xi * (1.0 + u_x) / one_m;
        let dxi = 2.0 * s_xi / (one_m * one_m) * w_x;
        let alpha = eval_alpha_imag_freq(oscillators, alpha_core_au, omega_core_au, xi);
        let eps = material.eps_imag_freq(xi);
        let beta = if !eps.is_finite() || eps > 1.0e14 { 1.0 } else { (eps - 1.0) / (eps + 1.0) };
        c3_int += alpha * beta * dxi;
    }
    let c3_au = c3_int / (4.0 * PI);

    // Exact retarded C_4 = (3 c alpha(0) / (8 pi)) * phi_ret(eps_s), where
    // phi_ret(eps_s) = (1/3) * int_1^inf dt (1 / (2 t^4)) * [(2 t^2 - 1) r_p(0, t) - r_s(0, t)] * ...
    // Evaluated exactly via: C_4 = (c alpha(0) / (2 pi)) * int_1^inf dt [ (2 t^2 - 1) r_p(0, t) - r_s(0, t) ] / (8 t^4) * 3 ...
    // Let's verify directly:
    // U_ret(z) = -alpha(0) / (2 pi c^3) * int_1^inf dt [(2t^2 - 1) r_p(0, t) - r_s(0, t)] * (3 c^4 / (8 t^4 z^4))
    //          = -(3 c alpha(0) / (16 pi z^4)) * int_1^inf dt [(2t^2 - 1) r_p(0, t) - r_s(0, t)] / t^4.
    // Check PEC (r_p = 1, r_s = -1): int_1^inf (2 t^2 / t^4) dt = 2 * 1 = 2 => C_4 = 3 c alpha(0) / (8 pi)! EXACT!
    let alpha0 = eval_alpha_imag_freq(oscillators, alpha_core_au, omega_core_au, 0.0);
    let mut phi_int = 0.0_f64;
    // Substitute t = 1 / u, u in (0, 1], dt / t^4 = u^2 du!
    for (&u_x, &w_x) in xg.iter().zip(wg.iter()) {
        let u = 0.5 * (u_x + 1.0);
        if u < 1.0e-12 {
            continue;
        }
        let du = 0.5 * w_x;
        let t = 1.0 / u;
        let (rp, rs) = material.fresnel_rp_rs(0.0, t);
        let term = ((2.0 * t * t - 1.0) * rp - rs) * u * u;
        phi_int += term * du;
    }
    let c4_au = (3.0 * C_AU * alpha0 / (16.0 * PI)) * phi_int;

    (c3_au, c4_au)
}

/// Compute a logarithmically spaced Casimir-Polder curve `U_CP(z)` from `z_min_um` to `z_max_um`.
#[allow(clippy::too_many_arguments)]
pub fn compute_casimir_polder_curve(
    species: String,
    state: String,
    oscillators: &[DipoleOscillator],
    alpha_core_au: f64,
    omega_core_au: f64,
    material: SurfaceMaterial,
    z_min_um: f64,
    z_max_um: f64,
    steps: usize,
) -> Result<CasimirPolderResult> {
    if z_min_um <= 0.0 || z_max_um <= z_min_um {
        bail!("invalid surface distance range [{z_min_um}, {z_max_um}] um");
    }
    let n_pts = steps.clamp(2, 200);
    let alpha0_au = eval_alpha_imag_freq(oscillators, alpha_core_au, omega_core_au, 0.0);
    let (c3_au, c4_au) = compute_c3_c4_au(oscillators, alpha_core_au, omega_core_au, material);
    let c3_khz_um3 = c3_au * C3_AU_TO_KHZ_UM3;
    let c4_khz_um4 = c4_au * C4_AU_TO_KHZ_UM4;
    let crossover_um = if c3_khz_um3.abs() > 1.0e-18 { c4_khz_um4 / c3_khz_um3 } else { 0.0 };

    let ln_min = z_min_um.ln();
    let ln_max = z_max_um.ln();
    let z_vals: Vec<f64> = (0..n_pts)
        .map(|i| (ln_min + (ln_max - ln_min) * (i as f64) / ((n_pts - 1) as f64)).exp())
        .collect();
    let u_au_vals: Vec<f64> = z_vals
        .iter()
        .map(|&z_um| {
            eval_casimir_polder_au(
                oscillators,
                alpha_core_au,
                omega_core_au,
                material,
                z_um / A0_UM,
            )
        })
        .collect();

    let mut curve = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let z_um = z_vals[i];
        let z_a0 = z_um / A0_UM;
        let u_khz = u_au_vals[i] * HA_TO_MHZ * 1.0e3;
        let u_vdw_khz = -c3_khz_um3 / (z_um * z_um * z_um);
        let u_ret_khz = -c4_khz_um4 / (z_um * z_um * z_um * z_um);
        let eff_exponent = if i == 0 {
            let dz = (z_vals[1] / z_vals[0]).ln();
            -((u_au_vals[1].abs() / u_au_vals[0].abs().max(1.0e-30)).ln()) / dz
        } else if i + 1 == n_pts {
            let dz = (z_vals[i] / z_vals[i - 1]).ln();
            -((u_au_vals[i].abs() / u_au_vals[i - 1].abs().max(1.0e-30)).ln()) / dz
        } else {
            let dz = (z_vals[i + 1] / z_vals[i - 1]).ln();
            -((u_au_vals[i + 1].abs() / u_au_vals[i - 1].abs().max(1.0e-30)).ln()) / dz
        };
        curve.push(CasimirPolderPoint {
            z_um,
            z_a0,
            u_cp_khz: u_khz,
            u_cp_mhz: u_khz * 1.0e-3,
            u_vdw_khz,
            u_ret_khz,
            eff_exponent,
        });
    }

    Ok(CasimirPolderResult {
        species,
        state,
        material: material.label(),
        alpha0_au,
        c3_au,
        c3_khz_um3,
        c4_au,
        c4_khz_um4,
        crossover_um,
        curve,
    })
}

/// Compute exact retarded QED Casimir-Polder potential curve for an alkali ground state
/// using `AlkaliAtom`'s relativistic FE-DVR + exchange-RPA dipole oscillator spectrum.
pub fn compute_alkali_ground_surface_cp(
    atom: &AlkaliAtom,
    material: SurfaceMaterial,
    z_min_um: f64,
    z_max_um: f64,
    steps: usize,
) -> Result<CasimirPolderResult> {
    let n0 = atom.data.n_base(0);
    let e0 = atom.energy_au(n0, 0, 0.5);
    let j0 = 0.5_f64;
    let pref = 2.0 / (3.0 * (2.0 * j0 + 1.0)); // = 1/3
    let mut oscs: Vec<DipoleOscillator> = Vec::new();
    let n_p_min = atom.data.n_base(1);
    for &j_p in &[0.5_f64, 1.5_f64] {
        for n_p in n_p_min..=(n_p_min + 18) {
            let ep = atom.energy_au(n_p, 1, j_p);
            let de = ep - e0;
            if de <= 1.0e-6 {
                continue;
            }
            let d_red = atom.reduced_e1(n0, 0, 0.5, n_p, 1, j_p);
            if d_red.abs() > 1.0e-6 {
                oscs.push(DipoleOscillator { de_au: de, weight_au: pref * d_red * d_red });
            }
        }
    }
    let alpha_core = atom.data.alpha_d_core_au.value;
    // Characteristic closed-core excitation energy (approximate ion-core resonance scale in Ha)
    let omega_core = (atom.data.ip_cm.value / HA_TO_CM) * 3.5;
    let state = format!("{n0}S1/2");
    compute_casimir_polder_curve(
        atom.data.species.clone(),
        state,
        &oscs,
        alpha_core,
        omega_core,
        material,
        z_min_um,
        z_max_um,
        steps,
    )
}

/// Compute exact retarded QED Casimir-Polder potential curve for a divalent clock state
/// (`"1S0"` or `"3P0"`) using `DivalentAtom`'s ab initio `CI + MBPT(GW) + RPA` oscillator spectrum.
pub fn compute_divalent_clock_surface_cp(
    atom: &DivalentAtom,
    is_3p0: bool,
    material: SurfaceMaterial,
    z_min_um: f64,
    z_max_um: f64,
    steps: usize,
) -> Result<CasimirPolderResult> {
    let ci = crate::ci_rpa::solve_divalent_ci_rpa_cached(
        atom.data.z.value,
        is_3p0,
        atom.data.mqdt.as_ref().map(|m| &m.low_n_levels_cm),
        None,
    )?;
    let raw_oscs = if is_3p0 { &ci.osc_3p0 } else { &ci.osc_1s0 };
    let oscs: Vec<DipoleOscillator> = raw_oscs
        .iter()
        .filter(|o| o.de_au > 1.0e-6 && o.d_au.abs() > 1.0e-7)
        .map(|o| DipoleOscillator { de_au: o.de_au, weight_au: (2.0 / 3.0) * o.d_au * o.d_au })
        .collect();
    let omega_core = (atom.data.ip_cm.value / HA_TO_CM) * 4.0;
    let state = if is_3p0 { "3P0".to_string() } else { "1S0".to_string() };
    compute_casimir_polder_curve(
        atom.data.species.clone(),
        state,
        &oscs,
        ci.alpha_core_0_au,
        omega_core,
        material,
        z_min_um,
        z_max_um,
        steps,
    )
}

/// Evaluate exact Cartesian-to-spherical image-dipole interaction weight matrix `w11_img[q1+1][q2+1]`
/// (in atomic units `1 / a0^3`, to be contracted directly with `T^(1)_{q1}(A) * T^(1)_{q2}(B)` in
/// [`crate::pair_3d::compute_pair_3d`]).
///
/// For two atoms at `r_1` (height `z_1` above planar surface with unit normal `n_hat`) and
/// `r_2 = r_1 + R_vec` (height `z_2 = z_1 + R_vec . n_hat > 0`), the reflected image of atom 2
/// sits at `r_2^img = r_2 - 2 z_2 n_hat` with reflected dipole `d_2^img = (2 n_hat n_hat^T - I) d_2`.
/// The image-mediated interaction between real dipoles `d_1` and `d_2` is:
/// `V_img = beta_0 * d_1^T * T(r_1 - r_2^img) * (2 n_hat n_hat^T - I) * d_2`,
/// where `T_{ab}(u) = (delta_{ab} - 3 u_hat_a u_hat_b) / |u|^3`.
pub fn image_dipole_spherical_weights(
    r_vec_a0: [f64; 3],
    surface: &PlanarSurfaceGeometry,
) -> Option<[[colmat::c64; 3]; 3]> {
    let z1 = surface.z_um / A0_UM;
    if z1 <= 0.0 || surface.beta_0 <= 1.0e-15 {
        return None;
    }
    let n = surface.unit_normal();
    let r_dot_n = r_vec_a0[0] * n[0] + r_vec_a0[1] * n[1] + r_vec_a0[2] * n[2];
    let z2 = z1 + r_dot_n;
    if z2 <= 1.0 {
        return None;
    }

    // Displacement from atom 2's image to atom 1: u = r_1 - r_2^img = -R_vec + 2 z_2 n_hat
    let u = [
        -r_vec_a0[0] + 2.0 * z2 * n[0],
        -r_vec_a0[1] + 2.0 * z2 * n[1],
        -r_vec_a0[2] + 2.0 * z2 * n[2],
    ];
    let u2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2];
    let u_mag = u2.sqrt();
    if u_mag < 1.0 {
        return None;
    }
    let u_hat = [u[0] / u_mag, u[1] / u_mag, u[2] / u_mag];
    let inv_u3 = surface.beta_0 / (u2 * u_mag);

    // Build 3x3 Cartesian tensor G_img[a][b] = beta_0 * sum_g T[a][g](u) * R_n[g][b]
    // where R_n[g][b] = 2 n_g n_b - delta_{gb}
    let mut g_cart = [[0.0_f64; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let mut acc = 0.0;
            for g in 0..3 {
                let t_ag = ((if a == g { 1.0 } else { 0.0 }) - 3.0 * u_hat[a] * u_hat[g]) * inv_u3;
                let r_gb = 2.0 * n[g] * n[b] - (if g == b { 1.0 } else { 0.0 });
                acc += t_ag * r_gb;
            }
            g_cart[a][b] = acc;
        }
    }

    // Express Cartesian components `r_a = sum_{q in {-1,0,+1}} U[a][q+1] * r C^(1)_q`:
    //   r_x = +(1/sqrt(2)) T_{-1} - (1/sqrt(2)) T_{+1}
    //   r_y = +(i/sqrt(2)) T_{-1} + (i/sqrt(2)) T_{+1}
    //   r_z = T_0
    // Then sum_{a,b} r_{1,a} G_{ab} r_{2,b} = sum_{q1, q2} W_img[q1][q2] T^(1)_{q1}(1) T^(1)_{q2}(2),
    // where W_img[q1][q2] = sum_{a,b} U[a][q1] * G_cart[a][b] * U[b][q2].
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let u_mat: [[colmat::c64; 3]; 3] = [
        [colmat::c64::new(inv_s2, 0.0), colmat::c64::new(0.0, 0.0), colmat::c64::new(-inv_s2, 0.0)],
        [colmat::c64::new(0.0, inv_s2), colmat::c64::new(0.0, 0.0), colmat::c64::new(0.0, inv_s2)],
        [colmat::c64::new(0.0, 0.0), colmat::c64::new(1.0, 0.0), colmat::c64::new(0.0, 0.0)],
    ];

    let mut w_img = [[colmat::c64::new(0.0, 0.0); 3]; 3];
    for q1 in 0..3 {
        for q2 in 0..3 {
            let mut acc = colmat::c64::new(0.0, 0.0);
            for a in 0..3 {
                let u_a = u_mat[a][q1];
                if u_a.re == 0.0 && u_a.im == 0.0 {
                    continue;
                }
                for b in 0..3 {
                    let u_b = u_mat[b][q2];
                    if u_b.re == 0.0 && u_b.im == 0.0 {
                        continue;
                    }
                    acc += u_a * colmat::c64::new(g_cart[a][b], 0.0) * u_b;
                }
            }
            w_img[q1][q2] = acc;
        }
    }
    Some(w_img)
}

/// Evaluate the non-retarded planar surface Casimir-Polder shift for a Rydberg state
/// `Delta E_surf = -(beta_0 / 12 z^3) <r^2> * (1 + (1/2)<P_2(n_hat . r_hat)>)` (in MHz and GHz)
/// directly from `<r^2>` for isotropic `S` states (where `<P_2> = 0`).
pub fn rydberg_s_surface_shift_mhz(r2_a02: f64, z_um: f64, beta_0: f64) -> (f64, f64) {
    let z_a0 = z_um / A0_UM;
    let de_au = -beta_0 * r2_a02 / (12.0 * z_a0 * z_a0 * z_a0);
    (de_au * HA_TO_MHZ, de_au * HA_TO_GHZ)
}
