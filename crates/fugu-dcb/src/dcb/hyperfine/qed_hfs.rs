//! First-principles four-component radiative QED corrections to the magnetic-dipole
//! hyperfine interaction:
//! 1. Exact Pauli anomalous magnetic moment interaction
//!    `H_anom = -a_e (alpha / 2) beta Sigma . B_nuc(r)`
//!    in the exact radial units of [`super::operator::reduced_m1`], reproducing
//!    `+a_e` for `S1/2` and `+a_e / (2 kappa)` for all `l >= 1` (`P1/2, P3/2, D3/2, D5/2`)
//!    in the nonrelativistic limit with zero species-specific parameters.
//! 2. Magnetic-loop Uehling vacuum-polarization modification of the nuclear magnetic-dipole
//!    vector potential `A_nuc(r) -> A_nuc(r) [1 + I_Ueh^M1(r)]`.
//!
//! Note: electric-loop Uehling VP (`V_Ueh`), Wichmann-Kroll (`V_WK`), and Flambaum-Ginges
//! orbital-energy SE potentials are already applied inside `DiracFockAtom::solve` when
//! `cfg.qed_in_scf` is enabled, so they must NOT be added a second time here.

use std::f64::consts::PI;

use super::operator::{radial_weights, NuclearMagnetizationModel};
use crate::angular::{ck_l, wigner6j, wigner9j};
use crate::constants::{ALPHA_FS, C_AU};

/// CODATA 2022 electron magnetic moment anomaly `a_e = (g_e - 2) / 2`.
pub const ELECTRON_ANOMALY_AE: f64 = 1.159_652_180_59e-3;
use crate::dcb::all_order::ActiveOrb;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::nucleus::gauss_legendre_nodes_weights;

/// Dimensionless coordinate-space magnetic-dipole Uehling vacuum-polarization factor
/// `I_Ueh^M1(r) = (2 alpha / (3 pi)) int_1^inf dt (sqrt(t^2 - 1) / t^2) (1 + 1/(2 t^2)) (1 + 2 c r t) exp(-2 c r t)`.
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

/// Reduced matrix element `<l_a j_a || sigma^(1) || l_b j_b>` in the orbital-first convention.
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
    ph * ((2.0 * ja + 1.0) * (2.0 * jb + 1.0)).sqrt()
        * wigner6j(0.5, ja, la as f64, jb, 0.5, 1.0)
        * 6.0_f64.sqrt()
}

/// Reduced matrix element of `3 rhat (rhat . sigma) - sigma = -sqrt(10) [C^(2) x sigma^(1)]^(1)`.
pub fn dipole_sigma_angular(kappa_a: i32, kappa_b: i32) -> f64 {
    let la = l_from_kappa(kappa_a);
    let lb = l_from_kappa(kappa_b);
    let c2 = ck_l(la, lb, 2);
    if c2 == 0.0 {
        return 0.0;
    }
    let ja = j_from_kappa(kappa_a);
    let jb = j_from_kappa(kappa_b);
    -(30.0_f64).sqrt()
        * ((2.0 * ja + 1.0) * (2.0 * jb + 1.0)).sqrt()
        * wigner9j(la as f64, lb as f64, 2.0, 0.5, 0.5, 1.0, ja, jb, 1.0)
        * c2
        * 6.0_f64.sqrt()
}

/// Radial weights `(w_contact(r), w_dipole(r))` for `B_nuc(r) = (2/3) mu w_contact(r) + [3 rhat(mu.rhat) - mu] w_dipole(r)`
/// where `w_contact(r) = F'(r)/r^2` and `w_dipole(r) = F(r)/r^3 - F'(r)/(3 r^2)`.
fn b_nuc_weights(df: &DiracFockAtom, model: NuclearMagnetizationModel) -> (Vec<f64>, Vec<f64>) {
    let grid = &df.grid;
    let n = grid.r.len();
    let mut wc = vec![0.0; n];
    let mut wd = vec![0.0; n];
    match model {
        NuclearMagnetizationModel::UniformBall { r_mag_bohr } => {
            if r_mag_bohr <= 0.0 {
                for (i, &r) in grid.r.iter().enumerate() {
                    if r > 0.0 {
                        wd[i] = r.powi(-3);
                    }
                }
            } else {
                let inv_r3 = r_mag_bohr.powi(-3);
                for (i, &r) in grid.r.iter().enumerate() {
                    if r < r_mag_bohr {
                        wc[i] = 3.0 * inv_r3;
                    } else {
                        wd[i] = r.powi(-3);
                    }
                }
            }
        }
        NuclearMagnetizationModel::SingleParticleShell { r_mag_bohr, c_ln, .. } => {
            if r_mag_bohr <= 0.0 {
                for (i, &r) in grid.r.iter().enumerate() {
                    if r > 0.0 {
                        wd[i] = r.powi(-3);
                    }
                }
            } else {
                let inv_r3 = r_mag_bohr.powi(-3);
                for (i, &r) in grid.r.iter().enumerate() {
                    if r >= r_mag_bohr {
                        wd[i] = r.powi(-3);
                    } else if r > 0.0 {
                        let x = r / r_mag_bohr;
                        let f_prime_over_r2 = (3.0 - c_ln - 3.0 * c_ln * x.ln()) * inv_r3;
                        let f_over_r3 = (1.0 - c_ln * x.ln()) * inv_r3;
                        wc[i] = f_prime_over_r2;
                        wd[i] = f_over_r3 - f_prime_over_r2 / 3.0;
                    }
                }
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
            for (i, &r) in grid.r.iter().enumerate() {
                if r > 0.0 {
                    wd[i] = r.powi(-3);
                }
            }
        }
    }
    (wc, wd)
}

/// Add the exact 4c Pauli anomalous magnetic moment (`a_e`) and magnetic-loop Uehling VP
/// radiative corrections to an existing bare reduced `M1_hfs` matrix on `orbs`.
///
/// The finite-nucleus model MUST be non-point (`UniformBall`, `SingleParticleShell`, or
/// `FermiChargeLike`) so the `F'(r)/r^2` contact term is cleanly resolved on the radial grid.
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
    let w = &df.grid.w;
    let base_fw = include_uehling_m1.then(|| radial_weights(df, model));
    let ueh_fw: Option<Vec<f64>> = base_fw.map(|fw| {
        fw.into_iter().zip(df.grid.r.iter()).map(|(f, &r)| f * uehling_m1_kernel(r)).collect()
    });
    let (wc, wd) =
        if include_anom_ae { b_nuc_weights(df, model) } else { (Vec::new(), Vec::new()) };
    // Positive sign verified analytically and against 1H 1S1/2 (+a_e), 2P1/2 (+a_e/2), 2P3/2 (-a_e/4).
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
