//! Four-component electromagnetic multipoles in the length and static-field limits.

use crate::angular::{ck_j, wigner6j};
use crate::constants::{ALPHA_FS, G_S, TIME_AU_S};
use crate::dcb::all_order::{ActiveOrb, CoulombSpace};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa, DiracSpinor};
use crate::dcb::ci_mbpt::phase_f;
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::hyperfine::m1_angular;

/// Spontaneous E1 decay rate in s⁻¹ for a photon energy in Hartree.
pub fn einstein_a_e1_s_inv(omega_au: f64, j_upper: f64, reduced_e1_ea0: f64) -> f64 {
    if omega_au <= 0.0 {
        return 0.0;
    }
    (4.0 / 3.0) * ALPHA_FS.powi(3) * omega_au.powi(3) * reduced_e1_ea0.powi(2)
        / ((2.0 * j_upper + 1.0) * TIME_AU_S)
}

/// Spontaneous E2 decay rate in s⁻¹ for a photon energy in Hartree.
pub fn einstein_a_e2_s_inv(omega_au: f64, j_upper: f64, reduced_e2_ea02: f64) -> f64 {
    if omega_au <= 0.0 {
        return 0.0;
    }
    (1.0 / 15.0) * ALPHA_FS.powi(5) * omega_au.powi(5) * reduced_e2_ea02.powi(2)
        / ((2.0 * j_upper + 1.0) * TIME_AU_S)
}

/// Spontaneous M1 decay rate in s⁻¹ for a photon energy in Hartree.
pub fn einstein_a_m1_s_inv(omega_au: f64, j_upper: f64, reduced_m1_mu_b: f64) -> f64 {
    if omega_au <= 0.0 {
        return 0.0;
    }
    (1.0 / 3.0) * ALPHA_FS.powi(5) * omega_au.powi(3) * reduced_m1_mu_b.powi(2)
        / ((2.0 * j_upper + 1.0) * TIME_AU_S)
}

/// Reduced length-form E1 tensor in units of `e a0`.
pub fn reduced_e1(df: &DiracFockAtom, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
    df.reduced_e1_df(a, b)
}

/// Reduced E1 matrix in units of `e a0`, indexed by `bra * cs.n_orb() + ket`.
pub fn reduced_e1_matrix(cs: &CoulombSpace) -> &[f64] {
    &cs.z_e1
}

/// Reduced length-form E2 tensor in units of `e a0^2`.
pub fn reduced_e2(df: &DiracFockAtom, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
    let angular = ck_j(a.l, a.j, b.l, b.j, 2);
    if angular == 0.0 {
        return 0.0;
    }
    angular * electric_quadrupole_radial(df, (&a.p, &a.q), (&b.p, &b.q))
}

/// Reduced E2 matrix in units of `e a0^2`, indexed by `bra * cs.n_orb() + ket`.
pub fn reduced_e2_matrix(df: &DiracFockAtom, cs: &CoulombSpace) -> Vec<f64> {
    reduced_e2_on_orbs(df, &cs.orbs)
}

pub(crate) fn reduced_e2_on_orbs(df: &DiracFockAtom, orbs: &[ActiveOrb]) -> Vec<f64> {
    reduced_matrix_on_orbs(
        orbs,
        |a, b| ck_j(a.l, a.j, b.l, b.j, 2),
        |a, b| electric_quadrupole_radial(df, a, b),
    )
}

/// Reduced magnetic dipole tensor in Bohr magnetons. Its nonrelativistic limit
/// is L + 2S, with the Zeeman energy shift given by +μ_B g_J M_J B.
pub fn reduced_magnetic_dipole(df: &DiracFockAtom, a: &DiracSpinor, b: &DiracSpinor) -> f64 {
    let angular = m1_angular(a.kappa, b.kappa);
    if angular == 0.0 {
        return 0.0;
    }
    angular * magnetic_dipole_radial(df, (&a.p, &a.q), (&b.p, &b.q))
}

/// Reduced magnetic dipole matrix in Bohr magnetons, indexed by `bra * cs.n_orb() + ket`.
pub fn reduced_magnetic_dipole_matrix(df: &DiracFockAtom, cs: &CoulombSpace) -> Vec<f64> {
    reduced_magnetic_dipole_on_orbs(df, &cs.orbs)
}

pub(crate) fn reduced_magnetic_dipole_on_orbs(df: &DiracFockAtom, orbs: &[ActiveOrb]) -> Vec<f64> {
    reduced_matrix_on_orbs(
        orbs,
        |a, b| m1_angular(a.kappa, b.kappa),
        |a, b| magnetic_dipole_radial(df, a, b),
    )
}

/// Reduced magnetic dipole in Bohr magnetons with the free-electron anomalous
/// moment `(G_S - 2) β S`. Its nonrelativistic limit is `L + G_S S`.
pub fn reduced_magnetic_dipole_with_qed(
    df: &DiracFockAtom,
    a: &DiracSpinor,
    b: &DiracSpinor,
) -> f64 {
    reduced_magnetic_dipole(df, a, b)
        + magnetic_dipole_anomaly(df, a.kappa, b.kappa, (&a.p, &a.q), (&b.p, &b.q))
}

/// Reduced magnetic dipole matrix with the free-electron anomalous moment in
/// Bohr magnetons, indexed by `bra * cs.n_orb() + ket`.
pub fn reduced_magnetic_dipole_matrix_with_qed(df: &DiracFockAtom, cs: &CoulombSpace) -> Vec<f64> {
    reduced_magnetic_dipole_with_qed_on_orbs(df, &cs.orbs)
}

pub(crate) fn reduced_magnetic_dipole_with_qed_on_orbs(
    df: &DiracFockAtom,
    orbs: &[ActiveOrb],
) -> Vec<f64> {
    let mut matrix = reduced_magnetic_dipole_on_orbs(df, orbs);
    let n = orbs.len();
    for (p, a) in orbs.iter().enumerate() {
        for (q, b) in orbs[..=p].iter().enumerate() {
            let anomaly = magnetic_dipole_anomaly(df, a.kappa, b.kappa, (&a.p, &a.q), (&b.p, &b.q));
            matrix[p * n + q] += anomaly;
            if p != q {
                matrix[q * n + p] += phase_f(a.j - b.j) * anomaly;
            }
        }
    }
    matrix
}

/// Landé factor from a diagonal reduced magnetic dipole matrix element in Bohr magnetons.
pub fn lande_g(j: f64, reduced_m1_mu_b: f64) -> f64 {
    if j <= 0.0 {
        return 0.0;
    }
    reduced_m1_mu_b / (j * (j + 1.0) * (2.0 * j + 1.0)).sqrt()
}

type Radial<'a> = (&'a [f64], &'a [f64]);

fn electric_quadrupole_radial(
    df: &DiracFockAtom,
    (pa, qa): Radial<'_>,
    (pb, qb): Radial<'_>,
) -> f64 {
    df.grid
        .r
        .iter()
        .zip(&df.grid.w)
        .enumerate()
        .map(|(i, (&r, &w))| w * r * r * (pa[i] * pb[i] + qa[i] * qb[i]))
        .sum()
}

fn magnetic_dipole_radial(df: &DiracFockAtom, (pa, qa): Radial<'_>, (pb, qb): Radial<'_>) -> f64 {
    df.grid
        .r
        .iter()
        .zip(&df.grid.w)
        .enumerate()
        .map(|(i, (&r, &w))| w * r * (pa[i] * qb[i] + qa[i] * pb[i]))
        .sum::<f64>()
        / ALPHA_FS
}

fn magnetic_dipole_anomaly(
    df: &DiracFockAtom,
    ka: i32,
    kb: i32,
    (pa, qa): Radial<'_>,
    (pb, qb): Radial<'_>,
) -> f64 {
    let large = spin_dipole_angular(ka, kb);
    let small = spin_dipole_angular(-ka, -kb);
    if large == 0.0 && small == 0.0 {
        return 0.0;
    }
    // β reverses the sign of the lower-component contribution.
    (G_S - 2.0)
        * df.grid
            .w
            .iter()
            .enumerate()
            .map(|(i, &w)| w * (large * pa[i] * pb[i] - small * qa[i] * qb[i]))
            .sum::<f64>()
}

// Reduced S^(1) for spin-first (1/2, l) j spinors, as in ck_j.
fn spin_dipole_angular(ka: i32, kb: i32) -> f64 {
    let l = l_from_kappa(ka);
    if l != l_from_kappa(kb) {
        return 0.0;
    }
    let (ja, jb) = (j_from_kappa(ka), j_from_kappa(kb));
    let l = l as f64;
    phase_f(0.5 + l + jb + 1.0)
        * (1.5 * (2.0 * ja + 1.0) * (2.0 * jb + 1.0)).sqrt()
        * wigner6j(0.5, ja, l, jb, 0.5, 1.0)
}

pub(crate) fn reduced_matrix_on_orbs(
    orbs: &[ActiveOrb],
    angular: impl Fn(&ActiveOrb, &ActiveOrb) -> f64,
    radial: impl Fn(Radial<'_>, Radial<'_>) -> f64,
) -> Vec<f64> {
    let n = orbs.len();
    let mut matrix = vec![0.0; n * n];
    for (p, a) in orbs.iter().enumerate() {
        for (q, b) in orbs[..=p].iter().enumerate() {
            let forward = angular(a, b);
            if forward == 0.0 {
                continue;
            }
            let integral = radial((&a.p, &a.q), (&b.p, &b.q));
            matrix[p * n + q] = forward * integral;
            matrix[q * n + p] = angular(b, a) * integral;
        }
    }
    matrix
}

#[cfg(test)]
#[path = "../unit_tests/dcb/multipole.rs"]
mod tests;
