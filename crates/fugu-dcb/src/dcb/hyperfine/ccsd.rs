//! Active-space hyperfine operator matrices on four-component DKB spinors.

use super::operator::{
    e2_hfs_angular, m1_angular, quadrupole_integral, quadrupole_weights, radial_integral,
    radial_weights, NuclearMagnetizationModel, NuclearQuadrupoleModel,
};
use crate::dcb::all_order::{ActiveOrb, CoulombSpace};
use crate::dcb::dirac_fock::DiracFockAtom;

/// Bare electronic M1 tensor on the active spinors, indexed as
/// `matrix[bra * cs.orbs.len() + ket]`. Units are inverse squared Bohr radii.
pub fn reduced_m1_matrix(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    model: NuclearMagnetizationModel,
) -> Vec<f64> {
    reduced_m1_on_orbs(df, &cs.orbs, model)
}

pub(crate) fn reduced_m1_on_orbs(
    df: &DiracFockAtom,
    orbs: &[ActiveOrb],
    model: NuclearMagnetizationModel,
) -> Vec<f64> {
    let field = radial_weights(df, model);
    reduced_matrix_on_orbs(orbs, m1_angular, |a, b| radial_integral(df, &field, a, b))
}

/// Bare electronic E2 hyperfine tensor on the active spinors, indexed as
/// `matrix[bra * cs.orbs.len() + ket]`. Units are inverse cubed Bohr radii.
pub fn reduced_e2_hfs_matrix(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    model: NuclearQuadrupoleModel,
) -> Vec<f64> {
    reduced_e2_hfs_on_orbs(df, &cs.orbs, model)
}

pub(crate) fn reduced_e2_hfs_on_orbs(
    df: &DiracFockAtom,
    orbs: &[ActiveOrb],
    model: NuclearQuadrupoleModel,
) -> Vec<f64> {
    let field = quadrupole_weights(df, model);
    reduced_matrix_on_orbs(orbs, e2_hfs_angular, |a, b| quadrupole_integral(df, &field, a, b))
}

fn reduced_matrix_on_orbs(
    orbs: &[ActiveOrb],
    angular: impl Fn(i32, i32) -> f64,
    radial: impl Fn((&[f64], &[f64]), (&[f64], &[f64])) -> f64,
) -> Vec<f64> {
    let n = orbs.len();
    let mut matrix = vec![0.; n * n];
    for (i, a) in orbs.iter().enumerate() {
        for (j, b) in orbs[..=i].iter().enumerate() {
            let forward = angular(a.kappa, b.kappa);
            if forward == 0. {
                continue;
            }
            let r = radial((&a.p, &a.q), (&b.p, &b.q));
            matrix[i * n + j] = forward * r;
            matrix[j * n + i] = angular(b.kappa, a.kappa) * r;
        }
    }
    matrix
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/hyperfine/ccsd.rs"]
mod tests;
