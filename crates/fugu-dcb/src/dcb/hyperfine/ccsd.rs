//! Active-space hyperfine operator matrices on four-component DKB spinors.

use super::operator::{
    e2_hfs_angular, m1_angular, quadrupole_integral, quadrupole_weights, radial_integral,
    radial_weights, NuclearMagnetizationModel, NuclearQuadrupoleModel,
};
use crate::dcb::all_order::{ActiveOrb, CoulombSpace};
use crate::dcb::dirac_fock::DiracFockAtom;
use crate::dcb::multipole::reduced_matrix_on_orbs;

/// Bare electronic M1 tensor on the active spinors, indexed as
/// `matrix[bra * cs.orbs.len() + ket]`. Units are inverse squared Bohr radii.
pub fn reduced_m1_matrix(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    model: NuclearMagnetizationModel,
) -> Vec<f64> {
    reduced_m1_on_orbs(df, &cs.orbs, model)
}

#[doc(hidden)]
pub fn reduced_m1_on_orbs(
    df: &DiracFockAtom,
    orbs: &[ActiveOrb],
    model: NuclearMagnetizationModel,
) -> Vec<f64> {
    let field = radial_weights(df, model);
    reduced_matrix_on_orbs(
        orbs,
        |a, b| m1_angular(a.kappa, b.kappa),
        |a, b| radial_integral(df, &field, a, b),
    )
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

#[doc(hidden)]
pub fn reduced_e2_hfs_on_orbs(
    df: &DiracFockAtom,
    orbs: &[ActiveOrb],
    model: NuclearQuadrupoleModel,
) -> Vec<f64> {
    let field = quadrupole_weights(df, model);
    reduced_matrix_on_orbs(
        orbs,
        |a, b| e2_hfs_angular(a.kappa, b.kappa),
        |a, b| quadrupole_integral(df, &field, a, b),
    )
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/hyperfine/ccsd.rs"]
mod tests;
