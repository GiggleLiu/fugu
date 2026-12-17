//! Active-space hyperfine matrices and the linked SD magnetic functional.

use super::operator::{
    e2_hfs_angular, m1_angular, quadrupole_integral, quadrupole_weights, radial_integral,
    radial_weights, NuclearMagnetizationModel, NuclearQuadrupoleModel,
};
use crate::dcb::all_order::{
    linked_rank_one_blocks, ActiveOrb, CoulombSpace, LccsdCore, LccsdValence, OperatorParity,
};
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

/// Signed reduced electronic matrix element and topology-resolved insertions.
/// All fields except `normalized` and `norm_factor` are unnormalized.
#[derive(Clone, Debug)]
pub struct M1CcsdBlocks {
    /// Connected numerator blocks in bra/ket order [1, T1, T2, S1, S2].
    pub blocks: [[f64; 5]; 5],
    /// Insertion on a particle line between valence doubles in block (4,4).
    pub valence_particle: f64,
    /// Insertion on a core hole between valence doubles in block (4,4).
    pub valence_hole: f64,
    /// Internal particle-line insertion between core doubles in block (2,2).
    pub core_particle: f64,
    /// Internal hole-line insertion between core doubles in block (2,2).
    pub core_hole: f64,
    /// Sum of the 25 signed blocks, in inverse squared Bohr radii.
    pub numerator: f64,
    /// Linked normalization 1 / sqrt((1 + N_w)(1 + N_v)).
    pub norm_factor: f64,
    /// Normalized reduced matrix element, in inverse squared Bohr radii.
    pub normalized: f64,
}

/// Evaluate the linked SD matrix-element functional with the supplied core
/// and valence amplitudes. Use `solve_ccsd_core` and `solve_ccsd_valence`
/// for nonlinear CCSD amplitudes. The structure-radiation numerator is all
/// of (4,4) plus the internal insertions `core_particle + core_hole` from
/// (2,2). The rest of (2,2) contains the external-leg blocking contractions.
pub fn m1_ccsd_blocks(
    cs: &CoulombSpace,
    z_m1: &[f64],
    core: &LccsdCore,
    w: &LccsdValence,
    v: &LccsdValence,
) -> M1CcsdBlocks {
    let raw = linked_rank_one_blocks(cs, z_m1, OperatorParity::Even, core, w, v);
    let numerator = raw.blocks.iter().flatten().sum::<f64>();
    let norm_factor = ((1.0 + w.norm_n_v) * (1.0 + v.norm_n_v)).sqrt().recip();
    M1CcsdBlocks {
        blocks: raw.blocks,
        valence_particle: raw.valence_particle,
        valence_hole: raw.valence_hole,
        core_particle: raw.core_particle,
        core_hole: raw.core_hole,
        numerator,
        norm_factor,
        normalized: numerator * norm_factor,
    }
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/hyperfine/ccsd.rs"]
mod tests;
