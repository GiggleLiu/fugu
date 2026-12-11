//! Active-space hyperfine matrices and the linked SD magnetic functional.

use super::operator::{
    e2_hfs_angular, m1_angular, quadrupole_integral, quadrupole_weights, radial_integral,
    radial_weights, NuclearMagnetizationModel, NuclearQuadrupoleModel,
};
use crate::dcb::all_order::{
    linked_rank_one_blocks, CoulombSpace, LccsdCore, LccsdValence, OperatorParity,
};
use crate::dcb::dirac_fock::DiracFockAtom;

/// Bare electronic M1 tensor on the active spinors, indexed as
/// `matrix[bra * cs.orbs.len() + ket]`. Units are inverse squared Bohr radii.
pub fn reduced_m1_matrix(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    model: NuclearMagnetizationModel,
) -> Vec<f64> {
    let field = radial_weights(df, model);
    reduced_matrix(cs, m1_angular, |a, b| radial_integral(df, &field, a, b))
}

/// Bare electronic E2 hyperfine tensor on the active spinors, indexed as
/// `matrix[bra * cs.orbs.len() + ket]`. Units are inverse cubed Bohr radii.
pub fn reduced_e2_hfs_matrix(
    df: &DiracFockAtom,
    cs: &CoulombSpace,
    model: NuclearQuadrupoleModel,
) -> Vec<f64> {
    let field = quadrupole_weights(df, model);
    reduced_matrix(cs, e2_hfs_angular, |a, b| quadrupole_integral(df, &field, a, b))
}

fn reduced_matrix(
    cs: &CoulombSpace,
    angular: impl Fn(i32, i32) -> f64,
    radial: impl Fn((&[f64], &[f64]), (&[f64], &[f64])) -> f64,
) -> Vec<f64> {
    let n = cs.orbs.len();
    let mut matrix = vec![0.; n * n];
    for (i, a) in cs.orbs.iter().enumerate() {
        for (j, b) in cs.orbs[..=i].iter().enumerate() {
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
mod tests {
    use super::*;
    use crate::dcb::all_order::LccsdConfig;
    use crate::dcb::dirac_fock::DcbConfig;
    use crate::dcb::hyperfine::{reduced_m1, UniformBall};

    #[test]
    fn active_m1_matrix_preserves_parity_and_exchange_for_each_magnetization() {
        let mut cfg = DcbConfig::coulomb_only(37, Some(87), 37);
        cfg.l_max = 2;
        cfg.n_spans = 20;
        cfg.r_max = 2.0;
        let df = DiracFockAtom::solve(cfg);
        let cs = CoulombSpace::build(
            &df,
            &LccsdConfig { n_virt_per_kappa: 2, l_max: 2, k_max: 4, ..Default::default() },
        );
        let n = cs.orbs.len();
        let at = |k| cs.virt_by_kap[&k][0];
        let mut diagonal_s = Vec::new();
        for model in [
            NuclearMagnetizationModel::Point,
            UniformBall::from_nuclear_model(&df.cfg.nuclear),
            NuclearMagnetizationModel::FermiChargeLike,
        ] {
            let z = reduced_m1_matrix(&df, &cs, model);
            // The p fine-structure pair must exercise the minus exchange phase.
            assert!(z[at(1) * n + at(-2)].abs() > 1e-8);
            diagonal_s.push(z[at(-1) * n + at(-1)]);
            for a in &cs.orbs {
                for b in &cs.orbs {
                    let entry = z[a.idx * n + b.idx];
                    let direct = reduced_m1(
                        &df,
                        df.orbital(a.n, a.l, a.j).unwrap(),
                        df.orbital(b.n, b.l, b.j).unwrap(),
                        model,
                    );
                    let tol = 2e-12 * (1.0 + direct.abs());
                    assert!((entry - direct).abs() < tol);
                    let phase = if (a.kappa.abs() - b.kappa.abs()) % 2 == 0 { 1.0 } else { -1.0 };
                    assert!((entry - phase * z[b.idx * n + a.idx]).abs() < tol);
                    if !(a.l + b.l).is_multiple_of(2) || (a.j - b.j).abs() > 1.0 {
                        assert_eq!(entry, 0.0);
                    }
                }
            }
        }
        assert_ne!(diagonal_s[0], diagonal_s[1]);
        assert_ne!(diagonal_s[1], diagonal_s[2]);
    }
}
