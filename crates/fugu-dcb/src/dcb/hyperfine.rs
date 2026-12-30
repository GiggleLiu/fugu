//! Four-component magnetic-dipole and electric-quadrupole hyperfine operators.

mod ccsd;
mod operator;
pub mod qed_hfs;
pub use ccsd::{reduced_e2_hfs_matrix, reduced_m1_matrix};
pub(crate) use ccsd::{reduced_e2_hfs_on_orbs, reduced_m1_on_orbs};
pub(super) use operator::m1_angular;
pub use operator::{
    a_mhz, b_mhz, e2_hfs_angular, reduced_e2_hfs, reduced_m1, NuclearMagnetizationModel,
    NuclearQuadrupoleModel, SingleParticleShell, UniformBall,
};
pub use qed_hfs::add_radiative_m1_hfs_on_orbs;

use super::bspline::DiracSpinor;
use super::dirac_fock::DiracFockAtom;

/// Fraction of the orbital norm inside the outer tenth of the radial box.
#[doc(hidden)]
pub fn orbital_box_edge_weight(df: &DiracFockAtom, orbital: &DiracSpinor) -> f64 {
    let edge = 0.9 * df.cfg.r_max;
    let mut total = 0.0;
    let mut outer = 0.0;
    for (i, (&r, &w)) in df.grid.r.iter().zip(&df.grid.w).enumerate() {
        let probability = w * (orbital.p[i].powi(2) + orbital.q[i].powi(2));
        total += probability;
        if r >= edge {
            outer += probability;
        }
    }
    outer / total
}
