//! Ground-state adjoint in normalized scalar excitation coordinates.

use super::{sector_2p2h::Sector, solver};
use anyhow::{ensure, Result};

/// Solve AᵀΛ = −∂E/∂T. The reference row contains the dressed occupied–virtual
/// Fock matrix and the bare antisymmetric Coulomb pair vertex.
pub(super) fn ground(sector: &Sector<'_>) -> Result<Vec<f64>> {
    let cs = sector.space();
    let b = &sector.basis;
    ensure!(b.k == 0 && b.parity == 0, "ground Lambda requires J=0 and even parity");
    let singles =
        b.singles.iter().map(|s| -(2. * cs.orbs[s.i].j + 1.).sqrt() * sector.hbar.f(s.i, s.a));
    let doubles = b.doubles.iter().map(|d| {
        -((2 * d.jh + 1) as f64).sqrt() * sector.hbar.ladders.oovv(d.jh, d.i, d.j, d.a, d.b)
    });
    let rhs: Vec<_> = singles.chain(doubles).collect();
    solver::linear(&b.diagonal, &rhs, 1e-14, |x| sector.apply_transpose(x))
}
