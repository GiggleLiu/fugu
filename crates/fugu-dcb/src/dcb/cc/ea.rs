//! Electron attachment on a spherical CCSD reference.
// Emit the active contraction before it starts so the EA benchmark can identify
// the last stage reached when a watchdog interrupts it.
macro_rules! timed {
    ($name:expr, $operation:expr) => {{
        #[cfg(any(test, feature = "benchmark-timing"))]
        let clock = std::env::var_os("FUGU_EA_TIMING").map(|_| {
            eprintln!("EA_BEGIN {}", $name);
            std::time::Instant::now()
        });
        let value = $operation;
        #[cfg(any(test, feature = "benchmark-timing"))]
        if let Some(start) = clock {
            eprintln!("EA_END {} {:.6}", $name, start.elapsed().as_secs_f64());
        }
        value
    }};
}
pub(super) mod hamiltonian;
mod operator;
pub use super::triples::EaTriples;
pub use hamiltonian::{EaHamiltonian, EaRightRoot, EaRoot};
pub use operator::{EaRankOne, EaTensor};
pub(in crate::dcb::cc) mod field_products;
mod ham_products;
mod panels;

use super::basis::Basis;
use super::tensor::{hat, phase};
use super::{dipole, sector_2p2h::Sector, solver};
use crate::angular::wigner3j;
use crate::dcb::bspline::j_from_kappa;
use anyhow::{ensure, Result};
use std::sync::Arc;

pub(in crate::dcb::cc) use ham_products::{CoreFieldRows, EaHProduct, EaHRows};
pub(in crate::dcb::cc) use operator::Creation;

// Coefficient for coupling the longitudinal component of a tensor to the
// standard EA component. Arguments and output use doubled angular momenta.
pub(super) fn longitudinal(k: i32, j: i32, out: i32) -> f64 {
    let m = 0.5 * f64::from(j % 2);
    let [k, j, out] = [k, j, out].map(|v| 0.5 * f64::from(v));
    phase(k - j + m) * hat(out) * wigner3j(k, j, out, 0., m, -m)
}

fn component(rank: usize, bra: i32, ket: i32) -> f64 {
    let (jb, jk) = (j_from_kappa(bra), j_from_kappa(ket));
    phase(rank as f64 + jk - jb)
        * longitudinal(2 * rank as i32, 2 * ket.abs() - 1, 2 * bra.abs() - 1)
        / hat(jb)
}

/// Diagonal reduced tensor moment. The gradient and multiplier refer to
/// the longitudinal field component in orthonormal core SD coordinates.
pub struct EaMoment {
    pub fixed: f64,
    pub relaxed: f64,
    pub gradient: Vec<f64>,
    pub z: Vec<f64>,
}

fn adjoint(sector: &Sector<'_>, gradient: &[f64]) -> Result<Vec<f64>> {
    let rhs: Vec<_> = gradient.iter().map(|v| -v).collect();
    let z = solver::linear_bounded_shifted_subspace(
        &sector.basis.diagonal,
        &rhs,
        0.0,
        1e-13,
        32,
        |x| sector.apply_transpose(x),
        None,
    )?;
    let residual = sector
        .apply_transpose(&z)
        .iter()
        .zip(gradient)
        .map(|(v, g)| (v + g).abs())
        .fold(0., f64::max);
    let scale = rhs.iter().map(|v| v.abs()).fold(1., f64::max);
    ensure!(residual <= 2e-12 * scale, "EA core-adjoint residual {residual:e} Ha");
    Ok(z)
}

/// The longitudinal component of the similarity-transformed operator
/// acting on the closed-shell reference, in orthonormal SD coordinates.
fn core_drive_from_basis(
    hbar: &super::hbar::RadialHBar<'_>,
    scalar_basis: &Basis,
    sector: &Sector<'_>,
    reduced: &[f64],
) -> Vec<f64> {
    let dressed = dipole::dressed(hbar.cs, hbar.core, reduced);
    dipole::core_drive_with(hbar, scalar_basis, &sector.basis, &dressed)
}

fn core_drive(scalar: &Sector<'_>, sector: &Sector<'_>, reduced: &[f64]) -> Vec<f64> {
    core_drive_from_basis(&scalar.hbar, &scalar.basis, sector, reduced)
}

/// Core contribution to an on-shell EA transition. The response frequency
/// changes sign when the two states are exchanged.
pub(super) struct EaTransitionResponse<'s, 'a> {
    sector: &'s Sector<'a>,
    drive: Vec<f64>,
    vertices: Arc<EaHRows>,
}

impl<'s, 'a> EaTransitionResponse<'s, 'a> {
    pub(super) fn new(
        scalar: &Sector<'a>,
        sector: &'s Sector<'a>,
        reduced: &[f64],
        vertices: Arc<EaHRows>,
    ) -> Self {
        Self { sector, drive: core_drive(scalar, sector, reduced), vertices }
    }

    pub(super) fn drive(&self) -> &[f64] {
        &self.drive
    }

    /// For v -> w, (A - (Ew - Ev)) X = -O_bar |0>. The projected
    /// commutator cancels against the frequency term between the two
    /// eigenstates. Only <Lw|H_bar Q (X Rv)> remains in addition to the
    /// fixed-amplitude vertex. This is the residue of the EA resolvent
    /// in the dynamic response, evaluated without solving at its pole.
    #[cfg(test)]
    pub(super) fn correction(
        &self,
        bra: &EaHamiltonian<'a>,
        w: &EaRoot,
        ket: &EaHamiltonian<'a>,
        v: &EaRoot,
    ) -> Result<f64> {
        self.correction_with_subspace(bra, w, ket, v, None)
    }

    pub(super) fn correction_with_subspace(
        &self,
        bra: &EaHamiltonian<'a>,
        w: &EaRoot,
        ket: &EaHamiltonian<'a>,
        v: &EaRoot,
        subspace: Option<&mut solver::ShiftedSubspace>,
    ) -> Result<f64> {
        bra.check_root(w)?;
        ket.check_root(v)?;
        let factor = component(self.sector.basis.k, bra.kappa, ket.kappa);
        ensure!(factor != 0., "forbidden longitudinal EA transition");
        let response =
            self.sector.shifted_solve_with_subspace(&self.drive, w.energy - v.energy, subspace)?;
        let drive = ham_products::EaHProduct::with_rows(
            bra,
            self.sector,
            ket,
            &v.right,
            self.vertices.clone(),
        )
        .apply_drive(&response);
        Ok(-solver::dot(&w.left, &drive) / factor)
    }
}

/// Compute the core-coordinate energy gradient `dE_v / d(T_1, T_2)` for an EA root.
pub(super) fn ea_moment_gradient(
    state: &EaHamiltonian<'_>,
    root: &EaRoot,
    sector: &Sector<'_>,
    vertices: Arc<EaHRows>,
    triples: Option<&super::triples::EaTriplesRelaxation>,
) -> Vec<f64> {
    timed!(format_args!("rank {} ham_products", sector.basis.k), {
        if let Some(rel) = triples {
            let scale = 1.0 - rel.norm_3;
            let bra_eff: Vec<f64> =
                root.left.iter().zip(&rel.delta_l).map(|(&l, &dl)| scale * l + dl).collect();
            let mut g = ham_products::EaHProduct::with_rows(
                state,
                sector,
                state,
                &root.right,
                vertices.clone(),
            )
            .gradient(&bra_eff);
            let grad_dr =
                ham_products::EaHProduct::with_rows(state, sector, state, &rel.delta_r, vertices)
                    .gradient(&root.left);
            for (gi, gd) in g.iter_mut().zip(grad_dr) {
                *gi += gd;
            }
            g
        } else {
            ham_products::EaHProduct::with_rows(state, sector, state, &root.right, vertices)
                .gradient(&root.left)
        }
    })
}

/// Forward core-field response `A x = -O_bar |0>` reusable across many EA states for the same
/// one-body operator (cuts `N_states` adjoint GMRES solves down to `N_operators`).
pub(super) struct EaCoreFieldResponse {
    rank: usize,
    x: Vec<f64>,
}

impl EaCoreFieldResponse {
    pub(super) fn new(scalar: &Sector<'_>, sector: &Sector<'_>, reduced: &[f64]) -> Result<Self> {
        Self::new_from_basis(&scalar.basis, sector, reduced, 1e-13, None)
    }

    pub(super) fn new_from_basis(
        scalar_basis: &Basis,
        sector: &Sector<'_>,
        reduced: &[f64],
        tol: f64,
        subspace: Option<&mut solver::ShiftedSubspace>,
    ) -> Result<Self> {
        let drive = timed!(
            "core field drive",
            core_drive_from_basis(&sector.hbar, scalar_basis, sector, reduced)
        );
        let rhs: Vec<_> = drive.iter().map(|v| -v).collect();
        let x = timed!(
            "core field linear",
            solver::linear_bounded_shifted_subspace(
                &sector.basis.diagonal,
                &rhs,
                0.0,
                tol,
                32,
                |v| sector.apply(v),
                subspace,
            )?
        );
        let residual =
            sector.apply(&x).iter().zip(&drive).map(|(v, d)| (v + d).abs()).fold(0., f64::max);
        let scale = rhs.iter().map(|v| v.abs()).fold(1., f64::max);
        ensure!(
            residual <= (20.0 * tol).max(2e-12) * scale,
            "EA core-field residual {residual:e} Ha"
        );
        Ok(Self { rank: sector.basis.k, x })
    }

    pub(super) fn response(&self) -> &[f64] {
        &self.x
    }

    fn direct_moment(
        &self,
        state: &EaHamiltonian<'_>,
        root: &EaRoot,
        reduced: &[f64],
        triples: Option<&super::triples::EaTriplesRelaxation>,
    ) -> Result<(f64, f64, f64)> {
        let op = EaTensor::new(state, state, self.rank, reduced)?;
        let fixed = timed!("moment fixed", op.moment(&root.left, &root.right));
        let direct = if let Some(rel) = triples {
            let z_dressed = dipole::dressed(state.hbar.cs, state.hbar.core, reduced);
            (1.0 - rel.norm_3) * fixed
                + op.moment(&rel.delta_l, &root.right)
                + op.moment(&root.left, &rel.delta_r)
                + rel.contract_3p2h(self.rank, reduced, &z_dressed)
        } else {
            fixed
        };
        let factor = component(self.rank, state.kappa, state.kappa);
        Ok((fixed, direct, factor))
    }

    pub(super) fn evaluate_with_gradient(
        &self,
        state: &EaHamiltonian<'_>,
        root: &EaRoot,
        reduced: &[f64],
        gradient: &[f64],
        triples: Option<&super::triples::EaTriplesRelaxation>,
    ) -> Result<(f64, f64)> {
        let (fixed, direct, factor) = self.direct_moment(state, root, reduced, triples)?;
        Ok((fixed, direct + solver::dot(gradient, &self.x) / factor))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn evaluate_with_drive(
        &self,
        state: &EaHamiltonian<'_>,
        root: &EaRoot,
        sector: &Sector<'_>,
        vertices: Arc<EaHRows>,
        reduced: &[f64],
        triples: Option<&super::triples::EaTriplesRelaxation>,
    ) -> Result<(f64, f64)> {
        let (fixed, direct, factor) = self.direct_moment(state, root, reduced, triples)?;
        let relax = if let Some(rel) = triples {
            let scale = 1.0 - rel.norm_3;
            let bra_eff: Vec<f64> =
                root.left.iter().zip(&rel.delta_l).map(|(&l, &dl)| scale * l + dl).collect();
            let d_r = ham_products::EaHProduct::with_rows(
                state,
                sector,
                state,
                &root.right,
                vertices.clone(),
            )
            .apply_drive(&self.x);
            let d_dr =
                ham_products::EaHProduct::with_rows(state, sector, state, &rel.delta_r, vertices)
                    .apply_drive(&self.x);
            solver::dot(&bra_eff, &d_r) + solver::dot(&root.left, &d_dr)
        } else {
            let drive =
                ham_products::EaHProduct::with_rows(state, sector, state, &root.right, vertices)
                    .apply_drive(&self.x);
            solver::dot(&root.left, &drive)
        };
        Ok((fixed, direct + relax / factor))
    }
}

/// State-only response to a tensor symmetry, reusable for any field of that symmetry.
pub(super) struct EaMomentResponse<'r, 'a> {
    state: &'r EaHamiltonian<'a>,
    root: &'r EaRoot,
    sector: &'r Sector<'a>,
    scalar_basis: &'r Basis,
    triples: Option<&'r super::triples::EaTriplesRelaxation>,
    gradient: Vec<f64>,
    z: Vec<f64>,
}

impl<'r, 'a> EaMomentResponse<'r, 'a> {
    #[cfg(test)]
    pub(super) fn new(
        state: &'r EaHamiltonian<'a>,
        root: &'r EaRoot,
        sector: &'r Sector<'a>,
        scalar: &'r Sector<'a>,
        vertices: Arc<EaHRows>,
    ) -> Result<Self> {
        Self::new_with_triples(state, root, sector, scalar, vertices, None)
    }

    pub(super) fn new_from_basis(
        state: &'r EaHamiltonian<'a>,
        root: &'r EaRoot,
        sector: &'r Sector<'a>,
        scalar_basis: &'r Basis,
        vertices: Arc<EaHRows>,
    ) -> Result<Self> {
        let gradient = ea_moment_gradient(state, root, sector, vertices, None);
        let z = timed!("moment adjoint", adjoint(sector, &gradient)?);
        Ok(Self { state, root, sector, scalar_basis, triples: None, gradient, z })
    }

    #[cfg(test)]
    pub(super) fn new_with_triples(
        state: &'r EaHamiltonian<'a>,
        root: &'r EaRoot,
        sector: &'r Sector<'a>,
        scalar: &'r Sector<'a>,
        vertices: Arc<EaHRows>,
        triples: Option<&'r super::triples::EaTriplesRelaxation>,
    ) -> Result<Self> {
        // In an eigenstate the two projected terms of [Hbar, X] cancel.
        // The surviving bra lies in the 3p2h and 4p3h spaces.
        // With triples relaxation, combine `(1 - norm_3) * L + delta_l` by bilinearity (2 gradient
        // calls instead of 3).
        let gradient = ea_moment_gradient(state, root, sector, vertices, triples);
        let z = timed!("moment adjoint", adjoint(sector, &gradient)?);
        Ok(Self { state, root, sector, scalar_basis: &scalar.basis, triples, gradient, z })
    }

    pub(super) fn evaluate(&self, reduced: &[f64]) -> Result<(f64, f64)> {
        let rank = self.sector.basis.k;
        let op = EaTensor::new(self.state, self.state, rank, reduced)?;
        let fixed = timed!("moment fixed", op.moment(&self.root.left, &self.root.right));
        let direct = if let Some(rel) = self.triples {
            let z_dressed = dipole::dressed(self.sector.space(), self.sector.core(), reduced);
            (1.0 - rel.norm_3) * fixed
                + op.moment(&rel.delta_l, &self.root.right)
                + op.moment(&self.root.left, &rel.delta_r)
                + rel.contract_3p2h(rank, reduced, &z_dressed)
        } else {
            fixed
        };
        let col = timed!(
            "moment field drive",
            core_drive_from_basis(&self.sector.hbar, self.scalar_basis, self.sector, reduced)
        );
        let factor = component(rank, self.state.kappa, self.state.kappa);
        Ok((fixed, direct + solver::dot(&self.z, &col) / factor))
    }
}

impl EaHamiltonian<'_> {
    /// Relaxed Hellmann-Feynman moment for an even-parity rank-one field.
    pub fn relaxed_m1(&self, root: &EaRoot, reduced: &[f64]) -> Result<EaMoment> {
        self.relaxed_moment(root, 1, 0, reduced)
    }

    /// Relaxed Hellmann-Feynman moment for an even-parity rank-two field.
    pub fn relaxed_e2(&self, root: &EaRoot, reduced: &[f64]) -> Result<EaMoment> {
        self.relaxed_moment(root, 2, 0, reduced)
    }

    /// Reduce the diagonal energy derivative with respect to a longitudinal
    /// tensor field. Symmetry-forbidden moments are zero.
    pub fn relaxed_moment(
        &self,
        root: &EaRoot,
        rank: usize,
        parity: u8,
        reduced: &[f64],
    ) -> Result<EaMoment> {
        let cs = self.hbar.cs;
        let n = cs.orbs.len();
        self.check_root(root)?;
        ensure!(matches!(rank, 1 | 2) && parity <= 1, "invalid tensor symmetry");
        ensure!(
            reduced.len() == n * n
                && reduced.iter().enumerate().all(|(i, &v)| {
                    v.is_finite()
                        && (v == 0. || (cs.orbs[i / n].l + cs.orbs[i % n].l) % 2 == parity as usize)
                }),
            "invalid reduced operator for rank {rank}, parity {parity}"
        );
        let factor = component(rank, self.kappa, self.kappa);
        if factor == 0. || parity != 0 {
            let zero = vec![0.; Basis::new(cs, rank, parity).diagonal.len()];
            return Ok(EaMoment { fixed: 0., relaxed: 0., gradient: zero.clone(), z: zero });
        }
        let sector = timed!("moment sector build", Sector::build(self.hbar.clone(), rank, parity));
        let scalar_basis = Basis::new(cs, 0, 0);
        let vertices = Arc::new(EaHRows::new(&self.hbar));
        let response =
            EaMomentResponse::new_from_basis(self, root, &sector, &scalar_basis, vertices)?;
        let (fixed, relaxed) = response.evaluate(reduced)?;
        Ok(EaMoment { fixed, relaxed, gradient: response.gradient, z: response.z })
    }
}

pub(in crate::dcb::cc) mod electric;
pub use electric::{EaElectric, EaPolarizability, EaTuneOut};

#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/ea/coupled.rs"]
mod coupled;
#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/ea/crosscheck.rs"]
mod crosscheck;
#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/ea/products.rs"]
mod products;

#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/ea.rs"]
mod tests;
