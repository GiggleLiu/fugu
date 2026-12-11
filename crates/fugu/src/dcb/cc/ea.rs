//! Electron attachment on a spherical CCSD reference.
// Opt-in timing for the ignored single-point benchmark. The test binary emits a
// start record so a watchdog kill still identifies the unfinished contraction.
macro_rules! timed {
    ($name:expr, $operation:expr) => {{
        #[cfg(test)]
        let clock = std::env::var_os("FUGU_EA_TIMING").map(|_| {
            eprintln!("EA_BEGIN {}", $name);
            std::time::Instant::now()
        });
        let value = $operation;
        #[cfg(test)]
        if let Some(start) = clock {
            eprintln!("EA_END {} {:.6}", $name, start.elapsed().as_secs_f64());
        }
        value
    }};
}
pub(super) mod hamiltonian;
mod operator;
pub use super::triples::EaTriples;
pub use hamiltonian::{EaHamiltonian, EaRoot};
pub use operator::{EaRankOne, EaTensor};
#[cfg(test)]
pub(in crate::dcb) mod benchmarks;
mod field_products;
mod ham_products;
mod panels;

use super::basis::Basis;
use super::tensor::{hat, phase};
use super::{dipole, sector_2p2h::Sector, solver};
use crate::angular::wigner3j;
use crate::dcb::bspline::j_from_kappa;
use anyhow::{ensure, Result};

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
    let z = solver::linear(&sector.basis.diagonal, &rhs, 2e-15, |x| sector.apply_transpose(x))?;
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

impl EaHamiltonian<'_> {
    fn energy_gradient(&self, root: &EaRoot, sector: &Sector<'_>) -> Vec<f64> {
        // In an eigenstate the two projected terms of [Hbar, X] cancel.
        // The surviving bra lies in the 3p2h and 4p3h spaces.
        ham_products::EaHProduct::new(self, sector, self, &root.right).gradient(&root.left)
    }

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
        let fixed = timed!(
            "moment fixed",
            EaTensor::new(self, self, rank, reduced)?.moment(&root.left, &root.right)
        );
        let scalar = timed!("moment scalar sector build", sector.with_symmetry(0, 0)?);
        let gradient =
            timed!(format_args!("rank {rank} ham_products"), self.energy_gradient(root, &sector));
        let z = timed!("moment adjoint", adjoint(&sector, &gradient)?);
        let dressed = dipole::dressed(cs, self.hbar.core, reduced);
        let (col, _) = timed!(
            "moment field drive",
            dipole::vectors_with(
                &scalar,
                &sector,
                &vec![0.; scalar.basis.diagonal.len()],
                &dressed,
            )
        );
        let relaxed = fixed + solver::dot(&z, &col) / factor;
        Ok(EaMoment { fixed, relaxed, gradient, z })
    }
}

mod electric;
pub use electric::{EaElectric, EaPolarizability, EaTuneOut};

#[cfg(test)]
mod coupled;
#[cfg(test)]
mod crosscheck;
#[cfg(test)]
mod products;

#[test]
fn longitudinal_agrees_with_clebsch_gordan() {
    for k in [0, 2, 4] {
        for j in 0..=11 {
            let m = 0.5 * f64::from(j % 2);
            for out in (j % 2..=15).step_by(2) {
                let actual = longitudinal(k, j, out);
                let [kf, jf, outf] = [k, j, out].map(|v| 0.5 * f64::from(v));
                let expected = crate::angular::clebsch_gordan(kf, 0., jf, m, outf, m);
                assert!(
                    (actual - expected).abs() < 2e-14,
                    "k={k}, j={j}, out={out}: got {actual}, want {expected}"
                );
            }
        }
    }
}
