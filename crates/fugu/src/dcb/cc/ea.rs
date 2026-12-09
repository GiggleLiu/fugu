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
pub use hamiltonian::{EaHamiltonian, EaRoot};
pub use operator::EaRankOne;
#[cfg(test)]
pub(in crate::dcb) mod benchmarks;
mod field_products;
mod ham_products;
mod panels;

use super::tensor::phase;
use super::{dipole, sector_2p2h::Sector, solver};
use crate::dcb::bspline::j_from_kappa;
use anyhow::{ensure, Result};

// Coefficient for coupling the longitudinal component of a tensor to the
// standard EA component. Arguments and output use doubled angular momenta.
fn longitudinal(k: i32, j: i32, out: i32) -> f64 {
    if k == 0 {
        return if j == out { 1. } else { 0. };
    }
    if k != 2 {
        return 0.;
    }
    if j == 2 && out == 0 {
        return -1. / 3f64.sqrt();
    }
    let jf = 0.5 * f64::from(j);
    let v = match out - j {
        0 if j > 0 => 0.5 / (jf * (jf + 1.)).sqrt(),
        2 => (((jf + 1.).powi(2) - 0.25) / ((jf + 1.) * (2. * jf + 1.))).sqrt(),
        -2 if j >= 3 => -((jf * jf - 0.25) / (jf * (2. * jf + 1.))).sqrt(),
        _ => return 0.,
    };
    phase(1. + 0.5 * f64::from(j - out)) * v
}

fn component(bra: i32, ket: i32) -> f64 {
    let (jb, jk) = (j_from_kappa(bra), j_from_kappa(ket));
    super::tensor::phase(1. + jk - jb) * longitudinal(2, (2. * jk) as i32, (2. * jb) as i32)
        / super::tensor::hat(jb)
}

/// Diagonal reduced rank-one moment. The gradient and multiplier refer to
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
        let cs = self.hbar.cs;
        let n = cs.orbs.len();
        self.check_root(root)?;
        ensure!(
            reduced.len() == n * n
                && reduced
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == 0.
                        || (cs.orbs[i / n].l + cs.orbs[i % n].l).is_multiple_of(2)),
            "expected an even rank-one tensor"
        );
        let fixed = timed!(
            "M1 fixed",
            EaRankOne::new(self, self, reduced)?.moment(&root.left, &root.right)
        );
        let sector = timed!("M1 Sector(1,0) build", Sector::build(self.hbar.clone(), 1, 0));
        let scalar = timed!("M1 Sector(0,0) build", sector.with_symmetry(0, 0)?);
        let gradient = timed!("M1 ham_products", self.energy_gradient(root, &sector));
        let z = timed!("M1 Sector(1,0) adjoint", adjoint(&sector, &gradient)?);
        let dressed = dipole::dressed(cs, self.hbar.core, reduced);
        let (col, _) = timed!(
            "M1 field drive",
            dipole::vectors_with(
                &scalar,
                &sector,
                &vec![0.; scalar.basis.diagonal.len()],
                &dressed,
            )
        );
        let relaxed = fixed + solver::dot(&z, &col) / component(self.kappa, self.kappa);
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
