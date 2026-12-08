//! Matrix-free closed-shell CCSD adjoint in normalized scalar coordinates.

use super::radial::{core_energy_gradient, core_to_radial, scalar_core_labels, RadialAmplitudes};
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::dcb::ee_eom::EeSector;

/// Left closed-shell amplitudes at the supplied nonlinear CCSD solution.
#[derive(Debug, Clone)]
pub struct SphericalLambda {
    pub(super) reference_key: u64,
    /// Radial singles and particle-hole multipoles in the all-order convention.
    pub radial: RadialAmplitudes,
    /// Coefficients in the normalized scalar CSF basis of `EeSector`.
    pub coupled: Vec<f64>,
    /// Infinity norm of the unpreconditioned residual AᵀΛ + ∂E/∂T, in Hartree.
    pub residual: f64,
}

impl SphericalLambda {
    /// Solve AᵀΛ = −∂E/∂T with the transposed EE-CCSD action in the even J=0
    /// sector. Orbital gaps precondition the coupled linear system.
    pub fn solve(cs: &CoulombSpace, cc: &CcsdCore) -> Result<Self, String> {
        let sector = EeSector::new(cs, cc, 0, 0).map_err(|e| e.to_string())?;
        let labels = scalar_core_labels(cs);
        if labels.len() != sector.dimension() {
            return Err("scalar radial channels and EE sector have different dimensions".into());
        }
        let rhs: Vec<_> = core_energy_gradient(cs, cc, &labels).into_iter().map(|g| -g).collect();
        let gaps: Vec<_> = labels.iter().map(|c| c.orbital_gap(&cs.orbs)).collect();
        let (coupled, residual) = gcr(&gaps, &rhs, |x| sector.apply(x, true))?;
        let radial = core_to_radial(cs, &labels, &coupled)?;
        Ok(Self { coupled, radial, residual, reference_key: cc.hbar.reference_key })
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn axpy(y: &mut [f64], alpha: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += alpha * x;
    }
}

fn max_abs(x: &[f64]) -> f64 {
    x.iter().map(|v| v.abs()).fold(0.0, f64::max)
}

/// Restarted generalized conjugate residual iteration. Each stored direction
/// p has an orthonormal Jacobian image Ap. The final check always recomputes
/// b − Ax using the original operator.
pub(super) fn gcr(
    gaps: &[f64],
    rhs: &[f64],
    apply: impl Fn(&[f64]) -> Vec<f64>,
) -> Result<(Vec<f64>, f64), String> {
    if !gaps.iter().chain(rhs).all(|v| v.is_finite()) {
        return Err("nonfinite response source or orbital gap".into());
    }
    let mut x = vec![0.0; rhs.len()];
    let rhs_norm = max_abs(rhs);
    if rhs_norm == 0.0 {
        return Ok((x, 0.0));
    }
    let tol = 2e-13 * rhs_norm;
    let gap_floor = f64::EPSILON * max_abs(gaps);
    let inverse: Vec<_> =
        gaps.iter().map(|g| if g.abs() > gap_floor { g.recip() } else { 1.0 }).collect();
    let mut r = rhs.to_vec();
    for _ in 0..16 {
        let mut directions = Vec::<(Vec<f64>, Vec<f64>)>::new();
        for _ in 0..24.min(rhs.len()) {
            let mut p: Vec<_> = r.iter().zip(&inverse).map(|(v, d)| v * d).collect();
            let mut ap = apply(&p);
            for (u, au) in &directions {
                let weight = dot(au, &ap);
                axpy(&mut ap, -weight, au);
                axpy(&mut p, -weight, u);
            }
            let norm = dot(&ap, &ap).sqrt();
            if !norm.is_finite() || norm == 0.0 {
                break;
            }
            for (v, w) in p.iter_mut().zip(&mut ap) {
                *v /= norm;
                *w /= norm;
            }
            let step = dot(&r, &ap);
            axpy(&mut x, step, &p);
            axpy(&mut r, -step, &ap);
            if max_abs(&r) <= tol {
                break;
            }
            directions.push((p, ap));
        }
        r.copy_from_slice(rhs);
        axpy(&mut r, -1.0, &apply(&x));
        if !x.iter().chain(&r).all(|v| v.is_finite()) {
            return Err("nonfinite response solution or residual".into());
        }
        let residual = max_abs(&r);
        if residual <= tol {
            return Ok((x, residual));
        }
    }
    Err(format!("coupled GCR residual {:.3e} Ha exceeds {tol:.3e} Ha", max_abs(&r)))
}
