//! Neutral excited-state E1 response on the reference plus EE singles and doubles.

use super::{EeResponse, EeRoot, EeSector, EeTensor};
use crate::angular::wigner6j;
use crate::constants::omega_au_to_wavelength_nm;
use crate::dcb::cc::{
    solver::{dot, linear},
    tensor::{phase, triangle},
};
use anyhow::{bail, ensure, Context, Result};

const RESPONSE_TOL: f64 = 1e-13;

/// Scalar and tensor E1 polarizabilities in a₀³.
#[derive(Clone, Copy, Debug)]
pub struct EeStatePolarizability {
    pub scalar: f64,
    pub tensor: f64,
}

impl EeStatePolarizability {
    /// Polarizability for linear polarization along the quantization axis.
    pub fn substate(&self, j: usize, m: i32) -> Result<f64> {
        ensure!(m.unsigned_abs() as usize <= j, "invalid EE substate M={m} for J={j}");
        if j == 0 {
            return Ok(self.scalar);
        }
        let (j, m) = (j as f64, f64::from(m));
        Ok(self.scalar + self.tensor * (3.0 * m * m - j * (j + 1.0)) / (j * (2.0 * j - 1.0)))
    }
}

/// A bracketed crossing of two dynamic polarizabilities.
#[derive(Clone, Copy, Debug)]
pub struct EeMagicWavelength {
    pub omega: f64,
    pub wavelength_nm: f64,
    pub alpha_au: f64,
    pub alpha_residual_au: f64,
    pub evaluations: usize,
}

struct Channel<'a> {
    sector: EeSector<'a>,
    drive: Vec<f64>,
    deexc: Vec<f64>,
    ground_pole: Option<f64>,
    scalar_weight: f64,
    tensor_weight: f64,
}

impl Channel<'_> {
    fn resolvent(&self, shift: f64) -> Result<f64> {
        let ground = if let Some(pole) = self.ground_pole {
            ensure!(shift != 0.0, "EE response at the ground-state pole");
            -pole / shift
        } else {
            0.0
        };
        let rhs = dot(&self.drive, &self.drive).sqrt();
        if rhs == 0.0 {
            return Ok(ground);
        }
        let diag: Vec<_> = self.sector.inner.basis.diagonal.iter().map(|d| d - shift).collect();
        let apply = |x: &[f64]| {
            let mut y = self.sector.apply(x, false);
            for (v, &u) in y.iter_mut().zip(x) {
                *v -= shift * u;
            }
            y
        };
        let x = linear(&diag, &self.drive, RESPONSE_TOL, apply)?;
        let residual =
            apply(&x).iter().zip(&self.drive).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let scale = diag.iter().map(|d| d.abs()).fold(1.0, f64::max);
        // Large shifts near a pole can give a small backward error while
        // leaving the driven solution unresolved relative to its source.
        let roundoff = 32.0 * f64::EPSILON * scale * dot(&x, &x).sqrt();
        ensure!(
            roundoff <= 1e-4 * rhs && residual <= (RESPONSE_TOL * rhs.max(1.0)).max(roundoff),
            "EE response at or near a pole, or unresolved linear residual {residual:e}"
        );
        Ok(dot(&self.deexc, &x) + ground)
    }
}

/// Electric dipole resolvent of a neutral EE-EOM-CCSD excited state.
pub struct EeElectric<'a> {
    j: usize,
    energy: f64,
    channels: Vec<Channel<'a>>,
}

impl<'a> EeElectric<'a> {
    pub fn new(sector: &EeSector<'a>, root: &EeRoot) -> Result<Self> {
        sector.check_root(root)?;
        ensure!(
            root.omega.is_finite() && root.right.iter().chain(&root.left).all(|x| x.is_finite()),
            "nonfinite EE root"
        );
        let (j, parity) = sector.symmetry;
        let z = &sector.inner.space().z_e1;
        let ground = if sector.symmetry == (1, 1) {
            Some(EeResponse::from_dipole_sector(sector.clone())?)
        } else {
            None
        };
        let mut channels = Vec::new();
        for k in j.saturating_sub(1)..=j + 1 {
            if !triangle(j as f64, k as f64, 1.0) {
                continue;
            }
            let scalar_ground = ground.as_ref().filter(|_| k == 0);
            let intermediate = match scalar_ground {
                Some(g) => g.even.clone(),
                None => sector.with_symmetry(k, 1 - parity)?,
            };
            let drive =
                EeTensor::new(&intermediate, sector, 1, z)?.apply_with_reference(&root.right);
            let mut deexc = EeTensor::new(sector, &intermediate, 1, z)?.apply_transpose(&root.left);
            let ground_pole = if let Some(ground) = scalar_ground {
                let (v0, u0) = ground.reduced_transition_vertices(root)?;
                // Block elimination of the reference row gives the explicit
                // ground pole and changes the SD left vertex by −u₀ Λᵀ.
                for (u, &l) in deexc.iter_mut().zip(&ground.lambda) {
                    *u -= u0 * l;
                }
                Some(u0 * v0)
            } else {
                None
            };
            let (scalar_weight, tensor_weight) = channel_weights(j, k);
            channels.push(Channel {
                sector: intermediate,
                drive,
                deexc,
                ground_pole,
                scalar_weight,
                tensor_weight,
            });
        }
        Ok(Self { j, energy: root.omega, channels })
    }

    /// Sum both signed resolvents at real frequency in Hartree.
    pub fn polarizability(&self, omega: f64) -> Result<EeStatePolarizability> {
        let shifts = [self.energy + omega, self.energy - omega];
        ensure!(shifts.iter().all(|x| x.is_finite()), "nonfinite EE response shift");
        let mut alpha = EeStatePolarizability { scalar: 0.0, tensor: 0.0 };
        for channel in &self.channels {
            let solve = |shift| {
                channel.resolvent(shift).with_context(|| {
                    format!("EE response in {:?} at shift {shift:.16} Ha", channel.sector.symmetry)
                })
            };
            let plus = solve(shifts[0])?;
            let minus = if omega == 0.0 { plus } else { solve(shifts[1])? };
            let strength = phase(self.j as f64 - channel.sector.symmetry.0 as f64) * (plus + minus);
            alpha.scalar += channel.scalar_weight * strength;
            alpha.tensor += channel.tensor_weight * strength;
        }
        ensure!(
            alpha.scalar.is_finite() && alpha.tensor.is_finite(),
            "nonfinite EE polarizability"
        );
        Ok(alpha)
    }

    pub fn substate_polarizability(&self, omega: f64, m: i32) -> Result<f64> {
        ensure!(m.unsigned_abs() as usize <= self.j, "invalid EE substate M={m} for J={}", self.j);
        self.polarizability(omega)?.substate(self.j, m)
    }

    /// Locate a scalar crossing in an ordered, positive, pole-free bracket.
    /// The tolerance is on the unscaled polarizability difference in a₀³.
    pub fn magic_wavelength_against(
        &self,
        omega_lo: f64,
        omega_hi: f64,
        tol: f64,
        reference: impl FnMut(f64) -> Result<f64>,
    ) -> Result<EeMagicWavelength> {
        crossing(omega_lo, omega_hi, tol, |w| Ok(self.polarizability(w)?.scalar), reference)
    }

    pub fn magic_wavelength(
        &self,
        ground: &EeResponse<'_>,
        omega_lo: f64,
        omega_hi: f64,
        tol: f64,
    ) -> Result<EeMagicWavelength> {
        self.magic_wavelength_against(omega_lo, omega_hi, tol, |w| {
            ground.dynamic_eom_polarizability(w)
        })
    }

    /// Locate a crossing for one longitudinal substate.
    pub fn substate_magic_wavelength_against(
        &self,
        m: i32,
        omega_lo: f64,
        omega_hi: f64,
        tol: f64,
        reference: impl FnMut(f64) -> Result<f64>,
    ) -> Result<EeMagicWavelength> {
        crossing(omega_lo, omega_hi, tol, |w| self.substate_polarizability(w, m), reference)
    }
}

fn channel_weights(j: usize, k: usize) -> (f64, f64) {
    let (j, k) = (j as f64, k as f64);
    let scalar = 1.0 / (3.0 * (2.0 * j + 1.0));
    let tensor = if j == 0.0 {
        0.0
    } else {
        let scale = (10.0 * j * (2.0 * j - 1.0)
            / (3.0 * (2.0 * j + 3.0) * (2.0 * j + 1.0) * (j + 1.0)))
            .sqrt();
        -scale * phase(j + k + 1.0) * wigner6j(j, 1.0, k, 1.0, j, 2.0)
    };
    (scalar, tensor)
}

fn crossing(
    mut lo: f64,
    mut hi: f64,
    tol: f64,
    mut excited: impl FnMut(f64) -> Result<f64>,
    mut reference: impl FnMut(f64) -> Result<f64>,
) -> Result<EeMagicWavelength> {
    ensure!(
        lo.is_finite() && hi.is_finite() && 0.0 < lo && lo < hi && tol.is_finite() && tol > 0.0,
        "expected an ordered positive magic-frequency bracket and a positive finite tolerance"
    );
    let mut evaluations = 0;
    let mut eval = |omega| {
        let alpha_au = excited(omega)?;
        let alpha_residual_au = alpha_au - reference(omega)?;
        let wavelength_nm = omega_au_to_wavelength_nm(omega);
        ensure!(
            alpha_residual_au.is_finite() && wavelength_nm.is_finite(),
            "nonfinite magic response"
        );
        evaluations += 1;
        Ok(EeMagicWavelength { omega, wavelength_nm, alpha_au, alpha_residual_au, evaluations })
    };
    let mut prev = eval(lo)?;
    if prev.alpha_residual_au == 0.0 {
        return Ok(prev);
    }
    let mut curr = eval(hi)?;
    if curr.alpha_residual_au == 0.0 {
        return Ok(curr);
    }
    let mut a = prev.alpha_residual_au;
    let b = curr.alpha_residual_au;
    ensure!(a.signum() != b.signum(), "magic wavelength requires a sign-changing bracket");
    let endpoint_min = a.abs().min(b.abs());
    // A weak pole can also change sign. Require a substantial reduction from
    // both endpoint residuals and always test the unscaled response.
    let tolerance = tol.min(1e-3 * endpoint_min);
    let mut best: Option<EeMagicWavelength> = None;
    for step in 0..100 {
        let c = curr.alpha_residual_au;
        let estimate = curr.omega - c * (curr.omega - prev.omega) / (c - prev.alpha_residual_au);
        let w = if step % 5 != 4 && lo < estimate && estimate < hi {
            estimate
        } else {
            lo + 0.5 * (hi - lo)
        };
        if w <= lo || w >= hi {
            break;
        }
        let next = eval(w)?;
        let value = next.alpha_residual_au;
        if best.is_none_or(|b| value.abs() < b.alpha_residual_au.abs()) {
            best = Some(next);
        }
        if value.abs() <= tolerance {
            return Ok(next);
        }
        if a.signum() == value.signum() {
            lo = w;
            a = value;
        } else {
            hi = w;
        }
        prev = curr;
        curr = next;
    }
    if let Some(best) = best {
        if best.alpha_residual_au.abs() <= tol && best.alpha_residual_au.abs() < 0.5 * endpoint_min
        {
            return Ok(best);
        }
    }
    bail!("magic wavelength failed the polarizability residual check; bracket may contain a pole")
}

#[cfg(test)]
mod tests {
    use super::{channel_weights, crossing, EeStatePolarizability};
    use crate::angular::wigner3j;
    use crate::dcb::cc::tensor::triangle;

    #[test]
    fn longitudinal_weights_match_scalar_and_tensor() {
        let mut max_error: f64 = 0.0;
        for j in 0_usize..=3 {
            for k in j.saturating_sub(1)..=j + 1 {
                if !triangle(j as f64, k as f64, 1.0) {
                    continue;
                }
                let (scalar, tensor) = channel_weights(j, k);
                for m in -(j as i32)..=j as i32 {
                    let actual = EeStatePolarizability { scalar, tensor }.substate(j, m).unwrap();
                    let m = f64::from(m);
                    let expected = wigner3j(j as f64, 1.0, k as f64, -m, 0.0, m).powi(2);
                    let error = (actual - expected).abs();
                    max_error = max_error.max(error);
                    assert!(error < 1e-14, "J={j}, J'={k}, M={m}");
                }
            }
        }
        eprintln!("EE longitudinal angular weights max error {max_error:.3e}");
    }

    #[test]
    fn crossing_checks_the_unscaled_residual() {
        let result = crossing(0.01, 0.2, 1e-12, |w| Ok(7.0 + 4.0 * w), |_| Ok(7.32)).unwrap();
        assert!((result.omega - 0.08).abs() < 1e-12);
        assert!(result.alpha_residual_au.abs() <= 1e-12);
        assert_eq!(result.evaluations, 3);
        let pole = |w: f64| Ok(1e-15 / (w - 0.05837));
        assert!(crossing(0.01, 0.2, 1e-7, pole, |_| Ok(0.0)).is_err());
        assert!(crossing(f64::NAN, 0.2, 1e-7, pole, |_| Ok(0.0)).is_err());
        // Tight valid bracket with tiny endpoint residuals still converges cleanly.
        let tight = crossing(0.08 - 1e-11, 0.08 + 1e-11, 1e-9, |w| Ok(7.0 + 4.0 * w), |_| Ok(7.32))
            .unwrap();
        assert!((tight.omega - 0.08).abs() < 1e-12);
    }
}
