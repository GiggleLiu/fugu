//! Scalar electric response for an attached state of definite angular momentum. The first-order
//! attached-state vector is expressed in fixed coordinates. Its EA component
//! is solved by GMRES; its 3p2h and 4p3h components follow from the driven
//! closed-core amplitudes at each frequency.

use super::coupled::Overlaps;
use super::products::{Expansion, HExterior};
use super::{EaHamiltonian, EaRankOne, EaRoot};
use crate::constants::omega_au_to_wavelength_nm;
use crate::dcb::bspline::l_from_kappa;
use crate::dcb::cc::{curvature, dipole, solver, EeResponse};
use anyhow::{bail, ensure, Result};
use std::cell::RefCell;

/// Dynamic responses in atomic units at the same frequency.
#[derive(Clone, Copy, Debug)]
pub struct EaPolarizability {
    pub core: f64,
    pub total: f64,
}

/// Zero of the full electric response between two principal poles.
#[derive(Clone, Copy, Debug)]
pub struct EaTuneOut {
    pub omega: f64,
    pub wavelength_nm: f64,
    pub alpha_residual_au: f64,
    pub full_response_calls: usize,
}

struct Channel<'a> {
    sector: EaHamiltonian<'a>,
    basis: Vec<Expansion>,
    drive: Vec<f64>,
    deexcitation: Vec<f64>,
    dipole_tail: Expansion,
    scalar_weight: f64,
}

struct Direction {
    // P and Q pieces of X R, with X = -(A-ω)^-1 D.
    projected: Expansion,
    exterior: Expansion,
    source: Vec<f64>,
    // u = r + P X R, the EA part of the physical first derivative.
    driven: Vec<f64>,
}

/// The scalar adjoint for the total attached energy includes the ionic
/// contribution. The same gradient, multiplier and dipole row apply at
/// every input frequency.
struct CoreAdjoint {
    gradient: Vec<f64>,
    z: Vec<f64>,
    dipole: Vec<f64>,
}

impl CoreAdjoint {
    fn new(core: &EeResponse<'_>, h_tail: &Expansion, right: &Expansion) -> Result<Self> {
        let (even, odd) = (&core.even.inner, &core.odd.inner);
        let gradient = h_tail.gradient(even, right);
        let z = super::adjoint(even, &gradient)?;
        let (_, left) = dipole::vectors(even, odd, &z);
        let (_, reference) = dipole::vectors(even, odd, &vec![0.; z.len()]);
        let dipole = left.iter().zip(reference).map(|(l, r)| l - r).collect();
        Ok(Self { gradient, z, dipole })
    }

    /// In fixed coordinates the SD projection of XY is already present in
    /// the second derivative of the wavefunction. Remove it from the T''
    /// coefficient eliminated by the scalar adjoint.
    fn second(
        &self,
        ee: &EeResponse<'_>,
        x: &[f64],
        y: &[f64],
        fields: &[Expansion; 2],
    ) -> Result<f64> {
        let (even, odd) = (&ee.even.inner, &ee.odd.inner);
        let field: f64 =
            self.dipole.iter().zip(x.iter().zip(y)).map(|(d, (a, b))| d * (a + b)).sum();
        let xy = fields[0].product(&fields[1], 0, 4..=4).sd(even);
        Ok(field + curvature::correction(even, odd, &self.z, x, y)?
            - solver::dot(&self.gradient, &xy))
    }
}

/// Core and attachment resolvents on a common CCSD reference. Each
/// intermediate angular momentum contributes its rotationally averaged weight.
pub struct EaElectric<'s, 'a> {
    ground: &'s EaHamiltonian<'a>,
    root: &'s EaRoot,
    core: EeResponse<'a>,
    adjoint: CoreAdjoint,
    right: Expansion,
    h_tail: Expansion,
    channels: Vec<Channel<'a>>,
    exterior_h: HExterior<'s, 'a>,
    angular: RefCell<Overlaps>,
}

impl<'s, 'a> EaElectric<'s, 'a> {
    pub fn new(ground: &'s EaHamiltonian<'a>, root: &'s EaRoot) -> Result<Self> {
        ground.check_root(root)?;
        let h = &ground.hbar;
        let core = EeResponse::from_hbar(h.clone())?;
        let left = Expansion::ea(ground, &root.left);
        let right = Expansion::ea(ground, &root.right);
        let exterior_h = HExterior::new(h);
        let h_tail = exterior_h.apply(&left);
        let adjoint = CoreAdjoint::new(&core, &h_tail, &right)?;
        let mut channels = Vec::new();
        let z = &h.cs.z_e1;
        let abs = ground.kappa.abs();
        let sectors = ((abs - 1).max(1)..=abs + 1).flat_map(|k| [-k, k]);
        for kappa in sectors {
            if (l_from_kappa(kappa) + l_from_kappa(ground.kappa)).is_multiple_of(2) {
                continue;
            }
            let sector = ground.with_symmetry(kappa)?;
            if sector.dimension() == 0 {
                continue;
            }
            let in_factor = super::component(kappa, ground.kappa);
            let out_factor = super::component(ground.kappa, kappa);
            let drive = EaRankOne::new(&sector, ground, z)?
                .apply(&root.right)
                .into_iter()
                .map(|v| v * in_factor)
                .collect();
            let deexcitation = EaRankOne::new(ground, &sector, z)?
                .apply_transpose(&root.left)
                .into_iter()
                .map(|v| v * out_factor)
                .collect();
            let dipole_tail = left.d_tail(h, 2 * kappa.abs() - 1, z);
            let basis = Expansion::basis_ea(&sector);
            // A full sum over the substates of the initial shell gives
            // (2Jw+1)/(3(2Jv+1)). Divide out the squared component coupling
            // already present in the two directed longitudinal vertices.
            let (jv, jw) = (2 * abs - 1, 2 * kappa.abs() - 1);
            let coupling = super::products::longitudinal(2, jv, jw);
            let scalar_weight = f64::from(jw + 1) / (3. * f64::from(jv + 1) * coupling.powi(2));
            channels.push(Channel {
                sector,
                basis,
                drive,
                deexcitation,
                dipole_tail,
                scalar_weight,
            });
        }
        Ok(Self {
            ground,
            root,
            core,
            right,
            h_tail,
            channels,
            adjoint,
            exterior_h,
            angular: RefCell::default(),
        })
    }

    /// Frequency-dependent polarizability including both signs of the real
    /// frequency (Hartree). The response is undefined at an electronic pole.
    pub fn polarizability(&self, omega: f64) -> Result<EaPolarizability> {
        self.response(omega, |_, _, _, _| {})
    }

    /// The optional observer reads both signed sources, their solutions,
    /// and the three energy contractions before summation.
    pub(in crate::dcb::cc) fn response(
        &self,
        omega: f64,
        mut observe: impl FnMut(&EaHamiltonian<'_>, &[f64], &[f64], [f64; 3]),
    ) -> Result<EaPolarizability> {
        ensure!(omega.is_finite(), "nonfinite EA response frequency");
        let mut plus = self.core.amplitudes(omega)?;
        let mut minus = if omega == 0. { plus.clone() } else { self.core.amplitudes(-omega)? };
        let core = self.core.polarizability_from_amplitudes(&plus, &minus)?;
        plus.iter_mut().for_each(|v| *v = -*v);
        minus.iter_mut().for_each(|v| *v = -*v);
        let fields = [
            Expansion::core(&self.core.odd.inner, &plus),
            Expansion::core(&self.core.odd.inner, &minus),
        ];
        let mut second = self.adjoint.second(&self.core, &plus, &minus, &fields)?;
        for channel in &self.channels {
            second += self.channel_second(channel, &fields, omega, &mut observe)?;
        }
        ensure!(second.is_finite(), "nonfinite attached-state polarizability");
        Ok(EaPolarizability { core, total: -second })
    }

    fn channel_second(
        &self,
        channel: &Channel<'a>,
        fields: &[Expansion; 2],
        omega: f64,
        observe: &mut impl FnMut(&EaHamiltonian<'_>, &[f64], &[f64], [f64; 3]),
    ) -> Result<f64> {
        let w = &channel.sector;
        let mut angular = self.angular.borrow_mut();
        let mut dot = |a: &Expansion, b: &Expansion| a.contract(b, &mut angular);
        let j = 2 * w.kappa.abs() - 1;
        let directions = if omega == 0. { 1 } else { 2 };
        let mut responses: Vec<Direction> = fields
            .iter()
            .take(directions)
            .map(|x| Direction {
                projected: x.product(&self.right, j, 3..=3),
                exterior: x.product(&self.right, j, 5..=7),
                source: channel.drive.iter().map(|v| -v).collect(),
                driven: Vec::new(),
            })
            .collect();
        // Stream one radial bra at a time. Both signed drives reuse its
        // higher-excitation tail without storing an EA-by-exterior matrix.
        for (row, e) in channel.basis.iter().enumerate() {
            let tail = self.exterior_h.apply(e);
            for r in &mut responses {
                r.source[row] -= dot(&tail, &r.exterior);
            }
        }
        for (response, shift) in responses.iter_mut().zip([omega, -omega]) {
            let e = self.root.energy + shift;
            let diag: Vec<_> = w.diagonal.iter().map(|d| d - e).collect();
            response.driven = solver::linear(&diag, &response.source, 1e-14, |x| {
                let mut y = w.apply(x);
                for (v, &u) in y.iter_mut().zip(x) {
                    *v -= e * u;
                }
                y
            })?;
        }
        let jv = 2 * self.ground.kappa.abs() - 1;
        let mut result = 0.;
        for (k, r) in responses.iter().enumerate() {
            let other = &fields[1 - k];
            let u = Expansion::ea(w, &r.driven);
            let pole = solver::dot(&channel.deexcitation, &r.driven);
            let exterior_dipole = dot(&channel.dipole_tail, &r.exterior);
            // Differentiate exp(ΔT)R at zero output frequency. Symmetrizing
            // X+ X- gives one half of X_opposite (Q-P) X_same per direction
            // after expressing the first derivatives in the fixed coordinates u.
            let mixed = dot(&self.h_tail, &other.product(&u, jv, 5..=7))
                + 0.5
                    * (dot(&self.h_tail, &other.product(&r.exterior, jv, 5..=7))
                        - dot(&self.h_tail, &other.product(&r.projected, jv, 5..=7)));
            observe(w, &r.source, &r.driven, [pole, exterior_dipole, mixed]);
            result += pole + exterior_dipole + mixed;
        }
        Ok(channel.scalar_weight * if directions == 1 { 2. * result } else { result })
    }

    /// Locate the inter-doublet zero. The two strictly positive attachment
    /// energy gaps are in Hartree. Every iteration uses the full dynamic
    /// polarizability of the same core and attachment root.
    pub fn tune_out(&self, principal_gaps: [f64; 2]) -> Result<EaTuneOut> {
        interdoublet_zero(principal_gaps, |w| Ok(self.polarizability(w)?.total))
    }
}

fn interdoublet_zero(
    poles: [f64; 2],
    mut alpha: impl FnMut(f64) -> Result<f64>,
) -> Result<EaTuneOut> {
    let [lower, upper] = poles;
    ensure!(
        lower.is_finite() && upper.is_finite() && 0. < lower && lower < upper,
        "expected ordered positive principal poles"
    );
    let gap = upper - lower;
    let mut calls = 0;
    let mut eval = |w: f64| -> Result<(f64, f64)> {
        let a = alpha(w)?;
        calls += 1;
        ensure!(a.is_finite(), "nonfinite polarizability inside the principal doublet");
        // Remove the two simple poles for interpolation. Acceptance always
        // checks the original, unscaled polarizability at the returned root.
        Ok((a, (w - lower) * (upper - w) * a))
    };
    let mut bracket = None;
    for power in [4, 8, 12, 16] {
        let margin = gap * 2f64.powi(-power);
        let (lo, hi) = (lower + margin, upper - margin);
        if lo <= lower || hi >= upper {
            break;
        }
        let (raw_lo, a) = eval(lo)?;
        let (raw_hi, b) = eval(hi)?;
        if a.signum() != b.signum() {
            // A pole also changes sign. Require a residual well below both
            // original bracket values even for a weak line whose absolute
            // polarizability stays below the usual tolerance.
            let tolerance = 1e-7_f64.min(1e-6 * raw_lo.abs().min(raw_hi.abs()));
            bracket = Some((lo, hi, a, b, tolerance));
            break;
        }
    }
    let Some((mut lo, mut hi, mut a, mut b, tolerance)) = bracket else {
        bail!("full EA polarizability does not bracket a zero between the principal poles")
    };
    for step in 0..60 {
        let estimate = lo + (hi - lo) * a / (a - b);
        let w = if step % 5 == 4 || !(lo < estimate && estimate < hi) {
            lo + 0.5 * (hi - lo)
        } else {
            estimate
        };
        let (residual, v) = eval(w)?;
        if residual.abs() <= tolerance {
            return Ok(EaTuneOut {
                omega: w,
                wavelength_nm: omega_au_to_wavelength_nm(w),
                alpha_residual_au: residual,
                full_response_calls: calls,
            });
        }
        if w <= lo || w >= hi {
            break;
        }
        if a.signum() == v.signum() {
            lo = w;
            a = v;
        } else {
            hi = w;
            b = v;
        }
    }
    bail!("inter-doublet zero failed the full-response residual check")
}

#[cfg(test)]
mod tests {
    use super::interdoublet_zero;

    #[test]
    fn interdoublet_search_checks_the_unscaled_response() {
        let poles = [0.058, 0.059];
        let alpha = |w| 1.2 / (poles[0] - w) + 2.7 / (poles[1] - w) + 34.;
        let result = interdoublet_zero(poles, |w| Ok(alpha(w))).unwrap();
        assert!(poles[0] < result.omega && result.omega < poles[1]);
        assert_eq!(result.alpha_residual_au, alpha(result.omega));
        assert!(result.alpha_residual_au.abs() < 1e-7);
        assert!(interdoublet_zero(poles, |_| Ok(1.)).is_err());
        // A weak internal pole changes sign and stays below the absolute
        // residual tolerance over most of the interval, but has no zero.
        assert!(interdoublet_zero(poles, |w| Ok(1e-15 / (w - 0.05837))).is_err());
    }
}
