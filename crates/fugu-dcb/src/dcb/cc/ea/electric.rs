//! Scalar electric response for an attached state of definite angular momentum. The first-order
//! attached-state vector is expressed in fixed coordinates. Its EA component
//! is solved by GMRES; its 3p2h and 4p3h components follow from the driven
//! closed-core amplitudes at each frequency.

use super::field_products::{self, FieldProducts};
use super::ham_products::{EaHProduct, EaHRows, LinearMap};
use super::{EaHamiltonian, EaRankOne, EaRoot};
use crate::constants::omega_au_to_wavelength_nm;
use crate::dcb::bspline::l_from_kappa;
use crate::dcb::cc::{curvature, dipole, solver, EeResponse, EeSector};
use anyhow::{bail, ensure, Result};
use std::sync::Arc;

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
    drive: Vec<f64>,
    deexcitation: Vec<f64>,
    source_h: LinearMap,
    mixed_h: LinearMap,
    field: FieldProducts,
    scalar_weight: f64,
}

struct Direction {
    projected: Vec<f64>,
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
    fn new(core: &EeResponse<'_>, gradient: Vec<f64>) -> Result<Self> {
        let (even, odd) = (&core.even.inner, &core.odd.inner);
        let z = super::adjoint(even, &gradient)?;
        let (_, left) = dipole::vectors(even, odd, &z);
        let (_, reference) = dipole::vectors(even, odd, &vec![0.; z.len()]);
        let dipole = left.iter().zip(reference).map(|(l, r)| l - r).collect();
        Ok(Self { gradient, z, dipole })
    }

    /// In fixed coordinates the SD projection of XY is already present in
    /// the second derivative of the wavefunction. Remove it from the T''
    /// coefficient eliminated by the scalar adjoint.
    fn second(&self, ee: &EeResponse<'_>, x: &[f64], y: &[f64]) -> Result<f64> {
        let (even, odd) = (&ee.even.inner, &ee.odd.inner);
        let field: f64 =
            self.dipole.iter().zip(x.iter().zip(y)).map(|(d, (a, b))| d * (a + b)).sum();
        let xy = field_products::sd(even, odd, x, y);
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
    channels: Vec<Channel<'a>>,
    odd_subspace: Option<std::sync::Mutex<solver::ShiftedSubspace>>,
}

impl<'s, 'a> EaElectric<'s, 'a> {
    pub fn new(ground: &'s EaHamiltonian<'a>, root: &'s EaRoot) -> Result<Self> {
        Self::with_scalar(ground, root, None, None)
    }

    pub(in crate::dcb::cc) fn with_scalar(
        ground: &'s EaHamiltonian<'a>,
        root: &'s EaRoot,
        scalar: Option<EeSector<'a>>,
        vertices: Option<Arc<EaHRows>>,
    ) -> Result<Self> {
        Self::with_sectors(ground, root, scalar, None, vertices, None)
    }

    pub(in crate::dcb::cc) fn with_sectors(
        ground: &'s EaHamiltonian<'a>,
        root: &'s EaRoot,
        scalar: Option<EeSector<'a>>,
        odd: Option<EeSector<'a>>,
        vertices: Option<Arc<EaHRows>>,
        odd_subspace: Option<solver::ShiftedSubspace>,
    ) -> Result<Self> {
        ground.check_root(root)?;
        let h = &ground.hbar;
        let core = timed!(
            "EE response setup",
            match odd {
                Some(odd) => EeResponse::from_dipole_and_scalar(odd, scalar)?,
                None => EeResponse::from_hbar(h.clone(), scalar)?,
            }
        );
        let vertices = vertices.unwrap_or_else(|| Arc::new(timed!("EaHRows", EaHRows::new(h))));
        let gradient = timed!(
            "scalar ham_products",
            EaHProduct::with_rows(ground, &core.even.inner, ground, &root.right, vertices.clone())
                .gradient(&root.left)
        );
        let adjoint = timed!("CoreAdjoint", CoreAdjoint::new(&core, gradient)?);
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
            let in_factor = super::component(1, kappa, ground.kappa);
            let out_factor = super::component(1, ground.kappa, kappa);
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
            let odd = &core.odd.inner;
            let source_h = timed!(
                "drive ham_products",
                EaHProduct::with_rows(&sector, odd, ground, &root.right, vertices.clone())
                    .into_drive()
            );
            let mixed_h = timed!(
                "mixed ham_products",
                EaHProduct::with_rows(ground, odd, &sector, &[], vertices.clone())
                    .into_ket(&root.left)
            );
            let field = timed!(
                "field_products",
                FieldProducts::new(ground, &root.left, &sector, odd, &root.right)
            );
            // A full sum over the substates of the initial shell gives
            // (2Jw+1)/(3(2Jv+1)). Divide out the squared component coupling
            // already present in the two directed longitudinal vertices.
            let (jv, jw) = (2 * abs - 1, 2 * kappa.abs() - 1);
            let coupling = super::longitudinal(2, jv, jw);
            let scalar_weight = f64::from(jw + 1) / (3. * f64::from(jv + 1) * coupling.powi(2));
            channels.push(Channel {
                sector,
                drive,
                deexcitation,
                source_h,
                mixed_h,
                field,
                scalar_weight,
            });
        }
        Ok(Self {
            ground,
            root,
            core,
            adjoint,
            channels,
            odd_subspace: odd_subspace.map(std::sync::Mutex::new),
        })
    }

    /// Frequency-dependent polarizability including both signs of the real
    /// frequency (Hartree). The response is undefined at an electronic pole.
    pub fn polarizability(&self, omega: f64) -> Result<EaPolarizability> {
        timed!(format_args!("polarizability {omega:.16}"), self.response(omega, |_, _, _, _| {}))
    }

    /// The optional observer reads both signed sources, their solutions,
    /// and the three energy contractions before summation.
    pub(in crate::dcb::cc) fn response(
        &self,
        omega: f64,
        observe: impl FnMut(&EaHamiltonian<'_>, &[f64], &[f64], [f64; 3]),
    ) -> Result<EaPolarizability> {
        let [plus, minus] = self.core_directions(omega)?;
        let core =
            timed!("core curvature", self.core.polarizability_from_amplitudes(&plus, &minus)?);
        let total = self.total(omega, plus, minus, observe)?;
        Ok(EaPolarizability { core, total })
    }

    fn core_directions(&self, omega: f64) -> Result<[Vec<f64>; 2]> {
        ensure!(omega.is_finite(), "nonfinite EA response frequency");
        let mut ss =
            self.odd_subspace.as_ref().map(|m| m.lock().unwrap_or_else(|e| e.into_inner()));
        let plus = timed!(
            "Sector(1,1) +omega",
            self.core.amplitudes_with_subspace(omega, ss.as_deref_mut())?
        );
        let minus = if omega == 0. {
            plus.clone()
        } else {
            timed!(
                "Sector(1,1) -omega",
                self.core.amplitudes_with_subspace(-omega, ss.as_deref_mut())?
            )
        };
        Ok([plus, minus])
    }

    fn total(
        &self,
        omega: f64,
        mut plus: Vec<f64>,
        mut minus: Vec<f64>,
        mut observe: impl FnMut(&EaHamiltonian<'_>, &[f64], &[f64], [f64; 3]),
    ) -> Result<f64> {
        plus.iter_mut().for_each(|v| *v = -*v);
        minus.iter_mut().for_each(|v| *v = -*v);
        let fields = [&plus[..], &minus[..]];
        let mut second =
            timed!("CoreAdjoint second", self.adjoint.second(&self.core, &plus, &minus)?);
        for channel in &self.channels {
            second +=
                timed!("EA channel", self.channel_second(channel, &fields, omega, &mut observe)?);
        }
        ensure!(second.is_finite(), "nonfinite attached-state polarizability");
        Ok(-second)
    }

    fn channel_second(
        &self,
        channel: &Channel<'a>,
        fields: &[&[f64]; 2],
        omega: f64,
        observe: &mut impl FnMut(&EaHamiltonian<'_>, &[f64], &[f64], [f64; 3]),
    ) -> Result<f64> {
        let w = &channel.sector;
        let directions = if omega == 0. { 1 } else { 2 };
        let mut responses: Vec<_> = fields
            .iter()
            .take(directions)
            .map(|x| {
                let projected = field_products::projected(
                    w,
                    &self.core.odd.inner,
                    x,
                    self.ground,
                    &self.root.right,
                );
                let mut source = channel.source_h.apply(x);
                for (s, &d) in source.iter_mut().zip(&channel.drive) {
                    *s = -(*s + d);
                }
                Direction { projected, source, driven: Vec::new() }
            })
            .collect();
        for (response, shift) in responses.iter_mut().zip([omega, -omega]) {
            let e = self.root.energy + shift;
            let diag: Vec<_> = w.diagonal.iter().map(|d| d - e).collect();
            response.driven = timed!(
                "EA GMRES",
                solver::linear(&diag, &response.source, 1e-14, |x| {
                    let mut y = w.apply(x);
                    for (v, &u) in y.iter_mut().zip(x) {
                        *v -= e * u;
                    }
                    y
                })?
            );
        }
        let mut result = 0.;
        for (k, r) in responses.iter().enumerate() {
            let other = fields[1 - k];
            let pole = solver::dot(&channel.deexcitation, &r.driven);
            let exterior_dipole = channel.field.dipole(fields[k]);
            // The first derivative in fixed coordinates contains P X R.
            // Subtract its share of the symmetrized second derivative.
            let h = channel.mixed_h.apply(other);
            let mixed = solver::dot(&h, &r.driven)
                + 0.5 * (channel.field.mixed(fields[k], other) - solver::dot(&h, &r.projected));
            observe(w, &r.source, &r.driven, [pole, exterior_dipole, mixed]);
            result += pole + exterior_dipole + mixed;
        }
        Ok(channel.scalar_weight * if directions == 1 { 2. * result } else { result })
    }

    /// Locate the inter-doublet zero. The two strictly positive attachment
    /// energy gaps are in Hartree. Every iteration uses the full dynamic
    /// polarizability of the same core and attachment root.
    pub fn tune_out(&self, principal_gaps: [f64; 2]) -> Result<EaTuneOut> {
        interdoublet_zero(principal_gaps, |w| {
            // The scalar adjoint already contains the ionic contribution to
            // the total. The separately reported ionic curvature is unused here.
            timed!(format_args!("polarizability total {w:.16}"), {
                let [plus, minus] = self.core_directions(w)?;
                self.total(w, plus, minus, |_, _, _, _| {})
            })
        })
    }
}

pub(in crate::dcb::cc) fn interdoublet_zero(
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
    let Some((mut lo, mut hi, mut a, b, tolerance)) = bracket else {
        bail!("full EA polarizability does not bracket a zero between the principal poles")
    };
    // Interpolate the pole-removed response through the two most recent
    // evaluations. Keep the sign bracket independently for bisection.
    let (mut prev, mut curr) = ((lo, a), (hi, b));
    for step in 0..60 {
        let estimate = curr.0 - curr.1 * (curr.0 - prev.0) / (curr.1 - prev.1);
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
        prev = curr;
        curr = (w, v);
        if a.signum() == v.signum() {
            lo = w;
            a = v;
        } else {
            hi = w;
        }
    }
    bail!("inter-doublet zero failed the full-response residual check")
}

#[cfg(test)]
#[path = "../../../unit_tests/dcb/cc/ea/electric.rs"]
mod tests;
