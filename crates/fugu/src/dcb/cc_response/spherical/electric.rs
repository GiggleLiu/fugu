//! Dipole response with a native rank-one core resolvent and separate
//! attachment resolvents of definite J and opposite parity.

use super::{SphericalProperty, SphericalSpace, TensorJacobian};
use crate::dcb::cc_response::{CoreResponse, Derivatives, EaState, Polarizability, Property};
use crate::linalg::{col_as_slice, col_from_slice, LuFactor};
use colmat::{Mat, Scale};

fn contract(l: &[f64], a: &Mat<f64>, r: &[f64]) -> f64 {
    (0..a.ncols())
        .filter(|&j| r[j] != 0.)
        .map(|j| l.iter().enumerate().map(|(i, w)| w * a[(i, j)]).sum::<f64>() * r[j])
        .sum()
}

/// Frequency-independent data for electric-dipole CCSD linear response.
/// Both signs of frequency use the same native K=1 odd Jacobian. The mixed
/// energy derivative includes the double commutator before SD projection.
pub struct SphericalE1<'s, 'a> {
    space: &'s SphericalSpace<'a>,
    response: &'s CoreResponse,
    dipole: SphericalProperty<'s, 'a>,
    jacobian: TensorJacobian<'a>,
    sector: std::ops::Range<usize>,
}

impl<'a> SphericalSpace<'a> {
    pub fn electric_response<'s>(
        &'s self,
        response: &'s CoreResponse,
    ) -> Result<SphericalE1<'s, 'a>, String> {
        super::response::require_space(Some(self.id), response.space_id)?;
        let i = self
            .core
            .blocks
            .iter()
            .position(|b| b.two_j == 2 && b.parity == 1)
            .ok_or("missing dipole core sector")?;
        let jacobian = TensorJacobian::new(self.cs, self.cc, 1, 1)?;
        let sector = self.core.ranges[i].clone();
        if sector.len() != jacobian.dimension() {
            return Err("inconsistent coupled dipole space".into());
        }
        Ok(SphericalE1 {
            space: self,
            response,
            dipole: self.tensor(&self.cs.z_e1, 1),
            jacobian,
            sector,
        })
    }
}

impl SphericalE1<'_, '_> {
    fn direction(&self, omega: f64) -> Result<Vec<f64>, String> {
        let col = &self.dipole.core_column()[1..];
        let source: Vec<_> = col[self.sector.clone()].iter().map(|d| -d).collect();
        let mut direction = vec![0.; self.space.core.len];
        direction[self.sector.clone()]
            .copy_from_slice(&self.jacobian.solve(&source, omega, false)?);
        Ok(direction)
    }

    fn vertex(&self, x: &[f64], omega: f64) -> Mat<f64> {
        let mut v = self.space.dh_ea(x);
        v += self.dipole.ea_matrix();
        if omega != 0. {
            v -= Scale(omega) * self.space.tau_ea(x);
        }
        v
    }

    fn mixed(&self, x: &[f64], y: &[f64], state: Option<&EaState>) -> (f64, f64) {
        let lambda = self.response.lambda();
        let h = self.space.ddh_expectations(x, y, lambda, state);
        let plus = self.dipole.derivative_expectations(x, lambda, state);
        let minus =
            if x == y { plus } else { self.dipole.derivative_expectations(y, lambda, state) };
        (h.0 + plus.0 + minus.0, h.1 + plus.1 + minus.1)
    }

    /// Ionic dynamic polarizability in a₀³. Frequency is in Hartree.
    pub fn core(&self, omega: f64) -> Result<f64, String> {
        let x = self.direction(omega)?;
        let y = if omega == 0. { x.clone() } else { self.direction(-omega)? };
        Ok(-self.mixed(&x, &y, None).0)
    }

    fn driven_attachment(
        &self,
        state: &EaState,
        vertex: &Mat<f64>,
        omega: f64,
    ) -> Result<Vec<f64>, String> {
        let s = self.space;
        let r = state.right();
        let sectors = &s.ea;
        let initial = sectors
            .ranges
            .iter()
            .position(|range| r[range.clone()].iter().any(|&v| v != 0.))
            .ok_or("empty EA root")?;
        let b = &sectors.blocks[initial];
        if sectors
            .ranges
            .iter()
            .enumerate()
            .any(|(i, range)| i != initial && r[range.clone()].iter().any(|&v| v != 0.))
        {
            return Err("electric response requires an EA root of definite symmetry".into());
        }
        let h = s.ea_hamiltonian();
        let mut result = vec![0.; r.len()];
        for (block, range) in sectors.blocks.iter().zip(&sectors.ranges) {
            if block.parity == b.parity || (block.two_j - b.two_j).abs() > 2 || range.is_empty() {
                continue;
            }
            let source: Vec<_> = range
                .clone()
                .map(|i| {
                    -sectors.ranges[initial].clone().map(|j| vertex[(i, j)] * r[j]).sum::<f64>()
                })
                .collect();
            if source.iter().all(|&v| v == 0.) {
                continue;
            }
            let a = Mat::from_fn(range.len(), range.len(), |i, j| {
                h[(range.start + i, range.start + j)]
                    - if i == j { state.energy() + omega } else { 0. }
            });
            let x = LuFactor::new(&a)
                .solve_vec(&col_from_slice(&source))
                .ok_or("singular driven EA sector")?;
            let x = col_as_slice(&x);
            let scale = source.iter().map(|v| v.abs()).fold(0., f64::max);
            for i in 0..x.len() {
                let err = (x.iter().enumerate().map(|(j, v)| a[(i, j)] * v).sum::<f64>()
                    - source[i])
                    .abs();
                if !err.is_finite() || err > 1e-9 * scale {
                    return Err("driven EA residual failed at requested frequency".into());
                }
            }
            result[range.clone()].copy_from_slice(x);
        }
        Ok(result)
    }

    /// Total attached-state and closed-core polarizabilities for a q=0 E1
    /// probe at M=1/2. Opposite parity enforces the projector orthogonal to R.
    pub fn polarizability(&self, state: &EaState, omega: f64) -> Result<Polarizability, String> {
        super::response::require_space(Some(self.space.id), state.space_id)?;
        let x = self.direction(omega)?;
        let y = if omega == 0. { x.clone() } else { self.direction(-omega)? };
        let (core, direct) = self.mixed(&x, &y, Some(state));
        let plus = self.vertex(&x, omega);
        let rx = self.driven_attachment(state, &plus, omega)?;
        let intermediate = if omega == 0. {
            2. * contract(state.left(), &plus, &rx)
        } else {
            let minus = self.vertex(&y, -omega);
            let ry = self.driven_attachment(state, &minus, -omega)?;
            contract(state.left(), &minus, &rx) + contract(state.left(), &plus, &ry)
        };
        Ok(Polarizability { core: -core, total: -direct - intermediate })
    }
}
