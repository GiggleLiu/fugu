//! Matrix-free CCSD Jacobians for tensor perturbations of the closed shell.

use super::coupling::Channel;
use super::lambda::gcr;
use super::radial::core_labels;
use super::{SphericalProperty, SphericalSpace};
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::dcb::cc_response::{Derivatives, Diagonal, EaState, Property};
use crate::dcb::ee_eom::EeSector;

/// Connected CCSD Jacobian in one orthonormal rank/parity sector.
pub struct TensorJacobian<'a> {
    sector: EeSector<'a>,
    labels: Vec<Channel>,
    gaps: Vec<f64>,
    rank: usize,
    parity: u8,
    core: &'a CcsdCore,
}

impl<'a> TensorJacobian<'a> {
    /// Build the sector from the nonlinear CCSD Hamiltonian. Parity 0 denotes
    /// even and parity 1 denotes odd. No axial response space is required.
    pub fn new(
        cs: &'a CoulombSpace,
        cc: &'a CcsdCore,
        rank: usize,
        parity: u8,
    ) -> Result<Self, String> {
        let sector = EeSector::new(cs, cc, rank, parity).map_err(|e| e.to_string())?;
        let labels = core_labels(cs, rank, parity);
        if labels.len() != sector.dimension() {
            return Err(
                "radial tensor labels and neutral-excitation Jacobian dimensions differ".into()
            );
        }
        let gaps = labels.iter().map(|label| label.orbital_gap(&cs.orbs)).collect();
        Ok(Self { sector, labels, gaps, rank, parity, core: cc })
    }

    pub fn dimension(&self) -> usize {
        self.labels.len()
    }

    /// Apply J or Jᵀ in normalized angular-momentum coordinates.
    pub fn apply(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        assert_eq!(x.len(), self.dimension(), "tensor response input dimensions differ");
        self.sector.apply(x, transpose)
    }

    /// Solve (J − shift I)x = rhs, optionally transposed. Shift is in Hartree.
    pub fn solve(&self, rhs: &[f64], shift: f64, transpose: bool) -> Result<Vec<f64>, String> {
        if rhs.len() != self.dimension() || !shift.is_finite() {
            return Err("invalid tensor response source dimension or shift".into());
        }
        let diagonal: Vec<_> = self.gaps.iter().map(|d| d - shift).collect();
        gcr(&diagonal, rhs, |x| {
            let mut y = self.apply(x, transpose);
            for (out, &v) in y.iter_mut().zip(x) {
                *out -= shift * v;
            }
            y
        })
        .map(|(x, _)| x)
    }
}

impl SphericalSpace<'_> {
    /// Diagonal q=0 M1 moment of an EA state. The core-relaxation multiplier
    /// solves the native even rank-one transposed Jacobian against the EA
    /// energy gradient. The general BCH backend supplies the two vertices.
    pub fn m1_diagonal(
        &self,
        tensor: &TensorJacobian<'_>,
        state: &EaState,
        magnetic: &SphericalProperty<'_, '_>,
    ) -> Result<Diagonal, String> {
        if tensor.rank != 1
            || tensor.parity != 0
            || !std::ptr::eq(tensor.core, self.cc)
            || state.space_id != Some(self.id)
            || !magnetic.even_rank_one
            || magnetic.space_id() != Some(self.id)
        {
            return Err(
                "M1 requires the even rank-one Jacobian, EA state and probe of the same reference"
                    .into(),
            );
        }
        let index = self
            .core
            .blocks
            .iter()
            .position(|b| b.two_j == 2 && b.parity == 0)
            .ok_or("even rank-one core sector is absent")?;
        if self.core.blocks[index].labels != tensor.labels {
            return Err("M1 radial labels differ from the attachment space".into());
        }
        let range = self.core.ranges[index].clone();
        let gradient = self.ea_gradient(state.left(), state.right());
        let rhs: Vec<_> = gradient[range.clone()].iter().map(|g| -g).collect();
        let z = tensor.solve(&rhs, 0.0, true)?;
        let column = &magnetic.core_column()[1..];
        let pure = state.moment(state, magnetic);
        let relaxation: f64 = z.iter().zip(&column[range]).map(|(l, o)| l * o).sum();
        Ok(Diagonal { pure, relaxed: pure + relaxation, core: 0.0 })
    }
}

#[cfg(test)]
pub(super) fn compare_actions(
    cs: &CoulombSpace,
    cc: &CcsdCore,
    ax: &crate::dcb::cc_response::AxialSpace<'_>,
) {
    use super::coupling::Coupling;
    let (dense, _) = ax.core_linearization().unwrap();
    for parity in [0, 1] {
        let jac = TensorJacobian::new(cs, cc, 1, parity).unwrap();
        let c = Coupling::core(cs, &ax.spins, &ax.basis, 1, i32::from(parity));
        assert_eq!(c.labels, jac.labels);
        let x: Vec<_> = (0..jac.dimension()).map(|i| ((i + 1) as f64).cos()).collect();
        let mut expanded = vec![0.; dense.nrows()];
        for (&v, column) in x.iter().zip(&c.columns) {
            for &(i, w) in column {
                expanded[i] += w * v;
            }
        }
        for tr in [false, true] {
            let magnetic: Vec<_> = (0..expanded.len())
                .map(|i| {
                    expanded
                        .iter()
                        .enumerate()
                        .map(|(j, &v)| v * if tr { dense[(j, i)] } else { dense[(i, j)] })
                        .sum::<f64>()
                })
                .collect();
            let y = jac.apply(&x, tr);
            for (got, col) in y.iter().zip(&c.columns) {
                let expected = col.iter().map(|&(i, w)| w * magnetic[i]).sum::<f64>();
                assert!(
                    (got - expected).abs() < 1e-11,
                    "rank-one parity={parity} transpose={tr} {got:e} vs {expected:e}"
                );
            }
            for shift in [-0.075, 0., 0.075] {
                let b: Vec<_> = y.iter().zip(&x).map(|(&g, &v)| g - shift * v).collect();
                let exact = jac.solve(&b, shift, tr).unwrap();
                for (&v, got) in x.iter().zip(exact) {
                    assert!(
                        (got - v).abs() < 1e-10,
                        "rank-one solve parity={parity} shift={shift} transpose={tr}"
                    );
                }
            }
        }
    }
}
