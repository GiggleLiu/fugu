//! Neutral excitation energies and one-body tensor response in a radial CCSD basis.

use super::{dipole, hbar::RadialHBar, lambda, sector_2p2h::Sector, solver};
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::par::*;
use anyhow::{ensure, Context, Result};
use std::sync::Arc;

mod electric;
mod tensor;
pub use electric::{EeElectric, EeMagicWavelength, EeStatePolarizability};
pub use tensor::EeTensor;

/// An excitation energy and its unit-norm right eigenvector.
#[derive(Debug, Clone)]
pub struct EeRightRoot {
    pub omega: f64,
    pub right: Vec<f64>,
    pub singles_weight: f64,
    sector: (usize, u8),
    basis_key: u64,
}

/// An eigenstate in the orthonormal coupled excitation basis, with unit
/// right norm and left normalization LᵀR=1.
#[derive(Debug, Clone)]
pub struct EeRoot {
    pub state: EeRightRoot,
    pub left: Vec<f64>,
}

impl std::ops::Deref for EeRoot {
    type Target = EeRightRoot;
    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

/// Connected CCSD Jacobian for one angular momentum and parity.
#[derive(Clone)]
pub struct EeSector<'a> {
    pub(super) inner: Arc<Sector<'a>>,
    symmetry: (usize, u8),
    key: u64,
}

impl<'a> EeSector<'a> {
    pub fn new(cs: &'a CoulombSpace, core: &'a CcsdCore, j: usize, parity: u8) -> Result<Self> {
        Ok(Self::from_inner(Sector::new(cs, core, j, parity)?))
    }

    pub(super) fn from_inner(inner: Sector<'a>) -> Self {
        let symmetry = (inner.basis.k, inner.basis.parity);
        let key = inner.hbar.key;
        Self { inner: Arc::new(inner), symmetry, key }
    }

    pub fn with_symmetry(&self, j: usize, parity: u8) -> Result<Self> {
        Ok(Self {
            inner: Arc::new(self.inner.with_symmetry(j, parity)?),
            symmetry: (j, parity),
            key: self.key,
        })
    }

    fn check_root(&self, root: &EeRoot) -> Result<()> {
        ensure!(
            root.sector == self.symmetry
                && root.basis_key == self.key
                && root.left.len() == self.dimension()
                && root.right.len() == self.dimension(),
            "root belongs to a different sector or reference"
        );
        Ok(())
    }

    pub fn dimension(&self) -> usize {
        self.inner.basis.diagonal.len()
    }

    pub fn apply(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        if transpose {
            self.inner.apply_transpose(x)
        } else {
            self.inner.apply(x)
        }
    }

    /// Radial (hole, particle, squared amplitude) decomposition of R₁.
    pub fn single_weights(&self, root: &EeRightRoot) -> Vec<(usize, usize, f64)> {
        assert!(
            self.symmetry == root.sector && self.key == root.basis_key,
            "root belongs to another EE sector"
        );
        self.inner.basis.singles.iter().zip(&root.right).map(|(s, &v)| (s.i, s.a, v * v)).collect()
    }

    /// Compute energies and right eigenvectors when only the spectrum or
    /// excitation character is required.
    pub fn solve_right(&self, nroots: usize, tol: f64) -> Result<Vec<EeRightRoot>> {
        let block = self.inner.singles_block();
        let mut guesses = Vec::new();
        if nroots < self.dimension() && block.ncols() > 0 {
            let (_, eigenvectors) = crate::linalg::symmetric_eigen(block);
            for root in 0..nroots.min(block.nrows()) {
                let mut v = vec![0.; self.dimension()];
                for i in 0..block.nrows() {
                    v[i] = eigenvectors[(i, root)];
                }
                guesses.push(v);
            }
        }
        let seeds: Vec<_> = guesses.iter().map(Vec::as_slice).collect();
        let roots = solver::davidson(&self.inner.basis.diagonal, nroots, tol, &seeds, |x| {
            self.apply(x, false)
        })?;
        Ok(roots
            .into_iter()
            .map(|r| {
                let mut right = r.vector;
                let norm = solver::dot(&right, &right).sqrt();
                right.iter_mut().for_each(|v| *v /= norm);
                let singles = &right[..self.inner.basis.singles.len()];
                EeRightRoot {
                    omega: r.omega,
                    singles_weight: solver::dot(singles, singles),
                    right,
                    sector: self.symmetry,
                    basis_key: self.key,
                }
            })
            .collect())
    }

    /// Find the lowest real Ritz roots using matrix-free right and transpose actions.
    pub fn solve(&self, nroots: usize, tol: f64) -> Result<Vec<EeRoot>> {
        let right = self.solve_right(nroots, tol)?;
        // Quasi-Hermiticity makes converged right vectors useful guesses for the
        // adjoint solve. The independent transpose residual controls convergence.
        let guesses: Vec<_> = right.iter().map(|r| r.right.as_slice()).collect();
        let left = solver::davidson(&self.inner.basis.diagonal, nroots, tol, &guesses, |x| {
            self.apply(x, true)
        })?;
        for (r, l) in right.iter().zip(&left) {
            ensure!(
                (r.omega - l.omega).abs() <= 20.0 * tol.max(1e-14) * (1.0 + r.omega.abs()),
                "unmatched left EE root at {} Ha",
                r.omega
            );
        }
        // The inverse overlap biorthogonalizes the whole invariant subspace,
        // including degenerate roots whose individual left/right overlap is zero.
        let overlap = colmat::Mat::from_fn(nroots, nroots, |i, j| {
            solver::dot(&left[i].vector, &right[j].right)
        });
        let inverse = crate::linalg::LuFactor::new(&overlap)
            .try_inverse()
            .ok_or_else(|| anyhow::anyhow!("defective EE eigenspace"))?;
        let mut roots = Vec::with_capacity(nroots);
        for (i, state) in right.into_iter().enumerate() {
            let mut vector = vec![0.; self.dimension()];
            let mut residual = vec![0.; self.dimension()];
            for (j, l) in left.iter().enumerate() {
                let weight = inverse[(i, j)];
                for (u, &v) in vector.iter_mut().zip(&l.vector) {
                    *u += weight * v;
                }
                for ((u, &av), &v) in residual.iter_mut().zip(&l.image).zip(&l.vector) {
                    *u += weight * (av - state.omega * v);
                }
            }
            let norm = solver::dot(&vector, &vector).sqrt();
            let err = solver::dot(&residual, &residual).sqrt() / norm;
            ensure!(
                err <= (4.0 * tol).max(50.0 * f64::EPSILON * (1.0 + state.omega.abs())),
                "biorthogonal transpose residual {err:e} at {} Ha",
                state.omega
            );
            roots.push(EeRoot { state, left: vector });
        }
        Ok(roots)
    }
}

/// Two polarizabilities (a₀³) obtained from the same odd-parity response.
#[derive(Clone, Copy, Debug)]
pub struct EePolarizabilities {
    /// Biorthogonal EOM sum over states, evaluated through the resolvent.
    pub eom: f64,
    /// Stationary CCSD energy curvature, −d²E/dF², at fixed orbitals.
    pub ccsd: f64,
}

/// Ground-to-excited one-body tensor vertices and E1 polarizability.
pub struct EeResponse<'a> {
    pub(super) odd: EeSector<'a>,
    pub(super) even: EeSector<'a>,
    pub(super) lambda: Vec<f64>,
    drive: Vec<f64>,
    deexc: Vec<f64>,
    curvature_cache: Option<super::curvature::InteractionCache>,
}

impl<'a> EeResponse<'a> {
    pub fn new(cs: &'a CoulombSpace, core: &'a CcsdCore) -> Result<Self> {
        Self::from_dipole_sector(EeSector::new(cs, core, 1, 1)?)
    }

    pub(super) fn from_hbar(
        hbar: Arc<RadialHBar<'a>>,
        scalar: Option<EeSector<'a>>,
    ) -> Result<Self> {
        let odd = EeSector::from_inner(Sector::build(hbar, 1, 1));
        Self::from_dipole_and_scalar(odd, scalar)
    }

    #[doc(hidden)]
    pub fn from_dipole_sector(odd: EeSector<'a>) -> Result<Self> {
        Self::from_dipole_and_scalar(odd, None)
    }

    fn from_dipole_and_scalar(odd: EeSector<'a>, scalar: Option<EeSector<'a>>) -> Result<Self> {
        ensure!(odd.symmetry == (1, 1), "electric response requires J=1 and odd parity");
        let z = dipole::dressed(odd.inner.space(), odd.inner.core(), &odd.inner.space().z_e1);
        Self::with_dressed(odd, &z, scalar)
    }

    /// Ground vertices for a reduced one-body matrix of the sector's rank and parity.
    pub fn for_operator(sector: &EeSector<'a>, reduced: &[f64]) -> Result<Self> {
        let (rank, parity) = sector.symmetry;
        let cs = sector.inner.space();
        tensor::validate(cs, rank, parity, reduced)?;
        let z = dipole::dressed(cs, sector.inner.core(), reduced);
        Self::with_dressed(sector.clone(), &z, None)
    }

    fn with_dressed(
        odd: EeSector<'a>,
        z: &colmat::Mat<f64>,
        scalar: Option<EeSector<'a>>,
    ) -> Result<Self> {
        let even = match scalar {
            Some(even) => even,
            None => odd.with_symmetry(0, 0)?,
        };
        let lambda = lambda::ground(&even.inner)?;
        let (drive, deexc) = dipole::vectors_with(&even.inner, &odd.inner, &lambda, z);
        Ok(Self { odd, even, lambda, drive, deexc, curvature_cache: None })
    }

    pub(super) fn reuse_curvature_interaction(mut self) -> Self {
        self.curvature_cache = Some(Default::default());
        self
    }

    /// The excited sector used to construct both ground-state vertices.
    pub fn dipole_sector(&self) -> &EeSector<'a> {
        &self.odd
    }

    /// Signed magnetic-component vertices (〈L₀|Ō₀|Rₖ〉, 〈Lₖ|Ō₀|0〉)
    /// at M = 0 and q = 0 in the phases and normalization of `root`.
    pub fn magnetic_transition_vertices(&self, root: &EeRoot) -> Result<(f64, f64)> {
        self.odd.check_root(root)?;
        Ok((solver::dot(&self.deexc, &root.right), solver::dot(&root.left, &self.drive)))
    }
    /// Signed reduced vertices (〈L₀‖Ō‖Rₖ〉, 〈Lₖ‖Ō‖0〉).
    pub fn reduced_transition_vertices(&self, root: &EeRoot) -> Result<(f64, f64)> {
        let (left, right) = self.magnetic_transition_vertices(root)?;
        let rank = self.odd.symmetry.0 as f64;
        let scale = super::tensor::hat(rank);
        Ok((super::tensor::phase(rank) * scale * left, scale * right))
    }

    /// Geometric mean of the magnitudes of the two reduced vertices.
    pub fn transition(&self, root: &EeRoot) -> Result<f64> {
        let (left, right) = self.reduced_transition_vertices(root)?;
        Ok(left.abs().sqrt() * right.abs().sqrt())
    }
    pub(super) fn amplitudes(&self, shift: f64) -> Result<Vec<f64>> {
        ensure!(self.odd.symmetry == (1, 1), "polarizability requires a rank-1 odd tensor");
        ensure!(shift.is_finite(), "nonfinite response frequency");
        let diagonal: Vec<_> = self.odd.inner.basis.diagonal.iter().map(|&d| d - shift).collect();
        solver::linear(&diagonal, &self.drive, 1e-14, |x| {
            let mut y = self.odd.apply(x, false);
            for (out, &v) in y.iter_mut().zip(x) {
                *out -= shift * v;
            }
            y
        })
    }
    /// EOM sum-over-states polarizability (a₀³), using the full SD resolvent.
    pub fn eom_polarizability(&self) -> Result<f64> {
        self.dynamic_eom_polarizability(0.0)
    }
    /// Dynamic EOM sum-over-states polarizability (a₀³) at real frequency in Hartree,
    /// without evaluating the stationary CCSD curvature correction.
    pub fn dynamic_eom_polarizability(&self, omega: f64) -> Result<f64> {
        let plus = self.amplitudes(omega)?;
        if omega == 0.0 {
            return Ok(2.0 * solver::dot(&self.deexc, &plus));
        }
        let minus = self.amplitudes(-omega)?;
        Ok(solver::dot(&self.deexc, &plus) + solver::dot(&self.deexc, &minus))
    }
    /// Analytic −d²E_CCSD/dF² for H(F)=H−F D₀ at fixed orbitals.
    pub fn static_polarizability(&self) -> Result<f64> {
        Ok(self.polarizabilities()?.ccsd)
    }

    /// Stationary CCSD dynamic polarizability in a₀³ at real frequency in Hartree.
    pub fn dynamic_polarizability(&self, omega: f64) -> Result<f64> {
        Ok(self.dynamic_polarizabilities(omega)?.ccsd)
    }

    /// EOM pole sum and stationary CCSD response at real frequency in Hartree.
    pub fn dynamic_polarizabilities(&self, omega: f64) -> Result<EePolarizabilities> {
        let plus = self.amplitudes(omega)?;
        if omega == 0.0 {
            return self.responses_from_amplitudes(&plus, &plus);
        }
        let minus = self.amplitudes(-omega)?;
        self.responses_from_amplitudes(&plus, &minus)
    }

    /// Share the costly real operator applications across both quadrature grids.
    pub(super) fn imaginary_basis_checked(
        &self,
        frequencies: &[f64],
        check_cancel: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Option<solver::ShiftedBasis<'_>>> {
        check_cancel()?;
        self.odd.inner.hbar.ladders.prepare_virtual_matrices();
        // Bound the extra basis storage even for large excitation spaces.
        let limit =
            (256 * 1024 * 1024 / std::mem::size_of_val(self.drive.as_slice()).max(1)).min(256);
        solver::ShiftedBasis::build_checked(
            &self.drive,
            frequencies,
            limit,
            |v| self.odd.apply(v, false),
            check_cancel,
        )
    }

    pub(super) fn imaginary_sweep(&self, frequencies: &[f64]) -> Result<Vec<EePolarizabilities>> {
        self.imaginary_sweep_checked(frequencies, &|| Ok(()))
    }

    pub(super) fn imaginary_sweep_checked(
        &self,
        frequencies: &[f64],
        check_cancel: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<EePolarizabilities>> {
        let basis = self.imaginary_basis_checked(frequencies, check_cancel)?;
        let amplitudes = frequencies
            .par_iter()
            .map(|&xi| {
                check_cancel()?;
                if let Some(x) = basis.as_ref().and_then(|b| {
                    b.solve(xi, &self.odd.inner.basis.diagonal, |v| self.odd.apply(v, false))
                }) {
                    return Ok(x);
                }
                self.imaginary_amplitudes_checked(xi, check_cancel)
                    .with_context(|| format!("CCSD response at ξ={xi} Ha"))
            })
            .collect::<Result<Vec<_>>>()?;
        drop(basis);
        check_cancel()?;
        Ok(self.imaginary_responses(&amplitudes))
    }

    /// EOM pole sum and stationary CCSD response at imaginary frequency iξ (ξ in Hartree).
    ///
    /// For x = u + iv = (A − iξ)⁻¹D, the negative-frequency solution is x*.
    /// The curvature contraction C is real, symmetric, and bilinear. Expanding
    /// C(x, x*) gives C(u,u) + C(v,v) + i[C(v,u) − C(u,v)]. The mixed terms
    /// cancel by symmetry, so α_CCSD(iξ) = 2 d·u − C(u,u) − C(v,v) is real.
    pub fn imaginary_polarizabilities(&self, xi: f64) -> Result<EePolarizabilities> {
        Ok(self.imaginary_responses(&[self.imaginary_amplitudes(xi)?])[0])
    }

    fn imaginary_amplitudes(&self, xi: f64) -> Result<Vec<f64>> {
        self.imaginary_amplitudes_checked(xi, &|| Ok(()))
    }

    fn imaginary_amplitudes_checked(
        &self,
        xi: f64,
        check_cancel: &(dyn Fn() -> Result<()> + Sync),
    ) -> Result<Vec<f64>> {
        check_cancel()?;
        ensure!(self.odd.symmetry == (1, 1), "polarizability requires a rank-1 odd tensor");
        ensure!(xi.is_finite() && xi >= 0.0, "imaginary frequency must be finite and nonnegative");
        let diagonal = &self.odd.inner.basis.diagonal;
        let n = self.drive.len();
        let mut rhs = self.drive.clone();
        rhs.resize(2 * n, 0.0);
        // Invert the 2 × 2 Jacobi block for each excitation. This also
        // preconditions the ξ-dominated tail of the quadrature.
        let inverse: Vec<_> = diagonal
            .iter()
            .map(|&d| {
                let scale = d.hypot(xi);
                if scale <= 1e-8 {
                    (1.0, 0.0, 1.0)
                } else {
                    (d / scale, xi / scale, scale)
                }
            })
            .collect();
        let max_diag = diagonal.iter().map(|d| d.hypot(xi)).fold(1.0, f64::max);
        solver::linear_preconditioned_checked(
            &rhs,
            1e-14,
            max_diag,
            |v| {
                let (re, im) = v.split_at_mut(n);
                for ((r, i), &(a, b, scale)) in re.iter_mut().zip(im).zip(&inverse) {
                    (*r, *i) = ((a * *r - b * *i) / scale, (b * *r + a * *i) / scale);
                }
            },
            |x| {
                let (re, im) = x.split_at(n);
                let mut y = self.odd.apply(re, false);
                let mut yi = self.odd.apply(im, false);
                solver::axpy(&mut y, xi, im);
                solver::axpy(&mut yi, -xi, re);
                y.extend(yi);
                y
            },
            check_cancel,
        )
    }

    fn imaginary_responses(&self, amplitudes: &[Vec<f64>]) -> Vec<EePolarizabilities> {
        let inputs = amplitudes
            .iter()
            .map(|x| {
                let (re, im) = x.split_at(self.drive.len());
                [re, im]
            })
            .collect::<Vec<_>>();
        let corrections = super::curvature::corrections(
            &self.even.inner,
            &self.odd.inner,
            &self.lambda,
            &inputs,
            super::curvature::Product::SumOfSquares,
            self.curvature_cache.as_ref(),
        );
        inputs
            .into_iter()
            .zip(corrections)
            .map(|([re, _], curvature)| {
                let poles = 2.0 * solver::dot(&self.deexc, re);
                EePolarizabilities { eom: poles, ccsd: poles - curvature }
            })
            .collect()
    }

    /// Closed-core response from the two positive-resolvent solutions
    /// (A ∓ ω)⁻¹ D. The attachment response reuses both solutions.
    pub(super) fn polarizability_from_amplitudes(
        &self,
        plus: &[f64],
        minus: &[f64],
    ) -> Result<f64> {
        Ok(self.responses_from_amplitudes(plus, minus)?.ccsd)
    }

    fn responses_from_amplitudes(&self, plus: &[f64], minus: &[f64]) -> Result<EePolarizabilities> {
        let poles = solver::dot(&self.deexc, plus) + solver::dot(&self.deexc, minus);
        Ok(EePolarizabilities { eom: poles, ccsd: poles - self.curvature(plus, minus)? })
    }

    fn curvature(&self, plus: &[f64], minus: &[f64]) -> Result<f64> {
        super::curvature::correction_with_cache(
            &self.even.inner,
            &self.odd.inner,
            &self.lambda,
            [plus, minus],
            super::curvature::Product::Cross,
            self.curvature_cache.as_ref(),
        )
    }

    /// Compute the EOM pole sum and the analytic CCSD energy curvature with one linear solve.
    pub fn polarizabilities(&self) -> Result<EePolarizabilities> {
        self.dynamic_polarizabilities(0.0)
    }
}
