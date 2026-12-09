//! Neutral excitation energies and electric response in a radial CCSD basis.

use super::{dipole, hbar::RadialHBar, lambda, sector_2p2h::Sector, solver};
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use anyhow::{ensure, Result};
use std::sync::Arc;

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
pub struct EeSector<'a> {
    pub(super) inner: Sector<'a>,
    symmetry: (usize, u8),
    key: u64,
}

impl<'a> EeSector<'a> {
    pub fn new(cs: &'a CoulombSpace, core: &'a CcsdCore, j: usize, parity: u8) -> Result<Self> {
        Ok(Self::from_inner(Sector::new(cs, core, j, parity)?))
    }

    fn from_inner(inner: Sector<'a>) -> Self {
        let symmetry = (inner.basis.k, inner.basis.parity);
        let key = inner.hbar.key;
        Self { inner, symmetry, key }
    }

    pub fn with_symmetry(&self, j: usize, parity: u8) -> Result<Self> {
        Ok(Self {
            inner: self.inner.with_symmetry(j, parity)?,
            symmetry: (j, parity),
            key: self.key,
        })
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

/// Two static polarizabilities (a₀³) obtained from the same odd-parity response.
#[derive(Clone, Copy, Debug)]
pub struct EePolarizabilities {
    /// Biorthogonal EOM sum over states, evaluated through the resolvent.
    pub eom: f64,
    /// Stationary CCSD energy curvature, −d²E/dF², at fixed orbitals.
    pub ccsd: f64,
}

/// Ground-to-excited E1 vertices and static response on a fixed orbital space.
pub struct EeResponse<'a> {
    pub(super) odd: EeSector<'a>,
    pub(super) even: EeSector<'a>,
    pub(super) lambda: Vec<f64>,
    drive: Vec<f64>,
    deexc: Vec<f64>,
}

impl<'a> EeResponse<'a> {
    pub fn new(cs: &'a CoulombSpace, core: &'a CcsdCore) -> Result<Self> {
        Self::from_dipole_sector(EeSector::new(cs, core, 1, 1)?)
    }

    pub(super) fn from_hbar(hbar: Arc<RadialHBar<'a>>) -> Result<Self> {
        Self::from_dipole_sector(EeSector::from_inner(Sector::build(hbar, 1, 1)))
    }

    pub(super) fn from_dipole_sector(odd: EeSector<'a>) -> Result<Self> {
        ensure!(odd.symmetry == (1, 1), "electric response requires J=1 and odd parity");
        let even = odd.with_symmetry(0, 0)?;
        let lambda = lambda::ground(&even.inner)?;
        let (drive, deexc) = dipole::vectors(&even.inner, &odd.inner, &lambda);
        Ok(Self { odd, even, lambda, drive, deexc })
    }

    /// The J=1, odd-parity EE sector used to construct both dipole vertices.
    pub fn dipole_sector(&self) -> &EeSector<'a> {
        &self.odd
    }

    /// Signed magnetic-component E1 vertices (〈L₀|D̄₀|Rₖ〉, 〈Lₖ|D̄₀|0〉)
    /// at M = 0 and q = 0 in the phases and normalization of `root`.
    pub fn magnetic_transition_vertices(&self, root: &EeRoot) -> Result<(f64, f64)> {
        ensure!(
            root.sector == (1, 1)
                && root.basis_key == self.odd.key
                && root.left.len() == self.odd.dimension()
                && root.right.len() == self.odd.dimension(),
            "E1 root belongs to a different sector or reference"
        );
        Ok((solver::dot(&self.deexc, &root.right), solver::dot(&root.left, &self.drive)))
    }
    /// Magnitude of the reduced E1 matrix element. Each M=0, q=0 vertex
    /// carries a factor sqrt(3) when converted to the J=0 → J=1 convention.
    pub fn transition(&self, root: &EeRoot) -> Result<f64> {
        let (d0k, dk0) = self.magnetic_transition_vertices(root)?;
        Ok((3.0 * (d0k * dk0).abs()).sqrt())
    }
    pub(super) fn amplitudes(&self, shift: f64) -> Result<Vec<f64>> {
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
        Ok(2.0 * solver::dot(&self.deexc, &self.amplitudes(0.0)?))
    }
    /// Analytic −d²E_CCSD/dF² for H(F)=H−F D₀ at fixed orbitals.
    pub fn static_polarizability(&self) -> Result<f64> {
        Ok(self.polarizabilities()?.ccsd)
    }

    /// Stationary CCSD dynamic polarizability in a₀³ at real frequency in Hartree.
    pub fn dynamic_polarizability(&self, omega: f64) -> Result<f64> {
        if omega == 0.0 {
            return self.static_polarizability();
        }
        let plus = self.amplitudes(omega)?;
        let minus = self.amplitudes(-omega)?;
        self.polarizability_from_amplitudes(&plus, &minus)
    }

    /// Closed-core response from the two positive-resolvent solutions
    /// (A ∓ ω)⁻¹ D. The attachment response reuses both solutions.
    pub(super) fn polarizability_from_amplitudes(
        &self,
        plus: &[f64],
        minus: &[f64],
    ) -> Result<f64> {
        let poles = solver::dot(&self.deexc, plus) + solver::dot(&self.deexc, minus);
        let correction = super::curvature::correction(
            &self.even.inner,
            &self.odd.inner,
            &self.lambda,
            plus,
            minus,
        )?;
        Ok(poles - correction)
    }

    /// Compute the EOM pole sum and the analytic CCSD energy curvature with one linear solve.
    pub fn polarizabilities(&self) -> Result<EePolarizabilities> {
        let x = self.amplitudes(0.0)?;
        let sos = 2.0 * solver::dot(&self.deexc, &x);
        let correction =
            super::curvature::correction(&self.even.inner, &self.odd.inner, &self.lambda, &x, &x)?;
        Ok(EePolarizabilities { eom: sos, ccsd: sos - correction })
    }
}
