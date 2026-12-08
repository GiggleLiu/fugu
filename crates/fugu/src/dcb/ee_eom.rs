//! Neutral excitation energies in the singles and doubles tangent space of
//! a spherical closed-shell CCSD reference. Parity is encoded as 0 (even)
//! or 1 (odd). Energies and matrix elements are in atomic units.

use super::all_order::{CcsdCore, CoulombSpace};
use anyhow::{ensure, Result};

mod action;
mod basis;
#[cfg(test)]
mod benchmarks;
mod curvature;
mod fno_basis;
#[cfg(test)]
mod oracle;
mod response;
mod solver;
mod triples;

use action::EeAction;
use basis::CoupledBasis;
pub use fno_basis::build_neutral_fno_space;
pub use response::{EePolarizabilities, EeResponse};
pub use triples::EeTriples;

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

/// A matrix-free block of the connected, similarity-transformed Hamiltonian.
pub struct EeSector<'a> {
    basis: CoupledBasis,
    action: std::sync::Arc<EeAction<'a>>,
    cs: &'a CoulombSpace,
    plan: action::ActionPlan,
    symmetry: (usize, u8),
    key: u64,
}

impl<'a> EeSector<'a> {
    /// Build an excitation sector from a nonlinear core that reached its
    /// configured tolerance in this Coulomb space. Parity is zero or one.
    pub fn new(cs: &'a CoulombSpace, core: &'a CcsdCore, j: usize, parity: u8) -> Result<Self> {
        ensure!(parity <= 1, "parity must be 0 (even) or 1 (odd)");
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();
        ensure!(nc > 0 && nv > 0, "empty active occupied or virtual space");
        let t = &core.core.t2;
        ensure!(
            t.n_v == nv
                && t.n_h1 == nc
                && t.n_h2 == nc
                && t.k_max == cs.k_max
                && core.core.t1.len() == nc * nv,
            "CCSD amplitude dimensions differ from orbital space"
        );
        ensure!(
            core.is_converged() && core.e_corr_core_au.is_finite(),
            "EE requires a converged CCSD reference (residual {:e}, tolerance {:e})",
            core.core.final_residual,
            core.hbar.convergence_tolerance
        );
        ensure!(
            core.hbar.reference_key == cs.reference_key(),
            "CCSD amplitudes belong to a different orbital space or Hamiltonian"
        );
        let basis = CoupledBasis::new(cs, j, parity);
        let action = std::sync::Arc::new(EeAction::new(cs, core, &basis.spin));
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        // Amplitudes and orbital ordering identify independently reconstructed
        // response and eigenvalue sectors without relying on pointer equality.
        core.hbar.reference_key.hash(&mut h);
        for x in core.core.t1.iter().chain(&core.core.t2.data) {
            x.to_bits().hash(&mut h);
        }
        let plan = action.plan(&basis.dets);
        Ok(Self { basis, action, cs, plan, symmetry: (j, parity), key: h.finish() })
    }
    /// Select another symmetry block of the same similarity-transformed Hamiltonian.
    /// Radial vertices are shared, including the four-virtual ladder.
    pub fn with_symmetry(&self, j: usize, parity: u8) -> Result<Self> {
        ensure!(parity <= 1, "parity must be 0 (even) or 1 (odd)");
        let basis = CoupledBasis::new(self.cs, j, parity);
        let plan = self.action.plan(&basis.dets);
        Ok(Self {
            basis,
            plan,
            action: self.action.clone(),
            cs: self.cs,
            symmetry: (j, parity),
            key: self.key,
        })
    }
    pub fn dimension(&self) -> usize {
        self.basis.columns.len()
    }
    /// Apply Hbar − E_CC, or its transpose, to coupled CSF coefficients.
    pub fn apply(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        self.basis.project(&self.action.apply(
            &self.plan,
            &self.basis.dets,
            &self.basis.expand(x),
            transpose,
        ))
    }
    /// Radial (hole, particle, squared amplitude) decomposition of R₁.
    pub fn single_weights(&self, root: &EeRightRoot) -> Vec<(usize, usize, f64)> {
        assert!(
            self.symmetry == root.sector && self.key == root.basis_key,
            "root belongs to another EE sector"
        );
        self.basis.singles.iter().zip(&root.right).map(|(&(i, a), &v)| (i, a, v * v)).collect()
    }

    /// Compute energies and right eigenvectors when only the spectrum or
    /// excitation character is required.
    pub fn solve_right(&self, nroots: usize, tol: f64) -> Result<Vec<EeRightRoot>> {
        let (j, parity) = self.symmetry;
        let singles = self.action.singles_block(&self.basis.singles, j, parity);
        let mut guesses = Vec::new();
        if nroots < self.dimension() && singles.ncols() > 0 {
            // Low eigenvectors of the symmetric part of H11 seed the full
            // non-Hermitian problem. Orbital-gap guesses also admit pure doubles.
            let (_, u) = crate::linalg::symmetric_eigen(&singles);
            for k in 0..nroots.min(singles.nrows()) {
                let mut v = vec![0.; self.dimension()];
                for i in 0..singles.nrows() {
                    v[i] = u[(i, k)];
                }
                guesses.push(v);
            }
        }
        let seeds: Vec<_> = guesses.iter().map(Vec::as_slice).collect();
        let roots =
            solver::davidson(&self.basis.diagonal, nroots, tol, &seeds, |x| self.apply(x, false))?;
        Ok(roots
            .into_iter()
            .map(|r| {
                let mut right = r.vector;
                let norm = solver::dot(&right, &right).sqrt();
                right.iter_mut().for_each(|v| *v /= norm);
                let singles = &right[..self.basis.singles.len()];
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
        let left =
            solver::davidson(&self.basis.diagonal, nroots, tol, &guesses, |x| self.apply(x, true))?;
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
