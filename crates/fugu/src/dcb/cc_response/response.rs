//! Stationary CCSD and EA-EOM-CCSD response in a common determinant convention.
//!
//! Let F(T) be the projected core residual, A = F_T, and B(T) the **total**
//! Hamiltonian projected onto the attachment sector. The stationary functional
//! for an attached state is L B R + Z F, with L R = 1. The closed-core
//! functional is Hbar[0,0] + Lambda F. Their difference gives the attachment
//! energy and its derivatives. Excitation operators commute with one another,
//! so all T derivatives are ordinary (nested) commutators before projection.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use colmat::{Mat, Scale};

use crate::linalg::{col_as_slice, col_from_slice, mat_col_as_slice, matvec, matvec_tr, LuFactor};

/// Identity of one fixed orbital space and its converged cluster amplitudes.
/// Custom backends can give their Hamiltonians and properties a shared ID.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceId(u64);

impl Default for SpaceId {
    fn default() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

pub(super) fn require_space(
    expected: Option<SpaceId>,
    actual: Option<SpaceId>,
) -> Result<(), String> {
    if expected == actual {
        Ok(())
    } else {
        Err("response operands belong to different orbital spaces or cluster solutions".into())
    }
}

/// Projected matrices in the reference plus singles/doubles and the 1p/2p1h spaces.
/// The first core determinant is the closed-shell reference. Coordinate k of
/// the cluster operator excites it into determinant k+1 with sign +1.
#[derive(Clone, Debug)]
pub struct Blocks {
    pub core: Mat<f64>,
    pub ea: Mat<f64>,
}

/// Action of the CCSD Jacobian at fixed orbitals. The transpose uses the same
/// canonical determinant coordinates. Both solves check the unpreconditioned residual.
pub trait JacobianAction: Send + Sync {
    fn diagonal(&self) -> &[f64];
    fn apply(&self, x: &[f64], shift: f64, transpose: bool, out: &mut [f64]);
}

pub struct ImplicitCore {
    pub action: Box<dyn JacobianAction>,
    pub energy_gradient: Vec<f64>,
}

/// Derivatives of the unprojected similarity transform, followed by projection.
/// Performing the commutators after projection loses contractions through
/// intermediate triples and higher excitations.
pub trait Derivatives {
    fn space_id(&self) -> Option<SpaceId> {
        None
    }
    fn h(&self) -> &Blocks;
    /// Optional matrix-free representation for large core excitation spaces.
    fn implicit_core(&self) -> Result<Option<ImplicitCore>, String> {
        Ok(None)
    }

    /// Produce the stationary core Jacobian and the correlation-energy gradient.
    /// A Wick backend can project into the Jacobian directly, avoiding a second
    /// copy of the full SD Hamiltonian throughout all frequency calculations.
    fn core_linearization(&self) -> Result<(Mat<f64>, Vec<f64>), String> {
        let h = &self.h().core;
        if h.nrows() != h.ncols() {
            return Err("core Hbar must be square".into());
        }
        linearize_core(h.nrows(), |i, j| h[(i, j)])
    }

    fn ea_hamiltonian(&self) -> &Mat<f64> {
        &self.h().ea
    }

    fn dh(&self, x: &[f64]) -> Blocks;
    fn ddh(&self, x: &[f64], y: &[f64]) -> Blocks;
    fn tau_ea(&self, x: &[f64]) -> Mat<f64>;

    /// Only the attachment block is needed for a driven EA vertex.
    fn dh_ea(&self, x: &[f64]) -> Mat<f64> {
        self.dh(x).ea
    }

    /// Contract the mixed directional Hessian with the closed-core and EA
    /// stationary bras. Backends may contract directly before projection.
    fn ddh_expectations(
        &self,
        x: &[f64],
        y: &[f64],
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        self.ddh(x, y).expectations(lambda, state)
    }

    /// Gradient of L B(T) R at fixed left and right eigenvectors.
    fn ea_gradient(&self, l: &[f64], r: &[f64]) -> Vec<f64> {
        let n = self.h().core.nrows() - 1;
        let mut direction = vec![0.0; n];
        (0..n)
            .map(|i| {
                direction[i] = 1.0;
                let g = sandwich(l, &self.dh(&direction).ea, r);
                direction[i] = 0.0;
                g
            })
            .collect()
    }
}

/// Projected e^{-T} O e^T and its directional T derivative.
pub trait Property {
    fn space_id(&self) -> Option<SpaceId> {
        None
    }
    fn value(&self) -> &Blocks;
    fn derivative(&self, x: &[f64]) -> Blocks;

    /// Reference column of Obar in the closed-shell sector.
    fn core_column(&self) -> &[f64] {
        mat_col_as_slice(&self.value().core, 0)
    }

    fn ea_matrix(&self) -> &Mat<f64> {
        &self.value().ea
    }

    /// Return the closed-core and EA directional derivative contractions.
    fn derivative_expectations(
        &self,
        x: &[f64],
        lambda: &[f64],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        self.derivative(x).expectations(lambda, state)
    }
}

impl Blocks {
    fn expectations(&self, lambda: &[f64], state: Option<&EaState>) -> (f64, f64) {
        let core = self.core[(0, 0)] + contraction(lambda, &self.core);
        let total = state
            .map_or(0.0, |s| sandwich(&s.left, &self.ea, &s.right) + contraction(&s.z, &self.core));
        (core, total)
    }
}

/// Static derivatives of the closed-core and attached-state energies in H + f O.
#[derive(Clone, Copy, Debug)]
pub struct Diagonal {
    /// L Obar R with fixed cluster amplitudes.
    pub pure: f64,
    /// Derivative of the total energy with the core amplitudes reoptimized.
    pub relaxed: f64,
    /// Relaxed closed-core derivative.
    pub core: f64,
}

/// Linear polarizability in atomic units. At zero frequency alpha = -d²E/df².
#[derive(Clone, Copy, Debug)]
pub struct Polarizability {
    pub total: f64,
    pub core: f64,
}

impl Polarizability {
    /// Response of the attachment energy, α(total) − α(core).
    pub fn valence(self) -> f64 {
        self.total - self.core
    }
}

/// Core CC adjoint; each entry of Lambda multiplies one core residual equation.
pub struct CoreResponse {
    solver: CoreSolver,
    pub(super) space_id: Option<SpaceId>,
    pub(super) lambda: Vec<f64>,
}

enum CoreSolver {
    Implicit(Box<dyn JacobianAction>),
    Explicit {
        jacobian: Mat<f64>,
        sectors: Vec<Vec<usize>>,
        adjoint_factors: Vec<OnceLock<LuFactor>>,
        sparse: Vec<Option<SparseShifted>>,
    },
}

/// A single nondegenerate root and its total-energy core adjoint Z.
/// The attachment-energy adjoint is Z minus Lambda.
#[derive(Clone, Debug)]
pub struct EaState {
    pub(super) energy: f64,
    pub(super) left: Vec<f64>,
    pub(super) right: Vec<f64>,
    pub(super) z: Vec<f64>,
    pub(super) space_id: Option<SpaceId>,
    bordered_sectors: Vec<Vec<usize>>,
    right_scale: f64,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn matrix_finite(a: &Mat<f64>) -> bool {
    (0..a.ncols()).all(|j| mat_col_as_slice(a, j).iter().all(|x| x.is_finite()))
}

fn sandwich(l: &[f64], matrix: &Mat<f64>, r: &[f64]) -> f64 {
    dot(l, col_as_slice(&matvec(matrix, &col_from_slice(r))))
}

fn contraction(weights: &[f64], core: &Mat<f64>) -> f64 {
    dot(weights, &mat_col_as_slice(core, 0)[1..])
}

#[cfg(test)]
fn shifted(a: &Mat<f64>, energy: f64) -> Mat<f64> {
    let mut m = a.clone();
    for i in 0..m.nrows() {
        m[(i, i)] -= energy;
    }
    m
}

fn solve(a: &Mat<f64>, b: &[f64], factor: &LuFactor, context: &str) -> Result<Vec<f64>, String> {
    if b.is_empty() {
        return Ok(Vec::new());
    }
    let rhs = col_from_slice(b);
    let x = factor.solve_vec(&rhs).ok_or_else(|| format!("singular {context}"))?;
    let scale = a.norm_max() * x.norm_max() * a.ncols() as f64 + rhs.norm_max();
    let residual = (matvec(a, &x) - &rhs).norm_max();
    if !col_as_slice(&x).iter().all(|v| v.is_finite())
        || !scale.is_finite()
        || !residual.is_finite()
        || residual > 1e-10 * scale
    {
        return Err(format!("{context} linear solve residual {residual:e} (scale {scale:e})"));
    }
    // At a pole machine rounding can leave a small nonzero pivot in an
    // exactly singular shifted Hamiltonian. Test amplification of this RHS.
    if x.norm_max() * a.norm_max() * (16.0 * f64::EPSILON) > rhs.norm_max() {
        return Err(format!("unresolved pole in {context}"));
    }
    Ok(col_as_slice(&x).to_vec())
}

/// Exact zeros split the unperturbed Hamiltonian into independent symmetry
/// sectors. Reuse this partition for both signs of every driving frequency.
/// A pole in a sector disconnected from the perturbation has zero residue.
fn sectors(n: usize, element: impl Fn(usize, usize) -> f64) -> Vec<Vec<usize>> {
    let mut visited = vec![false; n];
    let mut groups = Vec::new();
    for first in 0..n {
        if visited[first] {
            continue;
        }
        let mut group = vec![first];
        visited[first] = true;
        let mut head = 0;
        while head < group.len() {
            let i = group[head];
            for (j, seen) in visited.iter_mut().enumerate() {
                if !*seen && (element(i, j) != 0.0 || element(j, i) != 0.0) {
                    *seen = true;
                    group.push(j);
                }
            }
            head += 1;
        }
        group.sort_unstable();
        groups.push(group);
    }
    groups
}

/// Compressed columns of a large, sparse core Jacobian symmetry block.
/// The nonzero pattern is independent of the driving field or frequency.
struct SparseShifted {
    starts: Vec<usize>,
    rows: Vec<usize>,
    entries: Vec<f64>,
    diagonal: Vec<f64>,
    norm: f64,
}

impl SparseShifted {
    fn new(a: &Mat<f64>, idx: &[usize]) -> Option<Self> {
        let n = idx.len();
        if n < 512 {
            return None;
        }
        let mut starts = vec![0];
        let mut rows = Vec::new();
        let mut entries = Vec::new();
        let mut norm: f64 = 0.0;
        for &col in idx {
            for (k, &row) in idx.iter().enumerate() {
                let x = a[(row, col)];
                if x != 0.0 {
                    rows.push(k);
                    entries.push(x);
                    norm = norm.max(x.abs());
                }
            }
            // Dense sectors are cheaper to solve using colmat's blocked LU.
            if rows.len() > n * n / 4 {
                return None;
            }
            starts.push(entries.len());
        }
        Some(Self {
            starts,
            rows,
            entries,
            diagonal: idx.iter().map(|&i| a[(i, i)]).collect(),
            norm,
        })
    }

    fn apply(&self, x: &[f64], shift: f64, y: &mut [f64]) {
        for (out, &v) in y.iter_mut().zip(x) {
            *out = -shift * v;
        }
        for (j, &v) in x.iter().enumerate() {
            for k in self.starts[j]..self.starts[j + 1] {
                y[self.rows[k]] += self.entries[k] * v;
            }
        }
    }

    /// Right Jacobi-preconditioned BiCGSTAB. A breakdown, a pole, or an
    /// insufficient true residual returns the problem to the pivoted LU solve.
    fn solve(&self, b: &[f64], shift: f64) -> Option<Vec<f64>> {
        bicgstab(&self.diagonal, self.norm, b, shift, |x, y| self.apply(x, shift, y))
    }
}

fn bicgstab(
    diagonal: &[f64],
    norm: f64,
    b: &[f64],
    shift: f64,
    apply: impl Fn(&[f64], &mut [f64]),
) -> Option<Vec<f64>> {
    let max = |v: &[f64]| v.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let (n, scale) = (b.len(), max(b));
    let mut x = vec![0.0; n];
    if scale == 0.0 {
        return Some(x);
    }
    let tolerance = 2e-13 * scale;
    let inv: Vec<_> = diagonal
        .iter()
        .map(|d| if (d - shift).abs() <= f64::EPSILON * norm { 1.0 } else { (d - shift).recip() })
        .collect();
    let mut r = b.to_vec();
    let mut p = vec![0.0; n];
    let mut v = vec![0.0; n];
    let mut z = vec![0.0; n];
    let mut t = vec![0.0; n];
    let (mut rho_prev, mut alpha, mut omega) = (1.0, 1.0, 1.0);
    for _ in 0..96 {
        let rho = dot(b, &r);
        let beta = (rho / rho_prev) * (alpha / omega);
        if !beta.is_finite() || rho == 0.0 {
            return None;
        }
        for i in 0..n {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
            z[i] = inv[i] * p[i];
        }
        apply(&z, &mut v);
        alpha = rho / dot(b, &v);
        if !alpha.is_finite() {
            return None;
        }
        for i in 0..n {
            x[i] += alpha * z[i];
            r[i] -= alpha * v[i];
            z[i] = inv[i] * r[i];
        }
        if max(&r) <= tolerance {
            break;
        }
        apply(&z, &mut t);
        omega = dot(&t, &r) / dot(&t, &t);
        if !omega.is_finite() || omega == 0.0 {
            return None;
        }
        for i in 0..n {
            x[i] += omega * z[i];
            r[i] -= omega * t[i];
        }
        if max(&r) <= tolerance {
            break;
        }
        rho_prev = rho;
    }
    apply(&x, &mut t);
    let residual = t.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    (t.iter().all(|v| v.is_finite())
        && residual <= 5e-13 * scale
        && x.iter().all(|x| x.is_finite())
        && max(&x) * (norm + shift.abs()) * (16.0 * f64::EPSILON) <= scale)
        .then_some(x)
}

/// Restarted right-preconditioned GMRES for an implicit system when the
/// BiCGSTAB shadow residual breaks down. Check the original residual after
/// each restart, including when the projected Hessenberg matrix is singular.
fn gmres(op: &dyn JacobianAction, b: &[f64], shift: f64, transpose: bool) -> Option<Vec<f64>> {
    let n = b.len();
    let max = |v: &[f64]| v.iter().map(|x| x.abs()).fold(0.0, f64::max);
    let scale = max(b);
    let mut x = vec![0.0; n];
    if scale == 0.0 {
        return Some(x);
    }
    let norm = max(op.diagonal()) + shift.abs();
    let inv: Vec<_> = op
        .diagonal()
        .iter()
        .map(|d| {
            let pivot = d - shift;
            if pivot.abs() > f64::EPSILON * norm {
                pivot.recip()
            } else {
                1.0
            }
        })
        .collect();
    let restart = 24.min(n);
    let mut ax = vec![0.0; n];
    for cycle in 0..=8 {
        op.apply(&x, shift, transpose, &mut ax);
        let residual: Vec<_> = b.iter().zip(&ax).map(|(b, a)| b - a).collect();
        if residual.iter().all(|v| v.is_finite())
            && max(&residual) <= 5e-13 * scale
            && x.iter().all(|t| t.is_finite())
            && max(&x) * norm * 16.0 * f64::EPSILON <= scale
        {
            return Some(x);
        }
        if cycle == 8 {
            break;
        }
        let beta = dot(&residual, &residual).sqrt();
        if !(beta > 0.0 && beta.is_finite()) {
            return None;
        }
        let mut vectors = vec![residual.iter().map(|v| v / beta).collect::<Vec<_>>()];
        let mut h = Mat::<f64>::zeros(restart + 1, restart);
        let mut rotation = Vec::<(f64, f64)>::new();
        let mut g = vec![0.0; restart + 1];
        g[0] = beta;
        for j in 0..restart {
            let z: Vec<_> = vectors[j].iter().zip(&inv).map(|(v, d)| v * d).collect();
            let mut w = vec![0.0; n];
            op.apply(&z, shift, transpose, &mut w);
            for (k, v) in vectors.iter().enumerate() {
                let p = dot(v, &w);
                h[(k, j)] = p;
                for (out, &vk) in w.iter_mut().zip(v) {
                    *out -= p * vk;
                }
            }
            let tail = dot(&w, &w).sqrt();
            h[(j + 1, j)] = tail;
            for (k, &(c, s)) in rotation.iter().enumerate() {
                let (u, v) = (h[(k, j)], h[(k + 1, j)]);
                h[(k, j)] = c * u + s * v;
                h[(k + 1, j)] = c * v - s * u;
            }
            let diag = h[(j, j)].hypot(h[(j + 1, j)]);
            if diag == 0.0 || !diag.is_finite() {
                break;
            }
            let (c, s) = (h[(j, j)] / diag, h[(j + 1, j)] / diag);
            rotation.push((c, s));
            h[(j, j)] = diag;
            g[j + 1] = -s * g[j];
            g[j] *= c;
            if tail == 0.0 || g[j + 1].abs() < 1e-13 * scale {
                break;
            }
            vectors.push(w.iter().map(|w| w / tail).collect());
        }
        let m = rotation.len();
        if m == 0 {
            return None;
        }
        for k in (0..m).rev() {
            let y = (g[k] - (k + 1..m).map(|j| h[(k, j)] * g[j]).sum::<f64>()) / h[(k, k)];
            g[k] = y;
            for i in 0..n {
                x[i] += y * inv[i] * vectors[k][i];
            }
        }
    }
    None
}

enum SectorSolver<'a> {
    Direct,
    Adjoint(&'a [OnceLock<LuFactor>]),
    Shifted(&'a [Option<SparseShifted>], f64),
}

fn solve_sectors(
    groups: &[Vec<usize>],
    element: impl Fn(usize, usize) -> f64,
    solver: SectorSolver,
    rhs: &[f64],
    context: &str,
) -> Result<Vec<f64>, String> {
    let mut result = vec![0.0; rhs.len()];
    for (k, idx) in groups.iter().enumerate() {
        if idx.iter().all(|&i| rhs[i] == 0.0) {
            continue;
        }
        let b: Vec<_> = idx.iter().map(|&i| rhs[i]).collect();
        let iterative = match solver {
            SectorSolver::Shifted(sparse, w) => sparse[k].as_ref().and_then(|a| a.solve(&b, w)),
            _ => None,
        };
        let x = match iterative {
            Some(x) => x,
            None => {
                let a = Mat::from_fn(idx.len(), idx.len(), |i, j| element(idx[i], idx[j]));
                let local = OnceLock::new();
                let cache = match solver {
                    SectorSolver::Adjoint(factors) => &factors[k],
                    _ => &local,
                };
                solve(&a, &b, cache.get_or_init(|| LuFactor::new(&a)), context)?
            }
        };
        for (&i, x) in idx.iter().zip(x) {
            result[i] = x;
        }
    }
    Ok(result)
}

impl EaState {
    pub fn energy(&self) -> f64 {
        self.energy
    }
    pub fn left(&self) -> &[f64] {
        &self.left
    }
    pub fn right(&self) -> &[f64] {
        &self.right
    }
    /// Core adjoint for the total attached-state energy.
    pub fn z(&self) -> &[f64] {
        &self.z
    }

    /// Directed, fixed-T matrix element L_bra Obar R_ket.
    pub fn moment(&self, ket: &Self, op: &impl Property) -> f64 {
        assert_eq!(self.space_id, ket.space_id, "incompatible EA states");
        assert_eq!(self.space_id, op.space_id(), "incompatible property");
        sandwich(&self.left, op.ea_matrix(), &ket.right)
    }
}

pub(super) fn linearize_core(
    dimension: usize,
    element: impl Fn(usize, usize) -> f64,
) -> Result<(Mat<f64>, Vec<f64>), String> {
    let n = dimension.checked_sub(1).ok_or("core Hbar must contain the reference")?;
    let energy = element(0, 0);
    for i in 1..dimension {
        let residual = element(i, 0);
        if !residual.is_finite() || residual.abs() > 1e-7 {
            return Err(format!("CCSD core is not stationary (residual {residual:e} Hartree)"));
        }
    }
    // Higher-than-double residuals of Hbar|0> cannot return to SD under a pure excitation.
    let jacobian =
        Mat::from_fn(n, n, |i, j| element(i + 1, j + 1) - if i == j { energy } else { 0.0 });
    let gradient: Vec<_> = (1..dimension).map(|j| element(0, j)).collect();
    if !energy.is_finite() || !matrix_finite(&jacobian) || gradient.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite core Hamiltonian".into());
    }
    Ok((jacobian, gradient))
}

impl CoreSolver {
    fn solve(
        &self,
        rhs: &[f64],
        omega: f64,
        transpose: bool,
        context: &str,
    ) -> Result<Vec<f64>, String> {
        let n = match self {
            Self::Implicit(op) => op.diagonal().len(),
            Self::Explicit { jacobian, .. } => jacobian.nrows(),
        };
        if rhs.len() != n || !rhs.iter().all(|v| v.is_finite()) || !omega.is_finite() {
            return Err(format!("invalid right-hand side or frequency in {context}"));
        }
        match self {
            Self::Implicit(op) => {
                let diag = op.diagonal();
                let norm = diag.iter().map(|x| x.abs()).fold(0.0, f64::max);
                let solution =
                    bicgstab(diag, norm, rhs, omega, |x, y| op.apply(x, omega, transpose, y))
                        .or_else(|| gmres(op.as_ref(), rhs, omega, transpose));
                solution.ok_or_else(|| {
                    format!(
                        "{context} failed the matrix-free residual or pole check at {omega:e} Ha"
                    )
                })
            }
            Self::Explicit { jacobian, sectors, adjoint_factors, sparse } => {
                let solver = if transpose {
                    SectorSolver::Adjoint(adjoint_factors)
                } else {
                    SectorSolver::Shifted(sparse, omega)
                };
                solve_sectors(
                    sectors,
                    |i, j| {
                        let entry = if transpose { jacobian[(j, i)] } else { jacobian[(i, j)] };
                        entry - if i == j { omega } else { 0.0 }
                    },
                    solver,
                    rhs,
                    context,
                )
            }
        }
    }

    fn adjoint(&self, grad: &[f64], context: &str) -> Result<Vec<f64>, String> {
        self.solve(&grad.iter().map(|&g| -g).collect::<Vec<_>>(), 0.0, true, context)
    }
}

impl CoreResponse {
    /// Ground-state CCSD left amplitudes.
    pub fn lambda(&self) -> &[f64] {
        &self.lambda
    }

    /// Materialize the analytic Jacobian for inspection. Large axial solves
    /// do not allocate this square matrix during property calculations.
    pub fn jacobian(&self) -> Mat<f64> {
        match &self.solver {
            CoreSolver::Explicit { jacobian, .. } => jacobian.clone(),
            CoreSolver::Implicit(op) => {
                let n = op.diagonal().len();
                let mut result = Mat::zeros(n, n);
                let mut x = vec![0.0; n];
                for j in 0..n {
                    x[j] = 1.0;
                    op.apply(&x, 0.0, false, crate::linalg::mat_col_as_slice_mut(&mut result, j));
                    x[j] = 0.0;
                }
                result
            }
        }
    }

    pub(super) fn from_implicit(
        core: ImplicitCore,
        space_id: Option<SpaceId>,
    ) -> Result<Self, String> {
        if core.action.diagonal().len() != core.energy_gradient.len() {
            return Err("invalid matrix-free core dimensions".into());
        }
        if !core.action.diagonal().iter().chain(&core.energy_gradient).all(|x| x.is_finite()) {
            return Err("nonfinite implicit CCSD linearization".into());
        }
        let solver = CoreSolver::Implicit(core.action);
        let lambda = solver.adjoint(&core.energy_gradient, "CCSD Lambda")?;
        Ok(Self { solver, lambda, space_id })
    }

    pub fn new(backend: &impl Derivatives) -> Result<Self, String> {
        let space_id = backend.space_id();
        if let Some(core) = backend.implicit_core()? {
            return Self::from_implicit(core, space_id);
        }
        let (jacobian, gradient) = backend.core_linearization()?;
        if jacobian.nrows() != gradient.len()
            || jacobian.ncols() != gradient.len()
            || !matrix_finite(&jacobian)
            || !gradient.iter().all(|x| x.is_finite())
        {
            return Err("invalid CCSD linearization".into());
        }
        let groups = sectors(gradient.len(), |i, j| jacobian[(i, j)]);
        let factors = groups.iter().map(|_| OnceLock::new()).collect();
        let sparse = groups.iter().map(|idx| SparseShifted::new(&jacobian, idx)).collect();
        let solver =
            CoreSolver::Explicit { jacobian, sectors: groups, adjoint_factors: factors, sparse };
        let lambda = solver.adjoint(&gradient, "CCSD Lambda")?;
        Ok(Self { solver, lambda, space_id })
    }

    /// Use the supplied right EA-EOM root without changing its normalization.
    /// Energy and matrix must share a reference (both include the core energy).
    pub fn state(
        &self,
        backend: &impl Derivatives,
        energy: f64,
        right: &[f64],
    ) -> Result<EaState, String> {
        require_space(self.space_id, backend.space_id())?;
        let h = backend.ea_hamiltonian();
        let n = h.nrows();
        if n == 0
            || h.ncols() != n
            || right.len() != n
            || !matrix_finite(h)
            || !energy.is_finite()
            || !right.iter().all(|v| v.is_finite())
        {
            return Err("invalid EA root or EA Hamiltonian dimensions".into());
        }
        let right_scale = right.iter().copied().map(f64::abs).fold(0.0, f64::max);
        let r = col_from_slice(right);
        let residual = (matvec(h, &r) - Scale(energy) * &r).norm_max();
        if right_scale == 0.0 || !residual.is_finite() || residual > 1e-7 * right_scale {
            return Err(format!(
                "EA right eigenvector residual {residual:e} Hartree, norm {right_scale:e}"
            ));
        }
        // The auxiliary row and column normalize the left eigenvector.
        // Scale them to keep the solve independent of the supplied R scale.
        let element = |i, j| match (i == n, j == n) {
            (false, false) => h[(j, i)] - if i == j { energy } else { 0.0 },
            (false, true) => right[i] / right_scale,
            (true, false) => right[j] / right_scale,
            (true, true) => 0.0,
        };
        let mut rhs = vec![0.0; n + 1];
        rhs[n] = 1.0;
        let bordered_sectors = sectors(n + 1, element);
        let mut left = solve_sectors(
            &bordered_sectors,
            element,
            SectorSolver::Direct,
            &rhs,
            "left EA eigenvector",
        )?;
        left.truncate(n);
        for x in &mut left {
            *x /= right_scale;
        }
        let lr = dot(&left, right);
        let l = col_from_slice(&left);
        let residual = (matvec_tr(h, &l) - Scale(energy) * &l).norm_max();
        if !lr.is_finite()
            || (lr - 1.0).abs() > 1e-9
            || !residual.is_finite()
            || residual > 1e-7 * l.norm_max()
        {
            return Err(format!("EA left eigenvector residual {residual:e} Hartree, L R = {lr:e}"));
        }
        let z = self.solver.adjoint(&backend.ea_gradient(&left, right), "EA core adjoint")?;
        Ok(EaState {
            space_id: self.space_id,
            energy,
            left,
            right: right.to_vec(),
            z,
            bordered_sectors,
            right_scale,
        })
    }

    /// Linear contraction of the closed-shell one-body density with a probe O.
    /// Taking O = a†_p a_q gives the corresponding density-matrix element.
    pub fn density(&self, op: &impl Property) -> f64 {
        assert_eq!(self.space_id, op.space_id(), "incompatible property");
        let core = op.core_column();
        core[0] + dot(&self.lambda, &core[1..])
    }

    pub fn diagonal(&self, state: &EaState, op: &impl Property) -> Diagonal {
        assert_eq!(self.space_id, state.space_id, "incompatible core and EA state");
        let pure = state.moment(state, op);
        Diagonal {
            pure,
            relaxed: pure + dot(&state.z, &op.core_column()[1..]),
            core: self.density(op),
        }
    }

    fn driven_core(&self, op: &impl Property, omega: f64) -> Result<Vec<f64>, String> {
        if !omega.is_finite() {
            return Err("response frequency must be finite".into());
        }
        let rhs: Vec<_> = op.core_column()[1..].iter().map(|v| -v).collect();
        self.solver.solve(&rhs, omega, false, "driven CCSD amplitudes")
    }

    /// On-shell one-photon vertex. The coefficient of the EA pole in alpha is
    /// the product of this vertex with the one in the reverse direction.
    pub fn transition(
        &self,
        backend: &impl Derivatives,
        bra: &EaState,
        ket: &EaState,
        op: &impl Property,
    ) -> Result<f64, String> {
        for id in [backend.space_id(), bra.space_id, ket.space_id, op.space_id()] {
            require_space(self.space_id, id)?;
        }
        let omega = bra.energy - ket.energy;
        let x = self.driven_core(op, omega)?;
        Ok(sandwich(&bra.left, &driven_vertex(backend, op, &x, omega), &ket.right))
    }

    fn directions(&self, op: &impl Property, omega: f64) -> Result<[Vec<f64>; 2], String> {
        let plus = self.driven_core(op, omega)?;
        let minus = if omega == 0.0 { plus.clone() } else { self.driven_core(op, -omega)? };
        Ok([plus, minus])
    }

    /// Mixed derivative at zero output frequency, with x and y the two
    /// first-order solutions. The unknown second-order T is removed by its
    /// stationary adjoint and need never be formed.
    fn mixed(
        &self,
        backend: &impl Derivatives,
        op: &impl Property,
        [x, y]: &[Vec<f64>; 2],
        state: Option<&EaState>,
    ) -> (f64, f64) {
        let (core_h, ea_h) = backend.ddh_expectations(x, y, &self.lambda, state);
        let dipole = |d: &[f64]| op.derivative_expectations(d, &self.lambda, state);
        let plus = dipole(x);
        let minus = if x == y { plus } else { dipole(y) };
        (core_h + plus.0 + minus.0, ea_h + plus.1 + minus.1)
    }

    /// Closed-shell CCSD linear response of the same reference determinant.
    pub fn core_polarizability(
        &self,
        backend: &impl Derivatives,
        op: &impl Property,
        omega: f64,
    ) -> Result<f64, String> {
        require_space(self.space_id, backend.space_id())?;
        require_space(self.space_id, op.space_id())?;
        let directions = self.directions(op, omega)?;
        let (core, _) = self.mixed(backend, op, &directions, None);
        Ok(-core)
    }

    /// Time-dependent CCSD/EA-EOM-CCSD linear response, including the
    /// response of the common closed-shell T at both signs of the frequency.
    /// The EA Hamiltonian in moving coordinates is B(T) - i tau(dot T).
    pub fn polarizability(
        &self,
        backend: &impl Derivatives,
        state: &EaState,
        op: &impl Property,
        omega: f64,
    ) -> Result<Polarizability, String> {
        require_space(self.space_id, state.space_id)?;
        require_space(self.space_id, backend.space_id())?;
        require_space(self.space_id, op.space_id())?;
        let directions = self.directions(op, omega)?;
        let (core, direct) = self.mixed(backend, op, &directions, Some(state));
        let plus = driven_vertex(backend, op, &directions[0], omega);
        let x = driven_ea(backend, state, &plus, omega)?;
        let intermediates = if omega == 0.0 {
            2.0 * sandwich(&state.left, &plus, &x)
        } else {
            let minus = driven_vertex(backend, op, &directions[1], -omega);
            let y = driven_ea(backend, state, &minus, -omega)?;
            sandwich(&state.left, &minus, &x) + sandwich(&state.left, &plus, &y)
        };
        Ok(Polarizability { total: -direct - intermediates, core: -core })
    }
}

fn driven_vertex(
    backend: &impl Derivatives,
    op: &impl Property,
    direction: &[f64],
    omega: f64,
) -> Mat<f64> {
    let mut v = backend.dh_ea(direction);
    v += op.ea_matrix();
    if omega != 0.0 {
        v -= Scale(omega) * backend.tau_ea(direction);
    }
    v
}

fn driven_ea(
    backend: &impl Derivatives,
    state: &EaState,
    vertex: &Mat<f64>,
    omega: f64,
) -> Result<Vec<f64>, String> {
    let h = backend.ea_hamiltonian();
    let n = h.nrows();
    let shift = state.energy + omega;
    let element = |i, j| match (i == n, j == n) {
        (false, false) => h[(i, j)] - if i == j { shift } else { 0.0 },
        (false, true) => state.right[i] / state.right_scale,
        (true, false) => state.left[j] * state.right_scale,
        (true, true) => 0.0,
    };
    let mut rhs: Vec<_> =
        col_as_slice(&matvec(vertex, &col_from_slice(&state.right))).iter().map(|v| -v).collect();
    rhs.push(0.0);
    let mut x = solve_sectors(
        &state.bordered_sectors,
        element,
        SectorSolver::Direct,
        &rhs,
        "projected EA response",
    )?;
    x.pop();
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A single core excitation changes the common basis of both particle-number sectors.
    // The EA projection omits the third row. Coupling that row to the retained pair
    // makes both the state-specific adjoint and the mixed second derivative observable.
    struct Example {
        bare: Mat<f64>,
        blocks: Blocks,
    }

    fn core(rows: [[f64; 2]; 2]) -> Mat<f64> {
        Mat::from_fn(2, 2, |i, j| rows[i][j])
    }

    fn example(rows: [[f64; 3]; 3], core: Mat<f64>) -> Example {
        let bare = Mat::from_fn(3, 3, |i, j| rows[i][j]);
        let ea = bare.as_ref().submatrix(0, 0, 2, 2).to_owned();
        Example { bare, blocks: Blocks { core, ea } }
    }

    impl Example {
        fn project_derivative(&self, x: f64, y: Option<f64>) -> Blocks {
            let comm = |a: &Mat<f64>, t: &Mat<f64>| {
                let first = a * t - t * a;
                match y {
                    Some(z) => colmat::Scale(z) * (&first * t - t * &first),
                    None => first,
                }
            };
            let tau = |n| Mat::from_fn(n, n, |i, j| if i > 0 && j == 0 { 1.0 } else { 0.0 });
            let c = comm(&self.blocks.core, &tau(2));
            let e = comm(&self.bare, &tau(3));
            Blocks {
                core: colmat::Scale(x) * c,
                ea: colmat::Scale(x) * e.as_ref().submatrix(0, 0, 2, 2),
            }
        }
    }

    impl Derivatives for Example {
        fn h(&self) -> &Blocks {
            &self.blocks
        }

        fn dh(&self, x: &[f64]) -> Blocks {
            self.project_derivative(x[0], None)
        }

        fn ddh(&self, x: &[f64], y: &[f64]) -> Blocks {
            self.project_derivative(x[0], Some(y[0]))
        }

        fn tau_ea(&self, x: &[f64]) -> Mat<f64> {
            core([[0.0, 0.0], [x[0], 0.0]])
        }
    }

    impl Property for Example {
        fn value(&self) -> &Blocks {
            &self.blocks
        }

        fn derivative(&self, x: &[f64]) -> Blocks {
            self.project_derivative(x[0], None)
        }
    }

    fn model(leak: f64) -> (Example, Example) {
        (
            example(
                [[0.1, 0.2, 0.35 * leak], [0.0, 1.1, 0.5 * leak], [0.3 * leak, 0.4 * leak, 3.0]],
                core([[0.0, 0.3], [0.0, 3.0]]),
            ),
            example(
                [[0.3, 0.2, 0.4 * leak], [-0.5, 0.6, 0.7 * leak], [0.2 * leak, 0.8 * leak, 0.6]],
                core([[0.1, 0.3], [0.4, 0.7]]),
            ),
        )
    }

    #[test]
    fn matrix_free_solve_rejects_nonfinite_inputs_and_residuals() {
        struct NonfiniteAction;
        impl JacobianAction for NonfiniteAction {
            fn diagonal(&self) -> &[f64] {
                &[1.]
            }
            fn apply(&self, _: &[f64], _: f64, _: bool, y: &mut [f64]) {
                y.fill(f64::NAN);
            }
        }
        let solver = CoreSolver::Implicit(Box::new(NonfiniteAction));
        for rhs in [&[1.][..], &[f64::NAN], &[]] {
            assert!(solver.solve(rhs, 0., false, "nonfinite test").is_err());
        }
    }

    #[test]
    fn gmres_recovers_when_bicgstab_shadow_vector_is_orthogonal() {
        struct Rotation;
        impl JacobianAction for Rotation {
            fn diagonal(&self) -> &[f64] {
                &[0., 0.]
            }
            fn apply(&self, x: &[f64], shift: f64, transpose: bool, y: &mut [f64]) {
                let sign = if transpose { -1.0 } else { 1.0 };
                y[0] = -sign * x[1] - shift * x[0];
                y[1] = sign * x[0] - shift * x[1];
            }
        }
        let solver = CoreSolver::Implicit(Box::new(Rotation));
        for transpose in [false, true] {
            let x = solver.solve(&[1.0, 0.0], 0.0, transpose, "two-dimensional rotation").unwrap();
            let mut y = [0.0; 2];
            Rotation.apply(&x, 0.0, transpose, &mut y);
            assert!((y[0] - 1.0).abs() < 1e-13 && y[1].abs() < 1e-13);
        }
    }

    #[test]
    fn complete_ea_space_has_basis_independent_dynamic_response() {
        let (h, op) = model(0.0);
        let cc = CoreResponse::new(&h).unwrap();
        let g = cc.state(&h, 0.1, &[1.0, 0.0]).unwrap();
        let e = cc.state(&h, 1.1, &[0.2, 1.0]).unwrap();
        let down = g.moment(&e, &op);
        let up = e.moment(&g, &op);
        assert!((down - 0.16).abs() < 1e-12 && (up + 0.5).abs() < 1e-12);
        assert!((cc.transition(&h, &e, &g, &op).unwrap() - up).abs() < 1e-12);
        for omega in [0.0, 0.2, 0.95, -0.4] {
            let alpha = cc.polarizability(&h, &g, &op, omega).unwrap();
            let exact = up * down * (1.0 / (1.0 + omega) + 1.0 / (1.0 - omega));
            assert!((alpha.total - exact).abs() < 1e-11, "{omega} {alpha:?} {exact}");
            let core_exact = 0.0944 * ((3.0 + omega).recip() + (3.0 - omega).recip());
            assert!((alpha.core - core_exact).abs() < 1e-11);
            assert!((cc.core_polarizability(&h, &op, omega).unwrap() - core_exact).abs() < 1e-11);
        }
        assert!(cc.polarizability(&h, &g, &op, 1.0).is_err());
    }

    #[test]
    fn on_shell_vertices_remove_projected_ea_poles_of_relaxed_response() {
        let (h, op) = model(1.0);
        let cc = CoreResponse::new(&h).unwrap();
        let g = cc.state(&h, 0.1, &[1.0, 0.0]).unwrap();
        let e = cc.state(&h, 1.1, &[0.2, 1.0]).unwrap();
        let gap = e.energy - g.energy;
        let residue =
            cc.transition(&h, &g, &e, &op).unwrap() * cc.transition(&h, &e, &g, &op).unwrap();
        let fixed_t = g.moment(&e, &op) * e.moment(&g, &op);
        assert!((residue - fixed_t).abs() > 0.005);
        for delta in [1e-4, 1e-6] {
            for sign in [-1.0, 1.0] {
                let alpha = |w| cc.polarizability(&h, &g, &op, sign * w).unwrap().total;
                let (below, above) = (alpha(gap - delta), alpha(gap + delta));
                let extracted = delta * (below - above) * 0.5;
                assert!((extracted - residue).abs() < 2e-9, "{extracted} {residue}");
                let regular =
                    |w: f64, a: f64| a - residue * ((gap - w).recip() + (gap + w).recip());
                assert!((regular(gap - delta, below) - regular(gap + delta, above)).abs() < 5e-4);
            }
        }
    }

    #[test]
    fn dark_symmetry_sector_pole_does_not_block_driven_response() {
        let (h, mut op) = model(0.0);
        op.blocks.core.fill(0.0);
        let cc = CoreResponse::new(&h).unwrap();
        let g = cc.state(&h, 0.1, &[1.0, 0.0]).unwrap();
        let alpha = cc.polarizability(&h, &g, &op, 3.0).unwrap();
        assert!(alpha.core.abs() < 1e-12 && (alpha.total - 0.02).abs() < 1e-12);
    }

    #[test]
    fn shifted_sparse_response_solves_the_original_nonsymmetric_system() {
        let n = 520;
        let a = Mat::from_fn(n, n, |i, j| {
            if i == j {
                1.0 + i as f64 / n as f64
            } else if i == j + 1 {
                -0.04
            } else if i + 1 == j {
                0.02
            } else {
                0.0
            }
        });
        let idx: Vec<_> = (0..n).collect();
        let sparse = SparseShifted::new(&a, &idx).unwrap();
        let expected = colmat::Col::from_fn(n, |i| (0.01 * i as f64).cos());
        for omega in [0.0, 0.35, -0.35] {
            let b = matvec(&shifted(&a, omega), &expected);
            let x = sparse.solve(col_as_slice(&b), omega).unwrap();
            assert!((col_from_slice(&x) - &expected).norm_max() < 3e-12);
        }
    }

    #[test]
    fn ea_response_is_invariant_under_right_vector_rescaling() {
        let (h, op) = model(1.0);
        let cc = CoreResponse::new(&h).unwrap();
        let standard = cc.state(&h, 0.1, &[1.0, 0.0]).unwrap();
        let scaled = cc.state(&h, 0.1, &[1e-18, 0.0]).unwrap();
        assert!((dot(&scaled.left, &scaled.right) - 1.0).abs() < 1e-12);
        let at = |s| cc.polarizability(&h, s, &op, 0.3).unwrap().total;
        assert!((at(&scaled) - at(&standard)).abs() < 1e-12);
    }

    #[test]
    fn reoptimized_core_and_projected_ea_energy_give_relaxed_derivatives() {
        let (h, op) = model(1.0);
        let cc = CoreResponse::new(&h).unwrap();
        let g = cc.state(&h, 0.1, &[1.0, 0.0]).unwrap();
        let energies = |f: f64| {
            let b = 3.0 + f * 0.6;
            let t = -2.0 * f * 0.4 / (b + (b * b + 4.0 * f * 0.4 * (0.3 + f * 0.3)).sqrt());
            let core_energy = f * 0.1 + t * (0.3 + f * 0.3);
            let tau = Mat::from_fn(3, 3, |i, j| if i > 0 && j == 0 { t } else { 0.0 });
            let id = Mat::<f64>::identity(3, 3);
            let ea = (&id - &tau) * (&h.bare + colmat::Scale(f) * &op.bare) * (&id + &tau);
            let (a, b, c, d) = (ea[(0, 0)], ea[(0, 1)], ea[(1, 0)], ea[(1, 1)]);
            let lower = 0.5 * (a + d - ((a - d).powi(2) + 4.0 * b * c).sqrt());
            [core_energy, lower]
        };
        let delta = 0.0002;
        let ep = energies(delta);
        let em = energies(-delta);
        let e0 = energies(0.0);
        let d = cc.diagonal(&g, &op);
        let alpha = cc.polarizability(&h, &g, &op, 0.0).unwrap();
        assert!((d.pure - d.relaxed).abs() > 0.01);
        for (i, (slope, curvature)) in
            [(d.core, alpha.core), (d.relaxed, alpha.total)].into_iter().enumerate()
        {
            assert!((slope - (ep[i] - em[i]) / (2.0 * delta)).abs() < 5e-8);
            assert!((curvature + (ep[i] - 2.0 * e0[i] + em[i]) / delta.powi(2)).abs() < 5e-8);
        }
    }
}
