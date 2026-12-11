//! Uncoupled CCSD in an electric field. Both orbital parities enter the amplitude
//! equations. A common zero-field Jacobian preconditions the independent solves.

use super::{bare_matrix, determinants, inner, mul_vec, normal_hamiltonian};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::slater_oracle::{Oracle, Term};
use crate::linalg::LuFactor;
use colmat::{Col, Mat};

/// One excitation operator, normalized so that its action on the reference
/// produces the corresponding canonical determinant with positive coefficient.
struct ExcitationString {
    term: Term,
    phase: f64,
    row: usize,
    links: Vec<(usize, usize, f64)>,
}

struct FieldProblem {
    reference: usize,
    strings: Vec<ExcitationString>,
    h: Mat<f64>,
    d: Mat<f64>,
    electrons: usize,
}

impl FieldProblem {
    fn new(cs: &CoulombSpace, o: &Oracle, d: &[(Term, f64)]) -> Self {
        let mut dets = determinants(cs, o, 0, 0, u32::MAX);
        dets.extend(determinants(cs, o, 0, 1, u32::MAX));
        dets.sort_unstable();
        let reference = dets.binary_search(&o.reference).unwrap();
        let mut strings = Vec::new();
        for (row, &det) in dets.iter().enumerate() {
            let holes: Vec<_> = o.core.iter().copied().filter(|p| det & (1 << p) == 0).collect();
            let particles: Vec<_> =
                o.virtuals.iter().copied().filter(|p| det & (1 << p) != 0).collect();
            let op = match (holes.as_slice(), particles.as_slice()) {
                ([i], [a]) => Term::One(*a, *i),
                ([i, j], [a, b]) => Term::Two(*a, *b, *i, *j),
                _ => continue,
            };
            let (target, phase) = op.apply(o.reference).unwrap();
            assert_eq!(target, det);
            let links = dets
                .iter()
                .enumerate()
                .filter_map(|(j, &ket)| {
                    let (bra, sgn) = op.apply(ket)?;
                    Some((dets.binary_search(&bra).unwrap(), j, phase * sgn))
                })
                .collect();
            strings.push(ExcitationString { term: op, phase, row, links });
        }
        Self {
            reference,
            strings,
            h: normal_hamiltonian(cs, o, &dets),
            d: bare_matrix(&dets, &dets, d, 0.0),
            electrons: o.core.len(),
        }
    }

    fn exp_t(&self, t: &[f64], sign: f64, ket: &[f64]) -> Vec<f64> {
        let mut total = ket.to_vec();
        let mut term = ket.to_vec();
        for k in 1..=self.electrons {
            let mut next = vec![0.0; ket.len()];
            for (op, amplitude) in self.strings.iter().zip(t) {
                let coefficient = sign * amplitude / k as f64;
                for &(i, j, s) in &op.links {
                    next[i] += s * coefficient * term[j];
                }
            }
            for (v, a) in total.iter_mut().zip(&next) {
                *v += a;
            }
            term = next;
        }
        total
    }

    fn reference_ket(&self) -> Vec<f64> {
        let mut ket = vec![0.0; self.h.nrows()];
        ket[self.reference] = 1.0;
        ket
    }

    fn residual(&self, t: &[f64], field: f64) -> (Vec<f64>, Vec<f64>) {
        let psi = self.exp_t(t, 1.0, &self.reference_ket());
        let mut hpsi = mul_vec(&self.h, &psi);
        let dpsi = mul_vec(&self.d, &psi);
        for (h, d) in hpsi.iter_mut().zip(dpsi) {
            *h -= field * d;
        }
        let dressed = self.exp_t(t, -1.0, &hpsi);
        (self.strings.iter().map(|s| dressed[s.row]).collect(), psi)
    }

    fn solve(&self, initial: &[f64], field: f64, lu: &LuFactor) -> (Vec<f64>, Vec<f64>) {
        let mut t = initial.to_vec();
        for _ in 0..100 {
            let (residual, psi) = self.residual(&t, field);
            if residual.iter().all(|r| r.abs() < 3e-16) {
                return (t, psi);
            }
            let step = lu.solve_vec(&Col::from_fn(t.len(), |i| residual[i])).unwrap();
            for i in 0..t.len() {
                t[i] -= step[i];
            }
        }
        panic!("determinant CCSD did not converge in field {field:e}");
    }

    // Form the zero-field Jacobian from commutators [Hbar,tau_j]|0>.
    fn jacobian(&self, t: &[f64]) -> LuFactor {
        let ref_ket = self.reference_ket();
        let hground = self.exp_t(t, -1.0, &mul_vec(&self.h, &self.exp_t(t, 1.0, &ref_ket)));
        let n = t.len();
        let mut a = Mat::zeros(n, n);
        for (j, op) in self.strings.iter().enumerate() {
            let mut ket = vec![0.0; self.h.nrows()];
            ket[op.row] = 1.0;
            let mut action = self.exp_t(t, -1.0, &mul_vec(&self.h, &self.exp_t(t, 1.0, &ket)));
            for &(i, k, s) in &op.links {
                action[i] -= s * hground[k];
            }
            for (i, bra) in self.strings.iter().enumerate() {
                a[(i, j)] = action[bra.row];
            }
        }
        LuFactor::new(&a)
    }

    // Subtract the zero-field energy before summing the determinant coefficients.
    // The reference coefficient is exactly one at every field.
    fn delta_energy(&self, initial: &[f64], psi0: &[f64], field: f64, lu: &LuFactor) -> f64 {
        let (_, psi) = self.solve(initial, field, lu);
        let ref_h: Vec<_> = (0..psi.len()).map(|j| self.h[(self.reference, j)]).collect();
        let ref_d: Vec<_> = (0..psi.len()).map(|j| self.d[(self.reference, j)]).collect();
        let delta: Vec<_> = psi.iter().zip(psi0).map(|(x, y)| x - y).collect();
        inner(&ref_h, &delta) - field * inner(&ref_d, &psi)
    }
}

pub(super) fn polarizability(cs: &CoulombSpace, o: &Oracle, d: &[(Term, f64)]) -> (f64, f64) {
    let problem = FieldProblem::new(cs, o, d);
    let start = vec![0.0; problem.strings.len()];
    let (t, psi) = problem.solve(&start, 0.0, &problem.jacobian(&start));
    let lu = problem.jacobian(&t);
    // Centered eight-order second derivative, at two step sizes. The zero-field
    // energy has already been subtracted in each sample.
    let estimate = |h: f64| {
        let weights = [8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0];
        -weights
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let f = (i + 1) as f64 * h;
                w * (problem.delta_energy(&t, &psi, f, &lu)
                    + problem.delta_energy(&t, &psi, -f, &lu))
            })
            .sum::<f64>()
            / h.powi(2)
    };
    (estimate(0.0004), estimate(0.0003))
}

/// Independent determinant CCSD ground amplitudes, in canonical electron-string order.
pub(super) fn zero_field_cluster(cs: &CoulombSpace, o: &Oracle) -> Vec<(Term, f64)> {
    let problem = FieldProblem::new(cs, o, &[]);
    let start = vec![0.0; problem.strings.len()];
    let (t, _) = problem.solve(&start, 0.0, &problem.jacobian(&start));
    problem.strings.iter().zip(t).map(|(s, t)| (s.term, s.phase * t)).collect()
}
