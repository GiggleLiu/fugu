//! Exact N-electron determinant checks of the coupled EE Jacobian and its dipole response.
//! The bitmask exponential includes triples and quadruples before projection onto singles/doubles.

use super::*;
use crate::angular::clebsch_gordan;
use crate::angular::wigner3j;
use crate::dcb::all_order::{solve_ccsd_core, CcsdCore, CoulombSpace, LccsdConfig};
use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};
use crate::dcb::fno::{build_fno_coulomb_space_from_full, FnoConfig};
use crate::dcb::slater_oracle::{apply, dot, exponential, Oracle, State, Term};
use crate::linalg::{lu_solve_vec, matmul, matmul_tr_a, symmetric_eigen};
use colmat::{Col, Mat, Par};

#[path = "oracle/curvature.rs"]
mod curvature;
#[path = "oracle/dea.rs"]
mod dea;
#[path = "oracle/ea.rs"]
mod ea;
#[path = "oracle/ee_electric.rs"]
mod ee_electric;
#[path = "oracle/ee_tensor.rs"]
mod ee_tensor;
#[path = "oracle/finite_field.rs"]
mod finite_field;
#[path = "oracle/sdt.rs"]
mod sdt;
#[path = "oracle/triples.rs"]
mod triples;

fn close(actual: f64, expected: f64, tolerance: f64, quantity: &str) {
    assert!(
        (actual - expected).abs() < tolerance,
        "{quantity}: actual {actual:.15e}, oracle {expected:.15e}, difference {:.3e}",
        actual - expected
    );
}

fn dipole(cs: &CoulombSpace, o: &Oracle) -> Vec<(Term, f64)> {
    rank_one(cs, o, &cs.z_e1)
}

fn rank_one(cs: &CoulombSpace, o: &Oracle, reduced: &[f64]) -> Vec<(Term, f64)> {
    rank_tensor(cs, o, 1, reduced)
}

fn rank_tensor(cs: &CoulombSpace, o: &Oracle, rank: usize, reduced: &[f64]) -> Vec<(Term, f64)> {
    let mut terms = Vec::new();
    for (p, a) in o.orbitals.iter().enumerate() {
        let m = 0.5 * a.m2 as f64;
        let sign = (-1.0_f64).powi((a.j - m).round() as i32);
        for (q, b) in o.orbitals.iter().enumerate().filter(|(_, b)| b.m2 == a.m2) {
            let d = sign
                * wigner3j(a.j, rank as f64, b.j, -m, 0.0, m)
                * reduced[a.radial * cs.orbs.len() + b.radial];
            if d != 0.0 {
                terms.push((Term::One(p, q), d));
            }
        }
    }
    terms
}

/// Every N-electron determinant, filtered by M, parity, and excitation rank.
fn determinants(cs: &CoulombSpace, o: &Oracle, m2: i32, parity: u8, max_holes: u32) -> Vec<u32> {
    electron_determinants(cs, o, o.reference.count_ones(), m2, Some(parity), max_holes)
}

fn electron_determinants(
    cs: &CoulombSpace,
    o: &Oracle,
    electrons: u32,
    m2: i32,
    parity: Option<u8>,
    max_holes: u32,
) -> Vec<u32> {
    // Gosper's successor enumerates combinations in increasing bitmask order.
    let limit = 1_u64 << o.orbitals.len();
    let first = (1_u64 << electrons) - 1;
    std::iter::successors(Some(first), |&d| {
        let low = d & d.wrapping_neg();
        let high = d + low;
        let next = high | (((high ^ d) >> 2) / low);
        (next < limit).then_some(next)
    })
    .map(|d| d as u32)
    .filter(|&d| {
        if (o.reference & !d).count_ones() > max_holes {
            return false;
        }
        let mut m = 0;
        let mut l = 0;
        for (i, so) in o.orbitals.iter().enumerate() {
            if d & (1 << i) != 0 {
                m += so.m2;
                l += cs.orbs[so.radial].l;
            }
        }
        m == m2 && parity.is_none_or(|pi| pi == (l % 2) as u8)
    })
    .collect()
}

struct Projection {
    dets: Vec<u32>,
    h: Mat<f64>,
    kets: Vec<State>,
    bras: Vec<State>,
}

impl Projection {
    fn new(cs: &CoulombSpace, o: &Oracle, parity: u8) -> Self {
        Self::from_determinants(o, determinants(cs, o, 0, parity, 2))
    }

    fn from_determinants(o: &Oracle, dets: Vec<u32>) -> Self {
        let (kets, bras) = Self::dressed(o, &dets);
        let h_bras: Vec<_> = dets.iter().map(|&d| o.dressed_bra(d)).collect();
        let h = Mat::from_fn(dets.len(), dets.len(), |i, j| dot(&h_bras[i], &kets[j]));
        Self { dets, h, kets, bras }
    }

    fn dressed(o: &Oracle, dets: &[u32]) -> (Vec<State>, Vec<State>) {
        let kets = dets.iter().map(|&d| o.dressed_ket(d)).collect();
        let bras = dets
            .iter()
            .map(|&d| exponential(&o.minus_adjoint, &State::from([(d, 1.0)]), o.reference, 2))
            .collect();
        (kets, bras)
    }

    fn dbar(&self, terms: &[(Term, f64)], ket: &Self) -> Mat<f64> {
        let transposed: Vec<_> = terms
            .iter()
            .map(|&(term, z)| {
                let adjoint = match term {
                    Term::One(p, q) => Term::One(q, p),
                    Term::Two(p, q, r, s) => Term::Two(r, s, p, q),
                };
                (adjoint, z)
            })
            .collect();
        let d_bras: Vec<_> = self.bras.iter().map(|b| apply(&transposed, b)).collect();
        Mat::from_fn(self.dets.len(), ket.dets.len(), |i, j| dot(&d_bras[i], &ket.kets[j]))
    }

    // <0|(1+Lambda) Hbar = E <0|(1+Lambda) in the M=0 even reference + SD manifold.
    fn ground_left(&self, reference: u32, e_corr: f64) -> Vec<f64> {
        let n = self.dets.len();
        let ground = self.dets.binary_search(&reference).unwrap();
        let excited: Vec<_> = (0..n).filter(|&i| i != ground).collect();
        let ht = Mat::from_fn(n - 1, n - 1, |i, j| {
            self.h[(excited[j], excited[i])] - if i == j { e_corr } else { 0.0 }
        });
        let rhs = Col::from_fn(n - 1, |i| -self.h[(ground, excited[i])]);
        let lambda = lu_solve_vec(&ht, &rhs).unwrap();
        let mut left = vec![0.0; n];
        left[ground] = 1.0;
        for (&i, &v) in excited.iter().zip(lambda.iter()) {
            left[i] = v;
        }
        left
    }
}

fn angular_matrix(o: &Oracle, sector: &EeSector, dets: &[u32]) -> Mat<f64> {
    angular_matrix_at(o, sector, dets, 0)
}

fn angular_matrix_at(o: &Oracle, sector: &EeSector, dets: &[u32], m2: i32) -> Mat<f64> {
    let b = &sector.inner.basis;
    let k = b.k as f64;
    let m = 0.5 * f64::from(m2);
    let mut angular = Mat::zeros(dets.len(), sector.dimension());
    let sign = |x: f64| if x.round() as i32 & 1 == 0 { 1. } else { -1. };
    for (row, &mask) in dets.iter().enumerate() {
        let holes: Vec<_> = o.core.iter().copied().filter(|h| mask & (1 << h) == 0).collect();
        let parts: Vec<_> = o.virtuals.iter().copied().filter(|p| mask & (1 << p) != 0).collect();
        let spin = |id: usize| {
            let s = &o.orbitals[id];
            (s.radial, s.j, 0.5 * s.m2 as f64)
        };
        match (holes.as_slice(), parts.as_slice()) {
            ([i], [a]) => {
                let (h, ji, mi) = spin(*i);
                let (p, ja, ma) = spin(*a);
                if let Some(c) = b.singles.iter().position(|s| s.i == h && s.a == p) {
                    let (_, f) = Term::One(*a, *i).apply(o.reference).unwrap();
                    angular[(row, c)] = f * sign(ji - mi) * clebsch_gordan(ja, ma, ji, -mi, k, m);
                }
            }
            ([i, j], [a, bp]) => {
                let (i0, ji, mi) = spin(*i);
                let (j0, jj, mj) = spin(*j);
                let (a0, ja, ma) = spin(*a);
                let (b0, jb, mb) = spin(*bp);
                let (_, f) = Term::Two(*a, *bp, *i, *j).apply(o.reference).unwrap();
                let norm = ((1 + usize::from(i0 == j0)) * (1 + usize::from(a0 == b0))) as f64;
                for (c, d) in b
                    .doubles
                    .iter()
                    .enumerate()
                    .filter(|(_, d)| (d.i, d.j, d.a, d.b) == (i0, j0, a0, b0))
                {
                    let (p, h) = (d.jp as f64, d.jh as f64);
                    angular[(row, c + b.singles.len())] = f
                        * norm.sqrt()
                        * sign(h - mi - mj)
                        * clebsch_gordan(ja, ma, jb, mb, p, ma + mb)
                        * clebsch_gordan(ji, mi, jj, mj, h, mi + mj)
                        * clebsch_gordan(p, ma + mb, h, -mi - mj, k, m);
                }
            }
            _ => {}
        }
    }
    angular
}

fn mul_vec(h: &Mat<f64>, x: &[f64]) -> Vec<f64> {
    (0..h.nrows()).map(|i| (0..x.len()).map(|j| h[(i, j)] * x[j]).sum()).collect()
}

fn inner(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

struct SectorChecks<'a> {
    cs: &'a CoulombSpace,
    cc: &'a CcsdCore,
    o: &'a Oracle,
    ground_left: Vec<f64>,
    dm_to_odd: Mat<f64>,
    dm_to_even: Mat<f64>,
    ref_row: usize,
}

impl SectorChecks<'_> {
    // The CC curvature also contains <L|(Hbar-E) X²|0>. Build X from the
    // independent full M=0 odd SD resolvent, then apply its electron strings
    // twice. This probes the high-rank contractions on Mg without a field stencil.
    fn energy_derivative(&self, even: &Projection, odd: &Projection, omega: f64) -> f64 {
        let e = self.cc.e_corr_core_au;
        let rhs = Col::from_fn(odd.dets.len(), |i| self.dm_to_odd[(i, self.ref_row)]);
        let solve = |shift: f64| {
            let mut a = odd.h.clone();
            for i in 0..a.nrows() {
                a[(i, i)] -= e + shift;
            }
            lu_solve_vec(&a, &rhs).unwrap()
        };
        let x = solve(omega);
        let y = solve(-omega);
        let sum: Vec<_> = x.iter().zip(y.iter()).map(|(a, b)| a + b).collect();
        let pole_sum = inner(&self.ground_left, &mul_vec(&self.dm_to_even, &sum));
        let terms = |v: &Col<f64>| {
            odd.dets
                .iter()
                .enumerate()
                .map(|(row, &d)| {
                    let h: Vec<_> =
                        self.o.core.iter().copied().filter(|i| d & (1 << i) == 0).collect();
                    let p: Vec<_> =
                        self.o.virtuals.iter().copied().filter(|i| d & (1 << i) != 0).collect();
                    let op = match (h.as_slice(), p.as_slice()) {
                        ([i], [a]) => Term::One(*a, *i),
                        ([i, j], [a, b]) => Term::Two(*a, *b, *i, *j),
                        _ => unreachable!(),
                    };
                    let (target, phase) = op.apply(self.o.reference).unwrap();
                    assert_eq!(target, d);
                    (op, phase * v[row])
                })
                .collect::<Vec<_>>()
        };
        let ket = apply(&terms(&x), &apply(&terms(&y), &State::from([(self.o.reference, 1.0)])));
        let dressed = exponential(&self.o.cluster, &ket, self.o.reference, 4);
        let mut correction = 0.0;
        for (i, &d) in even.dets.iter().enumerate() {
            let hbra = self.o.dressed_bra(d);
            correction +=
                self.ground_left[i] * (dot(&hbra, &dressed) - e * ket.get(&d).unwrap_or(&0.0));
        }
        pole_sum - correction
    }

    fn check(
        &self,
        block: &Projection,
        sector: &EeSector,
        j: usize,
        parity: u8,
        response: &EeResponse,
    ) -> f64 {
        let n = sector.dimension();
        let count = |m| {
            determinants(self.cs, self.o, m, parity, 2)
                .iter()
                .filter(|&&d| d != self.o.reference)
                .count()
        };
        assert_eq!(
            n,
            count(2 * j as i32) - count(2 * j as i32 + 2),
            "J={j}, parity={parity} multiplicity"
        );
        let angular = angular_matrix(self.o, sector, &block.dets);
        let normalized = |a: usize, b: usize| {
            let mut v: Vec<_> = (0..n).map(|i| ((i * a + b) as f64).cos()).collect();
            let norm = inner(&v, &v).sqrt();
            for val in &mut v {
                *val /= norm;
            }
            v
        };
        let u = normalized(7, 5);
        let v = normalized(11, 1);
        let adjoint =
            (inner(&u, &sector.apply(&v, false)) - inner(&sector.apply(&u, true), &v)).abs();
        close(adjoint, 0., 1e-13, "adjoint dot product");
        // J² = J₋J₊ at M=0. Construct J₊ from literal electron strings so
        // the J label is checked independently of the production CG coefficients.
        let up = self
            .o
            .orbitals
            .iter()
            .enumerate()
            .filter_map(|(p, from)| {
                let q = self
                    .o
                    .orbitals
                    .iter()
                    .position(|to| to.radial == from.radial && to.m2 == from.m2 + 2)?;
                let m = 0.5 * from.m2 as f64;
                Some((Term::One(q, p), ((from.j - m) * (from.j + m + 1.)).sqrt()))
            })
            .collect::<Vec<_>>();
        let m1 = determinants(self.cs, self.o, 2, parity, 2);
        let ladder = bare_matrix(&m1, &block.dets, &up, 0.);
        let j_squared = matmul_tr_a(&ladder, &matmul(&ladder, &angular));
        for i in 0..angular.nrows() {
            for k in 0..n {
                close(
                    j_squared[(i, k)],
                    (j * (j + 1)) as f64 * angular[(i, k)],
                    1e-11,
                    "determinant total angular momentum",
                );
            }
        }
        let overlaps = matmul_tr_a(&angular, &angular);
        for i in 0..n {
            for k in 0..n {
                close(overlaps[(i, k)], f64::from(i == k), 1e-12, "coupled-basis overlap");
            }
        }
        let mut h = block.h.clone();
        for i in 0..h.nrows() {
            h[(i, i)] -= self.cc.e_corr_core_au;
        }
        // The reference is excluded from the excitation manifold, also for the J=0 even block.
        if let Ok(row) = block.dets.binary_search(&self.o.reference) {
            for k in 0..h.ncols() {
                h[(row, k)] = 0.0;
                h[(k, row)] = 0.0;
            }
        }
        let h11 = sector.inner.hbar.singles(&sector.inner.basis);
        let angular_h = matmul_tr_a(&angular, &matmul(&h, &angular));
        for i in 0..h11.nrows() {
            for k in 0..h11.ncols() {
                close(h11[(i, k)], angular_h[(i, k)], 1e-11, "coupled singles block");
            }
        }
        let mut by_block = [0.0_f64; 4];
        let ns = sector.inner.basis.singles.len();
        let mut max_action = 0.0_f64;
        for transpose in [false, true] {
            let action = if transpose {
                matmul(&h.transpose().to_owned(), &angular)
            } else {
                matmul(&h, &angular)
            };
            for k in 0..n {
                let mut unit = vec![0.0; n];
                unit[k] = 1.0;
                let image = sector.apply(&unit, transpose);
                for (l, &v) in image.iter().enumerate() {
                    let (row, col) = if transpose { (k, l) } else { (l, k) };
                    let block = usize::from(row >= ns) * 2 + usize::from(col >= ns);
                    by_block[block] = by_block[block].max((v - angular_h[(row, col)]).abs());
                }
                let production = mul_vec(&angular, &image);
                for (i, x) in production.into_iter().enumerate() {
                    max_action = max_action.max((x - action[(i, k)]).abs());
                }
            }
        }
        eprintln!("J={j} parity={parity} block errors {by_block:?}, adjoint {adjoint:.3e}");
        for error in by_block {
            close(error, 0., 1e-12, "radial projected Jacobian block");
        }
        close(max_action, 0.0, 1e-12, "largest error in any left/right action column");
        let projected = matmul_tr_a(&angular, &matmul(&h, &angular));
        let eig = projected.eigen(Par::Seq).unwrap();
        let mut energies: Vec<_> = (0..n)
            .map(|i| {
                close(eig.S()[i].im, 0.0, 1e-11, "imaginary eigenvalue");
                eig.S()[i].re
            })
            .collect();
        energies.sort_by(f64::total_cmp);
        if (j, parity) == (1, 1) && n > 5 {
            // A partial block forces Davidson expansion in the Mg and Be spaces.
            for (r, exact) in sector.solve(2, 1e-12).unwrap().iter().zip(&energies) {
                close(r.omega, *exact, 1e-11, "iterative low EE roots");
            }
        }
        let roots = sector.solve(n, 1e-13).unwrap();
        assert_eq!(roots.len(), n);
        let mut sum_over_states = 0.0;
        let mut max_energy = 0.0_f64;
        let mut max_dipole = 0.0_f64;
        let mut max_vertex = 0.0_f64;
        let mut max_strength = 0.0_f64;
        for (r, (omega, root)) in energies.iter().zip(&roots).enumerate() {
            max_energy = max_energy.max((root.omega - omega).abs());
            close(root.omega, *omega, 1e-12, "excitation energy");
            let right = mul_vec(&angular, &root.right);
            let left = mul_vec(&angular, &root.left);
            for (v, hv) in
                [(&right, mul_vec(&h, &right)), (&left, mul_vec(&h.transpose().to_owned(), &left))]
            {
                for (x, hx) in v.iter().zip(hv) {
                    close(hx, omega * x, 1e-11, "left/right eigenvector residual");
                }
            }
            for (s, other) in roots.iter().enumerate() {
                close(
                    inner(&root.left, &other.right),
                    f64::from(r == s),
                    1e-11,
                    "biorthogonal overlap",
                );
            }
            if j == 1 && parity == 1 {
                let dexc = (0..left.len())
                    .map(|i| left[i] * self.dm_to_odd[(i, self.ref_row)])
                    .sum::<f64>();
                let dgr = inner(&self.ground_left, &mul_vec(&self.dm_to_even, &right));
                let (d0k, dk0) = response.magnetic_transition_vertices(root).unwrap();
                close(d0k, dgr, 1e-11, "signed ground-left magnetic dipole");
                close(dk0, dexc, 1e-11, "signed excited-left magnetic dipole");
                max_vertex = max_vertex.max((d0k - dgr).abs()).max((dk0 - dexc).abs());
                let strength = dexc * dgr;
                let d = response.transition(root).unwrap();
                max_dipole = max_dipole.max((d - (3.0 * strength.abs()).sqrt()).abs());
                max_strength = max_strength.max((d * d - 3.0 * strength.abs()).abs());
                close(d * d, 3.0 * strength.abs(), 1e-11, "reduced biorthogonal line strength");
                close(d, (3.0 * strength.abs()).sqrt(), 1e-13, "reduced biorthogonal dipole");
                sum_over_states += 2.0 * strength / omega;
            }
        }
        eprintln!("EE determinant oracle J={j} parity={parity} dim={n}, max errors: action {max_action:.3e}, energy {max_energy:.3e}, E1 {max_dipole:.3e}, vertex {max_vertex:.3e}, strength {max_strength:.3e}");
        sum_over_states
    }
}

fn bare_matrix(bra: &[u32], ket: &[u32], terms: &[(Term, f64)], constant: f64) -> Mat<f64> {
    let mut h = Mat::zeros(bra.len(), ket.len());
    for (j, &d) in ket.iter().enumerate() {
        if let Ok(i) = bra.binary_search(&d) {
            h[(i, j)] = constant;
        }
        for &(op, v) in terms {
            if let Some((target, sign)) = op.apply(d) {
                if let Ok(i) = bra.binary_search(&target) {
                    h[(i, j)] += sign * v;
                }
            }
        }
    }
    h
}

// Slater–Condon rules relative to the closed shell. The occupied-spectator
// contributions to diagonal energies and one-electron substitutions depend
// only on occupation changes. This avoids subtracting large core energies
// when forming the small gap in a near-resonant Floquet denominator.
fn normal_hamiltonian(cs: &CoulombSpace, o: &Oracle, dets: &[u32]) -> Mat<f64> {
    normal_hamiltonian_between(cs, o, dets, dets)
}

fn normal_hamiltonian_between(cs: &CoulombSpace, o: &Oracle, bra: &[u32], ket: &[u32]) -> Mat<f64> {
    let mut h = Mat::zeros(bra.len(), ket.len());
    let interactions: Vec<_> =
        o.hn.iter()
            .filter_map(|&(op, g)| match op {
                Term::Two(p, q, r, s) => Some((p, q, r, s, g)),
                _ => None,
            })
            .collect();
    for (col, &mask) in ket.iter().enumerate() {
        let delta = |p: usize| f64::from((mask >> p) & 1) - f64::from((o.reference >> p) & 1);
        let diagonal = bra.binary_search(&mask).ok();
        if let Some(row) = diagonal {
            h[(row, col)] = o
                .orbitals
                .iter()
                .enumerate()
                .map(|(p, so)| delta(p) * cs.orbs[so.radial].energy_au)
                .sum();
        }
        for &(p, q, r, s, g) in &interactions {
            let (op, w) = if (p, q) == (r, s) {
                if let Some(row) = diagonal {
                    h[(row, col)] += g * delta(p) * delta(q);
                }
                continue;
            } else if p == r {
                (Term::One(q, s), g * delta(p))
            } else if p == s {
                (Term::One(q, r), -g * delta(p))
            } else if q == r {
                (Term::One(p, s), -g * delta(q))
            } else if q == s {
                (Term::One(p, r), g * delta(q))
            } else {
                (Term::Two(p, q, r, s), g)
            };
            if let Some((out, sgn)) = op.apply(mask) {
                if let Ok(row) = bra.binary_search(&out) {
                    h[(row, col)] += sgn * w;
                }
            }
        }
    }
    h
}

// For two electrons every determinant belongs to the reference + SD manifold. Bare FCI
// supplies a Hermitian check independent of ground Lambda and the excitation eigenvectors.
fn helium_fci(
    cs: &CoulombSpace,
    cc: &CcsdCore,
    o: &Oracle,
    even: &Projection,
    odd: &Projection,
    response: &EeResponse,
) {
    // Use normal-ordered Slater–Condon matrix elements so subtracting large 1s core energies
    // does not inject roundoff across the 1.4e-5 Ha 3P1–1P1 splitting in the 30 a0 box.
    let (eg, vg) = symmetric_eigen(&normal_hamiltonian(cs, o, &even.dets));
    let (eo, vo) = symmetric_eigen(&normal_hamiltonian(cs, o, &odd.dets));
    close(cc.e_corr_core_au, eg[0], 1e-12, "FCI ground energy");
    let dipoles =
        matmul_tr_a(&vo, &matmul(&bare_matrix(&odd.dets, &even.dets, &dipole(cs, o), 0.0), &vg));
    let alpha: f64 = (0..eo.len()).map(|i| 2.0 * dipoles[(i, 0)].powi(2) / (eo[i] - eg[0])).sum();
    let alpha_error = (response.static_polarizability().unwrap() - alpha).abs();
    close(alpha_error, 0.0, 1e-14, "FCI static polarizability");
    let mut max_energy = 0.0_f64;
    let mut max_dipole = 0.0_f64;
    let bare_d = bare_matrix(&odd.dets, &even.dets, &dipole(cs, o), 0.);
    let ground = Mat::from_fn(vg.nrows(), 1, |r, _| vg[(r, 0)]);
    let source = matmul(&bare_d, &ground);
    for parity in [0, 1] {
        let mut all_roots = Vec::new();
        for j in 0..=2 {
            let sector = EeSector::new(cs, cc, j, parity).unwrap();
            let roots = sector.solve(sector.dimension(), 1e-13).unwrap();
            all_roots.extend(roots.iter().map(|r| r.omega));
            if parity == 1 && !roots.is_empty() {
                // Nearly degenerate eigenvectors of different J can mix at
                // roundoff in a full fixed-projection eigensolve. Resolve J
                // using the independent determinant coupling coefficients.
                let u = angular_matrix(o, &sector, &odd.dets);
                let h = normal_hamiltonian(cs, o, &odd.dets);
                let (_, coeff) = symmetric_eigen(&matmul_tr_a(&u, &matmul(&h, &u)));
                let d = matmul_tr_a(&matmul(&u, &coeff), &source);
                for (ix, root) in roots.iter().enumerate() {
                    let value = if j == 1 { response.transition(root).unwrap() } else { 0. };
                    let exact = 3.0_f64.sqrt() * d[(ix, 0)].abs();
                    max_dipole = max_dipole.max((value - exact).abs());
                    close(value, exact, 1e-12, "FCI reduced dipole magnitude");
                }
            }
        }
        all_roots.sort_by(f64::total_cmp);
        let excited = if parity == 1 { &eo[..] } else { &eg[1..] };
        assert_eq!(all_roots.len(), excited.len());
        for (omega, e) in all_roots.into_iter().zip(excited) {
            max_energy = max_energy.max((omega - (e - eg[0])).abs());
            close(omega, e - eg[0], 1e-12, "FCI excitation energy");
        }
    }
    eprintln!("He bare FCI max errors: energy {max_energy:.3e}, E1 {max_dipole:.3e}, alpha {alpha_error:.3e}");
}

fn atom_space(
    z: u32,
    mass: u32,
    l_max: usize,
    fno_radial_test: bool,
    r_max: f64,
) -> (DiracFockAtom, CoulombSpace, LccsdConfig) {
    let mut cfg = DcbConfig::coulomb_only(z, Some(mass), 0);
    cfg.l_max = l_max;
    cfg.n_spans = 20;
    cfg.r_max = r_max;
    let mut df = DiracFockAtom::solve(cfg);
    assert!(df.scf_converged);
    // Freeze Mg 1s,2s. Its interacting 2p and 3s holes can both excite to 3p and 4s.
    let freeze = (z == 12).then(|| {
        let orbital = |l| df.core_orbitals.iter().find(|o| o.n == 2 && o.l == l).unwrap().energy_au;
        0.5 * (orbital(0) + orbital(1))
    });
    let cfg = LccsdConfig {
        breit_mode: Default::default(),
        l_max,
        n_virt_per_kappa: if fno_radial_test { 4 } else { 1 },
        k_max: 2 * l_max,
        kernel_rank_tol: 1e-13,
        max_iters: 250,
        tol: 1e-14,
        mixing: 0.6,
        core_min_energy_au: freeze,
        ..Default::default()
    };
    let cs = if fno_radial_test {
        // Two radial orbitals in each of s1/2, p1/2, p3/2 and d3/2.
        // Restrict the d space to one j channel so all determinants fit in 32 bits.
        df.spectrum.remove(&-3);
        let full = CoulombSpace::build(&df, &cfg);
        let fno = FnoConfig {
            l_max,
            n_virt_full_per_kappa: 4,
            n_virt_keep_per_kappa: 2,
            core_weight: 1.0,
            valence_weight: 0.0,
            compute_fno_mp2_diagnostics: false,
            ..Default::default()
        };
        let cs = build_fno_coulomb_space_from_full(&df, &full, &fno).cs_fno;
        for kappa in [-1, 1, -2, 2] {
            assert_eq!(cs.virt_by_kap[&kappa].len(), 2);
        }
        cs
    } else {
        CoulombSpace::build(&df, &cfg)
    };
    (df, cs, cfg)
}

fn check_atom(z: u32, mass: u32, fno_radial_test: bool) {
    let l_max = if fno_radial_test { 2 } else { 1 };
    let (_, mut cs, cfg) = atom_space(z, mass, l_max, fno_radial_test, 30.0);
    let cc = solve_ccsd_core(&cs, &cfg);
    assert!(
        cc.core.final_residual <= cfg.tol,
        "Z={z} CCSD residual {:.3e}",
        cc.core.final_residual
    );
    if z == 2 && !fno_radial_test {
        let trial = solve_ccsd_core(&cs, &LccsdConfig { max_iters: 1, ..cfg.clone() });
        assert!(!trial.is_converged());
        assert!(EeSector::new(&cs, &trial, 1, 1).is_err());
        let energy = cs.orbs[0].energy_au;
        cs.orbs[0].energy_au = energy + 0.1;
        assert!(EeSector::new(&cs, &cc, 1, 1).is_err());
        cs.orbs[0].energy_au = energy;
    }
    let o = Oracle::new(&cs, &cc);
    assert_eq!(o.core.len(), if z == 12 { 8 } else { z as usize });
    if z == 12 {
        for (core, n, l) in [(true, 2, 1), (true, 3, 0), (false, 3, 1), (false, 4, 0)] {
            assert!(
                cs.orbs.iter().any(|o| o.is_core == core && o.n == n && o.l == l),
                "missing Mg n={n} l={l}"
            );
        }
    }
    let even = Projection::new(&cs, &o, 0);
    let odd = Projection::new(&cs, &o, 1);
    let ref_row = even.dets.binary_search(&o.reference).unwrap();
    close(even.h[(ref_row, ref_row)], cc.e_corr_core_au, 1e-11, "literal CCSD ground energy");
    for i in 0..even.h.nrows() {
        if i != ref_row {
            close(even.h[(i, ref_row)], 0.0, 1e-12, "zero-field determinant CCSD residual");
        }
    }
    let d = dipole(&cs, &o);
    let checks = SectorChecks {
        cs: &cs,
        cc: &cc,
        o: &o,
        ground_left: even.ground_left(o.reference, cc.e_corr_core_au),
        dm_to_odd: odd.dbar(&d, &even),
        dm_to_even: even.dbar(&d, &odd),
        ref_row,
    };
    let response = EeResponse::new(&cs, &cc).unwrap();
    let mut sum = 0.0;
    for (j, parity) in [(1, 1), (0, 1), (2, 1), (0, 0), (1, 0)] {
        let sector = EeSector::new(&cs, &cc, j, parity).unwrap();
        sum += checks.check(if parity == 0 { &even } else { &odd }, &sector, j, parity, &response);
    }
    close(
        response.eom_polarizability().unwrap(),
        sum,
        1e-11,
        "EOM resolvent versus literal pole sum",
    );
    let analytic = response.static_polarizability().unwrap();
    let exact = checks.energy_derivative(&even, &odd, 0.0);
    close(analytic, exact, 1e-11, "literal CCSD energy curvature");
    eprintln!(
        "Z={z} CCSD alpha {analytic:.14}, literal curvature error {:.3e}",
        (analytic - exact).abs()
    );
    if z == 2 && !fno_radial_test {
        helium_fci(&cs, &cc, &o, &even, &odd, &response);
    }
    if z <= 4 && !fno_radial_test {
        let alpha = response.static_polarizability().unwrap();
        let (coarse, fine) = finite_field::polarizability(&cs, &o, &d);
        eprintln!("Z={z} CCSD alpha={alpha:.14}, determinant finite fields {coarse:.14}, {fine:.14}, EOM pole sum {sum:.14}");
        close(coarse, fine, 1e-9, "finite-field step convergence");
        close(alpha, fine, 1e-10, "finite-field CCSD static polarizability");
    }
}

#[test]
fn test_helium_4_every_ee_column_root_and_e1_matches_determinants_and_fci() {
    check_atom(2, 4, false);
}

#[test]
fn test_beryllium_9_ee_roots_and_energy_derivative_match_literal_ccsd() {
    check_atom(4, 9, false);
}

#[test]
fn test_magnesium_24_two_p_three_s_holes_and_three_p_four_s_particles_match_determinants() {
    check_atom(12, 24, false);
}

#[test]
fn test_helium_fno_radial_mixing_and_d_channel_match_every_determinant_column() {
    check_atom(2, 4, true);
}

#[test]
fn test_ionic_dynamic_response_matches_determinants_at_three_frequencies() {
    for (z, mass) in [(3, 7), (11, 23)] {
        let (_, cs, cc, _) = ea::fixture(z, mass);
        let radial = EeResponse::new(&cs, &cc).unwrap();
        let o = Oracle::new(&cs, &cc);
        let even = Projection::new(&cs, &o, 0);
        let odd = Projection::new(&cs, &o, 1);
        let d = dipole(&cs, &o);
        let checks = SectorChecks {
            cs: &cs,
            cc: &cc,
            o: &o,
            ground_left: even.ground_left(o.reference, cc.e_corr_core_au),
            dm_to_odd: odd.dbar(&d, &even),
            dm_to_even: even.dbar(&d, &odd),
            ref_row: even.dets.binary_search(&o.reference).unwrap(),
        };
        for omega in [0., 0.018, 0.095] {
            let v = radial.dynamic_polarizability(omega).unwrap();
            let exact = checks.energy_derivative(&even, &odd, omega);
            eprintln!(
                "ION Z={z} omega={omega} radial={v:.15e} determinant={exact:.15e} error={:.3e}",
                (v - exact).abs()
            );
            close(v, exact, 1e-12, "ionic dynamic polarizability");
        }
    }
}

#[test]
fn test_imaginary_response_matches_static_and_analytic_continuation() {
    // The compact Ca basis retains the 3p and 4s holes and gives a sizable curvature.
    let cfg = super::CcConfig { z: 20, l_max: 2, n_fno: 2, ..Default::default() };
    let (cs, cc) = super::driver::closed_shell_reference(&cfg).unwrap();
    let response = EeResponse::new(&cs, &cc).unwrap();
    let cached = EeResponse::new(&cs, &cc).unwrap().reuse_curvature_interaction();
    let zero = response.polarizabilities().unwrap();
    let imag_zero = response.imaginary_polarizabilities(0.0).unwrap();
    assert_eq!(imag_zero.eom, zero.eom);
    assert_eq!(imag_zero.ccsd, zero.ccsd);
    assert!((zero.eom - zero.ccsd).abs() > 1e-6, "fixture must exercise curvature");

    // Interpolate in ω² at 0, h², and 4h², then evaluate at −h².
    // Repeat with h/2 to check the O(h⁶) truncation of both continuations.
    let errors = |h| {
        let at_h = response.dynamic_polarizabilities(h).unwrap();
        let at_2h = response.dynamic_polarizabilities(2.0 * h).unwrap();
        let imag = response.imaginary_polarizabilities(h).unwrap();
        let cached_imag = cached.imaginary_polarizabilities(h).unwrap();
        assert_eq!(cached_imag.eom, imag.eom);
        assert_eq!(cached_imag.ccsd, imag.ccsd);
        let fit = |a0, a1, a2| (5.0 / 2.0) * a0 - (5.0 / 3.0) * a1 + a2 / 6.0;
        [
            (imag.eom - fit(zero.eom, at_h.eom, at_2h.eom)).abs(),
            (imag.ccsd - fit(zero.ccsd, at_h.ccsd, at_2h.ccsd)).abs(),
        ]
    };
    for (coarse, fine) in errors(0.003).into_iter().zip(errors(0.0015)) {
        assert!(fine < 2e-7 && fine < coarse / 50.0, "Taylor errors {coarse:e}, {fine:e}");
    }
}

#[test]
fn test_imaginary_response_matches_eom_poles_and_decreases() {
    let (_, cs, cc, _) = ea::fixture(11, 23);
    let response = EeResponse::new(&cs, &cc).unwrap();
    let sector = response.dipole_sector();
    let roots = sector.solve(sector.dimension(), 1e-11).unwrap();
    let poles: Vec<_> = roots
        .iter()
        .map(|root| {
            let (left, right) = response.magnetic_transition_vertices(root).unwrap();
            (root.omega, left * right)
        })
        .collect();
    let mut previous = response.polarizabilities().unwrap();
    let shifts = [0.01_f64, 0.1, 1.0, 10.0, 100.0];
    let sweep = response.imaginary_sweep(&shifts).unwrap();
    for (xi, shared) in shifts.into_iter().zip(sweep) {
        let current = response.imaginary_polarizabilities(xi).unwrap();
        close(shared.eom, current.eom, 1e-11, "shared EOM response");
        close(shared.ccsd, current.ccsd, 1e-11, "shared CCSD response");
        let expected = poles
            .iter()
            .map(|&(omega, strength)| 2.0 * omega * strength / (omega * omega + xi * xi))
            .sum();
        close(current.eom, expected, 1e-11, "imaginary EOM pole sum");
        assert!(current.eom > 0.0 && current.eom < previous.eom);
        assert!(current.ccsd > 0.0 && current.ccsd < previous.ccsd);
        previous = current;
    }
}

fn helium_breit_ccsd_and_ee_match_determinants(
    mode: crate::dcb::breit::BreitMode,
    recoil: crate::dcb::RecoilMode,
) {
    use crate::dcb::slater_oracle::{breit_core, breit_fixture};
    let (df, cs, cfg) = breit_fixture(2, 4, 2, 1, 2, mode, recoil);
    let cc = breit_core(&cs, &cfg);
    let o = Oracle::with_breit(&df, &cs, &cc);
    let even = determinants(&cs, &o, 0, 0, 2);
    let odd = determinants(&cs, &o, 0, 1, 2);
    // Construct the one-electron Hamiltonian directly in the converged DKB spinors.
    // The two-electron strings come from direct radial and substate quadrature.
    let h1: std::collections::BTreeMap<_, _> = df
        .bases
        .iter()
        .map(|(&k, b)| {
            let mut h = &b.h_free + b.build_local_potential(&df.grid, &df.v_nuc);
            h += crate::dcb::sms::build_nms_channel_matrix(
                &df.grid,
                b,
                df.cfg.z,
                cs.recoil_mass_me(),
                recoil,
            );
            (k, h)
        })
        .collect();
    let mut terms: Vec<_> =
        o.hn.iter().copied().filter(|(term, _)| matches!(term, Term::Two(..))).collect();
    let spinors: Vec<_> = cs
        .orbs
        .iter()
        .map(|p| {
            if p.is_core {
                df.core_orbitals.iter().find(|o| o.n == p.n && o.kappa == p.kappa).unwrap()
            } else {
                &df.spectrum[&p.kappa][p.n - p.l - 1]
            }
        })
        .collect();
    for (p, a) in o.orbitals.iter().enumerate() {
        for (q, b) in o.orbitals.iter().enumerate() {
            let (a, b) = (spinors[a.radial], spinors[b.radial]);
            if a.kappa == b.kappa && o.orbitals[p].m2 == o.orbitals[q].m2 {
                let x = crate::linalg::col_from_slice(&a.coeffs);
                let y = crate::linalg::col_from_slice(&b.coeffs);
                let value = crate::linalg::dot(
                    x.as_ref(),
                    crate::linalg::matvec(&h1[&a.kappa], &y).as_ref(),
                );
                terms.push((Term::One(p, q), value));
            }
        }
    }
    let even_h = bare_matrix(&even, &even, &terms, 0.0);
    let (e_even, _) = symmetric_eigen(&even_h);
    let refr = even.binary_search(&o.reference).unwrap();
    let e_cc = even_h[(refr, refr)] + cc.e_corr_core_au;
    let ground_error = (e_cc - e_even[0]).abs();
    let tol = if recoil == crate::dcb::RecoilMode::None { 1e-10 } else { 1e-13 };
    close(ground_error, 0.0, tol, "He absolute CCSD / FCI ground energy");

    // EE uses the canonical Fock energies of its reference. Reconstruct that
    // normal-ordered determinant operator with the same independent interactions.
    let (ee_even, _) = symmetric_eigen(&normal_hamiltonian(&cs, &o, &even));
    let (ee_odd, _) = symmetric_eigen(&normal_hamiltonian(&cs, &o, &odd));
    let mut ee_error = 0.0_f64;
    for (parity, expected) in [(0, &ee_even[1..]), (1, &ee_odd[..])] {
        let mut energies = Vec::new();
        for j in 0..=3 {
            let sector = EeSector::new(&cs, &cc, j, parity).unwrap();
            if sector.dimension() > 0 {
                energies.extend(
                    sector
                        .solve_right(sector.dimension(), 1e-14)
                        .unwrap()
                        .into_iter()
                        .map(|r| r.omega),
                );
            }
        }
        energies.sort_by(f64::total_cmp);
        assert_eq!(energies.len(), expected.len());
        for (got, &want) in energies.iter().zip(expected) {
            ee_error = ee_error.max((got - (want - ee_even[0])).abs());
        }
    }
    close(ee_error, 0.0, tol, "He EE / FCI excitation energies");
    eprintln!("He {mode:?} / {recoil:?}: DF {:.14} Ha, CCSD {e_cc:.14} Ha, FCI {:.14} Ha, ground error {ground_error:.3e} Ha, EE max error {ee_error:.3e} Ha",
            even_h[(refr, refr)], e_even[0]);
}

#[test]
fn test_helium_breit_ccsd_and_ee_match_determinants_gaunt() {
    helium_breit_ccsd_and_ee_match_determinants(
        crate::dcb::breit::BreitMode::GauntOnly,
        crate::dcb::RecoilMode::None,
    );
}

#[test]
fn test_helium_breit_ccsd_and_ee_match_determinants_full_static() {
    helium_breit_ccsd_and_ee_match_determinants(
        crate::dcb::breit::BreitMode::FullStaticBreit,
        crate::dcb::RecoilMode::None,
    );
}

#[test]
fn test_helium_recoil_ccsd_and_ee_match_fci() {
    helium_breit_ccsd_and_ee_match_determinants(
        crate::dcb::breit::BreitMode::FullStaticBreit,
        crate::dcb::RecoilMode::RelativisticShabaev,
    );
}
