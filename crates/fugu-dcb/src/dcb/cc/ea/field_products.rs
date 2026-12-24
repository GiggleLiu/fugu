//! Radial contractions of one or two electric-field directions with an
//! attachment state. Only the singles part of the outer field can connect
//! an intermediate 3p2h ket to the 4p3h Hamiltonian row.

use super::operator::Creation;
use super::panels::{contract, contract_matrix, radial_ids, Row, Shape, Tree};
use super::{component, longitudinal, EaHamiltonian};
use crate::angular::wigner9j;
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::j_from_kappa;
use crate::dcb::cc::{
    basis::Basis,
    hbar::RadialHBar,
    sector_2p2h::Sector,
    solver,
    tensor::{hat, pair_norm, phase},
};
use colmat::Mat;
use std::collections::HashMap;

fn orbital(cs: &CoulombSpace, p: usize) -> Shape {
    Shape::orbital(cs.orbs[p].kappa, cs.orbs[p].is_core)
}

fn pair(cs: &CoulombSpace, a: usize, b: usize, j: usize) -> Shape {
    Shape::pair(orbital(cs, a), orbital(cs, b), 2 * j as i32)
}

pub(super) fn ea_rows(ea: &EaHamiltonian<'_>, v: &[f64]) -> [Vec<Row>; 2] {
    let n = ea.singles.len();
    let cs = ea.hbar.cs;
    let j = 2 * ea.kappa.abs() - 1;
    assert_eq!(v.len(), ea.dimension());
    let singles = ea
        .singles
        .iter()
        .enumerate()
        .filter(|(m, _)| v[*m] != 0.)
        .map(|(m, &p)| Row {
            ids: radial_ids([p]),
            angular: orbital(cs, p),
            weight: v[m],
            index: m,
        })
        .collect();
    let pairs = ea
        .pairs
        .iter()
        .enumerate()
        .filter(|(m, _)| v[n + *m] != 0.)
        .map(|(m, p)| Row {
            ids: radial_ids([p.a, p.b, p.i]),
            angular: Shape::pair(pair(cs, p.a, p.b, p.jp), orbital(cs, p.i), j),
            weight: pair_norm(p.a, p.b) * v[n + m],
            index: n + m,
        })
        .collect();
    [singles, pairs]
}

fn basis_rows(cs: &CoulombSpace, b: &Basis, v: &[f64]) -> [Vec<Row>; 2] {
    let n = b.singles.len();
    let k = 2 * b.k as i32;
    assert_eq!(v.len(), b.diagonal.len());
    let singles = b
        .singles
        .iter()
        .enumerate()
        .filter(|(m, _)| v[*m] != 0.)
        .map(|(m, s)| Row {
            ids: radial_ids([s.a, s.i]),
            angular: pair(cs, s.a, s.i, b.k),
            weight: v[m],
            index: m,
        })
        .collect();
    let doubles = b
        .doubles
        .iter()
        .enumerate()
        .filter(|(m, _)| v[n + *m] != 0.)
        .map(|(m, d)| Row {
            ids: radial_ids([d.a, d.b, d.i, d.j]),
            angular: Shape::pair(pair(cs, d.a, d.b, d.jp), pair(cs, d.i, d.j, d.jh), k),
            weight: -pair_norm(d.a, d.b) * pair_norm(d.i, d.j) * v[n + m],
            index: n + m,
        })
        .collect();
    [singles, doubles]
}

pub(super) fn core_rows(sec: &Sector<'_>, v: &[f64]) -> [Vec<Row>; 2] {
    basis_rows(sec.space(), &sec.basis, v)
}

pub(super) fn scalar_rows(h: &RadialHBar<'_>) -> [Vec<Row>; 2] {
    let b = Basis::new(h.cs, 0, 0);
    let values = b
        .singles
        .iter()
        .map(|s| hat(h.cs.orbs[s.i].j) * h.f(s.i, s.a))
        .chain(
            b.doubles.iter().map(|d| hat(d.jh as f64) * h.ladders.oovv(d.jh, d.i, d.j, d.a, d.b)),
        )
        .collect::<Vec<_>>();
    basis_rows(h.cs, &b, &values)
}

fn singles_table(sector: &Sector<'_>, x: &[f64]) -> Mat<f64> {
    let n = sector.space().orbs.len();
    let mut table = Mat::zeros(n, n);
    for (s, &v) in sector.basis.singles.iter().zip(x) {
        table[(s.a, s.i)] = v;
    }
    table
}

// Choose the first member of a normalized antisymmetric pair. Equal
// orbitals contribute twice with the same phase.
fn orderings(
    cs: &CoulombSpace,
    a: usize,
    b: usize,
    j: usize,
) -> impl Iterator<Item = (usize, usize, f64)> {
    let swap = -phase(cs.orbs[a].j + cs.orbs[b].j - j as f64);
    [(a, b, 1. / pair_norm(a, b)), (b, a, swap)].into_iter().take(if a == b { 1 } else { 2 })
}

/// The scalar double projection of X₁Y₁. Moving the first hole past the
/// second particle cancels the minus sign in the normalized core double.
pub(in crate::dcb::cc) fn sd(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    x: &[f64],
    y: &[f64],
) -> Vec<f64> {
    let cs = even.space();
    let (x, y) = (singles_table(odd, x), singles_table(odd, y));
    let mut result = vec![0.; even.basis.diagonal.len()];
    let mut angular = HashMap::new();
    for (d, out) in even.basis.doubles.iter().zip(&mut result[even.basis.singles.len()..]) {
        for (a, b, p) in orderings(cs, d.a, d.b, d.jp) {
            for (i, j, h) in orderings(cs, d.i, d.j, d.jh) {
                let v = x[(a, i)] * y[(b, j)];
                if v == 0. {
                    continue;
                }
                let [ja, ji, jb, jj] = [a, i, b, j].map(|q| cs.orbs[q].j);
                let key = ([ja, ji, jb, jj].map(|z| (2. * z) as i32), d.jp, d.jh);
                let w = *angular.entry(key).or_insert_with(|| {
                    let (jp, jh) = (d.jp as f64, d.jh as f64);
                    longitudinal(2, 2, 0)
                        * 3.
                        * hat(jp)
                        * hat(jh)
                        * wigner9j(ja, ji, 1., jb, jj, 1., jp, jh, 0.)
                });
                *out += p * h * w * v;
            }
        }
    }
    result
}

/// P_EA X R has support only in 2p1h. The rank-one creation matrix
/// element is the same 1p → 2p1h vertex as for the bare core dipole.
pub(in crate::dcb::cc) fn projected(
    channel: &EaHamiltonian<'_>,
    odd: &Sector<'_>,
    x: &[f64],
    ground: &EaHamiltonian<'_>,
    right: &[f64],
) -> Vec<f64> {
    let cs = odd.space();
    let x = singles_table(odd, x);
    let mut spectator = vec![0.; cs.orbs.len()];
    for (&p, &amp) in ground.singles.iter().zip(right) {
        spectator[p] = amp;
    }
    let coupling = component(1, channel.kappa, ground.kappa) * hat(1.);
    let jw = j_from_kappa(channel.kappa);
    let mut create = Creation::new(1);
    let mut result = vec![0.; channel.dimension()];
    for (p, out) in channel.pairs.iter().zip(&mut result[channel.singles.len()..]) {
        for &v in [p.a, p.b].iter().take(if p.a == p.b { 1 } else { 2 }) {
            if spectator[v] != 0. {
                *out += coupling * spectator[v] * create.element(cs, jw, p, v, |a, i| x[(a, i)]);
            }
        }
    }
    result
}

fn dipole_rows(odd: &Sector<'_>) -> Vec<Row> {
    let cs = odd.space();
    let n = cs.orbs.len();
    odd.basis
        .singles
        .iter()
        .enumerate()
        .filter_map(|(index, s)| {
            let (ja, ji) = (cs.orbs[s.a].j, cs.orbs[s.i].j);
            let value = phase(ja - ji) * cs.z_e1[s.i * n + s.a] / hat(1.);
            if value == 0. {
                return None;
            }
            Some(Row {
                ids: radial_ids([s.a, s.i]),
                angular: pair(cs, s.a, s.i, 1),
                weight: value,
                index,
            })
        })
        .collect()
}

// ⟨(D₁ L₂)Jw | (X R)Jw⟩. Both product vertices are longitudinal.
fn exterior_dipole(
    odd: &Sector<'_>,
    left: &[Row],
    field: &[Vec<Row>; 2],
    right: &[Vec<Row>; 2],
    jv: i32,
    jw: i32,
) -> Vec<f64> {
    let d = dipole_rows(odd);
    let bra = Tree::pair(Tree::factor(0), Tree::factor(1), jw);
    let ket = Tree::pair(Tree::factor(2), Tree::factor(3), jw);
    let mut row = vec![0.; odd.basis.diagonal.len()];
    let cg2 = longitudinal(2, jv, jw).powi(2);
    for (x, r) in field.iter().zip(right.iter().rev()) {
        if !x.is_empty() && !r.is_empty() && !d.is_empty() && !left.is_empty() {
            let block = contract(&[&d, left, x, r], &bra, &ket, 2, row.len());
            for (a, b) in row.iter_mut().zip(block) {
                *a += cg2 * b;
            }
        }
    }
    row
}

struct MixedFactors {
    // Bra ordering is ((ab)J (ij)J)₀ times the normalized 2p1h component of L.
    oovv: Vec<Row>,
    left: Vec<Row>,
    fields: [Vec<Row>; 2],
    right: [Vec<Row>; 2],
    jv: i32,
    jw: i32,
}

impl MixedFactors {
    fn trees(&self) -> (Tree, Tree) {
        let bra = Tree::pair(Tree::factor(0), Tree::factor(1), self.jv);
        let xr = Tree::pair(Tree::factor(3), Tree::factor(4), self.jw);
        (bra, Tree::pair(Tree::factor(2), xr, self.jv))
    }

    /// Leave Y₁ and X open on the two matrix axes. X contributes its
    /// singles with R₂ or its doubles with R₁.
    fn matrices(&self) -> [Mat<f64>; 2] {
        let (bra, ket) = self.trees();
        std::array::from_fn(|k| {
            let (x, r) = (&self.fields[k], &self.right[1 - k]);
            let dims = [self.fields[0].len(), x.len()];
            if x.is_empty() || r.is_empty() {
                return Mat::zeros(dims[0], dims[1]);
            }
            contract_matrix(
                &[&self.oovv, &self.left, &self.fields[0], x, r],
                &bra,
                &ket,
                [2, 3],
                dims,
            )
        })
    }

    fn apply(&self, x: &[f64], y: &[f64]) -> f64 {
        let (bra, ket) = self.trees();
        let ns = self.fields[0].len();
        let mut sum = 0.;
        for (k, part) in [&x[..ns], &x[ns..]].into_iter().enumerate() {
            let r = &self.right[1 - k];
            if r.is_empty() {
                continue;
            }
            let xrows: Vec<_> = self.fields[k]
                .iter()
                .zip(part)
                .filter(|(_, v)| **v != 0.)
                .map(|(row, &v)| {
                    let mut row = row.clone();
                    row.weight *= v;
                    row
                })
                .collect();
            if !xrows.is_empty() {
                let row = contract(
                    &[&self.oovv, &self.left, &self.fields[0], &xrows, r],
                    &bra,
                    &ket,
                    2,
                    ns,
                );
                sum += solver::dot(&row, &y[..ns]);
            }
        }
        sum
    }
}

enum Mixed {
    Zero,
    Matrices([Mat<f64>; 2]),
    Stream(Box<MixedFactors>),
}

/// Exterior dipole row and bilinear Hamiltonian form for one intermediate J.
pub(in crate::dcb::cc) struct FieldProducts {
    dipole: Vec<f64>,
    mixed: Mixed,
    mixed_coupling: f64,
}

impl FieldProducts {
    pub(in crate::dcb::cc) fn new(
        ground: &EaHamiltonian<'_>,
        left: &[f64],
        channel: &EaHamiltonian<'_>,
        odd: &Sector<'_>,
        right: &[f64],
    ) -> Self {
        let jv = 2 * ground.kappa.abs() - 1;
        let jw = 2 * channel.kappa.abs() - 1;
        let [_, left] = ea_rows(ground, left);
        let right = ea_rows(ground, right);
        let mut fields = core_rows(odd, &vec![1.; odd.basis.diagonal.len()]);
        let dipole = exterior_dipole(odd, &left, &fields, &right, jv, jw);
        let mixed_coupling = longitudinal(2, jv, jw) * longitudinal(2, jw, jv);
        let cs = odd.space();
        let capacity =
            |ids: &[usize]| ids.iter().map(|&p| (2. * cs.orbs[p].j + 1.) as usize).sum::<usize>();
        let mixed = if left.is_empty()
            || fields[0].is_empty()
            || capacity(&cs.core_indices) < 3
            || capacity(&cs.virt_indices) < 4
        {
            Mixed::Zero
        } else {
            let ns = fields[0].len();
            // Each X block uses its own compact column axis.
            for row in &mut fields[1] {
                row.index -= ns;
            }
            let [_, oovv] = scalar_rows(&ground.hbar);
            let f = MixedFactors { oovv, left, fields, right, jv, jw };
            // Keep at most 16 MiB of frequency-independent coefficients per J.
            // For larger bases contract the same diagrams with the supplied X.
            if ns.saturating_mul(dipole.len()) <= (16 << 20) / size_of::<f64>() {
                Mixed::Matrices(f.matrices())
            } else {
                Mixed::Stream(Box::new(f))
            }
        };
        Self { dipole, mixed, mixed_coupling }
    }

    pub(in crate::dcb::cc) fn dipole(&self, x: &[f64]) -> f64 {
        solver::dot(&self.dipole, x)
    }

    /// ⟨L| H̄ Y Q(XR)⟩, retaining the specified intermediate J.
    pub(in crate::dcb::cc) fn mixed(&self, x: &[f64], y: &[f64]) -> f64 {
        let value = match &self.mixed {
            Mixed::Zero => 0.,
            Mixed::Stream(f) => f.apply(x, y),
            Mixed::Matrices(blocks) => {
                let ns = blocks[0].nrows();
                let mut sum = 0.;
                for (matrix, part) in blocks.iter().zip([&x[..ns], &x[ns..]]) {
                    for (c, &xc) in part.iter().enumerate() {
                        sum += xc * (0..ns).map(|r| y[r] * matrix[(r, c)]).sum::<f64>();
                    }
                }
                sum
            }
        };
        self.mixed_coupling * value
    }
}
