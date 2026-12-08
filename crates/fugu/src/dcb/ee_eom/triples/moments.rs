//! For T=T1+T2 let G=exp(-T1) H exp(T1). In quasiparticle coordinates T2
//! is a quartic exterior polynomial. The three-pair residual has the form
//! B(G,T2) grad(T2), where B is a three-creation, one-derivative vertex.
//! This follows by distributing the annihilators of G over exp(T2).
//! Differentiating that rank-three residual along (R1,R2) gives [Hbar,R]|0>.
//! The reference residual supplies the remaining R Hbar|0> term.

use super::super::basis::Excitation;
use super::super::EeSector;
use super::exterior::{add, Doubles, Field, StringTerm, WedgeRows};
use super::integrals::Integrals;
use super::residual::Residual;

pub(super) struct Moments {
    t: Doubles,
    r: Doubles,
    l: Doubles,
    r1: Field<2>,
    l1: Field<2>,
    // B for the bare interaction, its CCSD counterpart and the derivative
    // of that counterpart. The adjoint G supplies the left triples moment.
    bare: WedgeRows,
    cc: WedgeRows,
    derivative: WedgeRows,
    adjoint: WedgeRows,
    residual: Residual,
    left_pair: Field<2>,
    left_double: Field<4>,
}

fn linear_vertex(rows: &mut WedgeRows, op: StringTerm, weight: f64) {
    let [x, y, z, _] = op.c;
    rows.add([x, y, z], op.d[0], op.sign * weight);
}

/// When G has three annihilators, two hit the first T2 and one the second.
/// An occupied-virtual Fock element supplies two single derivatives.
fn quadratic_vertex(rows: &mut WedgeRows, op: StringTerm, weight: f64, t: &Doubles) {
    let v = op.sign * weight;
    if v == 0. {
        return;
    }
    let [a, b, c, _] = op.d;
    if op.nc == 0 {
        for &(rest, dt) in &t.first[b] {
            rows.add(rest, a, v * dt);
        }
    } else {
        for (pair, outer, sign) in [([a, b], c, 1.), ([a, c], b, -1.), ([b, c], a, 1.)] {
            if let Some(list) = t.second.get(&pair) {
                for &([x, y], dt) in list {
                    rows.add([op.c[0], x, y], outer, sign * v * dt);
                }
            }
        }
    }
}

impl Moments {
    pub fn new(sector: &EeSector<'_>, right: &[f64], left: &[f64]) -> Self {
        let spin = &sector.basis.spin;
        let no = spin.occ.len();
        let nv = spin.vir.len();
        let n = no + nv;
        let pq = |i: usize| n - i - 1;
        let v = &sector.action.v;
        let mut t_entries = Vec::new();
        for i in 0..no {
            for j in i + 1..no {
                for a in 0..nv {
                    for b in a + 1..nv {
                        let value = v.t2(a, b, i, j);
                        if value != 0. {
                            t_entries.push(([a, b, pq(j), pq(i)], value));
                        }
                    }
                }
            }
        }
        let mut r_entries = Vec::new();
        let mut l_entries = Vec::new();
        let (mut r1, mut l1) = (Field::new(), Field::new());
        let mut rotation = Vec::new();
        for ((&ex, &r), &l) in sector.basis.dets.iter().zip(right).zip(left) {
            match ex {
                Excitation::Single { i, a } => {
                    add(&mut r1, [a, pq(i)], r);
                    add(&mut l1, [a, pq(i)], l);
                    if r != 0. {
                        rotation.push((i, a, r));
                    }
                }
                Excitation::Double { i, j, a, b } => {
                    let ids = [a, b, pq(j), pq(i)];
                    r_entries.push((ids, r));
                    l_entries.push((ids, l));
                }
            }
        }
        let g = Integrals::new(sector, &rotation);
        let mut m = Self {
            t: Doubles::new(n, t_entries),
            r: Doubles::new(n, r_entries),
            l: Doubles::new(n, l_entries),
            r1,
            l1,
            bare: WedgeRows::new(n),
            cc: WedgeRows::new(n),
            derivative: WedgeRows::new(n),
            adjoint: WedgeRows::new(n),
            residual: Residual::new(n),
            left_pair: Field::new(),
            left_double: Field::new(),
        };
        for p in 0..n {
            for q in 0..n {
                let op = StringTerm::one(p, q, no, n);
                let f = g.f[p * n + q];
                m.residual.accumulate(op, f, &m.t);
                if op.nc == 0 {
                    let adj = StringTerm::one(q, p, no, n);
                    add(&mut m.left_pair, [adj.c[0], adj.c[1]], adj.sign * f);
                    quadratic_vertex(&mut m.cc, op, f, &m.t);
                    quadratic_vertex(&mut m.derivative, op, f, &m.r);
                    quadratic_vertex(&mut m.derivative, op, g.f_derivative(p, q), &m.t);
                }
            }
        }
        for &([p, q], m1, p1) in &g.pairs {
            for &([r, s], m2, p2) in &g.pairs {
                let parity = p1 ^ p2;
                if m1 != m2 || (parity != 0 && parity != sector.symmetry.1) {
                    continue;
                }
                let op = StringTerm::two([p, q], [r, s], no, n);
                if parity == 0 {
                    let integral = g.g(p, q, r, s);
                    m.residual.accumulate(op, integral, &m.t);
                    match op.nc {
                        3 => {
                            linear_vertex(&mut m.bare, op, v.bare(p, q, r, s));
                            linear_vertex(&mut m.cc, op, integral);
                        }
                        1 => {
                            quadratic_vertex(&mut m.cc, op, integral, &m.t);
                            quadratic_vertex(&mut m.derivative, op, integral, &m.r);
                            linear_vertex(
                                &mut m.adjoint,
                                StringTerm::two([r, s], [p, q], no, n),
                                integral,
                            );
                        }
                        0 => {
                            let adj = StringTerm::two([r, s], [p, q], no, n);
                            add(&mut m.left_double, adj.c, adj.sign * integral);
                        }
                        _ => {}
                    }
                }
                if parity == sector.symmetry.1 && (op.nc == 1 || op.nc == 3) {
                    let dg = g.derivative([p, q], [r, s]);
                    if op.nc == 1 {
                        quadratic_vertex(&mut m.derivative, op, dg, &m.t);
                    } else {
                        linear_vertex(&mut m.derivative, op, dg);
                    }
                }
            }
        }
        m.residual.finish(&m.t);
        m
    }

    pub fn project(&self, ids: [usize; 6], ground: bool, excited: bool) -> [f64; 3] {
        let (mut source, mut right, mut left) = (0., 0., 0.);
        for &(p, q, sgn) in &SPLIT_33 {
            let x = p.map(|i| ids[i]);
            let y = q.map(|i| ids[i]);
            if ground {
                source += sgn * self.bare.contract(x, &self.t.gradient, y);
            }
            if excited {
                right += sgn
                    * (self.cc.contract(x, &self.r.gradient, y)
                        + self.derivative.contract(x, &self.t.gradient, y));
                left += sgn * self.adjoint.contract(x, &self.l.gradient, y);
            }
        }
        if excited {
            for &(p, q, sgn) in &SPLIT_24 {
                let x = p.map(|i| ids[i]);
                let y = q.map(|i| ids[i]);
                right += sgn
                    * (product(&self.r1, &x, &self.residual.doubles, &y)
                        + product(&self.residual.singles, &x, &self.r.value, &y));
                left += sgn
                    * (product(&self.l1, &x, &self.left_double, &y)
                        + product(&self.left_pair, &x, &self.l.value, &y));
            }
        }
        [source, right, left]
    }
}

#[inline]
fn product<const A: usize, const B: usize>(
    a: &Field<A>,
    x: &[usize; A],
    b: &Field<B>,
    y: &[usize; B],
) -> f64 {
    a.get(x).and_then(|u| b.get(y).map(|v| u * v)).unwrap_or(0.)
}

// Exterior product shuffle tables depend only on the six external slots.
const fn splits<const A: usize, const B: usize, const N: usize>(
) -> [([usize; A], [usize; B], f64); N] {
    let mut data = [([0; A], [0; B], 0.); N];
    let mut row = 0;
    let mut mask = 0usize;
    while mask < 64 {
        if mask.count_ones() as usize == A {
            let mut i = 0;
            let (mut a, mut b) = (0, 0);
            // Sorting the left factor followed by the right factor crosses
            // each selected left index with earlier right indices.
            let mut inversions = 0;
            while i < 6 {
                if mask & (1 << i) != 0 {
                    data[row].0[a] = i;
                    inversions += b;
                    a += 1;
                } else {
                    data[row].1[b] = i;
                    b += 1;
                }
                i += 1;
            }
            data[row].2 = if inversions % 2 == 0 { 1. } else { -1. };
            row += 1;
        }
        mask += 1;
    }
    data
}
const SPLIT_33: [([usize; 3], [usize; 3], f64); 20] = splits();
const SPLIT_24: [([usize; 2], [usize; 4], f64); 15] = splits();
