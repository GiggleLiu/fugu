//! Overlaps of antisymmetrized products of radial tensors. Removing a leaf
//! changes the coupling order by a Racah transform. Repeated orbital labels
//! contribute all allowed exchanges, including their fermion signs.

use super::super::tensor::phase;
use crate::angular::wigner6j;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone)]
pub(super) struct Tensor(Rc<Node>);

struct Node {
    rank: i32,
    size: usize,
    kind: Kind,
}

enum Kind {
    Vacuum,
    Orbital(usize),
    Coupled(Tensor, Tensor),
}

impl Tensor {
    pub fn vacuum() -> Self {
        Self(Rc::new(Node { rank: 0, size: 0, kind: Kind::Vacuum }))
    }

    pub fn orbital(p: usize, j: f64) -> Self {
        Self(Rc::new(Node { rank: (2. * j) as i32, size: 1, kind: Kind::Orbital(p) }))
    }

    pub fn couple(&self, other: &Self, rank: i32) -> Self {
        debug_assert!(triangle(self.rank(), other.rank(), rank));
        if self.size() == 0 {
            return other.clone();
        }
        if other.size() == 0 {
            return self.clone();
        }
        Self(Rc::new(Node {
            rank,
            size: self.size() + other.size(),
            kind: Kind::Coupled(self.clone(), other.clone()),
        }))
    }
    pub fn rank(&self) -> i32 {
        self.0.rank
    }
    pub fn size(&self) -> usize {
        self.0.size
    }
    pub fn orbitals(&self, ids: &mut Vec<usize>) {
        match &self.0.kind {
            Kind::Vacuum => (),
            Kind::Orbital(p) => ids.push(*p),
            Kind::Coupled(a, b) => {
                a.orbitals(ids);
                b.orbitals(ids);
            }
        }
    }
    fn angular_key(&self, ids: &[usize], key: &mut Vec<u16>) {
        match &self.0.kind {
            Kind::Vacuum => key.push(0),
            Kind::Orbital(p) => {
                key.push(1 + self.rank() as u16 * 8 + ids.partition_point(|v| v < p) as u16);
            }
            Kind::Coupled(a, b) => {
                key.push(0x8000 | self.rank() as u16);
                a.angular_key(ids, key);
                b.angular_key(ids, key);
            }
        }
    }

    pub fn admissible(&self, ids: &[usize]) -> bool {
        match &self.0.kind {
            Kind::Vacuum => true,
            Kind::Orbital(p) => {
                (ids.partition_point(|v| v <= p) - ids.partition_point(|v| v < p))
                    <= (self.rank() + 1) as usize
            }
            Kind::Coupled(a, b) => a.admissible(ids) && b.admissible(ids),
        }
    }

    /// Replace a constituent by a tensor of the same angular momentum.
    pub fn substitute(&self, p: usize, by: &Self, out: &mut Vec<Self>) {
        match &self.0.kind {
            Kind::Orbital(q) if *q == p => out.push(by.clone()),
            Kind::Coupled(a, b) => {
                let mut part = Vec::new();
                a.substitute(p, by, &mut part);
                out.extend(part.drain(..).map(|x| x.couple(b, self.rank())));
                b.substitute(p, by, &mut part);
                out.extend(part.into_iter().map(|x| a.couple(&x, self.rank())));
            }
            _ => (),
        }
    }
}

fn triangle(a: i32, b: i32, c: i32) -> bool {
    (a - b).abs() <= c && c <= a + b && (a + b + c) % 2 == 0
}

#[derive(Default)]
pub(super) struct Overlaps {
    rotations: HashMap<[i32; 6], f64>,
    products: HashMap<Vec<u16>, f64>,
}

impl Overlaps {
    // <((ab)e c)J | (a (bc)f)J>. Ranks in doubled units.
    fn rotate(&mut self, a: i32, b: i32, c: i32, j: i32, e: i32, f: i32) -> f64 {
        *self.rotations.entry([a, b, c, j, e, f]).or_insert_with(|| {
            let [a, b, c, j, e, f] = [a, b, c, j, e, f].map(|v| 0.5 * f64::from(v));
            phase(a + b + c + j)
                * ((2. * e + 1.) * (2. * f + 1.)).sqrt()
                * wigner6j(a, b, e, c, j, f)
        })
    }

    // Strip the bra's leading tensor and return the residual ket. Coupling
    // the stripped tensor and residual in that order gives the original rank.
    fn strip(&mut self, bra: &Tensor, ket: &Tensor) -> Vec<(Tensor, f64)> {
        if bra.size() > ket.size() {
            return Vec::new();
        }
        match (&bra.0.kind, &ket.0.kind) {
            (Kind::Vacuum, _) => vec![(ket.clone(), 1.)],
            (Kind::Orbital(p), Kind::Orbital(q)) if p == q => vec![(Tensor::vacuum(), 1.)],
            (Kind::Orbital(_), Kind::Coupled(a, b)) => {
                let mut out = Vec::new();
                let exchange = phase(
                    0.5 * f64::from(a.rank() + b.rank() - ket.rank())
                        + (a.size() * b.size()) as f64,
                );
                for (first, second, sign) in [(a, b, 1.), (b, a, exchange)] {
                    for (residual, weight) in self.strip(bra, first) {
                        let low = (residual.rank() - second.rank())
                            .abs()
                            .max((ket.rank() - bra.rank()).abs());
                        let high = (residual.rank() + second.rank()).min(ket.rank() + bra.rank());
                        for r in (low..=high).step_by(2) {
                            let f = self.rotate(
                                bra.rank(),
                                residual.rank(),
                                second.rank(),
                                ket.rank(),
                                first.rank(),
                                r,
                            );
                            if f != 0. {
                                out.push((residual.couple(second, r), sign * weight * f));
                            }
                        }
                    }
                }
                out
            }
            (Kind::Coupled(a, b), _) => {
                let mut out = Vec::new();
                for (tail, w) in self.strip(a, ket) {
                    for (residual, v) in self.strip(b, &tail) {
                        if triangle(bra.rank(), residual.rank(), ket.rank()) {
                            let f = self.rotate(
                                a.rank(),
                                b.rank(),
                                residual.rank(),
                                ket.rank(),
                                bra.rank(),
                                tail.rank(),
                            );
                            if f != 0. {
                                out.push((residual, w * v * f));
                            }
                        }
                    }
                }
                out
            }
            _ => Vec::new(),
        }
    }

    pub fn dot(&mut self, bra: &Tensor, ket: &Tensor, ids: &[usize]) -> f64 {
        if bra.size() != ket.size() || bra.rank() != ket.rank() {
            return 0.;
        }
        let mut key = Vec::with_capacity(4 * ids.len());
        bra.angular_key(ids, &mut key);
        ket.angular_key(ids, &mut key);
        if let Some(v) = self.products.get(&key) {
            return *v;
        }
        let v = self.strip(bra, ket).into_iter().map(|(_, w)| w).sum();
        self.products.insert(key, v);
        v
    }
}
