//! Induced three-body terms reduced to one particle or hole tensor.
//! With B(U) the action of a normalized one-body tensor on scalar doubles U,
//! the doubles block is -B(T) B(V)^T on each species of line.

use super::basis::Basis;
use super::hbar::RadialHBar;
use super::tensor::{hat, lift, pair_norm, phase};
use crate::linalg::{matmul_tr_a, matmul_tr_b};
use colmat::Mat;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Line {
    Particle,
    Hole,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Row {
    spectator: usize,
    left: usize,
    right: usize,
    scalar_rank: usize,
}

struct Entry {
    d: usize,
    a: usize,
    weight: f64,
}
struct TraceBlock {
    line: Line,
    out: Vec<usize>,
    input: Vec<usize>,
    entries: Vec<Vec<Entry>>,
    t: Mat<f64>,
    g: Mat<f64>,
}

impl TraceBlock {
    fn pack(&self, x: &[f64]) -> Mat<f64> {
        let mut s = Mat::zeros(self.t.nrows(), self.out.len());
        for (r, row) in self.entries.iter().enumerate() {
            for e in row {
                s[(r, e.a)] += e.weight * x[e.d];
            }
        }
        s
    }
    fn scatter(&self, z: &Mat<f64>, y: &mut [f64]) {
        for (r, row) in self.entries.iter().enumerate() {
            for e in row {
                y[e.d] += e.weight * z[(r, e.a)];
            }
        }
    }
}

pub(super) struct TracePlan {
    blocks: Vec<TraceBlock>,
    nv: usize,
    nc: usize,
}

impl TracePlan {
    pub(super) fn new(h: &RadialHBar<'_>, basis: &Basis) -> Self {
        let cs = h.cs;
        let k = basis.k as f64;
        let mut blocks = BTreeMap::<(Line, i32, i32), BTreeMap<Row, Vec<Entry>>>::new();
        let mut angular = HashMap::new();
        let mut positions = vec![0; cs.orbs.len()];
        for group in cs.virt_by_kap.values().chain(cs.core_by_kap.values()) {
            for (pos, &id) in group.iter().enumerate() {
                positions[id] = pos;
            }
        }
        for (idx, d) in basis.doubles.iter().enumerate() {
            for (line, p, q, u, v, rank, scalar, order) in [
                (Line::Particle, d.a, d.b, d.i, d.j, d.jp, d.jh, 1.),
                (Line::Hole, d.i, d.j, d.a, d.b, d.jh, d.jp, phase((d.jp + d.jh) as f64 - k)),
            ] {
                let channels =
                    if line == Line::Particle { &cs.virt_by_kap } else { &cs.core_by_kap };
                let out_norm = pair_norm(p, q);
                let swap = -phase(cs.orbs[p].j + cs.orbs[q].j - rank as f64);
                for (a, b, exchange) in [(p, q, 1.), (q, p, swap)] {
                    for (&ke, group) in channels {
                        let oe = &cs.orbs[group[0]];
                        let oa = &cs.orbs[a];
                        let ob = &cs.orbs[b];
                        if (oa.l + oe.l) % 2 != usize::from(basis.parity)
                            || (oa.j - oe.j).abs() > k
                            || oa.j + oe.j < k
                            || (ob.j - oe.j).abs() > scalar as f64
                            || ob.j + oe.j < scalar as f64
                        {
                            continue;
                        }
                        let key = ([oa.j, ob.j, oe.j].map(|v| (v * 2.) as usize), rank, scalar);
                        let w = *angular.entry(key).or_insert_with(|| {
                            let s = scalar as f64;
                            let r = rank as f64;
                            // <K,0|U(K,0)|0> cancels the reduced matrix element
                            // hat(K) of the normalized one-body unit tensor.
                            lift(oa.j, oe.j, ob.j, r, s, k) * lift(r, s, s, k, 0., k)
                        });
                        if w == 0. {
                            continue;
                        }
                        let key = Row { spectator: b, left: u, right: v, scalar_rank: scalar };
                        blocks
                            .entry((line, oa.kappa, ke))
                            .or_default()
                            .entry(key)
                            .or_default()
                            .push(Entry {
                                d: idx,
                                a: positions[a],
                                weight: out_norm * order * exchange * w,
                            });
                    }
                }
            }
        }
        let blocks = blocks
            .into_iter()
            .map(|((line, ka, ke), rows)| {
                let channels =
                    if line == Line::Particle { &cs.virt_by_kap } else { &cs.core_by_kap };
                let (keys, entries): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
                let initial = &channels[&ke];
                let matrix = |amplitude| {
                    Mat::from_fn(keys.len(), initial.len(), |r, c| {
                        let Row { spectator: b, left, right, scalar_rank: s } = keys[r];
                        let e = initial[c];
                        let (a, bp, i, j) = if line == Line::Particle {
                            (e, b, left, right)
                        } else {
                            (left, right, e, b)
                        };
                        let value = if amplitude {
                            h.ladders.t2(s, a, bp, i, j)
                        } else {
                            h.ladders.oovv(s, i, j, a, bp)
                        };
                        hat(s as f64) * value / pair_norm(e, b)
                    })
                };
                TraceBlock {
                    line,
                    out: channels[&ka].iter().map(|&a| h.pos[a]).collect(),
                    input: initial.iter().map(|&e| h.pos[e]).collect(),
                    t: matrix(true),
                    g: matrix(false),
                    entries,
                }
            })
            .collect();
        Self { blocks, nv: cs.virt_indices.len(), nc: cs.core_indices.len() }
    }
    pub(super) fn apply(&self, x: &[f64], y: &mut [f64], transpose: bool) {
        // Different spectator rows within a given kappa pair contribute
        // coherently to the same residual density.
        for b in &self.blocks {
            let (left, right) = if transpose { (&b.t, &b.g) } else { (&b.g, &b.t) };
            let z = matmul_tr_a(&b.pack(x), left);
            let mut image = matmul_tr_b(right, &z);
            for j in 0..image.ncols() {
                for i in 0..image.nrows() {
                    image[(i, j)] = -image[(i, j)];
                }
            }
            b.scatter(&image, y);
        }
    }

    pub(super) fn add_from_one_body(&self, particle: &Mat<f64>, hole: &Mat<f64>, y: &mut [f64]) {
        for b in &self.blocks {
            let z = if b.line == Line::Particle { particle } else { hole };
            let z = Mat::from_fn(b.out.len(), b.input.len(), |a, e| z[(b.out[a], b.input[e])]);
            b.scatter(&matmul_tr_b(&b.t, &z), y);
        }
    }
    pub(super) fn one_body_adjoint(&self, y: &[f64]) -> (Mat<f64>, Mat<f64>) {
        let mut particle = Mat::zeros(self.nv, self.nv);
        let mut hole = Mat::zeros(self.nc, self.nc);
        for b in &self.blocks {
            let z = if b.line == Line::Particle { &mut particle } else { &mut hole };
            let block = matmul_tr_a(&b.pack(y), &b.t);
            for (a, &p) in b.out.iter().enumerate() {
                for (e, &q) in b.input.iter().enumerate() {
                    z[(p, q)] += block[(a, e)];
                }
            }
        }
        (particle, hole)
    }
}
