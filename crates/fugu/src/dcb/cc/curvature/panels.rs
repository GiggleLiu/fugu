//! Radial axes and dense matrix panels for recoupling particle and hole tensors.
use super::{hat, Racah};
use crate::dcb::cc::tensor::{pair_norm, phase};
use crate::linalg::{frobenius_dot, matmul, matmul_tr_a, matmul_tr_b};
use colmat::Mat;
use std::collections::{BTreeMap, HashMap};

// A side of a cut contains zero, one or two radial lines of each species.
// Empty slots carry no angular momentum.
pub(super) const NONE: usize = usize::MAX;
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
pub(super) struct Pair {
    pub(super) ids: [usize; 2],
    pub(super) rank: i32,
}
impl Pair {
    pub(super) const VAC: Self = Self { ids: [NONE, NONE], rank: 0 };
    pub(super) fn single(v: usize, j2: i32) -> Self {
        Self { ids: [v, NONE], rank: j2 }
    }
}

pub(super) fn split(
    j: &[i32],
    a: usize,
    b: usize,
    rank: usize,
    take: usize,
) -> Vec<(Pair, Pair, f64)> {
    let full = Pair { ids: [a, b], rank: 2 * rank as i32 };
    match take {
        0 => vec![(Pair::VAC, full, 1.)],
        2 => vec![(full, Pair::VAC, 1.)],
        _ => {
            let u = Pair::single(a, j[a]);
            let v = Pair::single(b, j[b]);
            if a == b {
                vec![(u, v, 1. / pair_norm(a, b))]
            } else {
                vec![(u, v, 1.), (v, u, -phase(0.5 * f64::from(j[a] + j[b]) - rank as f64))]
            }
        }
    }
}

pub(super) type Block = (i32, u8);
pub(super) type Channel = (Pair, Pair);
pub(super) type Axes = BTreeMap<Block, HashMap<Channel, usize>>;
pub(super) type Panels = BTreeMap<(Block, Block), [Mat<f64>; 2]>;

pub(super) fn index(axes: &mut Axes, block: Block, channel: Channel) -> usize {
    let channels = axes.entry(block).or_default();
    let next = channels.len();
    *channels.entry(channel).or_insert(next)
}

/// Geometry and weights are independent of the driving frequency.
#[derive(Clone, Copy)]
pub(super) enum Source {
    Fixed([f64; 2]),
    Response(usize, f64),
}

pub(super) struct Scatter {
    pub(super) blocks: (Block, Block),
    pub(super) row: usize,
    pub(super) col: usize,
    pub(super) values: Source,
}

pub(super) struct Plan {
    rows: usize,
    cols: usize,
    terms: Vec<(usize, usize, usize, f64)>,
}
impl Plan {
    pub(super) fn fill(&self, input: [&[f64]; 2]) -> [Mat<f64>; 2] {
        let mut out = std::array::from_fn(|_| Mat::zeros(self.rows, self.cols));
        for &(row, col, index, weight) in &self.terms {
            for k in 0..2 {
                out[k][(row, col)] += weight * input[k][index];
            }
        }
        out
    }
}

pub(super) type Plans = BTreeMap<(Block, Block), Plan>;
#[derive(Default)]
pub(super) struct Assembly {
    pub(super) fixed: Panels,
    pub(super) response: Plans,
}

pub(super) fn assemble(entries: Vec<Scatter>, rows: &Axes, cols: &Axes) -> Assembly {
    let mut result = Assembly::default();
    for entry in entries {
        let (a, b) = entry.blocks;
        match entry.values {
            Source::Fixed(values) => {
                let matrices = result.fixed.entry((a, b)).or_insert_with(|| {
                    std::array::from_fn(|_| Mat::zeros(rows[&a].len(), cols[&b].len()))
                });
                for (matrix, v) in matrices.iter_mut().zip(values) {
                    matrix[(entry.row, entry.col)] += v;
                }
            }
            Source::Response(index, weight) => {
                let plan = result.response.entry((a, b)).or_insert_with(|| Plan {
                    rows: rows[&a].len(),
                    cols: cols[&b].len(),
                    terms: Vec::new(),
                });
                plan.terms.push((entry.row, entry.col, index, weight));
            }
        }
    }
    result
}

pub(super) struct Angular<'a> {
    pub(super) j: &'a [i32],
    pub(super) parity: &'a [u8],
}

impl Angular<'_> {
    pub(super) fn block(&self, (p, h): Channel, rank: i32) -> Block {
        let parity = p
            .ids
            .into_iter()
            .chain(h.ids)
            .filter(|&i| i != NONE)
            .fold(0, |s, i| s ^ self.parity[i]);
        (rank, parity)
    }
}

/// Each pair is split into the left and right groups of the tensor. Transform
/// ((p_l p_r)P (h_l h_r)H)K to ((p_l h_l)a (p_r h_r)b)K.
pub(super) struct Coupling {
    pub(super) p: (Pair, Pair),
    pub(super) h: (Pair, Pair),
    pub(super) jp: i32,
    pub(super) jh: i32,
    pub(super) k: i32,
}

impl Coupling {
    pub(super) fn for_each(&self, mut visit: impl FnMut(Channel, i32, Channel, i32)) {
        let (p, q) = self.p;
        let (h, t) = self.h;
        for a in ((p.rank - h.rank).abs()..=p.rank + h.rank).step_by(2) {
            let low = (q.rank - t.rank).abs().max((a - self.k).abs());
            let high = (q.rank + t.rank).min(a + self.k);
            for b in (low..=high).step_by(2) {
                visit((p, h), a, (q, t), b);
            }
        }
    }

    pub(super) fn factor(&self, a: i32, b: i32, r: &mut Racah) -> f64 {
        let (p, q) = self.p;
        let (h, t) = self.h;
        hat(self.jp)
            * hat(self.jh)
            * hat(a)
            * hat(b)
            * r.nine([p.rank, q.rank, self.jp, h.rank, t.rank, self.jh, a, b, self.k])
    }
}

pub(super) fn trace(x: &Mat<f64>, y: &Mat<f64>, l: &Mat<f64>, f: &Mat<f64>) -> f64 {
    // Either contract B and C first, or contract A and D first. With D
    // empty the first choice reduces both doubles to radial vectors.
    let (a, b, c, d) = (x.nrows(), x.ncols(), y.nrows(), f.ncols());
    if a * d * (b + c) <= b * c * (a + d) {
        frobenius_dot(&matmul(x, f), &matmul(l, y))
    } else {
        frobenius_dot(&matmul_tr_a(x, l), &matmul_tr_b(f, y))
    }
}

/// Scalar trace shared by the mixed and quadruple exchange terms.
pub(super) fn exchange_trace(d: &Mat<f64>, s: &Mat<f64>, l: &Mat<f64>, g: &Mat<f64>) -> f64 {
    if d.nrows() * s.nrows() <= d.ncols() * s.ncols() {
        frobenius_dot(&matmul_tr_b(d, g), &matmul_tr_b(l, s))
    } else {
        frobenius_dot(&matmul_tr_a(l, d), &matmul_tr_a(s, g))
    }
}
