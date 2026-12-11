//! Factor ⟨Λ₂ ∧ g | X₂ ∧ Y₂⟩ by grouping the lines that run from each
//! response tensor into Λ₂. Four connected exchange patterns survive parity.

use super::{hat, sign_twice, Racah, Sector};
use crate::dcb::cc::basis::Double;
use crate::dcb::cc::tensor::{pair_norm, phase};
use crate::linalg::{matmul_tr_a, matmul_tr_b};
use colmat::Mat;
use std::collections::{BTreeMap, HashMap};

// A side of a cut contains zero, one or two radial lines of each species.
// Empty slots carry no angular momentum.
const NONE: usize = usize::MAX;
#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq)]
struct Pair {
    ids: [usize; 2],
    rank: i32,
}
impl Pair {
    const VAC: Self = Self { ids: [NONE, NONE], rank: 0 };
    fn single(v: usize, j2: i32) -> Self {
        Self { ids: [v, NONE], rank: j2 }
    }
}

fn split(j: &[i32], a: usize, b: usize, rank: usize, take: usize) -> Vec<(Pair, Pair, f64)> {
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

#[derive(Clone, Copy, Hash, Eq, PartialEq)]
struct Channel {
    p: Pair,
    h: Pair,
}
type Block = (i32, u8);
struct Axes {
    blocks: BTreeMap<Block, HashMap<Channel, usize>>,
}

impl Axes {
    fn index(&mut self, key: Block, c: Channel) -> usize {
        let b = self.blocks.entry(key).or_default();
        let next = b.len();
        *b.entry(c).or_insert(next)
    }
    fn len(&self, key: Block) -> usize {
        self.blocks[&key].len()
    }
}

#[derive(Default, Clone, Copy)]
struct Values {
    x: f64,
    y: f64,
    l: f64,
    g: f64,
}

struct Panels {
    x: Mat<f64>,
    y: Mat<f64>,
    l: Mat<f64>,
    g: Mat<f64>,
}
struct Scatter {
    key: (Block, Block),
    row: usize,
    col: usize,
    v: Values,
}

fn dot(a: &Mat<f64>, b: &Mat<f64>) -> f64 {
    (0..a.ncols())
        .map(|j| {
            crate::linalg::mat_col_as_slice(a, j)
                .iter()
                .zip(crate::linalg::mat_col_as_slice(b, j))
                .map(|(x, y)| x * y)
                .sum::<f64>()
        })
        .sum()
}

fn contraction(
    even: &Sector<'_>,
    entries: &[(Double, usize, Values)],
    nh: usize,
    np: usize,
    r: &mut Racah,
) -> f64 {
    let cs = even.space();
    let j: Vec<_> = cs.orbs.iter().map(|o| (2. * o.j) as i32).collect();
    let parity = |p: Pair| {
        p.ids.iter().filter(|&&i| i != NONE).fold(0u8, |acc, &i| acc ^ (cs.orbs[i].l % 2) as u8)
    };
    let mut rows = Axes { blocks: BTreeMap::new() };
    let mut cols = Axes { blocks: BTreeMap::new() };
    let mut scat = Vec::new();
    for &(d, k, v) in entries {
        let pp = split(&j, d.a, d.b, d.jp, np);
        let hh = split(&j, d.i, d.j, d.jh, nh);
        for &(pa, pb, sp) in &pp {
            for &(ha, hb, sh) in &hh {
                let (pi, pj) = (parity(pa) ^ parity(ha), parity(pb) ^ parity(hb));
                for a in ((pa.rank - ha.rank).abs()..=pa.rank + ha.rank).step_by(2) {
                    let bmin = (pb.rank - hb.rank).abs().max((a - 2 * k as i32).abs());
                    let bmax = (pb.rank + hb.rank).min(a + 2 * k as i32);
                    for b in (bmin..=bmax).step_by(2) {
                        let factor = sp
                            * sh
                            * hat(a)
                            * hat(b)
                            * hat(2 * d.jp as i32)
                            * hat(2 * d.jh as i32)
                            * r.nine([
                                pa.rank,
                                pb.rank,
                                2 * d.jp as i32,
                                ha.rank,
                                hb.rank,
                                2 * d.jh as i32,
                                a,
                                b,
                                2 * k as i32,
                            ]);
                        if factor == 0. {
                            continue;
                        }
                        let (row, col) = ((a, pi), (b, pj));
                        let i = rows.index(row, Channel { p: pa, h: ha });
                        let m = cols.index(col, Channel { p: pb, h: hb });
                        scat.push(Scatter {
                            key: (row, col),
                            row: i,
                            col: m,
                            v: Values {
                                x: factor * v.x,
                                y: factor * v.y,
                                l: factor * v.l,
                                g: factor * v.g,
                            },
                        });
                    }
                }
            }
        }
    }
    let mut panels = BTreeMap::new();
    for e in scat {
        let b = panels.entry(e.key).or_insert_with(|| {
            let n = rows.len(e.key.0);
            let m = cols.len(e.key.1);
            Panels {
                x: Mat::zeros(n, m),
                y: Mat::zeros(n, m),
                l: Mat::zeros(n, m),
                g: Mat::zeros(n, m),
            }
        });
        let i = (e.row, e.col);
        b.x[i] += e.v.x;
        b.y[i] += e.v.y;
        b.l[i] += e.v.l;
        b.g[i] += e.v.g;
    }

    let mut total = 0.;
    for (&(a, b), x) in &panels {
        if a.1 == b.1 {
            continue;
        }
        let (Some(y), Some(l), Some(g)) =
            (panels.get(&(b, a)), panels.get(&(a, a)), panels.get(&(b, b)))
        else {
            continue;
        };
        // Orthogonality of the two rank-one tensors leaves this scalar
        // angular trace, including time reversal on the two scalar panels.
        let angular = sign_twice(a.0 - b.0) / (hat(a.0) * hat(b.0));
        let value = if x.x.nrows() * y.y.nrows() <= x.x.ncols() * y.y.ncols() {
            dot(&matmul_tr_b(&x.x, &g.g), &matmul_tr_b(&l.l, &y.y))
                + dot(&matmul_tr_b(&x.y, &g.g), &matmul_tr_b(&l.l, &y.x))
        } else {
            dot(&matmul_tr_a(&l.l, &x.x), &matmul_tr_a(&y.y, &g.g))
                + dot(&matmul_tr_a(&l.l, &x.y), &matmul_tr_a(&y.x, &g.g))
        };
        total += 0.5 * angular * value;
    }
    total
}

pub(super) fn evaluate(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    x: &[f64],
    y: &[f64],
    r: &mut Racah,
) -> f64 {
    let mut entries = Vec::new();
    let b = &even.basis;
    for (&d, &l) in b.doubles.iter().zip(&lambda[b.singles.len()..]) {
        let g = hat(2 * d.jp as i32) * even.hbar.ladders.oovv(d.jp, d.i, d.j, d.a, d.b);
        if g != 0. || l != 0. {
            entries.push((d, 0, Values { l, g, ..Default::default() }));
        }
    }
    let b = &odd.basis;
    let offset = b.singles.len();
    for (&d, (&x, &y)) in b.doubles.iter().zip(x[offset..].iter().zip(&y[offset..])) {
        if x != 0. || y != 0. {
            entries.push((d, 1, Values { x, y, ..Default::default() }));
        }
    }
    [(1, 0, -2.0), (0, 1, -2.0), (2, 0, 2.0), (1, 1, 1.0)]
        .into_iter()
        .map(|(h, p, w)| w * contraction(even, &entries, h, p, r))
        .sum()
}
