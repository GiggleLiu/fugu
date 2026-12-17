//! In a two-particle, one-hole CSF a number-conserving one-body substitution
//! leaves two radial orbitals fixed. Each such spectator pair is one column
//! of a dense panel. The reduced radial operator is shared by all columns
//! with the same spectator angular momenta.

use super::super::super::tensor::{lift, phase};
use super::{legs, EaHamiltonian};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::j_from_kappa;
use crate::dcb::cc::tensor::triangle;
use crate::linalg::{matmul, matmul_tr_a};
use colmat::Mat;
use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Spectators {
    Particle { other: usize, hole: usize },
    Hole { a: usize, b: usize, jp: usize },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Geometry {
    Particle { other: i32, hole: i32 },
    Hole { jp: usize },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Axis {
    kappa: i32,
    jp: usize,
}

#[derive(Clone, Copy)]
struct Leg {
    index: usize,
    radial: usize,
    weight: f64,
}

type Column = Arc<[Leg]>;
type Groups = BTreeMap<Spectators, BTreeMap<Axis, Column>>;

fn groups(sector: &EaHamiltonian<'_>, local: &[usize]) -> Groups {
    let cs = sector.hbar.cs;
    let mut groups = BTreeMap::<_, BTreeMap<_, Vec<Leg>>>::new();
    for (index, p) in sector.pairs.iter().enumerate() {
        let mut add = |s, a: usize, weight| {
            let axis = Axis { kappa: cs.orbs[a].kappa, jp: p.jp };
            groups.entry(s).or_default().entry(axis).or_default().push(Leg {
                index,
                radial: local[a],
                weight,
            });
        };
        add(Spectators::Hole { a: p.a, b: p.b, jp: p.jp }, p.i, 1.);
        for (active, other, w) in legs(cs, p) {
            add(Spectators::Particle { other, hole: p.i }, active, w);
        }
    }
    groups
        .into_iter()
        .map(|(s, axes)| (s, axes.into_iter().map(|(k, v)| (k, v.into())).collect()))
        .collect()
}

struct Block {
    matrix: Mat<f64>,
    // (outgoing, incoming) orbital lists for the same radial spectators.
    columns: Vec<(Column, Column)>,
}

impl Block {
    fn new(
        cs: &CoulombSpace,
        z: &Mat<f64>,
        total: (f64, f64),
        shape: Geometry,
        rank: f64,
        bra: Axis,
        ket: Axis,
    ) -> Option<Self> {
        let (jo, ji) = (j_from_kappa(bra.kappa), j_from_kappa(ket.kappa));
        if !triangle(jo, ji, rank) {
            return None;
        }
        let (bo, ki) = total;
        let (po, pi) = (bra.jp as f64, ket.jp as f64);
        let (factor, channels) = match shape {
            Geometry::Particle { other, hole } => (
                lift(jo, ji, j_from_kappa(other), po, pi, rank)
                    * lift(po, pi, j_from_kappa(hole), bo, ki, rank),
                &cs.virt_by_kap,
            ),
            Geometry::Hole { jp } => {
                let p = jp as f64;
                // Reverse the order of particle pair and hole on each side so
                // lift() acts on the first constituent. The time-reversed hole
                // carries -(-1)^(j_o-j_i+K) and the transposed radial element.
                let swaps = phase(p + jo - bo + p + ji - ki);
                (-swaps * phase(jo - ji + rank) * lift(jo, ji, p, bo, ki, rank), &cs.core_by_kap)
            }
        };
        if factor == 0. {
            return None;
        }
        let (rows, cols) = (&channels[&bra.kappa], &channels[&ket.kappa]);
        let matrix = Mat::from_fn(rows.len(), cols.len(), |r, c| {
            let v = match shape {
                Geometry::Particle { .. } => z[(rows[r], cols[c])],
                Geometry::Hole { .. } => z[(cols[c], rows[r])],
            };
            factor * v
        });
        if matrix.norm_max() == 0. {
            return None;
        }
        Some(Self { matrix, columns: Vec::new() })
    }

    fn apply(&self, x: &[f64], y: &mut [f64], transpose: bool) {
        let rows = if transpose { self.matrix.nrows() } else { self.matrix.ncols() };
        for columns in self.columns.chunks(64) {
            let mut input = Mat::<f64>::zeros(rows, columns.len());
            for (c, (bra, ket)) in columns.iter().enumerate() {
                for leg in (if transpose { bra } else { ket }).iter() {
                    input[(leg.radial, c)] += leg.weight * x[leg.index];
                }
            }
            let output = if transpose {
                matmul_tr_a(&self.matrix, &input)
            } else {
                matmul(&self.matrix, &input)
            };
            for (c, (bra, ket)) in columns.iter().enumerate() {
                for leg in (if transpose { ket } else { bra }).iter() {
                    y[leg.index] += leg.weight * output[(leg.radial, c)];
                }
            }
        }
    }
}

#[derive(Default)]
pub(super) struct PairBlocks(Vec<Block>);

impl PairBlocks {
    pub(super) fn new(
        bra: &EaHamiltonian<'_>,
        ket: &EaHamiltonian<'_>,
        rank: f64,
        z: &Mat<f64>,
    ) -> Self {
        let cs = bra.hbar.cs;
        let js = (j_from_kappa(bra.kappa), j_from_kappa(ket.kappa));
        let mut local = vec![0; cs.orbs.len()];
        for ids in cs.core_by_kap.values().chain(cs.virt_by_kap.values()) {
            for (i, &a) in ids.iter().enumerate() {
                local[a] = i;
            }
        }
        let incoming = groups(ket, &local);
        let mut blocks = BTreeMap::new();
        for (s, aa) in groups(bra, &local) {
            let Some(bb) = incoming.get(&s) else { continue };
            let geometry = match s {
                Spectators::Hole { jp, .. } => Geometry::Hole { jp },
                Spectators::Particle { other, hole } => Geometry::Particle {
                    other: cs.orbs[other].kappa.abs(),
                    hole: cs.orbs[hole].kappa.abs(),
                },
            };
            for (a, left) in aa {
                for (&b, right) in bb {
                    let block = blocks
                        .entry((geometry, a, b))
                        .or_insert_with(|| Block::new(cs, z, js, geometry, rank, a, b));
                    if let Some(block) = block {
                        block.columns.push((left.clone(), right.clone()));
                    }
                }
            }
        }
        Self(blocks.into_values().flatten().collect())
    }

    pub(super) fn apply(&self, x: &[f64], y: &mut [f64], transpose: bool) {
        for block in &self.0 {
            block.apply(x, y, transpose);
        }
    }
}
