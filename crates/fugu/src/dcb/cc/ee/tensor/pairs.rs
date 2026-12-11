//! Spectator-grouped one-body substitutions on two-particle, two-hole tensors.

use super::super::super::{
    basis::Basis,
    dipole::legs,
    tensor::{lift, phase, triangle},
};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::j_from_kappa;
use crate::linalg::{matmul, matmul_tr_a, matmul_tr_b};
use colmat::Mat;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Copy, Ord, PartialOrd, Eq, PartialEq)]
enum Spectators {
    Particle { other: usize, i: usize, j: usize, jh: usize },
    Hole { other: usize, a: usize, b: usize, jp: usize },
}

#[derive(Clone, Copy, Ord, PartialOrd, Eq, PartialEq)]
struct Geometry {
    particle: bool,
    other: i32,
    fixed: usize,
}

#[derive(Clone, Copy, Ord, PartialOrd, Eq, PartialEq)]
struct Axis {
    kappa: i32,
    pair: usize,
}

#[derive(Clone, Copy)]
struct Leg {
    index: usize,
    radial: usize,
    weight: f64,
}

type Column = Arc<[Leg]>;
type Groups = BTreeMap<Spectators, BTreeMap<Axis, Column>>;
type Columns = [(Column, Column)];

fn groups(cs: &CoulombSpace, basis: &Basis, local: &[usize]) -> Groups {
    let mut groups = BTreeMap::<_, BTreeMap<_, Vec<Leg>>>::new();
    for (index, d) in basis.doubles.iter().enumerate() {
        let mut add = |s, active: usize, pair, weight| {
            let axis = Axis { kappa: cs.orbs[active].kappa, pair };
            groups.entry(s).or_default().entry(axis).or_default().push(Leg {
                index,
                radial: local[active],
                weight,
            });
        };
        for (a, other, w) in legs(cs, d.a, d.b, d.jp) {
            add(Spectators::Particle { other, i: d.i, j: d.j, jh: d.jh }, a, d.jp, w);
        }
        for (i, other, w) in legs(cs, d.i, d.j, d.jh) {
            add(Spectators::Hole { other, a: d.a, b: d.b, jp: d.jp }, i, d.jh, w);
        }
    }
    groups
        .into_iter()
        .map(|(s, axes)| (s, axes.into_iter().map(|(axis, v)| (axis, v.into())).collect()))
        .collect()
}

/// One radial kernel shared by all columns with these spectator angular momenta.
pub(super) struct PairBlock {
    particle: bool,
    rows: Vec<usize>,
    cols: Vec<usize>,
    factor: f64,
    columns: Vec<(Column, Column)>,
}

impl PairBlock {
    fn new(
        cs: &CoulombSpace,
        total: (usize, usize),
        rank: f64,
        geometry: Geometry,
        bra: Axis,
        ket: Axis,
    ) -> Option<Self> {
        let (a, b) = (j_from_kappa(bra.kappa), j_from_kappa(ket.kappa));
        let (po, pi) = (bra.pair as f64, ket.pair as f64);
        let (jo, ji) = (total.0 as f64, total.1 as f64);
        if !triangle(a, b, rank) || !triangle(po, pi, rank) {
            return None;
        }
        let fixed = geometry.fixed as f64;
        let factor = lift(a, b, j_from_kappa(geometry.other), po, pi, rank)
            * lift(po, pi, fixed, jo, ji, rank);
        if factor == 0. {
            return None;
        }
        let (channels, factor) = if geometry.particle {
            (&cs.virt_by_kap, factor)
        } else {
            // Time reversal on the active hole and exchange of the coupled
            // particle and hole pairs so that the active pair is first.
            (&cs.core_by_kap, -factor * phase(a - b + rank + po + pi - jo - ji))
        };
        Some(Self {
            particle: geometry.particle,
            rows: channels[&bra.kappa].clone(),
            cols: channels[&ket.kappa].clone(),
            factor,
            columns: Vec::new(),
        })
    }

    pub(super) fn build(cs: &CoulombSpace, bra: &Basis, ket: &Basis, rank: usize) -> Vec<Self> {
        let mut local = vec![0; cs.orbs.len()];
        for ids in cs.core_by_kap.values().chain(cs.virt_by_kap.values()) {
            for (n, &p) in ids.iter().enumerate() {
                local[p] = n;
            }
        }
        let incoming = groups(cs, ket, &local);
        let mut blocks = BTreeMap::new();
        for (spectators, left) in groups(cs, bra, &local) {
            let Some(right) = incoming.get(&spectators) else { continue };
            let (particle, other, fixed) = match spectators {
                Spectators::Particle { other, jh, .. } => (true, other, jh),
                Spectators::Hole { other, jp, .. } => (false, other, jp),
            };
            let geom = Geometry { particle, other: cs.orbs[other].kappa.abs(), fixed };
            for (a, out) in left {
                for (&b, input) in right {
                    let block = blocks
                        .entry((geom, a, b))
                        .or_insert_with(|| Self::new(cs, (bra.k, ket.k), rank as f64, geom, a, b));
                    if let Some(block) = block {
                        block.columns.push((out.clone(), input.clone()));
                    }
                }
            }
        }
        blocks.into_values().flatten().collect()
    }

    // Hole kernels use the transpose of the orbital matrix. A pair of field
    // matrices keeps the independently coupled particle and hole terms apart.
    fn orbitals(&self, row: usize, col: usize) -> (usize, usize) {
        let (a, b) = (self.rows[row], self.cols[col]);
        if self.particle {
            (a, b)
        } else {
            (b, a)
        }
    }

    pub(super) fn kernel(&self, z: &Mat<f64>) -> Mat<f64> {
        Mat::from_fn(self.rows.len(), self.cols.len(), |r, c| self.factor * z[self.orbitals(r, c)])
    }

    pub(super) fn apply(&self, kernel: &Mat<f64>, x: &[f64], y: &mut [f64], transpose: bool) {
        for cols in self.columns.chunks(64) {
            let input = gather(
                cols,
                x,
                if transpose { self.rows.len() } else { self.cols.len() },
                !transpose,
            );
            let output =
                if transpose { matmul_tr_a(kernel, &input) } else { matmul(kernel, &input) };
            scatter(cols, &output, y, transpose);
        }
    }

    pub(super) fn drive(&self, fields: &[Mat<f64>; 2], t: &[f64], y: &mut [f64]) {
        let kernel = self.kernel(&fields[usize::from(self.particle)]);
        self.apply(&kernel, t, y, false);
    }

    pub(super) fn drive_transpose(&self, x: &[f64], t: &[f64], fields: &mut [Mat<f64>; 2]) {
        let field = &mut fields[usize::from(self.particle)];
        for cols in self.columns.chunks(64) {
            let left = gather(cols, x, self.rows.len(), false);
            let right = gather(cols, t, self.cols.len(), true);
            let kernel = matmul_tr_b(&left, &right);
            for col in 0..self.cols.len() {
                for row in 0..self.rows.len() {
                    field[self.orbitals(row, col)] += self.factor * kernel[(row, col)];
                }
            }
        }
    }
}

fn gather(cols: &Columns, x: &[f64], rows: usize, ket: bool) -> Mat<f64> {
    let mut panel = Mat::<f64>::zeros(rows, cols.len());
    for (c, (left, right)) in cols.iter().enumerate() {
        for leg in (if ket { right } else { left }).iter() {
            panel[(leg.radial, c)] += leg.weight * x[leg.index];
        }
    }
    panel
}

fn scatter(cols: &Columns, panel: &Mat<f64>, y: &mut [f64], ket: bool) {
    for (c, (left, right)) in cols.iter().enumerate() {
        for leg in (if ket { right } else { left }).iter() {
            y[leg.index] += leg.weight * panel[(leg.radial, c)];
        }
    }
}
