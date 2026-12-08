//! Factor the induced three-body action through particle and hole density
//! matrices. For the particle trace, a column of X contains R(ij,ab) at fixed
//! a and runs over spectator triples (i<j,b). The hole trace instead keeps i
//! and runs over (a<b,j). Both obey Z = −XᵀG + B₁R₁ and Y = TZᵀ.
//! Magnetic projection and parity partition each product into rectangles.

use super::folded::Folded;
use super::integrals::SpinIntegrals;
use super::{EeAction, Excitation};
use crate::linalg::{matmul, matmul_tr_a, matmul_tr_b};
use colmat::Mat;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
enum Line {
    Particle,
    Hole,
}

struct ScalarBlock {
    // Each column is an active orbital. Rows run over spectator triples.
    g: Mat<f64>,
    t: Mat<f64>,
}

pub(super) struct TraceSpace {
    line: Line,
    no: usize,
    nv: usize,
    scalar: Vec<ScalarBlock>,
    // Single spin orbitals partitioned by (m,parity).
    classes: Vec<Vec<usize>>,
    orbital_slot: Vec<(usize, usize)>,
    // Map a spectator triple to its scalar block and row.
    spectator_slot: Vec<(usize, usize)>,
}

fn pair(a: usize, b: usize) -> usize {
    b * (b - 1) / 2 + a
}

impl TraceSpace {
    pub(super) fn new(v: &SpinIntegrals<'_>, folded: &Folded, particles: bool) -> Self {
        let (start, count, like, other) =
            if particles { (v.no, v.nv, v.no, v.nv) } else { (0, v.no, v.nv, v.no) };
        let (pair_offset, third_offset) = if particles { (0, v.no) } else { (v.no, 0) };
        let line = if particles { Line::Particle } else { Line::Hole };
        let sym = |p: usize| {
            let o = v.spins[p];
            (o.m2, v.cs.orbs[o.orb].l % 2)
        };
        let mut by_sym = BTreeMap::new();
        let mut classes: Vec<Vec<usize>> = Vec::new();
        let mut orbital_slot = Vec::new();
        for a in 0..count {
            let c = *by_sym.entry(sym(start + a)).or_insert_with(|| {
                classes.push(Vec::new());
                classes.len() - 1
            });
            orbital_slot.push((c, classes[c].len()));
            classes[c].push(a);
        }
        let mut spectators = vec![Vec::new(); classes.len()];
        let mut spectator_slot = vec![(usize::MAX, 0); like * (like - 1) / 2 * other];
        for j in 0..like {
            for i in 0..j {
                let (mi, pi) = sym(pair_offset + i);
                let (mj, pj) = sym(pair_offset + j);
                for b in 0..other {
                    let (mb, pb) = sym(third_offset + b);
                    if let Some(&c) = by_sym.get(&(mi + mj - mb, pi ^ pj ^ pb)) {
                        spectator_slot[pair(i, j) * other + b] = (c, spectators[c].len());
                        spectators[c].push((i, j, b));
                    }
                }
            }
        }
        let scalar = classes
            .iter()
            .zip(spectators)
            .map(|(orbitals, triples)| {
                let mut g = Mat::zeros(triples.len(), orbitals.len());
                let mut t = Mat::zeros(triples.len(), orbitals.len());
                for (col, &e) in orbitals.iter().enumerate() {
                    for (row, &(i, j, b)) in triples.iter().enumerate() {
                        let (i, j, a, b) = if particles { (i, j, e, b) } else { (e, b, i, j) };
                        g[(row, col)] = folded.get(0, i, j, a, b);
                        t[(row, col)] = folded.get(1, i, j, a, b);
                    }
                }
                ScalarBlock { g, t }
            })
            .collect();
        Self { line, no: v.no, nv: v.nv, scalar, classes, orbital_slot, spectator_slot }
    }

    pub(super) fn plan(&self, dets: &[Excitation], op: &EeAction<'_>) -> TracePlan {
        let mut blocks = BTreeMap::new();
        let mut singles = Vec::new();
        for (index, &d) in dets.iter().enumerate() {
            let Excitation::Double { i, j, a, b } = d else {
                if let Excitation::Single { i, a } = d {
                    singles.push((index, i, a));
                }
                continue;
            };
            let mut add = |active: usize, spec: usize, sign: isize| {
                let (c, row) = self.spectator_slot[spec];
                if c == usize::MAX {
                    return;
                }
                let (u, col) = self.orbital_slot[active];
                let rows = self.scalar[c].g.nrows();
                let entries = blocks
                    .entry((c, u))
                    .or_insert_with(|| vec![0_isize; rows * self.classes[u].len()]);
                entries[col * rows + row] = sign * ((index + 1) as isize);
            };
            match self.line {
                Line::Particle => {
                    let k = pair(i, j) * self.nv;
                    add(a, k + b, 1);
                    add(b, k + a, -1);
                }
                Line::Hole => {
                    let k = pair(a, b) * self.no;
                    add(i, k + j, 1);
                    add(j, k + i, -1);
                }
            }
        }
        let blocks = blocks
            .into_iter()
            .map(|((c, u), packing)| {
                let active = &self.classes[u];
                let scalar = &self.classes[c];
                // B1 couples the singles to the same one-body intermediate.
                let b1 = Mat::from_fn(active.len() * scalar.len(), singles.len(), |row, s| {
                    let a = active[row % active.len()];
                    let e = scalar[row / active.len()];
                    let (_, i, b) = singles[s];
                    match self.line {
                        Line::Particle => {
                            op.element(i, self.no + a, self.no + b, self.no + e, |w| &w.ov_vv)
                        }
                        Line::Hole => op.element(i, e, a, self.no + b, |w| &w.hh_ov),
                    }
                });
                PackedBlock { c, packing, b1 }
            })
            .collect();
        TracePlan { blocks, singles: singles.into_iter().map(|s| s.0).collect() }
    }

    pub(super) fn apply(&self, plan: &TracePlan, x: &[f64], y: &mut [f64], transpose: bool) {
        let r1 = Mat::from_fn(plan.singles.len(), 1, |i, _| x[plan.singles[i]]);
        for block in &plan.blocks {
            let scalar = &self.scalar[block.c];
            let rows = scalar.g.nrows();
            let cols = block.packing.len() / rows;
            let mut packed = Mat::from_fn(rows, cols, |i, j| {
                let code = block.packing[j * rows + i];
                if code > 0 {
                    x[code as usize - 1]
                } else if code < 0 {
                    -x[(-code) as usize - 1]
                } else {
                    0.
                }
            });
            let (first, second) =
                if transpose { (&scalar.t, &scalar.g) } else { (&scalar.g, &scalar.t) };
            let mut z = matmul_tr_a(&packed, first);
            if transpose {
                let flat = Mat::from_fn(z.nrows() * z.ncols(), 1, |k, _| z[(k % cols, k / cols)]);
                let singles = matmul_tr_a(&block.b1, &flat);
                for (i, &det) in plan.singles.iter().enumerate() {
                    y[det] += singles[(i, 0)];
                }
                for j in 0..z.ncols() {
                    for i in 0..cols {
                        z[(i, j)] = -z[(i, j)];
                    }
                }
            } else {
                let singles = matmul(&block.b1, &r1);
                for j in 0..z.ncols() {
                    for i in 0..cols {
                        z[(i, j)] = singles[(j * cols + i, 0)] - z[(i, j)];
                    }
                }
            }
            packed = matmul_tr_b(second, &z);
            for j in 0..cols {
                for i in 0..rows {
                    let code = block.packing[j * rows + i];
                    if code > 0 {
                        y[code as usize - 1] += packed[(i, j)];
                    } else if code < 0 {
                        y[(-code) as usize - 1] -= packed[(i, j)];
                    }
                }
            }
        }
    }
}

pub(super) struct TracePlan {
    blocks: Vec<PackedBlock>,
    singles: Vec<usize>,
}

struct PackedBlock {
    c: usize,
    packing: Vec<isize>,
    b1: Mat<f64>,
}
