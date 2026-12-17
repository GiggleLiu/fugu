//! Connected doubles creation from the occupied-virtual part of Z.

use super::super::super::{
    basis::{Basis, Single},
    hbar::RadialHBar,
    tensor::{hat, phase, triangle},
};
use super::pairs::PairBlock;
use crate::angular::wigner6j;
use crate::dcb::bspline::j_from_kappa;
use crate::linalg::{matmul, matmul_tr_b};
use colmat::Mat;
use std::collections::HashMap;

/// One angular channel of the product R₁ Z (particles) or (Z R₁)ᵀ (holes).
/// Both are stored with the incoming singles in the left GEMM operand.
struct FieldBlock {
    particle: bool,
    rows: Vec<usize>,
    cols: Vec<usize>,
    singles: Vec<(usize, usize, usize)>,
    z: Mat<f64>,
}

impl FieldBlock {
    fn apply(&self, x: &[f64], field: &mut Mat<f64>) {
        let mut r = Mat::<f64>::zeros(self.rows.len(), self.z.nrows());
        for &(row, col, single) in &self.singles {
            r[(row, col)] = x[single];
        }
        let panel = matmul(&r, &self.z);
        for (col, &b) in self.cols.iter().enumerate() {
            for (row, &a) in self.rows.iter().enumerate() {
                let pq = if self.particle { (a, b) } else { (b, a) };
                field[pq] += panel[(row, col)];
            }
        }
    }

    fn apply_transpose(&self, field: &Mat<f64>, y: &mut [f64]) {
        let panel = Mat::from_fn(self.rows.len(), self.cols.len(), |r, c| {
            let (a, b) = (self.rows[r], self.cols[c]);
            field[if self.particle { (a, b) } else { (b, a) }]
        });
        let r = matmul_tr_b(&panel, &self.z);
        for &(row, col, single) in &self.singles {
            y[single] += r[(row, col)];
        }
    }
}

pub(super) struct Connected {
    fields: Vec<FieldBlock>,
    pairs: Vec<PairBlock>,
    t: Vec<f64>,
    n: usize,
}

impl Connected {
    pub(super) fn new(
        h: &RadialHBar<'_>,
        bra: &Basis,
        ket: &Basis,
        rank: usize,
        z: &Mat<f64>,
    ) -> Option<Self> {
        if ket.singles.is_empty() || bra.doubles.is_empty() {
            return None;
        }
        let cs = h.cs;
        let n = cs.orbs.len();
        let ids: HashMap<_, _> = ket.singles.iter().enumerate().map(|(n, &s)| (s, n)).collect();
        let (ji, jf, k) = (ket.k as f64, bra.k as f64, rank as f64);
        let mut fields = Vec::new();
        // Since R₁ and T₂ commute, the connected effect on a single is
        // [[Z_ov,T₂],R₁]|0> = [[Z_ov,R₁],T₂]|0>. The inner bracket is the
        // one-body field −R₁ Z_ov on particles and +Z_ov R₁ on holes.
        // Couple in (J_i,K) order, the same order as the WE matrix element.
        for particle in [true, false] {
            let (outer, inner) = if particle {
                (&cs.virt_by_kap, &cs.core_by_kap)
            } else {
                (&cs.core_by_kap, &cs.virt_by_kap)
            };
            for (&a, rows) in outer {
                let ja = j_from_kappa(a);
                for (&m, mids) in inner {
                    let jm = j_from_kappa(m);
                    if !triangle(ja, jm, ji) {
                        continue;
                    }
                    let mut singles = Vec::new();
                    for (r, &p) in rows.iter().enumerate() {
                        for (c, &q) in mids.iter().enumerate() {
                            let s = if particle {
                                Single { a: p, i: q }
                            } else {
                                Single { a: q, i: p }
                            };
                            if let Some(&ix) = ids.get(&s) {
                                singles.push((r, c, ix));
                            }
                        }
                    }
                    if singles.is_empty() {
                        continue;
                    }
                    for (&b, cols) in outer {
                        let jb = j_from_kappa(b);
                        if !triangle(ja, jb, jf) || !triangle(jm, jb, k) {
                            continue;
                        }
                        // Reduced matrix of a coupled one-body product.
                        // Each unit excitation contributes hat(J_i).
                        let recouple = if particle {
                            -wigner6j(ji, k, jf, jb, ja, jm)
                        } else {
                            phase(ji + k - jf) * wigner6j(k, ji, jf, ja, jb, jm)
                        };
                        let scale = phase(ja + jb + jf) * hat(jf) * hat(ji) * recouple;
                        if scale == 0. {
                            continue;
                        }
                        let panel = Mat::from_fn(mids.len(), cols.len(), |r, c| {
                            scale
                                * if particle {
                                    z[(mids[r], cols[c])]
                                } else {
                                    z[(cols[c], mids[r])]
                                }
                        });
                        if panel.norm_max() != 0. {
                            fields.push(FieldBlock {
                                particle,
                                rows: rows.clone(),
                                cols: cols.clone(),
                                singles: singles.clone(),
                                z: panel,
                            });
                        }
                    }
                }
            }
        }
        if fields.is_empty() {
            return None;
        }
        let scalar = Basis::new(cs, 0, 0);
        let pairs = PairBlock::build(cs, bra, &scalar, bra.k);
        let t = scalar
            .doubles
            .iter()
            .map(|d| hat(d.jp as f64) * h.ladders.t2(d.jp, d.a, d.b, d.i, d.j))
            .collect();
        Some(Self { fields, pairs, t, n })
    }

    pub(super) fn apply(&self, x: &[f64], y: &mut [f64], transpose: bool) {
        let mut fields = std::array::from_fn(|_| Mat::zeros(self.n, self.n));
        if transpose {
            for block in &self.pairs {
                block.drive_transpose(x, &self.t, &mut fields);
            }
            for block in &self.fields {
                block.apply_transpose(&fields[usize::from(block.particle)], y);
            }
        } else {
            for block in &self.fields {
                block.apply(x, &mut fields[usize::from(block.particle)]);
            }
            for block in &self.pairs {
                block.drive(&fields, &self.t, y);
            }
        }
    }
}
