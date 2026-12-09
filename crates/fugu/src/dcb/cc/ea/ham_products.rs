//! Radial contractions of ⟨L|H̄ Q(X R)⟩. The free coordinate can be an
//! attached-state bra, a core excitation, or an attached-state ket. Rows of
//! the interaction contain at most four radial orbitals.

mod diagrams;

use super::field_products::{core_rows, ea_rows, scalar_rows};
use super::panels::{self, Row, Shape, Tree};
use super::{longitudinal, EaHamiltonian};
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::sector_2p2h::Sector;
use crate::dcb::cc::tensor::{hat, pair_norm};
use crate::linalg::matvec;
use colmat::{Col, Mat};
use diagrams::{Diagram, Vertex};
use std::{collections::HashMap, rc::Rc};

type Rows = [Vec<Row>; 2];

/// The F and G rows are independent of attachment symmetry and frequency.
pub(super) struct EaHRows {
    scalar: Rows,
    // vv-o and oo-v substitutions, respectively, with the incoming radial
    // orbital on the last axis of each vertex.
    mixed: Rows,
    diagrams: Vec<Diagram>,
}

impl EaHRows {
    pub(super) fn new(h: &RadialHBar<'_>) -> Self {
        let cs = h.cs;
        let capacity =
            |ids: &[usize]| ids.iter().map(|&p| (2. * cs.orbs[p].j + 1.) as usize).sum::<usize>();
        // n holes require n+1 particles in the attached sector.
        let max_holes =
            capacity(&cs.core_indices).min(capacity(&cs.virt_indices).saturating_sub(1));
        let diagrams = diagrams::diagrams(max_holes);
        let mixed = if diagrams.is_empty() {
            Default::default()
        } else {
            [mixed_rows(h, false), mixed_rows(h, true)]
        };
        Self { scalar: scalar_rows(h), mixed, diagrams }
    }
}

fn mixed_rows(h: &RadialHBar<'_>, hole: bool) -> Vec<Row> {
    let cs = h.cs;
    let (same, other) = if hole {
        (&cs.core_indices, &cs.virt_indices)
    } else {
        (&cs.virt_indices, &cs.core_indices)
    };
    let leaf = |p: usize| Shape::orbital(cs.orbs[p].kappa, cs.orbs[p].is_core);
    let mut rows = Vec::new();
    let mut shapes = HashMap::new();
    for &d in same {
        let jd = cs.orbs[d].j;
        for (start, &a) in same.iter().enumerate() {
            for &b in &same[start..] {
                let (ja, jb) = (cs.orbs[a].j, cs.orbs[b].j);
                for &i in other {
                    if !(cs.orbs[a].l + cs.orbs[b].l + cs.orbs[i].l + cs.orbs[d].l)
                        .is_multiple_of(2)
                    {
                        continue;
                    }
                    let ji = cs.orbs[i].j;
                    let low = (ja - jb).abs().max((jd - ji).abs()) as usize;
                    let high = ((ja + jb).min(jd + ji) as usize).min(cs.k_max);
                    for p in (low..=high).filter(|p| a != b || p.is_multiple_of(2)) {
                        let g = if hole {
                            h.mixed.g_hh_vo(p, a, b, i, d)
                        } else {
                            -h.mixed.g_ov_vv(p, i, d, a, b)
                        };
                        if g == 0. {
                            continue;
                        }
                        let key = ([a, b, i, d].map(|q| cs.orbs[q].kappa), p);
                        let angular = shapes.entry(key).or_insert_with(|| {
                            let pair = Shape::pair(leaf(a), leaf(b), 2 * p as i32);
                            Shape::pair(pair, leaf(i), (2. * jd) as i32)
                        });
                        rows.push(Row {
                            ids: vec![a, b, i, d],
                            angular: angular.clone(),
                            weight: hat(p as f64) / hat(jd) * pair_norm(a, b) * g,
                            index: rows.len(),
                        });
                    }
                }
            }
        }
    }
    rows
}

fn weighted(rows: &Rows, amplitudes: &[f64]) -> Rows {
    rows.each_ref().map(|part| {
        part.iter()
            .filter(|r| amplitudes[r.index] != 0.)
            .map(|r| {
                let mut row = r.clone();
                row.weight *= amplitudes[r.index];
                row
            })
            .collect()
    })
}

const LEFT: usize = 0;
const FIELD: usize = 1;
const RIGHT: usize = 2;
const H: usize = 3;

pub(super) struct EaHProduct {
    h: Rc<EaHRows>,
    left: Rows,
    core: Rows,
    ket: Rows,
    fixed_ket: bool,
    dims: [usize; 3],
    out: i32,
    component: f64,
}

impl EaHProduct {
    pub(super) fn new(
        bra: &EaHamiltonian<'_>,
        core: &Sector<'_>,
        ket: &EaHamiltonian<'_>,
        right: &[f64],
    ) -> Self {
        Self::with_rows(bra, core, ket, right, Rc::new(EaHRows::new(&bra.hbar)))
    }

    pub(super) fn with_rows(
        bra: &EaHamiltonian<'_>,
        core: &Sector<'_>,
        ket: &EaHamiltonian<'_>,
        right: &[f64],
        h: Rc<EaHRows>,
    ) -> Self {
        debug_assert_eq!(bra.hbar.key, core.hbar.key);
        debug_assert_eq!(bra.hbar.key, ket.hbar.key);
        let dims = [bra.dimension(), core.basis.diagonal.len(), ket.dimension()];
        let left = ea_rows(bra, &vec![1.; dims[LEFT]]);
        let field = core_rows(core, &vec![1.; dims[FIELD]]);
        let ket_rows = if right.is_empty() {
            ea_rows(ket, &vec![1.; dims[RIGHT]])
        } else {
            ea_rows(ket, right)
        };
        let out = 2 * bra.kappa.abs() - 1;
        let component = longitudinal(2 * core.basis.k as i32, 2 * ket.kappa.abs() - 1, out);
        Self {
            h,
            left,
            core: field,
            fixed_ket: !right.is_empty(),
            ket: ket_rows,
            dims,
            out,
            component,
        }
    }

    /// Bind the free radial indices according to each exterior diagram.
    fn terms(
        &self,
        left: &Rows,
        field: &Rows,
        right: &Rows,
        mut visit: impl FnMut(&[&[Row]], &Tree, &Tree),
    ) {
        if self.component == 0. {
            return;
        }
        let ket = Tree::pair(Tree::factor(FIELD), Tree::factor(RIGHT), self.out);
        for &d in &self.h.diagrams {
            let (bra, vertex) = match d.vertex {
                Vertex::Scalar(k) => {
                    (Tree::pair(Tree::factor(H), Tree::factor(LEFT), self.out), &self.h.scalar[k])
                }
                Vertex::Replace(slot) => {
                    (Tree::replace(LEFT, slot, H), &self.h.mixed[usize::from(slot == 2)])
                }
            };
            let factors =
                [&left[d.left][..], &field[d.field][..], &right[d.right][..], &vertex[..]];
            if factors.iter().all(|f| !f.is_empty()) {
                visit(&factors, &bra, &ket);
            }
        }
    }

    pub(super) fn gradient(&self, left: &[f64]) -> Vec<f64> {
        assert_eq!(left.len(), self.dims[LEFT]);
        assert!(self.fixed_ket || self.dims[RIGHT] == 0);
        let bra = weighted(&self.left, left);
        self.vector(&bra, &self.core, FIELD)
    }

    fn vector(&self, left: &Rows, field: &Rows, out: usize) -> Vec<f64> {
        let mut result = vec![0.; self.dims[out]];
        self.terms(left, field, &self.ket, |rows, b, k| {
            let values = panels::contract(rows, b, k, out, result.len());
            for (y, v) in result.iter_mut().zip(values) {
                *y += self.component * v;
            }
        });
        result
    }

    /// ⟨L_i|H̄ Q(X_α R)⟩, reusable for either signed field at each frequency.
    pub(super) fn into_drive(self) -> LinearMap {
        assert!(self.fixed_ket || self.dims[RIGHT] == 0);
        self.into_map(LEFT)
    }

    /// ⟨L|H̄ Q(X_α R_i)⟩ for a fixed bra. This orientation multiplies a
    /// driven attachment ket in the mixed derivative of the total energy.
    pub(super) fn into_ket(mut self, left: &[f64]) -> LinearMap {
        assert_eq!(left.len(), self.dims[LEFT]);
        assert!(!self.fixed_ket);
        self.left = weighted(&self.left, left);
        self.into_map(RIGHT)
    }

    fn into_map(self, ea: usize) -> LinearMap {
        let dims = [self.dims[ea], self.dims[FIELD]];
        // At most 8 MiB of permanent drive coefficients per orientation.
        // For larger bases, bind X first and contract directly to the EA row.
        if dims[0].saturating_mul(dims[1]) > 1 << 20 {
            return LinearMap::Streaming(Box::new(self), ea);
        }
        let mut matrix = Mat::zeros(dims[0], dims[1]);
        self.terms(&self.left, &self.core, &self.ket, |rows, b, k| {
            let contribution = panels::contract_matrix(rows, b, k, [ea, FIELD], dims);
            matrix += contribution * colmat::Scale(self.component);
        });
        LinearMap::Dense(matrix)
    }
}

pub(super) enum LinearMap {
    Dense(Mat<f64>),
    Streaming(Box<EaHProduct>, usize),
}

impl LinearMap {
    pub(super) fn apply(&self, x: &[f64]) -> Vec<f64> {
        match self {
            Self::Dense(m) => {
                assert_eq!(m.ncols(), x.len());
                matvec(m, &Col::from_fn(x.len(), |i| x[i])).iter().copied().collect()
            }
            Self::Streaming(p, ea) => {
                assert_eq!(p.dims[FIELD], x.len());
                p.vector(&p.left, &weighted(&p.core, x), *ea)
            }
        }
    }
}
