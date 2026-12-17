//! Reduced Wigner–Eckart matrix of a one-body tensor between EE sectors.

mod connected;
mod pairs;

use super::super::{
    basis::{Basis, Single},
    dipole, lambda, solver,
    tensor::{hat, lift, phase, triangle},
};
use super::{EeRoot, EeSector};
use crate::angular::wigner9j;
use crate::dcb::all_order::CoulombSpace;
use crate::linalg::{matmul, matmul_tr_a};
use anyhow::{ensure, Result};
use colmat::Mat;
use connected::Connected;
use pairs::PairBlock;
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq)]
struct Coordinates {
    symmetry: (usize, u8),
    key: u64,
    dim: usize,
    singles: usize,
}

impl Coordinates {
    fn of(sector: &EeSector<'_>) -> Self {
        Self {
            symmetry: sector.symmetry,
            key: sector.key,
            dim: sector.dimension(),
            singles: sector.inner.basis.singles.len(),
        }
    }

    fn check(self, root: &EeRoot) -> Result<()> {
        ensure!(
            root.sector == self.symmetry
                && root.basis_key == self.key
                && root.left.len() == self.dim
                && root.right.len() == self.dim,
            "root belongs to a different EE sector or reference"
        );
        Ok(())
    }
}

pub(super) fn validate(cs: &CoulombSpace, rank: usize, parity: u8, reduced: &[f64]) -> Result<()> {
    ensure!(matches!(rank, 1 | 2), "EE tensors require rank 1 or 2");
    let n = cs.orbs.len();
    ensure!(reduced.len() == n * n, "one-body tensor must have {n} × {n} entries");
    for (ix, &value) in reduced.iter().enumerate() {
        ensure!(value.is_finite(), "nonfinite one-body tensor entry");
        let (bra, ket) = (&cs.orbs[ix / n], &cs.orbs[ix % n]);
        ensure!(
            value == 0.
                || ((bra.l + ket.l) % 2 == usize::from(parity)
                    && triangle(bra.j, ket.j, rank as f64)),
            "one-body tensor disagrees with rank {rank} and parity {parity}"
        );
    }
    Ok(())
}

// This entry joins one double coordinate to one single coordinate. The
// same entries serve both directions of the real transpose.
struct Edge {
    double: usize,
    single: usize,
    value: f64,
}

fn crossover(
    cs: &CoulombSpace,
    doubles: &Basis,
    singles: &Basis,
    rank: usize,
    drive: &impl Fn(usize, usize) -> f64,
) -> Vec<Edge> {
    let index: HashMap<_, _> = singles.singles.iter().enumerate().map(|(n, &s)| (s, n)).collect();
    let mut angular = HashMap::new();
    let mut edges = Vec::new();
    let (jf, ji, k) = (doubles.k as f64, singles.k as f64, rank as f64);
    let scale = phase(k + ji - jf) * hat(jf) * hat(k) * hat(ji);
    for (double, d) in doubles.doubles.iter().enumerate() {
        let (jp, jh) = (d.jp as f64, d.jh as f64);
        for (a, b, wp) in dipole::legs(cs, d.a, d.b, d.jp) {
            for (i, j, wh) in dipole::legs(cs, d.i, d.j, d.jh) {
                let Some(&single) = index.get(&Single { i: j, a: b }) else { continue };
                let radial = drive(i, a);
                if radial == 0. {
                    continue;
                }
                let [ja, ji0, jb, jj] = [a, i, b, j].map(|p| cs.orbs[p].j);
                let key = ([a, i, b, j].map(|p| cs.orbs[p].kappa.abs()), d.jp, d.jh);
                let w = *angular.entry(key).or_insert_with(|| {
                    scale * hat(jp) * hat(jh) * wigner9j(ja, ji0, k, jb, jj, ji, jp, jh, jf)
                });
                if w != 0. {
                    edges.push(Edge { double, single, value: w * wp * wh * radial });
                }
            }
        }
    }
    edges
}

fn singles_block(cs: &CoulombSpace, bra: &Basis, ket: &Basis, k: f64, z: &Mat<f64>) -> Mat<f64> {
    let (jf, ji) = (bra.k as f64, ket.k as f64);
    let j = |p: usize| cs.orbs[p].j;
    Mat::from_fn(bra.singles.len(), ket.singles.len(), |row, col| {
        let (f, i) = (bra.singles[row], ket.singles[col]);
        let mut v = 0.;
        if f.i == i.i {
            v += z[(f.a, i.a)] * lift(j(f.a), j(i.a), j(f.i), jf, ji, k);
        }
        if f.a == i.a {
            let (a, b, p) = (j(f.i), j(i.i), j(f.a));
            // Reverse the order in which the particle and hole couple,
            // then apply the time-reversed, transposed hole operator.
            v -= phase(a - b + k + 2. * p + a + b - jf - ji)
                * z[(i.i, f.i)]
                * lift(a, b, p, jf, ji, k);
        }
        v
    })
}

struct Blocks {
    ss: Mat<f64>,
    sd: Vec<Edge>,
    ds: Vec<Edge>,
    connected: Option<Connected>,
    dd: Vec<(PairBlock, Mat<f64>)>,
}

struct ReferenceProjection {
    lambda: Vec<f64>,
    drive: Vec<f64>,
}

/// Similarity-transformed reduced rank-1 or rank-2 one-body tensor.
/// Its rectangular coordinates are the bra and ket EE singles and doubles.
/// After dressing by T₁, the BCH expansion contributes Z and [Z, T₂] in
/// this space. The next commutator is a pure triple excitation.
pub struct EeTensor {
    bra: Coordinates,
    ket: Coordinates,
    rank: usize,
    blocks: Option<Blocks>,
    reference: Option<ReferenceProjection>,
}

impl EeTensor {
    /// Construct from a radial reduced matrix in row-major (bra, ket) order.
    pub fn new(
        bra: &EeSector<'_>,
        ket: &EeSector<'_>,
        rank: usize,
        reduced: &[f64],
    ) -> Result<Self> {
        ensure!(bra.key == ket.key, "EE sectors require a common CCSD reference");
        let cs = bra.inner.space();
        let parity = bra.symmetry.1 ^ ket.symmetry.1;
        validate(cs, rank, parity, reduced)?;
        let mut tensor = Self {
            bra: Coordinates::of(bra),
            ket: Coordinates::of(ket),
            rank,
            blocks: None,
            reference: None,
        };
        let (f, i) = (&bra.inner.basis, &ket.inner.basis);
        let (jf, ji, k) = (f.k as f64, i.k as f64, rank as f64);
        if !triangle(jf, ji, k) || reduced.iter().all(|&v| v == 0.) {
            return Ok(tensor);
        }

        let z = dipole::dressed(cs, bra.inner.core(), reduced);
        let ss = singles_block(cs, f, i, k, &z);

        // <S||Z_ov||D> follows from the reversed excitation operator.
        // The two adjoint phases are respectively orbital and sector WE phases.
        let sd = crossover(cs, i, f, rank, &|h, a| {
            phase(jf - ji + cs.orbs[a].j - cs.orbs[h].j) * z[(h, a)] / hat(k)
        });

        // The disconnected term creates the complete reference singles
        // vertex alongside the incoming single before antisymmetrization.
        let mut op_singles = Vec::new();
        for &h in &cs.core_indices {
            for &a in &cs.virt_indices {
                if (cs.orbs[h].l + cs.orbs[a].l) % 2 == usize::from(parity)
                    && triangle(cs.orbs[h].j, cs.orbs[a].j, k)
                {
                    op_singles.push(Single { i: h, a });
                }
            }
        }
        let drive = dipole::right_singles(&bra.inner.hbar, &op_singles, rank, &z);
        let drives: HashMap<_, _> = op_singles.into_iter().zip(drive).collect();
        let ds = crossover(cs, f, i, rank, &|h, a| {
            drives.get(&Single { i: h, a }).copied().unwrap_or(0.)
        });
        let connected = Connected::new(&bra.inner.hbar, f, i, rank, &z);
        let dd = PairBlock::build(cs, f, i, rank)
            .into_iter()
            .filter_map(|block| {
                let kernel = block.kernel(&z);
                (kernel.norm_max() != 0.).then_some((block, kernel))
            })
            .collect();
        tensor.blocks = Some(Blocks { ss, sd, ds, connected, dd });

        if ket.symmetry == (0, 0) {
            let lambda = lambda::ground(&ket.inner)?;
            let (mut drive, _) = dipole::vectors_with(&ket.inner, &bra.inner, &lambda, &z);
            drive.iter_mut().for_each(|v| *v *= hat(k));
            tensor.reference = Some(ReferenceProjection { lambda, drive });
        }
        Ok(tensor)
    }

    /// Apply the reduced excitation-space matrix to ket coordinates.
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, false)
    }

    /// Apply the real transpose of the reduced excitation-space matrix.
    pub fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, true)
    }

    fn action(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        let (out, input) = if transpose { (self.ket, self.bra) } else { (self.bra, self.ket) };
        assert_eq!(x.len(), input.dim);
        let mut y = vec![0.; out.dim];
        let Some(blocks) = &self.blocks else { return y };
        let (xs, xd) = x.split_at(input.singles);
        let (ys, yd) = y.split_at_mut(out.singles);
        let v = Mat::from_fn(xs.len(), 1, |i, _| xs[i]);
        let s = if transpose { matmul_tr_a(&blocks.ss, &v) } else { matmul(&blocks.ss, &v) };
        for (i, val) in ys.iter_mut().enumerate() {
            *val = s[(i, 0)];
        }
        let (ds, sd) = if transpose { (&blocks.sd, &blocks.ds) } else { (&blocks.ds, &blocks.sd) };
        for e in ds {
            yd[e.double] += e.value * xs[e.single];
        }
        for e in sd {
            ys[e.single] += e.value * xd[e.double];
        }
        if let Some(connected) = &blocks.connected {
            if transpose {
                connected.apply(xd, ys, true);
            } else {
                connected.apply(xs, yd, false);
            }
        }
        for (block, kernel) in &blocks.dd {
            block.apply(kernel, xd, yd, transpose);
        }
        y
    }

    /// Biorthogonal reduced element, including the reference component of
    /// a scalar even excited ket fixed by orthogonality to the CCSD ground.
    pub fn matrix_element(&self, bra: &EeRoot, ket: &EeRoot) -> Result<f64> {
        self.bra.check(bra)?;
        self.ket.check(ket)?;
        Ok(solver::dot(&bra.left, &self.apply_with_reference(&ket.right)))
    }

    pub(super) fn apply_with_reference(&self, right: &[f64]) -> Vec<f64> {
        let mut drive = self.apply(right);
        if let Some(reference) = &self.reference {
            let r0 = -solver::dot(&reference.lambda, right);
            for (v, &d) in drive.iter_mut().zip(&reference.drive) {
                *v += r0 * d;
            }
        }
        drive
    }

    /// Biorthogonal reduced moment of a state in the common bra and ket sector.
    pub fn diagonal_moment(&self, state: &EeRoot) -> Result<f64> {
        ensure!(self.bra == self.ket, "a diagonal moment requires matching EE sectors");
        self.matrix_element(state, state)
    }

    /// Geometric mean of the magnitudes of the two reduced transition elements.
    pub fn transition_strength(
        forward: &Self,
        reverse: &Self,
        f: &EeRoot,
        i: &EeRoot,
    ) -> Result<f64> {
        ensure!(forward.rank == reverse.rank, "transition tensor ranks differ");
        let fi = forward.matrix_element(f, i)?;
        let if_ = reverse.matrix_element(i, f)?;
        Ok(fi.abs().sqrt() * if_.abs().sqrt())
    }
}
