//! Reduced fixed-amplitude one-body matrix elements between attachment sectors.
//! Within 1p + 2p1h, the T₂ commutator contributes only to 1p → 2p1h.
//! Its two terms excite the core with the valence electron as spectator and
//! replace the valence electron with an occupied spinor in the scalar T₂ pair.

mod pairs;

use super::super::basis::Single;
use super::super::dipole;
use super::super::tensor::{hat, pair_norm, phase, triangle};
use super::hamiltonian::{EaHamiltonian, EaPair};
use crate::angular::wigner6j;
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::linalg::{matmul, matmul_tr_a};
use anyhow::{ensure, Result};
use colmat::Mat;
use pairs::PairBlocks;
use std::collections::HashMap;

/// The two ordered legs of a normalized antisymmetric particle pair. The
/// first orbital is active. For equal orbitals both contributions coincide.
fn legs(cs: &CoulombSpace, p: &EaPair) -> impl Iterator<Item = (usize, usize, f64)> {
    let norm = 1. / pair_norm(p.a, p.b);
    let swap = -phase(cs.orbs[p.a].j + cs.orbs[p.b].j - p.jp as f64);
    [(p.a, p.b, norm), (p.b, p.a, swap)].into_iter().take(if p.a == p.b { 1 } else { 2 })
}

/// P_EA exp(-T) O^(K) exp(T) P_EA in reduced Wigner–Eckart units.
/// Rows and columns have the same orthonormal coordinates as their Hamiltonians.
/// The input radial operator can be non-Hermitian.
pub struct EaTensor {
    one_one: Mat<f64>,
    pair_one: Mat<f64>,
    one_pair: Mat<f64>,
    pair_pair: PairBlocks,
}

// Recouple [x (a i)K]J to [(x a)p i]J.
pub(in crate::dcb::cc) struct Creation {
    rank: f64,
    recouplings: HashMap<[usize; 5], f64>,
}

impl Creation {
    pub(in crate::dcb::cc) fn new(rank: usize) -> Self {
        Self { rank: rank as f64, recouplings: HashMap::new() }
    }

    pub(in crate::dcb::cc) fn element(
        &mut self,
        cs: &CoulombSpace,
        total: f64,
        p: &EaPair,
        x: usize,
        reduced: impl Fn(usize, usize) -> f64,
    ) -> f64 {
        let mut value = 0.;
        for (a, spectator, weight) in legs(cs, p) {
            if spectator != x {
                continue;
            }
            let (jx, ja, ji, jp) = (cs.orbs[x].j, cs.orbs[a].j, cs.orbs[p.i].j, p.jp as f64);
            let key = [jx, ja, ji, jp, total].map(|v| (v * 2.) as usize);
            let coeff = *self.recouplings.entry(key).or_insert_with(|| {
                phase(jx + ja + ji + total)
                    * hat(total)
                    * hat(jp)
                    * wigner6j(jx, ja, jp, ji, total, self.rank)
            });
            // legs() places the operator's particle first. Swap the ordered
            // pair to the spectator-first order in the recoupling above.
            value -= weight * phase(jx + ja - jp) * coeff * reduced(a, p.i);
        }
        value
    }
}

/// Rank-one constructor retained for existing E1 and M1 callers.
pub struct EaRankOne(EaTensor);

impl EaRankOne {
    /// Build a reduced rank-one operator on a common CCSD reference.
    pub fn new(bra: &EaHamiltonian<'_>, ket: &EaHamiltonian<'_>, reduced: &[f64]) -> Result<Self> {
        EaTensor::new(bra, ket, 1, reduced).map(Self)
    }

    /// Apply the reduced operator to a ket.
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.0.apply(x)
    }

    /// Apply the transpose of the reduced operator to a bra.
    pub fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.0.apply_transpose(x)
    }

    /// Directed reduced matrix element between the supplied amplitudes.
    pub fn moment(&self, left: &[f64], right: &[f64]) -> f64 {
        self.0.moment(left, right)
    }
}

impl EaTensor {
    /// `reduced[p*n + q]` stores ⟨p‖O‖q⟩ on the occupied and virtual spinors
    /// of the common CCSD reference, in the ordering of `CoulombSpace::orbs`.
    pub fn new(
        bra: &EaHamiltonian<'_>,
        ket: &EaHamiltonian<'_>,
        rank: usize,
        reduced: &[f64],
    ) -> Result<Self> {
        ensure!(matches!(rank, 1 | 2), "expected tensor rank 1 or 2");
        let hbar = &bra.hbar;
        let cs = hbar.cs;
        ensure!(
            hbar.key == ket.hbar.key,
            "EA transition requires a common closed-shell CCSD reference"
        );
        let n = cs.orbs.len();
        ensure!(
            reduced.len() == n * n && reduced.iter().all(|v| v.is_finite()),
            "invalid reduced one-body operator"
        );
        let (jb, jk) = (j_from_kappa(bra.kappa), j_from_kappa(ket.kappa));
        let k = rank as f64;
        if !triangle(jb, jk, k) {
            return Ok(Self {
                one_one: Mat::zeros(bra.singles.len(), ket.singles.len()),
                pair_one: Mat::zeros(bra.pairs.len(), ket.singles.len()),
                one_pair: Mat::zeros(bra.singles.len(), ket.pairs.len()),
                pair_pair: PairBlocks::default(),
            });
        }
        let z = dipole::dressed(cs, hbar.core, reduced);
        let parity = (l_from_kappa(bra.kappa) + l_from_kappa(ket.kappa)) % 2;
        let mut singles = Vec::new();
        for &i in &cs.core_indices {
            for &a in &cs.virt_indices {
                let (oa, oi) = (&cs.orbs[a], &cs.orbs[i]);
                if (oa.l + oi.l) % 2 == parity && triangle(oa.j, oi.j, k) {
                    singles.push(Single { i, a });
                }
            }
        }
        let mut drive = Mat::<f64>::zeros(n, n);
        for (s, v) in singles.iter().zip(dipole::right_singles(hbar, &singles, rank, &z)) {
            drive[(s.a, s.i)] = hat(k) * v;
        }
        let mut create = Creation::new(rank);
        let one_one = Mat::from_fn(bra.singles.len(), ket.singles.len(), |r, c| {
            z[(bra.singles[r], ket.singles[c])]
        });
        let one_pair = Mat::from_fn(bra.singles.len(), ket.pairs.len(), |r, c| {
            let x = bra.singles[r];
            phase(jb - jk)
                * create.element(cs, jk, &ket.pairs[c], x, |a, i| {
                    phase(cs.orbs[a].j - cs.orbs[i].j) * z[(i, a)]
                })
        });
        let mut pair_one = Mat::from_fn(bra.pairs.len(), ket.singles.len(), |r, c| {
            create.element(cs, jb, &bra.pairs[r], ket.singles[c], |a, i| drive[(a, i)])
        });
        // [a†_h,T₂] is a 2p1h creation tensor of rank j_h. The angular
        // transform here is the same open-hole normalization as in B₂₁.
        let holes: Vec<_> =
            cs.core_indices.iter().copied().filter(|&h| cs.orbs[h].kappa == bra.kappa).collect();
        if !holes.is_empty() {
            let hv =
                Mat::from_fn(holes.len(), ket.singles.len(), |r, c| z[(holes[r], ket.singles[c])]);
            pair_one -= matmul(&bra.hole_t, &hv);
        }
        Ok(Self { one_one, one_pair, pair_one, pair_pair: PairBlocks::new(bra, ket, k, &z) })
    }

    /// Apply the reduced operator to a ket in the incoming attachment sector.
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, false)
    }

    /// Apply the transpose of the same rectangular reduced block to a bra.
    pub fn apply_transpose(&self, x: &[f64]) -> Vec<f64> {
        self.action(x, true)
    }

    /// Directed reduced matrix element for arbitrary coupled left and right amplitudes.
    pub fn moment(&self, left: &[f64], right: &[f64]) -> f64 {
        let y = self.apply(right);
        assert_eq!(left.len(), y.len());
        left.iter().zip(y).map(|(l, v)| l * v).sum()
    }

    fn action(&self, x: &[f64], transpose: bool) -> Vec<f64> {
        let (n, m, len, ps, sp) = if transpose {
            (
                self.one_one.nrows(),
                self.one_one.ncols(),
                self.pair_one.nrows(),
                &self.one_pair,
                &self.pair_one,
            )
        } else {
            (
                self.one_one.ncols(),
                self.one_one.nrows(),
                self.one_pair.ncols(),
                &self.pair_one,
                &self.one_pair,
            )
        };
        assert_eq!(x.len(), n + len);
        let xs = Mat::from_fn(n, 1, |r, _| x[r]);
        let xp = Mat::from_fn(len, 1, |r, _| x[n + r]);
        let mul =
            |a: &Mat<f64>, b: &Mat<f64>| if transpose { matmul_tr_a(a, b) } else { matmul(a, b) };
        let ys = mul(&self.one_one, &xs) + mul(sp, &xp);
        let yp: Mat<f64> = mul(ps, &xs);
        let mut y: Vec<_> =
            (0..m).map(|r| ys[(r, 0)]).chain((0..yp.nrows()).map(|r| yp[(r, 0)])).collect();
        self.pair_pair.apply(&x[n..], &mut y[m..], transpose);
        y
    }
}
