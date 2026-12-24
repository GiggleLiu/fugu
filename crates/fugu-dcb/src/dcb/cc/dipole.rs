//! Right and left one-body tensor vertices for a closed-shell CCSD reference.
//! All one-body coefficients use the reduced Wigner–Eckart convention.

use super::tensor::{lift, phase};
use super::{
    basis::{Basis, Double, Single},
    hbar::RadialHBar,
    sector_2p2h::Sector,
};
use crate::angular::wigner9j;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use colmat::Mat;
use std::collections::{BTreeMap, HashMap};

fn hat(k: usize) -> f64 {
    ((2 * k + 1) as f64).sqrt()
}

/// Ordered components of a normalized antisymmetric pair, with its first
/// member exposed for substitution or contraction.
pub(super) fn legs(
    cs: &CoulombSpace,
    a: usize,
    b: usize,
    k: usize,
) -> impl Iterator<Item = (usize, usize, f64)> {
    let equal = a == b;
    let first = if equal { std::f64::consts::SQRT_2 } else { 1.0 };
    let exchange = -phase(cs.orbs[a].j + cs.orbs[b].j - k as f64);
    [(a, b, first), (b, a, exchange)].into_iter().take(if equal { 1 } else { 2 })
}

pub(super) fn dressed(cs: &CoulombSpace, cc: &CcsdCore, reduced: &[f64]) -> Mat<f64> {
    let n = cs.orbs.len();
    assert_eq!(reduced.len(), n * n);
    let d = Mat::from_fn(n, n, |p, q| reduced[p * n + q]);
    let mut ket = d.clone();
    let nv = cs.virt_indices.len();
    for (ir, &i) in cs.core_indices.iter().enumerate() {
        for (ar, &a) in cs.virt_indices.iter().enumerate() {
            if cs.orbs[a].kappa == cs.orbs[i].kappa {
                let t = cc.core.t1[ir * nv + ar];
                for p in 0..n {
                    ket[(p, i)] += d[(p, a)] * t;
                }
            }
        }
    }
    let mut out = ket.clone();
    for (ir, &i) in cs.core_indices.iter().enumerate() {
        for (ar, &a) in cs.virt_indices.iter().enumerate() {
            if cs.orbs[a].kappa == cs.orbs[i].kappa {
                let t = cc.core.t1[ir * nv + ar];
                for q in 0..n {
                    out[(a, q)] -= t * ket[(i, q)];
                }
            }
        }
    }
    out
}

#[derive(Default)]
struct Angular {
    rank: usize,
    recouplings: HashMap<[usize; 7], f64>,
    lifts: HashMap<[usize; 5], f64>,
}

impl Angular {
    fn new(rank: usize) -> Self {
        Self { rank, ..Self::default() }
    }

    fn pair_factor(&mut self, jp: f64, js: f64, jq: f64, bra: usize, ket: usize) -> f64 {
        *self
            .lifts
            .entry([(2. * jp) as usize, (2. * js) as usize, (2. * jq) as usize, bra, ket])
            .or_insert_with(|| lift(jp, jq, js, bra as f64, ket as f64, self.rank as f64))
    }
    /// Project the exterior product of the operator-rank excitation and a rank-l
    /// excitation onto the normalized ((ab)Jp (ij)Jh)K pair coordinates.
    /// One of the excitation or total ranks is scalar.
    fn wedge(
        &mut self,
        cs: &CoulombSpace,
        d: &Double,
        l: usize,
        k: usize,
        mut emit: impl FnMut(usize, usize, usize, usize, f64),
    ) {
        let rank_hat = hat(self.rank);
        let couple = if k == 0 { phase(self.rank as f64) / rank_hat } else { 1.0 };
        let scale = couple * rank_hat * hat(l) * hat(d.jp) * hat(d.jh);
        for (a, b, wp) in legs(cs, d.a, d.b, d.jp) {
            for (i, j, wh) in legs(cs, d.i, d.j, d.jh) {
                let (ja, jb, ji, jj) = (cs.orbs[a].j, cs.orbs[b].j, cs.orbs[i].j, cs.orbs[j].j);
                let key = [
                    (2. * ja) as usize,
                    (2. * ji) as usize,
                    (2. * jb) as usize,
                    (2. * jj) as usize,
                    l,
                    d.jp,
                    d.jh,
                ];
                let w = *self.recouplings.entry(key).or_insert_with(|| {
                    wigner9j(
                        ja,
                        ji,
                        self.rank as f64,
                        jb,
                        jj,
                        l as f64,
                        d.jp as f64,
                        d.jh as f64,
                        k as f64,
                    )
                });
                emit(i, a, j, b, scale * wp * wh * w);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    active: usize,
    t: f64,
    l: f64,
}

// Two common orbitals in the other pair, the spectator orbital in this
// pair, and the scalar pair rank.
type Groups = BTreeMap<(usize, usize, usize, usize), Vec<Entry>>;

fn density(cs: &CoulombSpace, groups: &Groups) -> Mat<f64> {
    let n = cs.orbs.len();
    let mut out = Mat::zeros(n, n);
    for row in groups.values() {
        for x in row {
            for y in row {
                if cs.orbs[x.active].kappa == cs.orbs[y.active].kappa {
                    out[(x.active, y.active)] += x.t * y.l / (2.0 * cs.orbs[x.active].j + 1.0);
                }
            }
        }
    }
    out
}

pub(super) fn vectors(even: &Sector<'_>, odd: &Sector<'_>, lambda: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let z = dressed(even.space(), even.core(), &even.space().z_e1);
    vectors_with(even, odd, lambda, &z)
}

/// Single-excitation part of the similarity-transformed tensor on the reference.
pub(super) fn right_singles(
    h: &RadialHBar<'_>,
    singles: &[Single],
    rank: usize,
    z: &Mat<f64>,
) -> Vec<f64> {
    let scalar = Basis::new(h.cs, 0, 0);
    singles_with(h, singles, &scalar.doubles, rank, z)
}

fn singles_with(
    h: &RadialHBar<'_>,
    singles: &[Single],
    doubles: &[Double],
    rank: usize,
    z: &Mat<f64>,
) -> Vec<f64> {
    let cs = h.cs;
    let mut angular = Angular::new(rank);
    let index: HashMap<_, _> = singles.iter().enumerate().map(|(n, s)| ((s.i, s.a), n)).collect();
    let mut drive: Vec<_> = singles.iter().map(|s| z[(s.a, s.i)] / hat(rank)).collect();
    for d in doubles {
        let t = hat(d.jp) * h.ladders.t2(d.jp, d.a, d.b, d.i, d.j);
        angular.wedge(cs, d, rank, 0, |i, a, hole, b, w| {
            if let Some(&n) = index.get(&(hole, b)) {
                drive[n] += w * phase(cs.orbs[a].j - cs.orbs[i].j) * z[(i, a)] * t / hat(rank);
            }
        });
    }
    drive
}

pub(super) fn vectors_with(
    even: &Sector<'_>,
    odd: &Sector<'_>,
    lambda: &[f64],
    z: &Mat<f64>,
) -> (Vec<f64>, Vec<f64>) {
    let rank = odd.basis.k;
    let mut angular = Angular::new(rank);
    let cs = even.space();
    let j = |p: usize| cs.orbs[p].j;
    // Reversing bra and ket in the longitudinal 3j also reverses the
    // projections. The two 3j phases cancel, leaving the WE prefactor.
    let zt = |p, q| phase(j(p) - j(q)) * z[(q, p)];
    let (e, o) = (&even.basis, &odd.basis);
    let n = cs.orbs.len();
    let mut scalar_l1 = Mat::<f64>::zeros(n, n);
    for (s, &l) in e.singles.iter().zip(lambda) {
        scalar_l1[(s.i, s.a)] = l;
    }
    let mut drive = singles_with(&even.hbar, &o.singles, &e.doubles, rank, z);
    drive.resize(o.diagonal.len(), 0.);
    let mut left = vec![0.; drive.len()];
    let mut odd_indices = HashMap::new();
    for (ix, s) in o.singles.iter().enumerate() {
        odd_indices.insert((s.i, s.a), ix);
        let mut v = zt(s.a, s.i);
        for &b in &cs.virt_indices {
            v += zt(s.a, b) * scalar_l1[(s.i, b)] / (2.0 * j(s.i) + 1.0).sqrt();
        }
        for &h in &cs.core_indices {
            v -= scalar_l1[(h, s.a)] * zt(h, s.i) / (2.0 * j(s.a) + 1.0).sqrt();
        }
        left[ix] = v / hat(rank);
    }
    let mut particles = Groups::new();
    let mut holes = Groups::new();
    let mut u = Mat::<f64>::zeros(n, n);
    for (d, &l) in e.doubles.iter().zip(&lambda[e.singles.len()..]) {
        let t = hat(d.jp) * even.hbar.ladders.t2(d.jp, d.a, d.b, d.i, d.j);
        for (a, b, w) in legs(cs, d.a, d.b, d.jp) {
            particles.entry((d.i, d.j, b, d.jh)).or_default().push(Entry {
                active: a,
                t: w * t,
                l: w * l,
            });
        }
        for (i, j, w) in legs(cs, d.i, d.j, d.jh) {
            holes.entry((d.a, d.b, j, d.jp)).or_default().push(Entry {
                active: i,
                t: w * t,
                l: w * l,
            });
        }
        angular.wedge(cs, d, rank, 0, |i, a, h, b, w| {
            if let Some(&ix) = odd_indices.get(&(h, b)) {
                let t_part = w * zt(a, i) * t / hat(rank);
                u[(h, b)] += t_part;
                left[ix] += w * z[(a, i)] * l / hat(rank);
            }
        });
    }

    for (ix, d) in o.doubles.iter().enumerate() {
        let ix = ix + o.singles.len();
        for (a, s, w) in legs(cs, d.a, d.b, d.jp) {
            if let Some(row) = particles.get(&(d.i, d.j, s, d.jh)) {
                for v in row {
                    let b = v.active;
                    let f = w * angular.pair_factor(j(a), j(s), j(b), d.jp, d.jh)
                        / (hat(rank) * hat(d.jh));
                    drive[ix] += f * z[(a, b)] * v.t;
                    left[ix] += f * zt(a, b) * v.l;
                }
            }
        }
        for (i, s, w) in legs(cs, d.i, d.j, d.jh) {
            if let Some(row) = holes.get(&(d.a, d.b, s, d.jp)) {
                for v in row {
                    let h = v.active;
                    let f = -w * angular.pair_factor(j(h), j(s), j(i), d.jp, d.jh)
                        / (hat(rank) * hat(d.jp));
                    drive[ix] += f * z[(h, i)] * v.t;
                    left[ix] += f * zt(h, i) * v.l;
                }
            }
        }
        angular.wedge(cs, d, 0, rank, |i, a, h, b, w| {
            left[ix] += w * zt(a, i) / hat(rank) * scalar_l1[(h, b)];
        });
    }

    // Connected part of <Λ₂|D' T₂ R₁>. Two contractions use the scalar
    // one-particle/one-hole densities. The third joins Λ₂ to u=(D'_ov T₂)₁.
    let hh = density(cs, &holes);
    let pp = density(cs, &particles);
    for (ix, s) in o.singles.iter().enumerate() {
        for &m in &cs.core_indices {
            left[ix] -= zt(s.a, m) * hh[(m, s.i)] / hat(rank);
        }
        for &a in &cs.virt_indices {
            left[ix] -= zt(a, s.i) * pp[(a, s.a)] / hat(rank);
        }
    }
    for (d, &l) in e.doubles.iter().zip(&lambda[e.singles.len()..]) {
        angular.wedge(cs, d, rank, 0, |i, a, h, b, w| {
            if let Some(&ix) = odd_indices.get(&(h, b)) {
                left[ix] += w * l * u[(i, a)];
            }
        });
    }
    (drive, left)
}

/// Right-hand drive vector `O_bar |0>` in orthonormal SD coordinates of `target_basis`,
/// skipping all left/Lambda work performed by [`vectors_with`].
pub(super) fn core_drive_with(
    hbar: &RadialHBar<'_>,
    scalar_basis: &Basis,
    target_basis: &Basis,
    z: &Mat<f64>,
) -> Vec<f64> {
    let rank = target_basis.k;
    let mut angular = Angular::new(rank);
    let cs = hbar.cs;
    let j = |p: usize| cs.orbs[p].j;
    let mut drive = singles_with(hbar, &target_basis.singles, &scalar_basis.doubles, rank, z);
    drive.resize(target_basis.diagonal.len(), 0.0);

    type TGroups = BTreeMap<(usize, usize, usize, usize), Vec<(usize, f64)>>;
    let mut particles = TGroups::new();
    let mut holes = TGroups::new();
    for d in &scalar_basis.doubles {
        let t = hat(d.jp) * hbar.ladders.t2(d.jp, d.a, d.b, d.i, d.j);
        for (a, b, w) in legs(cs, d.a, d.b, d.jp) {
            particles.entry((d.i, d.j, b, d.jh)).or_default().push((a, w * t));
        }
        for (i, j, w) in legs(cs, d.i, d.j, d.jh) {
            holes.entry((d.a, d.b, j, d.jp)).or_default().push((i, w * t));
        }
    }

    let n_singles = target_basis.singles.len();
    for (ix, d) in target_basis.doubles.iter().enumerate() {
        let ix = ix + n_singles;
        for (a, s, w) in legs(cs, d.a, d.b, d.jp) {
            if let Some(row) = particles.get(&(d.i, d.j, s, d.jh)) {
                for &(b, vt) in row {
                    let f = w * angular.pair_factor(j(a), j(s), j(b), d.jp, d.jh)
                        / (hat(rank) * hat(d.jh));
                    drive[ix] += f * z[(a, b)] * vt;
                }
            }
        }
        for (i, s, w) in legs(cs, d.i, d.j, d.jh) {
            if let Some(row) = holes.get(&(d.a, d.b, s, d.jp)) {
                for &(h, vt) in row {
                    let f = -w * angular.pair_factor(j(h), j(s), j(i), d.jp, d.jh)
                        / (hat(rank) * hat(d.jp));
                    drive[ix] += f * z[(h, i)] * vt;
                }
            }
        }
    }
    drive
}
