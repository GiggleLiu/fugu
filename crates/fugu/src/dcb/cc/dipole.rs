//! Right and left E1 vertices for a closed-shell CCSD reference.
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
fn legs(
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
    recouplings: HashMap<[usize; 7], f64>,
    lifts: HashMap<[usize; 5], f64>,
}

impl Angular {
    fn pair_factor(&mut self, jp: f64, js: f64, jq: f64, bra: usize, ket: usize) -> f64 {
        *self
            .lifts
            .entry([(2. * jp) as usize, (2. * js) as usize, (2. * jq) as usize, bra, ket])
            .or_insert_with(|| lift(jp, jq, js, bra as f64, ket as f64, 1.0))
    }
    /// Project the exterior product of a rank-one excitation and a rank-l
    /// excitation onto the normalized ((ab)Jp (ij)Jh)K pair coordinates.
    /// Only l=0,K=1 and l=1,K=0 enter the ground-state E1 vertices.
    fn wedge(
        &mut self,
        cs: &CoulombSpace,
        d: &Double,
        l: usize,
        k: usize,
        mut emit: impl FnMut(usize, usize, usize, usize, f64),
    ) {
        let couple = if k == 0 { -1.0 / hat(1) } else { 1.0 };
        let scale = couple * hat(1) * hat(l) * hat(d.jp) * hat(d.jh);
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
                    wigner9j(ja, ji, 1.0, jb, jj, l as f64, d.jp as f64, d.jh as f64, k as f64)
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

/// Single-excitation part of the similarity-transformed rank-one tensor on the reference.
pub(super) fn right_singles(h: &RadialHBar<'_>, singles: &[Single], z: &Mat<f64>) -> Vec<f64> {
    let scalar = Basis::new(h.cs, 0, 0);
    singles_with(h, singles, &scalar.doubles, z)
}

fn singles_with(
    h: &RadialHBar<'_>,
    singles: &[Single],
    doubles: &[Double],
    z: &Mat<f64>,
) -> Vec<f64> {
    let cs = h.cs;
    let mut angular = Angular::default();
    let index: HashMap<_, _> = singles.iter().enumerate().map(|(n, s)| ((s.i, s.a), n)).collect();
    let mut drive: Vec<_> = singles.iter().map(|s| z[(s.a, s.i)] / hat(1)).collect();
    for d in doubles {
        let t = hat(d.jp) * h.ladders.t2(d.jp, d.a, d.b, d.i, d.j);
        angular.wedge(cs, d, 1, 0, |i, a, hole, b, w| {
            if let Some(&n) = index.get(&(hole, b)) {
                drive[n] += w * phase(cs.orbs[a].j - cs.orbs[i].j) * z[(i, a)] * t / hat(1);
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
    let mut angular = Angular::default();
    let cs = even.space();
    let j = |p: usize| cs.orbs[p].j;
    let zt = |p, q| phase(j(p) - j(q)) * z[(q, p)];
    let (e, o) = (&even.basis, &odd.basis);
    let n = cs.orbs.len();
    let mut scalar_l1 = Mat::<f64>::zeros(n, n);
    for (s, &l) in e.singles.iter().zip(lambda) {
        scalar_l1[(s.i, s.a)] = l;
    }
    let mut drive = singles_with(&even.hbar, &o.singles, &e.doubles, z);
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
        left[ix] = v / hat(1);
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
        angular.wedge(cs, d, 1, 0, |i, a, h, b, w| {
            if let Some(&ix) = odd_indices.get(&(h, b)) {
                let t_part = w * zt(a, i) * t / hat(1);
                u[(h, b)] += t_part;
                left[ix] += w * z[(a, i)] * l / hat(1);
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
                        / (hat(1) * hat(d.jh));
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
                        / (hat(1) * hat(d.jp));
                    drive[ix] += f * z[(h, i)] * v.t;
                    left[ix] += f * zt(h, i) * v.l;
                }
            }
        }
        angular.wedge(cs, d, 0, 1, |i, a, h, b, w| {
            left[ix] += w * zt(a, i) / hat(1) * scalar_l1[(h, b)];
        });
    }

    // Connected part of <Λ₂|D' T₂ R₁>. Two contractions use the scalar
    // one-particle/one-hole densities. The third joins Λ₂ to u=(D'_ov T₂)₁.
    let hh = density(cs, &holes);
    let pp = density(cs, &particles);
    for (ix, s) in o.singles.iter().enumerate() {
        for &m in &cs.core_indices {
            left[ix] -= zt(s.a, m) * hh[(m, s.i)] / hat(1);
        }
        for &a in &cs.virt_indices {
            left[ix] -= zt(a, s.i) * pp[(a, s.a)] / hat(1);
        }
    }
    for (d, &l) in e.doubles.iter().zip(&lambda[e.singles.len()..]) {
        angular.wedge(cs, d, 1, 0, |i, a, h, b, w| {
            if let Some(&ix) = odd_indices.get(&(h, b)) {
                left[ix] += w * l * u[(i, a)];
            }
        });
    }
    (drive, left)
}
