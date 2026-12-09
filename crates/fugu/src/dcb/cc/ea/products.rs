//! Products of core excitation tensors with attachment amplitudes. Only the
//! 3p2h and 4p3h terms can return to the EA space under the Hamiltonian.
//! Grouping by radial occupation eliminates overlaps between distinct shells.

use super::coupled::{Overlaps, Tensor};
use super::EaHamiltonian;
use crate::dcb::bspline::j_from_kappa;
use crate::dcb::cc::{
    basis::Basis,
    hbar::RadialHBar,
    sector_2p2h::Sector,
    tensor::{hat, pair_norm, phase},
};
use std::{collections::BTreeMap, ops::RangeInclusive};

#[derive(Clone)]
pub(super) struct Expansion {
    rank: i32,
    terms: BTreeMap<Vec<usize>, Vec<(Tensor, f64)>>,
}

// Coefficient for coupling the longitudinal component of a tensor to the
// standard EA component. Arguments and output use doubled angular momenta.
pub(super) fn longitudinal(k: i32, j: i32, out: i32) -> f64 {
    if k == 0 {
        return if j == out { 1. } else { 0. };
    }
    if k != 2 {
        return 0.;
    }
    if j == 2 && out == 0 {
        return -1. / 3f64.sqrt();
    }
    let jf = 0.5 * f64::from(j);
    let v = match out - j {
        0 if j > 0 => 0.5 / (jf * (jf + 1.)).sqrt(),
        2 => (((jf + 1.).powi(2) - 0.25) / ((jf + 1.) * (2. * jf + 1.))).sqrt(),
        -2 if j >= 3 => -((jf * jf - 0.25) / (jf * (2. * jf + 1.))).sqrt(),
        _ => return 0.,
    };
    phase(1. + 0.5 * f64::from(j - out)) * v
}

impl Expansion {
    fn new(rank: i32) -> Self {
        Self { rank, terms: BTreeMap::new() }
    }
    fn add(&mut self, t: Tensor, v: f64) {
        if v != 0. {
            let mut ids = Vec::with_capacity(t.size());
            t.orbitals(&mut ids);
            ids.sort_unstable();
            if !t.admissible(&ids) {
                return;
            }
            self.terms.entry(ids).or_default().push((t, v));
        }
    }
    fn from_term(t: Tensor, v: f64) -> Self {
        let mut e = Self::new(t.rank());
        e.add(t, v);
        e
    }
    fn orbital(h: &RadialHBar<'_>, p: usize) -> Tensor {
        Tensor::orbital(p, h.cs.orbs[p].j)
    }

    pub fn basis_ea(ea: &EaHamiltonian<'_>) -> Vec<Self> {
        let j = (2. * j_from_kappa(ea.kappa)) as i32;
        let t = |p| Self::orbital(&ea.hbar, p);
        ea.singles
            .iter()
            .map(|&p| Self::from_term(t(p), 1.))
            .chain(ea.pairs.iter().map(|p| {
                Self::from_term(
                    t(p.a).couple(&t(p.b), 2 * p.jp as i32).couple(&t(p.i), j),
                    pair_norm(p.a, p.b),
                )
            }))
            .collect()
    }

    pub fn ea(ea: &EaHamiltonian<'_>, v: &[f64]) -> Self {
        assert_eq!(ea.dimension(), v.len());
        Self::combine((2. * j_from_kappa(ea.kappa)) as i32, Self::basis_ea(ea), v)
    }

    fn core_basis(h: &RadialHBar<'_>, b: &Basis) -> Vec<Self> {
        let k = 2 * b.k as i32;
        let t = |p| Self::orbital(h, p);
        b.singles
            .iter()
            .map(|s| Self::from_term(t(s.a).couple(&t(s.i), k), 1.))
            .chain(b.doubles.iter().map(|d| {
                let pair = t(d.a).couple(&t(d.b), 2 * d.jp as i32);
                let holes = t(d.i).couple(&t(d.j), 2 * d.jh as i32);
                // The excitation removes the two core electrons in reverse order.
                Self::from_term(pair.couple(&holes, k), -pair_norm(d.a, d.b) * pair_norm(d.i, d.j))
            }))
            .collect()
    }

    fn combine(rank: i32, basis: Vec<Self>, v: &[f64]) -> Self {
        assert_eq!(basis.len(), v.len());
        let mut e = Self::new(rank);
        for (u, &x) in basis.into_iter().zip(v).filter(|(_, x)| **x != 0.) {
            for (ids, ts) in u.terms {
                e.terms.entry(ids).or_default().extend(ts.into_iter().map(|(t, w)| (t, w * x)));
            }
        }
        e
    }

    pub fn core(s: &Sector<'_>, v: &[f64]) -> Self {
        Self::combine(2 * s.basis.k as i32, Self::core_basis(&s.hbar, &s.basis), v)
    }

    pub fn product(&self, b: &Self, out: i32, sizes: RangeInclusive<usize>) -> Self {
        let mut e = Self::new(out);
        let cg = longitudinal(self.rank, b.rank, out);
        if cg == 0. {
            return e;
        }
        for (ids, left) in &self.terms {
            for (js, right) in &b.terms {
                if !sizes.contains(&(ids.len() + js.len())) {
                    continue;
                }
                for (x, u) in left {
                    for (y, v) in right {
                        e.add(x.couple(y, out), cg * u * v);
                    }
                }
            }
        }
        e
    }

    pub fn dot(&self, b: &Self) -> f64 {
        self.contract(b, &mut Overlaps::default())
    }

    pub(super) fn contract(&self, b: &Self, angular: &mut Overlaps) -> f64 {
        let (small, large) = if self.terms.len() <= b.terms.len() { (self, b) } else { (b, self) };
        small
            .terms
            .iter()
            .filter_map(|(key, x)| Some((key, x, large.terms.get(key)?)))
            .map(|(key, x, y)| {
                let mut sum = 0.;
                for (t, u) in x {
                    for (s, v) in y {
                        sum += u * v * angular.dot(t, s, key);
                    }
                }
                sum
            })
            .sum()
    }

    pub fn h_tail(&self, h: &RadialHBar<'_>) -> Self {
        HExterior::new(h).apply(self)
    }

    pub fn d_tail(&self, h: &RadialHBar<'_>, out: i32, reduced: &[f64]) -> Self {
        let mut field = Self::new(2);
        let n = h.cs.orbs.len();
        for &i in &h.cs.core_indices {
            for &a in &h.cs.virt_indices {
                let v = reduced[i * n + a];
                if v != 0. {
                    let (i, a) = (Self::orbital(h, i), Self::orbital(h, a));
                    if (i.rank() - a.rank()).abs() <= 2 {
                        let sign = phase(0.5 * f64::from(a.rank() - i.rank()));
                        field.add(a.couple(&i, 2), sign * v / 3f64.sqrt());
                    }
                }
            }
        }
        field.product(self, out, 5..=5)
    }

    pub fn gradient(&self, sector: &Sector<'_>, right: &Self) -> Vec<f64> {
        let mut angular = Overlaps::default();
        Self::core_basis(&sector.hbar, &sector.basis)
            .iter()
            .map(|x| self.contract(&x.product(right, self.rank, 5..=7), &mut angular))
            .collect()
    }

    pub fn sd(&self, sector: &Sector<'_>) -> Vec<f64> {
        Self::core_basis(&sector.hbar, &sector.basis).iter().map(|x| x.dot(self)).collect()
    }
}

/// The scalar reference row and the three-leg substitutions that connect
/// an EA bra to the exterior. For response at several frequencies, each
/// occupied or virtual substitution is built once on first use.
pub(super) struct HExterior<'h, 'a> {
    h: &'h RadialHBar<'a>,
    scalar: Expansion,
    substitutions: Vec<std::cell::OnceCell<Vec<(Tensor, f64)>>>,
}

impl<'h, 'a> HExterior<'h, 'a> {
    pub fn new(h: &'h RadialHBar<'a>) -> Self {
        let b = Basis::new(h.cs, 0, 0);
        let weights: Vec<_> = b
            .singles
            .iter()
            .map(|s| hat(h.cs.orbs[s.i].j) * h.f(s.i, s.a))
            .chain(
                b.doubles
                    .iter()
                    .map(|d| hat(d.jh as f64) * h.ladders.oovv(d.jh, d.i, d.j, d.a, d.b)),
            )
            .collect();
        let scalar = Expansion::combine(0, Expansion::core_basis(h, &b), &weights);
        Self {
            h,
            scalar,
            substitutions: (0..h.cs.orbs.len()).map(|_| std::cell::OnceCell::new()).collect(),
        }
    }

    fn vertices(&self, d: usize) -> &[(Tensor, f64)] {
        self.substitutions[d].get_or_init(|| {
            let h = self.h;
            let cs = h.cs;
            let t = |id| Expansion::orbital(h, id);
            let mut vertices = Vec::new();
            let hole = cs.orbs[d].is_core;
            let (same, other) = if hole {
                (&cs.core_indices, &cs.virt_indices)
            } else {
                (&cs.virt_indices, &cs.core_indices)
            };
            let jd = cs.orbs[d].j;
            for (first, &a) in same.iter().enumerate() {
                for &b in &same[first..] {
                    let (ja, jb) = (cs.orbs[a].j, cs.orbs[b].j);
                    for &i in other {
                        let ji = cs.orbs[i].j;
                        let low = (ja - jb).abs().max((jd - ji).abs()) as usize;
                        let high = (ja + jb).min(jd + ji) as usize;
                        for p in (low..=high).filter(|p| a != b || p.is_multiple_of(2)) {
                            let g = if hole {
                                h.mixed.g_hh_vo(p, a, b, i, d)
                            } else {
                                -h.mixed.g_ov_vv(p, i, d, a, b)
                            };
                            if g == 0. {
                                continue;
                            }
                            let vertex =
                                t(a).couple(&t(b), 2 * p as i32).couple(&t(i), (2. * jd) as i32);
                            let coeff = hat(p as f64) / hat(jd) * pair_norm(a, b) * g;
                            vertices.push((vertex, coeff));
                        }
                    }
                }
            }
            vertices
        })
    }

    pub fn apply(&self, left: &Expansion) -> Expansion {
        let mut result = self.scalar.product(left, left.rank, 5..=7);
        // A two-electron de-excitation can also replace a single constituent
        // of a 2p1h bra by three constituents with the same total j.
        for (ids, row) in &left.terms {
            if ids.len() != 3 {
                continue;
            }
            for (n, &d) in ids.iter().enumerate() {
                if n > 0 && ids[n - 1] == d {
                    continue;
                }
                for (vertex, coeff) in self.vertices(d) {
                    for (bra, amp) in row {
                        let mut terms = Vec::new();
                        bra.substitute(d, vertex, &mut terms);
                        for v in terms {
                            result.add(v, coeff * amp);
                        }
                    }
                }
            }
        }
        result
    }
}
