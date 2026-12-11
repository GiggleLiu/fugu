//! Exterior products of excitations in a reduced angular-momentum basis.
use super::parentage::Side;
use crate::angular::{wigner6j, wigner9j};
use crate::dcb::cc::basis::Basis;
use std::collections::{BTreeMap, HashMap};

/// Particle and hole multiplet IDs and twice their coupled angular momentum.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub(super) struct Ket {
    pub p: usize,
    pub h: usize,
    pub k: i32,
}
pub(super) type Vector = BTreeMap<Ket, f64>;
pub(super) fn hat(j: i32) -> f64 {
    f64::from(j + 1).sqrt()
}
pub(super) fn phase(j: i32) -> f64 {
    debug_assert_eq!(j % 2, 0);
    if j.rem_euclid(4) == 0 {
        1.
    } else {
        -1.
    }
}
pub(super) fn ranks(a: i32, b: i32) -> impl Iterator<Item = i32> {
    ((a - b).abs()..=a + b).step_by(2)
}
pub(super) fn racah(a: i32, b: i32, x: i32, c: i32, j: i32, y: i32) -> f64 {
    let [af, bf, xf, cf, jf, yf] = [a, b, x, c, j, y].map(|v| f64::from(v) * 0.5);
    phase(a + b + c + j) * hat(x) * hat(y) * wigner6j(af, bf, xf, cf, jf, yf)
}

pub(super) struct Products {
    pub side: Side,
    fusion: HashMap<(usize, usize), Vec<(usize, f64)>>,
    nine: HashMap<[i32; 9], f64>,
}
impl Products {
    pub fn new(side: Side) -> Self {
        Self { side, fusion: HashMap::new(), nine: HashMap::new() }
    }
    pub fn orbital(&mut self, p: usize) -> usize {
        self.side.add(0, p)[0].0
    }
    pub fn pair(&mut self, p: usize, q: usize, j: usize) -> usize {
        let one = self.orbital(p);
        self.side
            .add(one, q)
            .into_iter()
            .find(|(id, _)| self.side.j(*id) == 2 * j as i32)
            .unwrap()
            .0
    }
    pub fn sd(&mut self, b: &Basis) -> Vec<Ket> {
        let k = 2 * b.k as i32;
        let mut out = Vec::with_capacity(b.diagonal.len());
        for s in &b.singles {
            out.push(Ket { p: self.orbital(s.a), h: self.orbital(s.i), k });
        }
        for d in &b.doubles {
            out.push(Ket { p: self.pair(d.a, d.b, d.jp), h: self.pair(d.i, d.j, d.jh), k });
        }
        out
    }
    /// Couple the normalized creations for two sides in the indicated order.
    /// Removing one chosen subshell from the second factor resolves its identity
    /// with a divisor equal to that shell's occupation.
    fn fuse(&mut self, a: usize, b: usize) -> Vec<(usize, f64)> {
        if a == 0 {
            return vec![(b, 1.)];
        }
        if b == 0 {
            return vec![(a, 1.)];
        }
        if let Some(v) = self.fusion.get(&(a, b)) {
            return v.clone();
        }
        let bs = self.side.shells(b);
        let last = *bs.last().unwrap();
        if bs.len() == 1 {
            return self.side.add(a, last);
        }
        let mult = bs.iter().filter(|&&id| id == last).count() as f64;
        let (ja, jb) = (self.side.j(a), self.side.j(b));
        let one = self.orbital(last);
        let js = self.side.j(one);
        let mut sums = BTreeMap::<usize, f64>::new();
        for (parent, cut) in self.side.remove(b, last) {
            let jr = self.side.j(parent);
            for (inter, left) in self.fuse(a, parent) {
                let ji = self.side.j(inter);
                for (end, right) in self.side.add(inter, last) {
                    let je = self.side.j(end);
                    if (ja - jb).abs() <= je && je <= ja + jb {
                        *sums.entry(end).or_default() +=
                            cut * left * right * racah(ja, jr, ji, js, je, jb) / mult;
                    }
                }
            }
        }
        let result: Vec<_> = sums.into_iter().filter(|(_, w)| w.abs() > 2e-14).collect();
        self.fusion.insert((a, b), result.clone());
        result
    }
    /// The right factor is a scalar core excitation or its deexcitation adjoint.
    /// The hole tensor is an adjoint, so its annihilators appear in reverse
    /// order. Crossing the right particles over the left holes contributes
    /// (-1)^(h_left * p_right). Reversing the hole blocks contributes
    /// (-1)^(h_left * h_right), which cancels it since p_right = h_right.
    pub fn multiply(&mut self, x: &Vector, y: &Vector, limit: usize) -> Vector {
        let mut out = Vector::new();
        for (&a, &u) in x {
            for (&b, &v) in y {
                if u == 0.
                    || v == 0.
                    || self.side.shells(a.p).len() + self.side.shells(b.p).len() > limit
                {
                    continue;
                }
                debug_assert!(a.k == 0 || b.k == 0);
                let k = a.k + b.k;
                let [pa, ha, pb, hb] = [a.p, a.h, b.p, b.h].map(|i| self.side.j(i));
                let pp = self.fuse(a.p, b.p);
                if pp.is_empty() {
                    continue;
                }
                let hh = self.fuse(a.h, b.h);
                for &(p, pw) in &pp {
                    for &(h, hw) in &hh {
                        let (jp, jh) = (self.side.j(p), self.side.j(h));
                        if (jp - jh).abs() > k || jp + jh < k {
                            continue;
                        }
                        let key = [pa, ha, a.k, pb, hb, b.k, jp, jh, k];
                        let w = *self.nine.entry(key).or_insert_with(|| {
                            let [a, b, c, d, e, f, g, h, i] = key.map(|v| f64::from(v) * 0.5);
                            hat(key[2])
                                * hat(key[5])
                                * hat(jp)
                                * hat(jh)
                                * wigner9j(a, b, c, d, e, f, g, h, i)
                        });
                        *out.entry(Ket { p, h, k }).or_default() += u * v * pw * hw * w;
                    }
                }
            }
        }
        out
    }
    pub fn dress_t2(&mut self, t: &Vector, x: &Vector, limit: usize, sign: f64) -> Vector {
        let mut out = x.clone();
        let mut term = x.clone();
        for n in 1..=limit / 2 {
            term = self.multiply(&term, t, limit);
            if term.is_empty() {
                break;
            }
            for (&key, w) in &mut term {
                *w *= sign / n as f64;
                *out.entry(key).or_default() += *w;
            }
        }
        out
    }
}
pub(super) fn vector(ids: &[Ket], x: &[f64]) -> Vector {
    ids.iter().copied().zip(x.iter().copied()).filter(|(_, w)| *w != 0.).collect()
}
pub(super) fn dot(x: &Vector, y: &Vector) -> f64 {
    x.iter().map(|(id, w)| w * y.get(id).copied().unwrap_or_default()).sum()
}
