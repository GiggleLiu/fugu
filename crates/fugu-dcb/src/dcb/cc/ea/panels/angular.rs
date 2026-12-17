//! Racah rotation for a fixed exchange of angular lines. Each bit labels a
//! distinct line. Interning the coupling trees makes a cut a pair of indices.
use crate::{angular::wigner6j, dcb::cc::tensor::phase};
use std::{
    cell::RefCell,
    collections::HashMap,
    hash::{BuildHasherDefault, Hasher},
    ops::{Deref, DerefMut},
    rc::Rc,
};

// FxHash for the small integer keys in these private caches.
#[derive(Default)]
struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let (words, tail) = bytes.as_chunks::<8>();
        for &word in words {
            self.write_u64(u64::from_le_bytes(word));
        }
        if !tail.is_empty() {
            let mut word = [0; 8];
            word[..tail.len()].copy_from_slice(tail);
            self.write_u64(u64::from_le_bytes(word));
        }
    }
    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0.rotate_left(5) ^ value).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.write_u64(u64::from(value));
    }
    #[inline]
    fn write_i32(&mut self, value: i32) {
        self.write_u32(value as u32);
    }
    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.write_u64(u64::from(value));
    }
}

type Cache<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub(super) struct Spin(u32);

const VACUUM: Spin = Spin(0);

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct Node {
    rank: i32,
    lines: u16,
    children: [Spin; 2],
}

impl Node {
    fn is_pair(self) -> bool {
        self.children[0] != VACUUM
    }
}

#[derive(Clone)]
enum Cuts {
    Empty,
    One([(Spin, f64); 1]),
    Several(Rc<[(Spin, f64)]>),
}

impl Cuts {
    fn from_terms(mut terms: Vec<(Spin, f64)>) -> Self {
        match terms.len() {
            0 => Self::Empty,
            1 => Self::One([terms.pop().unwrap()]),
            _ => Self::Several(terms.into()),
        }
    }

    fn as_slice(&self) -> &[(Spin, f64)] {
        match self {
            Self::Empty => &[],
            Self::One(x) => x,
            Self::Several(xs) => xs,
        }
    }
}

pub(super) struct Recoupler {
    rotations: Cache<[i32; 6], f64>,
    nodes: Vec<Node>,
    index: Cache<Node, Spin>,
    cuts: Cache<(Spin, Spin), Cuts>,
}

thread_local! {
    static WORKER_CACHE: RefCell<Option<Recoupler>> = const { RefCell::new(None) };
}

/// The scalar and mixed diagrams and the two photon directions reuse
/// angular cuts on the same worker. All entries are independent of radial
/// orbitals. Taking ownership also permits nested evaluations on one thread.
pub(super) struct Worker(Option<Recoupler>);

impl Deref for Worker {
    type Target = Recoupler;
    fn deref(&self) -> &Recoupler {
        self.0.as_ref().unwrap()
    }
}

impl DerefMut for Worker {
    fn deref_mut(&mut self) -> &mut Recoupler {
        self.0.as_mut().unwrap()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        WORKER_CACHE.with(|cache| *cache.borrow_mut() = self.0.take());
    }
}

impl Default for Recoupler {
    fn default() -> Self {
        let vacuum = Node { rank: 0, lines: 0, children: [VACUUM; 2] };
        Self {
            rotations: Cache::default(),
            nodes: vec![vacuum],
            index: Cache::default(),
            cuts: Cache::default(),
        }
    }
}

impl Recoupler {
    pub(super) fn worker() -> Worker {
        Worker(Some(WORKER_CACHE.with(RefCell::take).unwrap_or_default()))
    }
    fn node(&self, x: Spin) -> Node {
        self.nodes[x.0 as usize]
    }

    fn intern(&mut self, node: Node) -> Spin {
        *self.index.entry(node).or_insert_with(|| {
            let id = Spin(self.nodes.len() as u32);
            self.nodes.push(node);
            id
        })
    }

    pub(super) fn line(&mut self, id: usize, rank: i32) -> Spin {
        self.intern(Node { rank, lines: 1 << id, children: [VACUUM; 2] })
    }

    pub(super) fn couple(&mut self, a: Spin, b: Spin, rank: i32) -> Spin {
        if a == VACUUM {
            return b;
        }
        if b == VACUUM {
            return a;
        }
        let lines = self.node(a).lines | self.node(b).lines;
        self.intern(Node { rank, lines, children: [a, b] })
    }

    /// Start a new group with fresh handles when the angular working set is
    /// full. Six-j values have no tree handles and survive the reset.
    pub(super) fn reset_if_full(&mut self) -> bool {
        const LIMIT: usize = 1024 * 1024;
        if self.nodes.len() + self.cuts.len() < LIMIT {
            return false;
        }
        self.cuts.clear();
        self.index.clear();
        self.nodes.truncate(1);
        if self.rotations.len() > LIMIT {
            self.rotations.clear();
        }
        true
    }

    fn rotate(&mut self, ranks: [i32; 6]) -> f64 {
        *self.rotations.entry(ranks).or_insert_with(|| {
            let [a, b, c, j, e, f] = ranks.map(|v| 0.5 * f64::from(v));
            phase(a + b + c + j)
                * ((2. * e + 1.) * (2. * f + 1.)).sqrt()
                * wigner6j(a, b, e, c, j, f)
        })
    }

    fn exchange(&self, a: Spin, b: Spin, rank: i32) -> f64 {
        let (a, b) = (self.node(a), self.node(b));
        phase(
            0.5 * f64::from(a.rank + b.rank - rank)
                + f64::from(a.lines.count_ones() * b.lines.count_ones()),
        )
    }

    // Remove the target coupling from the source. Remaining lines and their
    // angular momenta are shared by different choices of surrounding vertices.
    fn strip(&mut self, bra: Spin, ket: Spin) -> Cuts {
        if bra == ket {
            return Cuts::One([(VACUUM, 1.)]);
        }
        let (bn, kn) = (self.node(bra), self.node(ket));
        if bn.lines & kn.lines != bn.lines || (bn.lines == kn.lines && bn.rank != kn.rank) {
            return Cuts::Empty;
        }
        if let Some(cached) = self.cuts.get(&(bra, ket)) {
            return cached.clone();
        }
        let cuts = self.compute_cut(bra, ket, bn, kn);
        self.cuts.insert((bra, ket), cuts.clone());
        cuts
    }

    fn compute_cut(&mut self, bra: Spin, ket: Spin, bn: Node, kn: Node) -> Cuts {
        let [a, b] = bn.children;
        let [c, d] = kn.children;
        if bn.lines == kn.lines && bn.is_pair() && kn.is_pair() {
            // Orthogonality factorizes a complete cut if the daughter line
            // sets agree, including the reversed order of their two blocks.
            let sa = self.node(a).lines;
            let matched = if sa == self.node(c).lines {
                Some((c, d, 1.))
            } else if sa == self.node(d).lines {
                Some((d, c, self.exchange(c, d, kn.rank)))
            } else {
                None
            };
            if let Some((u, v, exchange)) = matched {
                let w = exchange * self.overlap(a, u) * self.overlap(b, v);
                return if w == 0. { Cuts::Empty } else { Cuts::One([(VACUUM, w)]) };
            }
        }
        let mut terms = Vec::<(Spin, f64)>::new();
        if bn.is_pair() {
            for &(tail, w) in self.strip(a, ket).as_slice() {
                for &(residual, v) in self.strip(b, tail).as_slice() {
                    let r = self.node(residual).rank;
                    if (bn.rank - r).abs() <= kn.rank && kn.rank <= bn.rank + r {
                        let f = self.rotate([
                            self.node(a).rank,
                            self.node(b).rank,
                            r,
                            kn.rank,
                            bn.rank,
                            self.node(tail).rank,
                        ]);
                        if f != 0. {
                            let value = w * v * f;
                            if let Some((_, sum)) =
                                terms.iter_mut().find(|(cut, _)| *cut == residual)
                            {
                                *sum += value;
                            } else {
                                terms.push((residual, value));
                            }
                        }
                    }
                }
            }
        } else if kn.is_pair() {
            let (first, second, sign) = if bn.lines & self.node(c).lines != 0 {
                (c, d, 1.)
            } else {
                (d, c, self.exchange(c, d, kn.rank))
            };
            let j2 = self.node(second).rank;
            for &(tail, w) in self.strip(bra, first).as_slice() {
                let jt = self.node(tail).rank;
                let low = (jt - j2).abs().max((kn.rank - bn.rank).abs());
                let high = (jt + j2).min(kn.rank + bn.rank);
                for r in (low..=high).step_by(2) {
                    let f = self.rotate([bn.rank, jt, j2, kn.rank, self.node(first).rank, r]);
                    if f != 0. {
                        terms.push((self.couple(tail, second, r), sign * w * f));
                    }
                }
            }
        }
        Cuts::from_terms(terms)
    }

    pub(super) fn overlap(&mut self, bra: Spin, ket: Spin) -> f64 {
        self.strip(bra, ket).as_slice().iter().map(|(_, w)| w).sum()
    }
}
