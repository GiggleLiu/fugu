//! Normal-ordered particle-hole strings. The cluster operator contains only
//! quasiparticle creators. Every connected commutator consumes at least one
//! annihilator and can only increase the number of creators. Thus four nested
//! commutators exhaust a two-electron Hamiltonian, and terms with more than
//! four creators can never reach an SD bra, even after differentiation.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

// Four quasiparticles suffice for every core SD or EA 2p1h bra. Orbital
// indices (unlike determinant occupation masks) do not limit the basis to 32 or 64 spins.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Word {
    pub ids: [u16; 4],
    n: u8,
}

impl Word {
    pub fn ids(&self) -> &[u16] {
        &self.ids[..self.n as usize]
    }

    fn push(&mut self, id: u16) {
        self.ids[self.n as usize] = id;
        self.n += 1;
    }

    pub fn sorted(ids: &[u16]) -> Self {
        let mut w = Self::default();
        for &id in ids {
            w.push(id);
        }
        w.ids[..ids.len()].sort_unstable();
        w
    }

    pub fn subsets(self) -> impl Iterator<Item = Word> {
        (0..(1u8 << self.n)).map(move |m| self.without(m))
    }

    fn without(&self, mask: u8) -> Self {
        let mut result = Self::default();
        for (i, &p) in self.ids().iter().enumerate() {
            if mask >> i & 1 == 0 {
                result.push(p);
            }
        }
        result
    }
}

#[inline]
pub(super) fn sign(count: usize) -> f64 {
    if count.is_multiple_of(2) {
        1.0
    } else {
        -1.0
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Normal {
    pub c: Word,
    pub a: Word,
}

// The annihilator word denotes the adjoint of its ascending creator word.
pub(super) fn ordered(operators: &[(u16, bool)], occupied: &[bool]) -> (Normal, f64) {
    let mut term = Normal::default();
    let mut inversions = 0;
    for &(p, electron_creation) in operators {
        let create = electron_creation != occupied[p as usize];
        if create {
            inversions += term.a.n as usize + term.c.ids().iter().filter(|&&q| q > p).count();
            term.c.push(p);
        } else {
            inversions += term.a.ids().iter().filter(|&&q| q < p).count();
            term.a.push(p);
        }
    }
    term.c.ids[..term.c.n as usize].sort_unstable();
    term.a.ids[..term.a.n as usize].sort_unstable();
    (term, sign(inversions))
}

mod kernel;
pub(super) use kernel::Kernel;

/// Emit the connected contractions in [C† A, X†]. A contraction mask selects
/// which annihilators differentiate X. Those that pass through X pick up its
/// current Grassmann parity. The zero-contraction term cancels exactly.
#[inline]
fn contract(normal: Normal, x: Word, c_max: u8, a_max: u8, mut emit: impl FnMut(Normal, f64)) {
    let mut shared = 0u8;
    let mut positions = [0; 4];
    for (i, p) in normal.a.ids().iter().enumerate() {
        if let Some(j) = x.ids().iter().position(|q| p == q) {
            positions[i] = j;
            shared |= 1 << i;
        }
    }
    let mut subset = shared;
    while subset != 0 {
        let selected = subset;
        subset = (subset - 1) & shared;
        let lines = selected.count_ones() as u8;
        if normal.c.n + x.n - lines > c_max || normal.a.n - lines > a_max {
            continue;
        }
        let mut removed = 0u8;
        let mut swaps = 0;
        for (i, &j) in positions[..normal.a.n as usize].iter().enumerate() {
            if selected >> i & 1 == 1 {
                swaps += j - (removed & ((1 << j) - 1)).count_ones() as usize;
                removed |= 1 << j;
            } else {
                swaps += x.n as usize - removed.count_ones() as usize;
            }
        }
        let mut creators = normal.c;
        for (j, &p) in x.ids().iter().enumerate() {
            if removed >> j & 1 == 0 {
                if normal.c.ids().contains(&p) {
                    break;
                }
                swaps += normal.c.ids().iter().filter(|&&q| q > p).count();
                creators.push(p);
            }
        }
        if creators.n == normal.c.n + x.n - removed.count_ones() as u8 {
            creators.ids[..creators.n as usize].sort_unstable();
            emit(Normal { c: creators, a: normal.a.without(selected) }, sign(swaps));
        }
    }
}

/// Index cluster amplitudes by their possible contraction lines. When a
/// Hamiltonian term already has three creators, at least three lines of a
/// T2 must contract to reach an SD bra. Looking up that triple directly
/// avoids scanning all doubles that share any one of those orbital indices.
pub(super) struct Cluster {
    pub terms: Vec<(Word, f64)>,
    by_spin: [Vec<Vec<usize>>; 2],
    by_subset: [HashMap<Word, Vec<usize>>; 2],
    pub allowed: Arc<HashSet<Word>>,
}

impl Cluster {
    pub fn new(
        n: usize,
        terms: impl IntoIterator<Item = (Word, f64)>,
        allowed: &Arc<HashSet<Word>>,
    ) -> Self {
        let terms: Vec<_> = terms.into_iter().filter(|(_, t)| *t != 0.0).collect();
        let mut by_spin = std::array::from_fn(|_| vec![Vec::new(); n]);
        let mut by_subset = std::array::from_fn(|_| HashMap::<Word, Vec<usize>>::new());
        for (i, (word, _)) in terms.iter().enumerate() {
            let rank = (word.n / 2 - 1) as usize;
            for &p in word.ids() {
                by_spin[rank][p as usize].push(i);
            }
            for part in word.subsets().filter(|w| w.n >= 2) {
                by_subset[rank].entry(part).or_default().push(i);
            }
        }
        Self { terms, by_spin, by_subset, allowed: Arc::clone(allowed) }
    }

    fn for_each(&self, k: Normal, c_max: u8, a_max: u8, mut f: impl FnMut(usize, Word, f64)) {
        for rank in 0..2 {
            let needed = (k.c.n + 2 * (1 + rank as u8))
                .saturating_sub(c_max)
                .max(k.a.n.saturating_sub(a_max))
                .max(1);
            if k.a.n < needed {
                continue;
            }
            if needed == 1 {
                for (i, &spin) in k.a.ids().iter().enumerate() {
                    for &j in &self.by_spin[rank][spin as usize] {
                        let (word, t) = self.terms[j];
                        if !k.a.ids()[..i].iter().any(|p| word.ids().contains(p)) {
                            f(j, word, t);
                        }
                    }
                }
            } else {
                for part in k.a.subsets().filter(|part| part.n == needed) {
                    if let Some(js) = self.by_subset[rank].get(&part) {
                        for &j in js {
                            let (word, t) = self.terms[j];
                            // Choose the first "needed" shared lines as the
                            // unique owner of this contraction.
                            if k.a
                                .ids()
                                .iter()
                                .filter(|p| word.ids().contains(p))
                                .take(needed as usize)
                                .eq(part.ids().iter())
                            {
                                f(j, word, t);
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(super) fn commutator(h: &Kernel, x: &Cluster) -> Kernel {
    commutator_block(h, x, 4, 4)
}

pub(super) fn commutator_block(h: &Kernel, x: &Cluster, c_max: u8, a_max: u8) -> Kernel {
    let mut result = h.empty_like();
    h.for_each(|op, value| accumulate_commutator(&mut result, op, value, x, c_max, a_max));
    result
}

#[inline]
fn accumulate_commutator(
    result: &mut Kernel,
    k: Normal,
    value: f64,
    x: &Cluster,
    c_max: u8,
    a_max: u8,
) {
    x.for_each(k, c_max, a_max, |_, word, t| {
        contract(k, word, c_max, a_max, |op, phase| {
            if x.allowed.contains(&op.c) {
                result.add(op, phase * value * t);
            }
        });
    });
}

// Contract the last commutator directly into the two energy functionals.
// For the core reference column all remaining annihilators must contract.
pub(super) fn contract_energy(
    h: &Kernel,
    x: &Cluster,
    weights: &HashMap<Normal, [f64; 2]>,
    a_max: u8,
) -> (f64, f64) {
    let mut result = [0.0; 2];
    h.for_each(|k, value| {
        x.for_each(k, 4, a_max, |_, word, t| {
            contract(k, word, 4, a_max, |op, phase| {
                if let Some(w) = weights.get(&op) {
                    let coeff = phase * value * t;
                    result[0] += coeff * w[0];
                    result[1] += coeff * w[1];
                }
            });
        });
    });
    (result[0], result[1])
}

// Reverse contraction of a linear combination of projected matrix elements
// with every coordinate of T, in one traversal of the Wick expansion.
pub(super) fn gradient(h: &Kernel, axes: &Cluster, weights: &Kernel) -> Vec<f64> {
    let mut result = vec![0.0; axes.terms.len()];
    h.for_each(|k, value| {
        axes.for_each(k, 3, 3, |j, word, t| {
            contract(k, word, 3, 3, |op, phase| {
                if let Some(w) = weights.get(&op) {
                    result[j] += w * phase * value * t;
                }
            });
        });
    });
    result
}

pub(super) fn dress(h: Kernel, cluster: &Cluster, order: usize) -> Kernel {
    let mut total = h;
    total.retain(|op| cluster.allowed.contains(&op.c));
    if order == 0 {
        return total;
    }
    let mut term = commutator(&total, cluster);
    for level in 1..=order {
        if term.len() == 0 {
            break;
        }
        // Every connected commutator consumes at least one annihilator.
        // Once a rank has been read, its buckets can hold the next Taylor
        // coefficient. The accumulated series reuses the larger allocation
        // when it takes ownership of each processed bucket.
        for i in 0..term.bucket_count() {
            let mut part = term.take_bucket(i);
            part.for_each_mut(|op, v| {
                *v /= level as f64;
                if level != order && op.a.n != 0 {
                    accumulate_commutator(&mut term, op, *v, cluster, 4, 4);
                }
            });
            total.merge_bucket(i, part);
        }
    }
    total
}

// Uncontracted spectators must be common to the bra and ket. At most 16
// subsets contribute to any matrix element, independent of orbital count.
pub(super) fn matrix_terms(bra: Word, ket: Word, mut f: impl FnMut(Normal, f64)) {
    let mut common = 0u8;
    let mut positions = [0; 4];
    for (i, p) in bra.ids().iter().enumerate() {
        if let Some(j) = ket.ids().iter().position(|q| q == p) {
            common |= 1 << i;
            positions[i] = j;
        }
    }
    let mut bra_mask = common;
    loop {
        let mut ket_mask = 0;
        let mut swaps = 0;
        for (i, &j) in positions[..bra.n as usize].iter().enumerate() {
            if bra_mask >> i & 1 == 1 {
                ket_mask |= 1 << j;
                swaps += bra.n as usize - 1 - i + ket.n as usize - 1 - j;
            }
        }
        f(Normal { c: bra.without(bra_mask), a: ket.without(ket_mask) }, sign(swaps));
        if bra_mask == 0 {
            break;
        }
        bra_mask = (bra_mask - 1) & common;
    }
}

mod core_hessian;
pub(super) use core_hessian::core_hessian;
