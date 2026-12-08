//! Wick coefficient storage. Five annihilator ranks allow each BCH term to
//! overwrite its predecessor after the lower ranks have been consumed.
use super::{Normal, Word};
use std::collections::HashMap;
use std::hash::Hash;

// A zero byte terminates a word. Spin ordinals 0 through 254 occupy bytes
// 1 through 255. The empty word and the ordinal-zero singleton remain distinct.
#[inline]
fn pack_word(w: Word) -> Option<u32> {
    if w.ids().last().is_some_and(|&p| p >= 255) {
        return None;
    }
    let bytes = u32::from_le_bytes(w.ids.map(|p| p as u8));
    const MASK: [u32; 5] = [0, 0xff, 0xffff, 0xffffff, u32::MAX];
    Some(bytes.wrapping_add(0x01010101) & MASK[w.n as usize])
}

#[inline]
fn pack(op: Normal) -> Option<u64> {
    Some(u64::from(pack_word(op.c)?) | (u64::from(pack_word(op.a)?) << 32))
}

#[inline]
fn unpack_word(k: u32) -> Word {
    Word {
        ids: k.to_le_bytes().map(|b| u16::from(b.saturating_sub(1))),
        n: 4 - (k.leading_zeros() / 8) as u8,
    }
}

#[inline]
fn unpack(k: u64) -> Normal {
    Normal { c: unpack_word(k as u32), a: unpack_word((k >> 32) as u32) }
}

pub(super) enum Bucket {
    Compact(HashMap<u64, f64>),
    Wide(HashMap<Normal, f64>),
}

impl Bucket {
    fn empty_like(&self) -> Self {
        match self {
            Self::Compact(_) => Self::Compact(HashMap::new()),
            Self::Wide(_) => Self::Wide(HashMap::new()),
        }
    }
    pub(super) fn for_each_mut(&mut self, mut f: impl FnMut(Normal, &mut f64)) {
        match self {
            Self::Compact(map) => {
                for (&key, v) in map {
                    f(unpack(key), v);
                }
            }
            Self::Wide(map) => {
                for (&op, v) in map {
                    f(op, v);
                }
            }
        }
    }
    pub(super) fn merge(&mut self, other: Self) {
        fn merge<K: Eq + Hash>(to: &mut HashMap<K, f64>, mut from: HashMap<K, f64>) {
            // Preserve the allocation already holding the larger set of keys.
            if from.len() > to.len() {
                std::mem::swap(to, &mut from);
            }
            for (k, v) in from {
                *to.entry(k).or_default() += v;
            }
        }
        match (self, other) {
            (Self::Compact(a), Self::Compact(b)) => merge(a, b),
            (Self::Wide(a), Self::Wide(b)) => merge(a, b),
            _ => unreachable!("BCH coefficient tables use the same orbital domain"),
        }
    }
}

pub(in super::super) struct Kernel {
    buckets: Vec<Bucket>,
    shards: usize,
}

impl Kernel {
    pub(in super::super) fn new(nspin: usize) -> Self {
        // Shard larger tables so growth of one hash table does not allocate
        // a second copy of an entire, potentially multi-gigabyte, rank block.
        let shards = if nspin > 32 { 16 } else { 1 };
        let buckets = (0..5 * shards)
            .map(|_| {
                if nspin <= 255 {
                    Bucket::Compact(HashMap::new())
                } else {
                    Bucket::Wide(HashMap::new())
                }
            })
            .collect();
        Self { buckets, shards }
    }
    pub(in super::super) fn from_terms(
        nspin: usize,
        terms: impl IntoIterator<Item = (Normal, f64)>,
    ) -> Self {
        let mut kernel = Self::new(nspin);
        for (op, v) in terms {
            kernel.insert(op, v);
        }
        kernel
    }
    pub(super) fn empty_like(&self) -> Self {
        Self { buckets: self.buckets.iter().map(Bucket::empty_like).collect(), shards: self.shards }
    }

    #[inline]
    fn slot(&self, op: Normal) -> usize {
        if self.shards == 1 {
            return op.a.n as usize;
        }
        let sample = u64::from(op.c.ids[0])
            | (u64::from(op.c.ids[1]) << 16)
            | (u64::from(op.a.ids[0]) << 32)
            | (u64::from(op.a.ids[1]) << 48);
        let shard = sample.wrapping_mul(0x9e3779b97f4a7c15) >> 60;
        op.a.n as usize * self.shards + shard as usize
    }
    pub(in super::super) fn get(&self, op: &Normal) -> Option<&f64> {
        match &self.buckets[self.slot(*op)] {
            Bucket::Compact(map) => map.get(&pack(*op)?),
            Bucket::Wide(map) => map.get(op),
        }
    }
    pub(in super::super) fn insert(&mut self, op: Normal, v: f64) {
        let slot = self.slot(op);
        match &mut self.buckets[slot] {
            Bucket::Compact(map) => {
                map.insert(pack(op).expect("spin ordinal outside compact basis"), v);
            }
            Bucket::Wide(map) => {
                map.insert(op, v);
            }
        }
    }
    pub(in super::super) fn add(&mut self, op: Normal, v: f64) {
        let slot = self.slot(op);
        match &mut self.buckets[slot] {
            Bucket::Compact(map) => {
                *map.entry(pack(op).expect("spin ordinal outside compact basis")).or_default() += v
            }
            Bucket::Wide(map) => *map.entry(op).or_default() += v,
        }
    }
    pub(in super::super) fn len(&self) -> usize {
        self.buckets
            .iter()
            .map(|b| match b {
                Bucket::Compact(map) => map.len(),
                Bucket::Wide(map) => map.len(),
            })
            .sum()
    }
    pub(in super::super) fn for_each(&self, mut f: impl FnMut(Normal, f64)) {
        for b in &self.buckets {
            match b {
                Bucket::Compact(map) => {
                    for (&key, &v) in map {
                        f(unpack(key), v);
                    }
                }
                Bucket::Wide(map) => {
                    for (&op, &v) in map {
                        f(op, v);
                    }
                }
            }
        }
    }
    pub(super) fn retain(&mut self, mut keep: impl FnMut(Normal) -> bool) {
        for b in &mut self.buckets {
            match b {
                Bucket::Compact(map) => map.retain(|key, _| keep(unpack(*key))),
                Bucket::Wide(map) => map.retain(|op, _| keep(*op)),
            }
        }
    }
    pub(super) fn bucket_count(&self) -> usize {
        self.buckets.len()
    }
    pub(super) fn take_bucket(&mut self, i: usize) -> Bucket {
        let empty = self.buckets[i].empty_like();
        std::mem::replace(&mut self.buckets[i], empty)
    }
    pub(super) fn merge_bucket(&mut self, i: usize, part: Bucket) {
        self.buckets[i].merge(part);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::AxialSpace;
    use super::*;
    use crate::dcb::all_order::{solve_ccsd_core, CoulombSpace, LccsdConfig};
    use crate::dcb::dirac_fock::{DcbConfig, DiracFockAtom};

    #[test]
    fn byte_keys_round_trip_every_word_length_and_preserve_the_wide_domain() {
        let mut small = Kernel::new(255);
        let mut wide = Kernel::new(256);
        let mut expected = HashMap::new();
        for c in 0..=4 {
            for a in 0..=4 {
                let op = Normal {
                    c: Word::sorted(&[0, 42, 128, 254][..c]),
                    a: Word::sorted(&[0, 64, 173, 254][..a]),
                };
                let value = (c * 7 + a) as f64 + 0.25;
                small.insert(op, value);
                wide.insert(op, value);
                expected.insert(op, value);
            }
        }
        for storage in [&small, &wide] {
            let mut decoded = HashMap::new();
            storage.for_each(|op, v| {
                decoded.insert(op, v);
            });
            assert_eq!(decoded, expected);
            assert_eq!(storage.len(), 25);
        }
        let beyond = Normal { c: Word::sorted(&[0, 255, 256, u16::MAX]), a: Word::sorted(&[255]) };
        assert_eq!(small.get(&beyond), None);
        wide.insert(beyond, -3.5);
        assert_eq!(wide.get(&beyond), Some(&-3.5));
        let mut found = false;
        wide.for_each(|op, v| {
            if op == beyond {
                assert_eq!(v, -3.5);
                found = true;
            }
        });
        assert!(found);
    }

    #[test]
    fn compact_streaming_bch_matches_wide_taylor_series_on_lithium() {
        let mut dc = DcbConfig::coulomb_only(3, Some(7), 1);
        dc.l_max = 1;
        dc.n_spans = 20;
        dc.r_max = 30.;
        let df = DiracFockAtom::solve(dc);
        let cfg = LccsdConfig {
            l_max: 1,
            n_virt_per_kappa: 2,
            k_max: 2,
            tol: 1e-13,
            ..Default::default()
        };
        let cs = CoulombSpace::build(&df, &cfg);
        let cc = solve_ccsd_core(&cs, &cfg);
        let ax = AxialSpace::new(&cs, &cc).unwrap();
        let bare = ax.spins.hamiltonian(&cs);
        let mut wide = Kernel::new(256);
        let mut many_buckets = Kernel::new(255);
        let mut term = Kernel::new(256);
        bare.for_each(|op, v| {
            if ax.cluster.allowed.contains(&op.c) {
                wide.insert(op, v);
                many_buckets.insert(op, v);
                term.insert(op, v);
            }
        });
        for n in 1..=4 {
            let comm = super::super::commutator(&term, &ax.cluster);
            term = Kernel::new(256);
            comm.for_each(|op, v| {
                let v = v / n as f64;
                term.insert(op, v);
                wide.add(op, v);
            });
        }
        let sharded = super::super::dress(many_buckets, &ax.cluster, 4);
        let mut worst = 0.0_f64;
        for packed in [&ax.hbar, &sharded] {
            assert_eq!(packed.len(), wide.len());
            wide.for_each(|op, v| {
                worst = worst.max((packed.get(&op).expect("missing packed coefficient") - v).abs());
            });
        }
        assert!(worst < 1e-11, "largest BCH coefficient error {worst:e}");
    }
}
