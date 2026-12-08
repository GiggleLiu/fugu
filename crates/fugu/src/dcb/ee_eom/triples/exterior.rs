//! Exterior algebra in the quasiparticle vacuum. Virtual creators come first,
//! followed by hole creators in reversed occupied order. A sorted monomial
//! thus has exactly the phase of the canonical electronic excitation.

use std::collections::HashMap;

pub(super) type Field<const K: usize> = HashMap<[usize; K], f64>;

pub(super) fn signed_sort<const K: usize>(mut indices: [usize; K]) -> ([usize; K], f64) {
    let mut sign = 1.;
    for k in 1..K {
        let mut j = k;
        while j > 0 && indices[j] < indices[j - 1] {
            indices.swap(j, j - 1);
            sign = -sign;
            j -= 1;
        }
    }
    if indices.windows(2).any(|w| w[0] == w[1]) {
        sign = 0.;
    }
    (indices, sign)
}

pub(super) fn add<const K: usize>(field: &mut Field<K>, indices: [usize; K], value: f64) {
    let (key, sign) = signed_sort(indices);
    if sign != 0. && value != 0. {
        *field.entry(key).or_default() += sign * value;
    }
}

pub(super) struct WedgeRows {
    n: usize,
    rows: HashMap<[usize; 3], Vec<f64>>,
}

impl WedgeRows {
    pub fn new(n: usize) -> Self {
        Self { n, rows: HashMap::new() }
    }

    pub fn add(&mut self, triple: [usize; 3], index: usize, value: f64) {
        if value == 0. {
            return;
        }
        let (key, sign) = signed_sort(triple);
        if sign != 0. {
            self.rows.entry(key).or_insert_with(|| vec![0.; self.n])[index] += sign * value;
        }
    }

    pub fn contract(&self, x: [usize; 3], other: &Self, y: [usize; 3]) -> f64 {
        match (self.rows.get(&x), other.rows.get(&y)) {
            (Some(a), Some(b)) => a.iter().zip(b).map(|(a, b)| a * b).sum(),
            _ => 0.,
        }
    }
}

/// Derivatives of a doubles tensor, indexed by the labels differentiated in
/// ascending order. The coordinates that survive are kept in wedge order.
pub(super) struct Doubles {
    pub value: Field<4>,
    pub first: Vec<Vec<([usize; 3], f64)>>,
    pub second: HashMap<[usize; 2], Vec<([usize; 2], f64)>>,
    pub third: HashMap<[usize; 3], Vec<(usize, f64)>>,
    pub gradient: WedgeRows,
}

impl Doubles {
    pub fn new(n: usize, entries: impl IntoIterator<Item = ([usize; 4], f64)>) -> Self {
        let mut tensor = Self {
            value: Field::new(),
            first: vec![Vec::new(); n],
            second: HashMap::new(),
            third: HashMap::new(),
            gradient: WedgeRows::new(n),
        };
        for (indices, v) in entries {
            if v == 0. {
                continue;
            }
            tensor.value.insert(indices, v);
            for i in 0..4 {
                let rest = std::array::from_fn(|k| indices[k + usize::from(k >= i)]);
                let sign = if i % 2 == 0 { 1. } else { -1. };
                tensor.first[indices[i]].push((rest, sign * v));
                tensor.gradient.add(rest, indices[i], sign * v);
                tensor.third.entry(rest).or_default().push((indices[i], -sign * v));
                for j in i + 1..4 {
                    let mut keep = (0..4).filter(|&k| k != i && k != j).map(|k| indices[k]);
                    let rest = [keep.next().unwrap(), keep.next().unwrap()];
                    let sign = if (i + j - 1) % 2 == 0 { 1. } else { -1. };
                    tensor
                        .second
                        .entry([indices[i], indices[j]])
                        .or_default()
                        .push((rest, sign * v));
                }
            }
        }
        tensor
    }
}

/// A normal-ordered electron string translated into quasiparticle creators
/// and left derivatives. Derivatives are listed in order of application.
#[derive(Clone, Copy)]
pub(super) struct StringTerm {
    pub c: [usize; 4],
    pub d: [usize; 4],
    pub nc: usize,
    pub nd: usize,
    pub sign: f64,
}

impl StringTerm {
    pub fn electronic(ops: &[(usize, bool)], no: usize, n: usize) -> Self {
        let mut op = Self { c: [0; 4], d: [0; 4], nc: 0, nd: 0, sign: 1. };
        for &(p, creates) in ops {
            let q = if p < no { n - 1 - p } else { p - no };
            if creates == (p >= no) {
                if op.nd % 2 == 1 {
                    op.sign = -op.sign;
                }
                op.c[op.nc] = q;
                op.nc += 1;
            } else {
                op.d[op.nd] = q;
                op.nd += 1;
            }
        }
        op.d[..op.nd].reverse();
        for slice in [&mut op.c[..op.nc], &mut op.d[..op.nd]] {
            for i in 1..slice.len() {
                let mut j = i;
                while j > 0 && slice[j] < slice[j - 1] {
                    slice.swap(j, j - 1);
                    op.sign = -op.sign;
                    j -= 1;
                }
            }
        }
        op
    }

    pub fn two([p, q]: [usize; 2], [r, s]: [usize; 2], no: usize, n: usize) -> Self {
        Self::electronic(&[(p, true), (q, true), (s, false), (r, false)], no, n)
    }

    pub fn one(p: usize, q: usize, no: usize, n: usize) -> Self {
        Self::electronic(&[(p, true), (q, false)], no, n)
    }
}

/// Shuffle sign for the two factors differentiated by an ordered Leibniz rule.
pub(super) fn shuffle<const N: usize>(mask: usize) -> f64 {
    let mut inversions = 0u32;
    for j in 0..N {
        if mask & (1 << j) == 0 {
            inversions += (mask & ((1 << j) - 1)).count_ones();
        }
    }
    if inversions.is_multiple_of(2) {
        1.
    } else {
        -1.
    }
}
