//! Normal-ordered quasiparticle contractions. A line is a magnetic component
//! of a spherical orbital. Exterior amplitudes are stored through triples.
use std::collections::HashMap;

/// Sorted quasiparticle labels (particles first). Zero marks an unused slot.
#[derive(Clone, Copy, Default, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct Lines(u128);

impl Lines {
    pub fn from_sorted(lines: &[u16]) -> Self {
        Self(lines.iter().rev().fold(0, |x, &i| (x << 16) | u128::from(i)))
    }

    pub fn one(i: u16) -> Self {
        Self(u128::from(i))
    }

    /// Concatenate particles and holes, whose label ranges are disjoint.
    pub fn append(self, holes: Self) -> Self {
        Self(self.0 | (holes.0 << (16 * self.len())))
    }

    pub fn iter(self) -> impl Iterator<Item = u16> {
        std::iter::successors((self.0 != 0).then_some(self.0), |x| {
            (x >> 16 != 0).then_some(x >> 16)
        })
        .map(|x| x as u16)
    }

    #[cfg(test)]
    pub fn tail(self, skip: usize) -> Self {
        Self(self.0 >> (16 * skip))
    }

    pub fn len(self) -> usize {
        (128 - self.0.leading_zeros()).div_ceil(16) as usize
    }

    /// Extract an ordered derivative and its complement, with the parity of
    /// moving the selected lines to the front.
    pub fn split(self, mask: u8) -> (Self, Self, f64) {
        let (mut a, mut b, mut na, mut nb) = (0, 0, 0, 0);
        let mut odd = false;
        for (k, i) in self.iter().enumerate() {
            if mask & (1 << k) == 0 {
                b |= u128::from(i) << (16 * nb);
                nb += 1;
            } else {
                a |= u128::from(i) << (16 * na);
                na += 1;
                odd ^= nb % 2 != 0;
            }
        }
        (Self(a), Self(b), if odd { -1. } else { 1. })
    }

    pub fn wedge(self, other: Self) -> Option<(Self, f64)> {
        let (mut a, mut b) = (self.0, other.0);
        let mut odd = false;
        let mut result = 0;
        let mut pos = 0;
        let mut remaining = self.len();
        while a != 0 && b != 0 {
            let (i, j) = (a as u16, b as u16);
            if i == j {
                return None;
            }
            let line = if i < j {
                a >>= 16;
                remaining -= 1;
                i
            } else {
                b >>= 16;
                odd ^= !remaining.is_multiple_of(2);
                j
            };
            result |= u128::from(line) << pos;
            pos += 16;
        }
        debug_assert!(pos + (128 - (a | b).leading_zeros()) <= 96);
        result |= (a | b) << pos;
        Some((Self(result), if odd { -1. } else { 1. }))
    }

    fn np(self, last_particle: u16) -> usize {
        self.iter().take_while(|&a| a <= last_particle).count()
    }
}

pub(super) type Amplitudes = HashMap<Lines, f64>;
pub(super) type Terms = Vec<(Lines, f64)>;

pub(super) fn ordered<K: Ord>(map: HashMap<K, f64>) -> Vec<(K, f64)> {
    let mut terms: Vec<_> = map.into_iter().filter(|&(_, w)| w != 0.).collect();
    terms.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    terms
}

pub(super) fn masks(n: usize, k: usize) -> impl Iterator<Item = u8> {
    (0..(1u8 << n)).filter(move |m| m.count_ones() as usize == k)
}

#[derive(Clone, Copy)]
pub(super) struct Vertex {
    pub create: Lines,
    pub destroy: Lines,
    pub value: f64,
}

/// Coefficients of the derivatives of a single exterior amplitude. The sign
/// follows from applying annihilators in increasing line order.
pub(super) struct Cuts(HashMap<Lines, Terms>);

impl Cuts {
    pub fn new(terms: &[(Lines, f64)], n: usize) -> Self {
        let mut cuts = HashMap::<_, Terms>::new();
        for &(lines, value) in terms {
            for mask in masks(lines.len(), n) {
                let (cut, rest, sign) = lines.split(mask);
                cuts.entry(cut).or_default().push((rest, sign * value));
            }
        }
        Self(cuts)
    }

    pub fn get(&self, lines: Lines) -> &[(Lines, f64)] {
        self.0.get(&lines).map_or(&[], Vec::as_slice)
    }
}

/// Attach exactly n annihilation lines to one exterior factor. The remaining
/// annihilators cross the undifferentiated lines of that factor.
pub(super) fn attach(vertex: Vertex, cuts: &Cuts, n: usize, mut emit: impl FnMut(Vertex)) {
    for mask in masks(vertex.destroy.len(), n) {
        let (cut, destroy, sign) = vertex.destroy.split(mask);
        for &(rest, value) in cuts.get(cut) {
            if let Some((create, wedge)) = vertex.create.wedge(rest) {
                let cross = if (destroy.len() * rest.len()).is_multiple_of(2) { 1. } else { -1. };
                emit(Vertex {
                    create,
                    destroy,
                    value: sign * cross * wedge * vertex.value * value,
                });
            }
        }
    }
}

pub(super) fn combined(map: HashMap<(Lines, Lines), f64>) -> impl Iterator<Item = Vertex> {
    ordered(map).into_iter().map(|((create, destroy), value)| Vertex { create, destroy, value })
}

pub(super) fn add_vertex(map: &mut HashMap<(Lines, Lines), f64>, v: Vertex) {
    *map.entry((v.create, v.destroy)).or_default() += v.value;
}

/// Wick overlap ⟨G ∧ L | R ∧ C⟩. A routing partitions R into lines A
/// contracted with G and lines B contracted with L. C supplies the remaining
/// lines D to G and E to L. Contract the two opposite edges that minimize
/// the free particle and hole counts, then dot their two open indices.
pub(super) fn overlap(g: &Terms, l: &Terms, r: &Terms, c: &Terms, np: u16) -> f64 {
    let counts = |ts: &Terms| ts.first().map(|&(a, _)| [a.np(np), a.len() - a.np(np)]);
    let (Some(ng), Some(nl), Some(nr), Some(nc)) = (counts(g), counts(l), counts(r), counts(c))
    else {
        return 0.;
    };
    let mut value = 0.;
    for ap in 0..=ng[0].min(nr[0]) {
        for ah in 0..=ng[1].min(nr[1]) {
            let a = [ap, ah];
            let b = [nr[0] - ap, nr[1] - ah];
            let d = [ng[0] - ap, ng[1] - ah];
            if b[0] > nl[0] || b[1] > nl[1] || d[0] > nc[0] || d[1] > nc[1] {
                continue;
            }
            let e = [nl[0] - b[0], nl[1] - b[1]];
            debug_assert_eq!(nc, [d[0] + e[0], d[1] + e[1]]);
            let total = |x: [usize; 2]| x[0] + x[1];
            let bd = [b[0] + d[0], b[1] + d[1]];
            let ae = [a[0] + e[0], a[1] + e[1]];
            let rank = |x: [usize; 2]| (total(x), x[0]);
            let sign = |n: usize| if n.is_multiple_of(2) { 1. } else { -1. };
            if rank(bd) < rank(ae) {
                // Cuts A and E leave open labels (B,D).
                let x = partial(r, g, a, np);
                let y = partial(l, c, e, np);
                value += sign(total(b) * total(d) + (total(b) + total(d)) * total(e)) * dot(x, &y);
            } else {
                // Cuts B and D leave open labels (A,E).
                let x = partial(r, l, b, np);
                let y = partial(g, c, d, np);
                value += sign(total(b) * total(d) + total(a) * (total(b) + total(d))) * dot(x, &y);
            }
        }
    }
    value
}

type CutMatrix = HashMap<(Lines, Lines), f64>;

fn partial(x: &Terms, y: &Terms, [p, h]: [usize; 2], np: u16) -> CutMatrix {
    let cuts = Cuts::new(y, p + h);
    let mut values = HashMap::<_, f64>::new();
    for &(a, x) in x {
        for mask in masks(a.len(), p + h) {
            let (cut, rest, s) = a.split(mask);
            if cut.np(np) == p {
                for &(other, y) in cuts.get(cut) {
                    *values.entry((rest, other)).or_default() += s * x * y;
                }
            }
        }
    }
    values
}

fn dot(x: CutMatrix, y: &CutMatrix) -> f64 {
    ordered(x).into_iter().map(|(key, v)| v * y.get(&key).copied().unwrap_or_default()).sum()
}

pub(super) fn wedge_add(x: &Terms, y: &Terms, out: &mut Amplitudes) {
    for &(a, u) in x {
        for &(b, v) in y {
            if let Some((lines, sign)) = a.wedge(b) {
                *out.entry(lines).or_default() += sign * u * v;
            }
        }
    }
}
