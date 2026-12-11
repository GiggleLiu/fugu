//! Orthonormal particle and time-reversed hole tensors. A double couples
//! the particle pair first, then the hole pair, with hole phase (-1)^(Jh-Mh).

use crate::dcb::all_order::CoulombSpace;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Single {
    pub(crate) i: usize,
    pub(crate) a: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(crate) struct Double {
    pub(crate) i: usize,
    pub(crate) j: usize,
    pub(crate) jh: usize,
    pub(crate) a: usize,
    pub(crate) b: usize,
    pub(crate) jp: usize,
}

pub(crate) struct Basis {
    pub(crate) singles: Vec<Single>,
    pub(crate) doubles: Vec<Double>,
    pub(crate) diagonal: Vec<f64>,
    pub(crate) k: usize,
    pub(crate) parity: u8,
}

impl Basis {
    pub(crate) fn new(cs: &CoulombSpace, k: usize, parity: u8) -> Self {
        assert!(parity <= 1);
        let mut singles = Vec::new();
        let mut doubles = Vec::new();
        let mut diagonal = Vec::new();
        let ranks = |p: usize, q: usize| {
            let (u, v) = (&cs.orbs[p], &cs.orbs[q]);
            (u.j - v.j).abs() as usize..=(u.j + v.j) as usize
        };
        let pair_parity = |p: usize, q: usize| ((cs.orbs[p].l + cs.orbs[q].l) % 2) as u8;
        let e = |p: usize| cs.orbs[p].energy_au;
        for &i in &cs.core_indices {
            for &a in &cs.virt_indices {
                if pair_parity(a, i) == parity && ranks(a, i).contains(&k) {
                    singles.push(Single { i, a });
                    diagonal.push(e(a) - e(i));
                }
            }
        }
        // Keep the same pair and rank order as the spherical response basis.
        for (u, &i) in cs.core_indices.iter().enumerate() {
            for &j in &cs.core_indices[u..] {
                for jh in ranks(i, j).filter(|x| i != j || x.is_multiple_of(2)) {
                    for (v, &a) in cs.virt_indices.iter().enumerate() {
                        for &b in &cs.virt_indices[v..] {
                            if pair_parity(a, b) ^ pair_parity(i, j) != parity {
                                continue;
                            }
                            let pp = ranks(a, b);
                            let lo = (*pp.start()).max(jh.abs_diff(k));
                            let hi = (*pp.end()).min(jh.saturating_add(k));
                            for jp in (lo..=hi).filter(|x| a != b || x.is_multiple_of(2)) {
                                doubles.push(Double { i, j, jh, a, b, jp });
                                diagonal.push((e(a) + e(b)) - (e(i) + e(j)));
                            }
                        }
                    }
                }
            }
        }
        Self { singles, doubles, diagonal, k, parity }
    }
}
