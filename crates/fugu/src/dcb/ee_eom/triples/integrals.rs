//! Magnetic pair blocks of the T1-transformed Hamiltonian and its exact
//! directional derivative along the EOM singles vector.

use super::super::{action::SpinIntegrals, EeSector};
use crate::par::*;
use std::collections::BTreeMap;

struct PairBlock {
    npairs: usize,
    with_holes: usize,
    g: Vec<f64>,
}

pub(super) struct Integrals<'s, 'a> {
    native: &'s SpinIntegrals<'a>,
    blocks: Vec<PairBlock>,
    positions: Vec<(usize, usize)>,
    pub pairs: Vec<([usize; 2], i32, u8)>,
    pub f: Vec<f64>,
    pub no: usize,
    rotation: Vec<Vec<(usize, f64)>>,
}

fn pair_index(p: usize, q: usize) -> usize {
    q * (q - 1) / 2 + p
}

impl<'s, 'a> Integrals<'s, 'a> {
    pub fn new(sector: &'s EeSector<'a>, r1: &[(usize, usize, f64)]) -> Self {
        let spin = &sector.basis.spin;
        let so: Vec<_> = spin.occ.iter().chain(&spin.vir).collect();
        let no = spin.occ.len();
        let n = so.len();
        let v = &sector.action.v;
        let cs = sector.cs;
        let mut sorted = BTreeMap::<_, Vec<_>>::new();
        let mut pairs = Vec::new();
        for q in 0..n {
            for p in 0..q {
                let m = so[p].m2 + so[q].m2;
                let parity = ((cs.orbs[so[p].orb].l + cs.orbs[so[q].orb].l) % 2) as u8;
                sorted.entry((m, parity)).or_default().push([p, q]);
                pairs.push(([p, q], m, parity));
            }
        }
        let mut positions = vec![(0, 0); pairs.len()];
        let mut lists: Vec<_> = sorted.into_values().collect();
        for list in &mut lists {
            list.sort_by_key(|&[p, _]| p >= no);
        }
        for (k, list) in lists.iter().enumerate() {
            for (row, &[p, q]) in list.iter().enumerate() {
                positions[pair_index(p, q)] = (k, row);
            }
        }
        let blocks = lists
            .into_par_iter()
            .map(|pairs| {
                let npairs = pairs.len();
                let with_holes = pairs.partition_point(|&[p, _]| p < no);
                let mut g = Vec::with_capacity(with_holes * (2 * npairs - with_holes));
                for (row, &[p, q]) in pairs.iter().enumerate() {
                    let limit = if row < with_holes { npairs } else { with_holes };
                    for &[r, s] in &pairs[..limit] {
                        g.push(v.dressed(p, q, r, s));
                    }
                }
                PairBlock { npairs, with_holes, g }
            })
            .collect();
        let mut rotation = vec![Vec::new(); n];
        for &(i, a, value) in r1 {
            rotation[i].push((a + no, value));
            rotation[a + no].push((i, value));
        }
        let mut table =
            Self { native: v, blocks, positions, pairs, f: vec![0.; n * n], no, rotation };
        let mut core_position = vec![0; cs.orbs.len()];
        let mut virt_position = core_position.clone();
        for (k, &i) in cs.core_indices.iter().enumerate() {
            core_position[i] = k;
        }
        for (k, &a) in cs.virt_indices.iter().enumerate() {
            virt_position[a] = k;
        }
        let mut singles = Vec::new();
        for (i, h) in spin.occ.iter().enumerate() {
            for (a, p) in spin.vir.iter().enumerate() {
                if h.m2 == p.m2 && cs.orbs[h.orb].kappa == cs.orbs[p.orb].kappa {
                    let value = v.core.core.t1
                        [core_position[h.orb] * cs.virt_indices.len() + virt_position[p.orb]];
                    if value != 0. {
                        singles.push((i, no + a, value));
                    }
                }
            }
        }
        for p in 0..n {
            for q in 0..n {
                if so[p].m2 != so[q].m2 || cs.orbs[so[p].orb].kappa != cs.orbs[so[q].orb].kappa {
                    continue;
                }
                let ep = cs.orbs[so[p].orb].energy_au;
                let eq = cs.orbs[so[q].orb].energy_au;
                let mut f = if p == q { ep } else { 0. };
                for &(i, a, t) in &singles {
                    if p == a && q == i {
                        f += (ep - eq) * t;
                    }
                    f += table.g(p, i, q, a) * t;
                }
                table.f[p * n + q] = f;
            }
        }
        table
    }

    #[inline]
    pub fn g(&self, p: usize, q: usize, r: usize, s: usize) -> f64 {
        if p == q || r == s {
            return 0.;
        }
        let (left, i) = self.positions[pair_index(p.min(q), p.max(q))];
        let (right, j) = self.positions[pair_index(r.min(s), r.max(s))];
        if left != right {
            return 0.;
        }
        let block = &self.blocks[left];
        // Four-virtual integrals stay in their native radial factorization.
        let index = if i < block.with_holes {
            i * block.npairs + j
        } else if j < block.with_holes {
            block.with_holes * block.npairs + (i - block.with_holes) * block.with_holes + j
        } else {
            return self.native.dressed(p, q, r, s);
        };
        let x = block.g[index];
        if (p < q) == (r < s) {
            x
        } else {
            -x
        }
    }

    pub fn derivative(&self, [p, q]: [usize; 2], [r, s]: [usize; 2]) -> f64 {
        let mut value = 0.;
        if p >= self.no {
            for &(i, x) in &self.rotation[p] {
                value -= x * self.g(i, q, r, s);
            }
        }
        if q >= self.no {
            for &(i, x) in &self.rotation[q] {
                value -= x * self.g(p, i, r, s);
            }
        }
        if r < self.no {
            for &(a, x) in &self.rotation[r] {
                value += x * self.g(p, q, a, s);
            }
        }
        if s < self.no {
            for &(a, x) in &self.rotation[s] {
                value += x * self.g(p, q, r, a);
            }
        }
        value
    }

    /// The occupied-virtual block of the transformed Fock derivative. Its
    /// orbital-rotation commutator vanishes in this block. Normal ordering
    /// the derivative of the two-electron integral contributes this trace.
    pub fn f_derivative(&self, i: usize, a: usize) -> f64 {
        (0..self.no)
            .map(|j| self.rotation[j].iter().map(|&(b, r)| r * self.g(i, j, a, b)).sum::<f64>())
            .sum()
    }
}
