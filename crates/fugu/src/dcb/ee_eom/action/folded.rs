//! The two internal lines of the induced three-body vertex carry a particle
//! and a hole, or two like orbitals. Magnetic projection and parity fix the
//! symmetry of the fourth spin orbital given the other three.

use super::integrals::SpinIntegrals;
use super::pairs::Vertices;
use crate::par::*;
use std::collections::BTreeMap;

pub(super) struct Folded {
    // <ij||ab> and T(ab,ij) share the same symmetry and antisymmetric pair order.
    values: Vec<Vec<[f64; 2]>>,
    particle_index: Vec<usize>,
}

fn pair(p: usize, q: usize) -> usize {
    q * (q - 1) / 2 + p
}

impl Folded {
    pub(super) fn new(v: &SpinIntegrals<'_>, w: &Vertices) -> Self {
        let symmetry: Vec<_> = v.spins.iter().map(|s| (s.m2, v.cs.orbs[s.orb].l % 2)).collect();
        let mut pp = BTreeMap::new();
        let mut particle_index = Vec::with_capacity(v.nv * (v.nv - 1) / 2);
        for b in 0..v.nv {
            for a in 0..b {
                let (ma, pa) = symmetry[v.no + a];
                let (mb, pb) = symmetry[v.no + b];
                let list = pp.entry((ma + mb, pa ^ pb)).or_insert_with(Vec::new);
                particle_index.push(list.len());
                list.push((a, b));
            }
        }
        let hh: Vec<_> = (0..v.no).flat_map(|j| (0..j).map(move |i| (i, j))).collect();
        let values = hh
            .par_iter()
            .map(|&(i, j)| {
                let (mi, pi) = symmetry[i];
                let (mj, pj) = symmetry[j];
                let hs = w.projection(i, j);
                pp.get(&(mi + mj, pi ^ pj))
                    .into_iter()
                    .flatten()
                    .map(|&(a, b)| {
                        let mut value = [0.; 2];
                        let ps = w.projection(v.no + a, v.no + b);
                        for h in hs {
                            if let Some(p) = ps.iter().find(|p| h.channel == p.channel) {
                                let weight = h.weight * p.weight;
                                let block = &w.channels[h.channel];
                                value[0] += weight * block.oovv[(h.row, p.row)];
                                value[1] += weight * block.t[(p.row, h.row)];
                            }
                        }
                        value
                    })
                    .collect()
            })
            .collect();
        Self { values, particle_index }
    }

    /// The trace builder supplies quartets with equal pair M and parity.
    pub(super) fn get(&self, which: usize, i: usize, j: usize, a: usize, b: usize) -> f64 {
        if i == j || a == b {
            return 0.;
        }
        let sign = if (i < j) == (a < b) { 1. } else { -1. };
        sign * self.values[pair(i.min(j), i.max(j))][self.particle_index[pair(a.min(b), a.max(b))]]
            [which]
    }
}
