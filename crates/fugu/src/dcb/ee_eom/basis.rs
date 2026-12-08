//! Orthonormal particle–hole tensors at M=0. Hole pairs transform as
//! time-reversed spherical tensors, with phase (-1)^(Jh-Mh).

use std::collections::HashMap;

use crate::angular::clebsch_gordan;
use crate::dcb::all_order::CoulombSpace;

#[derive(Clone, Copy, Debug)]
pub(super) struct SpinOrb {
    pub orb: usize,
    pub m2: i32,
}

pub(super) struct SpinBasis {
    pub occ: Vec<SpinOrb>,
    pub vir: Vec<SpinOrb>,
}

#[derive(Clone, Copy, Debug, Hash, Eq, PartialEq, Ord, PartialOrd)]
pub(super) enum Excitation {
    Single { i: usize, a: usize },
    Double { i: usize, j: usize, a: usize, b: usize },
}

pub(super) struct CoupledBasis {
    pub spin: SpinBasis,
    pub dets: Vec<Excitation>,
    pub columns: Vec<Vec<(usize, f64)>>,
    pub diagonal: Vec<f64>,
    pub singles: Vec<(usize, usize)>,
}

fn phase(n: i32) -> f64 {
    if n.rem_euclid(2) == 0 {
        1.0
    } else {
        -1.0
    }
}

fn spins(cs: &CoulombSpace, ids: &[usize]) -> (Vec<SpinOrb>, Vec<std::ops::Range<usize>>) {
    let mut spin = Vec::new();
    let ranges = ids
        .iter()
        .map(|&orb| {
            let start = spin.len();
            let j2 = (cs.orbs[orb].j * 2.0) as i32;
            spin.extend((-j2..=j2).step_by(2).map(|m2| SpinOrb { orb, m2 }));
            start..spin.len()
        })
        .collect();
    (spin, ranges)
}

struct Pair {
    rank: i32,
    parity: usize,
    energy: f64,
    // Components grouped by M + rank.
    components: Vec<Vec<(usize, usize, f64)>>,
}

fn pairs(
    cs: &CoulombSpace,
    ids: &[usize],
    spin: &[SpinOrb],
    ranges: &[std::ops::Range<usize>],
) -> Vec<Pair> {
    let mut out = Vec::new();
    for (p, &pid) in ids.iter().enumerate() {
        for (q, &qid) in ids.iter().enumerate().skip(p) {
            let (u, v) = (&cs.orbs[pid], &cs.orbs[qid]);
            for rank in (u.j - v.j).abs() as i32..=(u.j + v.j) as i32 {
                if p == q && rank % 2 != 0 {
                    continue;
                }
                let mut components = vec![Vec::new(); (2 * rank + 1) as usize];
                for a in ranges[p].clone() {
                    for b in ranges[q].clone() {
                        if a >= b {
                            continue;
                        }
                        let m = (spin[a].m2 + spin[b].m2) / 2;
                        if m.abs() > rank {
                            continue;
                        }
                        let coeff = clebsch_gordan(
                            u.j,
                            0.5 * spin[a].m2 as f64,
                            v.j,
                            0.5 * spin[b].m2 as f64,
                            rank as f64,
                            m as f64,
                        );
                        if coeff != 0.0 {
                            components[(m + rank) as usize].push((
                                a,
                                b,
                                coeff * if p == q { 2f64.sqrt() } else { 1.0 },
                            ));
                        }
                    }
                }
                out.push(Pair {
                    rank,
                    parity: (u.l + v.l) % 2,
                    energy: u.energy_au + v.energy_au,
                    components,
                });
            }
        }
    }
    out
}

impl CoupledBasis {
    pub(super) fn new(cs: &CoulombSpace, j: usize, parity: u8) -> Self {
        let (occ, oranges) = spins(cs, &cs.core_indices);
        let (vir, vranges) = spins(cs, &cs.virt_indices);
        let mut dets = Vec::new();
        let mut index = HashMap::new();
        let mut add = |col: &mut Vec<(usize, f64)>, ex, coef| {
            if coef != 0.0 {
                let k = *index.entry(ex).or_insert_with(|| {
                    dets.push(ex);
                    dets.len() - 1
                });
                col.push((k, coef));
            }
        };
        let mut columns = Vec::new();
        let mut diagonal = Vec::new();
        let mut singles = Vec::new();
        for (ir, &ii) in cs.core_indices.iter().enumerate() {
            for (ar, &aa) in cs.virt_indices.iter().enumerate() {
                let (h, p) = (&cs.orbs[ii], &cs.orbs[aa]);
                if (h.l + p.l) % 2 != parity as usize
                    || j < (h.j - p.j).abs() as usize
                    || j > (h.j + p.j) as usize
                {
                    continue;
                }
                let mut col = Vec::new();
                for i in oranges[ir].clone() {
                    for a in vranges[ar].clone().filter(|&a| vir[a].m2 == occ[i].m2) {
                        let m = occ[i].m2 as f64 * 0.5;
                        let coeff = phase((h.j - m) as i32)
                            * clebsch_gordan(p.j, m, h.j, -m, j as f64, 0.0);
                        add(&mut col, Excitation::Single { i, a }, coeff);
                    }
                }
                columns.push(col);
                diagonal.push(p.energy_au - h.energy_au);
                singles.push((ii, aa));
            }
        }
        let holes = pairs(cs, &cs.core_indices, &occ, &oranges);
        let particles = pairs(cs, &cs.virt_indices, &vir, &vranges);
        let mut angular = HashMap::new();
        for h in &holes {
            for p in &particles {
                if (p.parity ^ h.parity) != parity as usize
                    || j < p.rank.abs_diff(h.rank) as usize
                    || j > (p.rank + h.rank) as usize
                {
                    continue;
                }
                let min = h.rank.min(p.rank);
                let weights = angular.entry((p.rank, h.rank)).or_insert_with(|| {
                    (-min..=min)
                        .map(|m| {
                            phase(h.rank - m)
                                * clebsch_gordan(
                                    p.rank as f64,
                                    m as f64,
                                    h.rank as f64,
                                    -(m as f64),
                                    j as f64,
                                    0.0,
                                )
                        })
                        .collect::<Vec<_>>()
                });
                let mut col = Vec::new();
                for (m, &weight) in (-min..=min).zip(weights.iter()) {
                    if weight == 0.0 {
                        continue;
                    }
                    for &(i, j, ci) in &h.components[(m + h.rank) as usize] {
                        for &(a, b, ca) in &p.components[(m + p.rank) as usize] {
                            add(&mut col, Excitation::Double { i, j, a, b }, ci * ca * weight);
                        }
                    }
                }
                columns.push(col);
                diagonal.push(p.energy - h.energy);
            }
        }
        Self { spin: SpinBasis { occ, vir }, dets, columns, diagonal, singles }
    }

    pub(super) fn expand(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.columns.len());
        let mut y = vec![0.0; self.dets.len()];
        for (col, &v) in self.columns.iter().zip(x) {
            if v != 0.0 {
                for &(i, w) in col {
                    y[i] += w * v;
                }
            }
        }
        y
    }

    pub(super) fn project(&self, y: &[f64]) -> Vec<f64> {
        assert_eq!(y.len(), self.dets.len());
        self.columns.iter().map(|col| col.iter().map(|&(i, w)| w * y[i]).sum()).collect()
    }
}
