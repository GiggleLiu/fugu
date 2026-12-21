//! Resolve the normalized coupled amplitudes into magnetic components for
//! Wick contractions. Only one total projection is needed in each sector.
use super::basis::Triple;
use super::wick::{Amplitudes, Lines, Vertex};
use crate::angular::clebsch_gordan;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::phase;
use std::collections::BTreeMap;

fn cg(a: i32, ma: i32, b: i32, mb: i32, j: i32) -> f64 {
    if (ma + mb).abs() > j || (a - b).abs() > j || a + b < j {
        return 0.;
    }
    let [a, ma, b, mb, j] = [a, ma, b, mb, j].map(|x| 0.5 * f64::from(x));
    clebsch_gordan(a, ma, b, mb, j, ma + mb)
}

#[derive(Clone, Copy)]
pub(super) struct Component {
    pub lines: Lines,
    m: i32,
    pub weight: f64,
}

pub(super) struct Multiplet {
    pub j: i32,
    pub components: Vec<Component>,
}

pub(super) struct Magnetic {
    pub np: u16,
    offsets: Vec<u16>,
    ranks: Vec<i32>,
    #[cfg(test)]
    energies: Vec<f64>,
}

impl Magnetic {
    pub fn new(h: &RadialHBar<'_>) -> Self {
        let ranks: Vec<_> = h.cs.orbs.iter().map(|o| 2 * o.kappa.abs() - 1).collect();
        let mut offsets = vec![0; ranks.len()];
        let mut next = 1;
        for &i in &h.cs.virt_indices {
            offsets[i] = next;
            next += (ranks[i] + 1) as u16;
        }
        let np = next - 1;
        for &i in &h.cs.core_indices {
            offsets[i] = next;
            next += (ranks[i] + 1) as u16;
        }
        #[cfg(test)]
        let mut energies = vec![0.; usize::from(next)];
        #[cfg(test)]
        for &i in h.cs.virt_indices.iter().chain(&h.cs.core_indices) {
            let begin = usize::from(offsets[i]);
            let end = begin + (ranks[i] + 1) as usize;
            let energy = h.cs.orbs[i].energy_au;
            energies[begin..end].fill(if h.cs.orbs[i].is_core { -energy } else { energy });
        }
        Self {
            np,
            offsets,
            ranks,
            #[cfg(test)]
            energies,
        }
    }

    #[cfg(test)]
    pub fn gap(&self, lines: Lines) -> f64 {
        lines.iter().map(|i| self.energies[usize::from(i)]).sum()
    }

    fn spin(&self, i: usize) -> impl Iterator<Item = (u16, i32)> {
        let j = self.ranks[i];
        (self.offsets[i]..).zip((-j..=j).step_by(2))
    }

    #[cfg(test)]
    pub fn empty(&self) -> Multiplet {
        Multiplet {
            j: 0,
            components: vec![Component { lines: Lines::default(), m: 0, weight: 1. }],
        }
    }

    pub fn orbital(&self, i: usize) -> Multiplet {
        let components =
            self.spin(i).map(|(a, m)| Component { lines: Lines::one(a), m, weight: 1. }).collect();
        Multiplet { j: self.ranks[i], components }
    }

    pub fn pair(&self, a: usize, b: usize, j: usize) -> Multiplet {
        let (ja, jb, j) = (self.ranks[a], self.ranks[b], 2 * j as i32);
        let norm = if a == b { std::f64::consts::SQRT_2 } else { 1. };
        let mut components = Vec::new();
        for (x, mx) in self.spin(a) {
            for (y, my) in self.spin(b) {
                if a == b && x >= y {
                    continue;
                }
                let weight = norm * cg(ja, mx, jb, my, j);
                if weight != 0. {
                    let (lines, sign) = Lines::one(x).wedge(Lines::one(y)).unwrap();
                    components.push(Component { lines, m: mx + my, weight: weight * sign });
                }
            }
        }
        components.sort_by_key(|a| a.m);
        Multiplet { j, components }
    }

    pub fn triple(&self, t: &Triple) -> Multiplet {
        let mut weights = BTreeMap::<_, f64>::new();
        for p in &t.peel {
            let pair = self.pair(p.p, p.q, p.j);
            for a in pair.components {
                for (b, m) in self.spin(p.spectator) {
                    if let Some((lines, sign)) = a.lines.wedge(Lines::one(b)) {
                        let cg = cg(pair.j, a.m, self.ranks[p.spectator], m, t.j2);
                        *weights.entry((lines, a.m + m)).or_default() +=
                            sign * a.weight * p.weight * cg / 3.;
                    }
                }
            }
        }
        let mut components: Vec<_> = weights
            .into_iter()
            .filter(|&(_, weight)| weight != 0.)
            .map(|((lines, m), weight)| Component { lines, m, weight })
            .collect();
        components.sort_by_key(|a| a.m);
        Multiplet { j: t.j2, components }
    }

    #[cfg(test)]
    pub fn pair_deexcitation(&self, h: &RadialHBar<'_>) -> Vec<Vertex> {
        let mut terms = Vec::new();
        for &i in &h.cs.core_indices {
            for &a in &h.cs.virt_indices {
                let f = h.f(i, a);
                if f != 0. {
                    for ((h, _), (p, _)) in self.spin(i).zip(self.spin(a)) {
                        terms.push(Vertex {
                            create: Lines::default(),
                            destroy: Lines::from_sorted(&[p, h]),
                            value: f,
                        });
                    }
                }
            }
        }
        terms
    }

    /// Project the T₁-transformed interaction, or the dressed one-line
    /// excitation vertex, into normal-ordered quasiparticle coordinates.
    pub fn vertex_blocks(
        &self,
        h: &RadialHBar<'_>,
        n_destroy: usize,
        mut emit: impl FnMut(Vec<Vertex>),
    ) {
        let pairs = |ids: &[usize], other: &[usize]| {
            ids.iter()
                .enumerate()
                .flat_map(|(index, &p)| {
                    let tail = if ids == other { &other[index..] } else { other };
                    tail.iter().map(move |&q| [p, q])
                })
                .collect::<Vec<_>>()
        };
        let kinds = [
            pairs(&h.cs.virt_indices, &h.cs.virt_indices),
            pairs(&h.cs.virt_indices, &h.cs.core_indices),
            pairs(&h.cs.core_indices, &h.cs.core_indices),
        ];
        let columns: Vec<_> = kinds
            .iter()
            .map(|rows| {
                rows.iter()
                    .map(|&[a, b]| {
                        let (ja, jb) = (self.ranks[a], self.ranks[b]);
                        ((ja - jb).abs() / 2..=(ja + jb) / 2)
                            .map(|j| {
                                if a == b && j % 2 != 0 {
                                    (j as usize, self.empty_pair())
                                } else {
                                    (j as usize, self.pair(a, b, j as usize))
                                }
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        for (nh_bra, left) in kinds.iter().enumerate() {
            let Some(nv_ket) = n_destroy.checked_sub(nh_bra).filter(|&n| n <= 2) else {
                continue;
            };
            let nh_ket = 2 - nv_ket;
            let right = &kinds[nh_ket];
            let calculate = |(i, &[p, q]): (usize, &[usize; 2])| {
                let mut block = Vec::new();
                let parity = (h.cs.orbs[p].l + h.cs.orbs[q].l) % 2;
                for (k, &[r, s]) in right.iter().enumerate() {
                    if (h.cs.orbs[r].l + h.cs.orbs[s].l) % 2 != parity {
                        continue;
                    }
                    for (j, a) in &columns[nh_bra][i] {
                        if a.components.is_empty() {
                            continue;
                        }
                        let Some((_, b)) = columns[nh_ket][k].iter().find(|(l, _)| l == j) else {
                            continue;
                        };
                        if b.components.is_empty() {
                            continue;
                        }
                        let v = if n_destroy == 1 && *j <= h.cs.k_max {
                            if nh_bra == 0 {
                                h.mixed.attachment(*j, p, q, s, r).0
                                    * -phase(h.cs.orbs[r].j + h.cs.orbs[s].j - *j as f64)
                            } else {
                                h.mixed.excite_holes(*j, p, q, r, s)
                            }
                        } else if n_destroy == 4 {
                            h.ladders.oovv(*j, p, q, r, s)
                        } else {
                            h.ladders.g(*j, p, q, r, s)
                        };
                        if v != 0. {
                            for a in &a.components {
                                for b in &b.components {
                                    if a.m == b.m {
                                        block.push(self.normal(
                                            a.lines,
                                            b.lines,
                                            v * a.weight * b.weight,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                block
            };
            // Bound the temporary vertex batch and preserve the radial row
            // order for every thread count, including the serial WASM path.
            for (batch, rows) in left.chunks(24).enumerate() {
                #[cfg(not(target_arch = "wasm32"))]
                let blocks = {
                    use rayon::prelude::*;
                    rows.par_iter()
                        .enumerate()
                        .map(|(i, row)| calculate((24 * batch + i, row)))
                        .collect::<Vec<_>>()
                };
                #[cfg(target_arch = "wasm32")]
                let blocks =
                    rows.iter().enumerate().map(|(i, row)| calculate((24 * batch + i, row)));
                for block in blocks {
                    emit(block);
                }
            }
        }
    }

    fn empty_pair(&self) -> Multiplet {
        Multiplet { j: 0, components: Vec::new() }
    }

    fn normal(&self, bra: Lines, ket: Lines, value: f64) -> Vertex {
        let mut bra = bra.iter();
        let mut ket = ket.iter();
        let [p, q, r, s] =
            [bra.next().unwrap(), bra.next().unwrap(), ket.next().unwrap(), ket.next().unwrap()];
        let key = |id: u16, electron_create| {
            let create = electron_create == (id <= self.np);
            if create {
                i32::from(id)
            } else {
                131_072 - i32::from(id)
            }
        };
        let mut order = [key(p, true), key(q, true), key(s, false), key(r, false)];
        let inversions =
            (0..4).map(|i| (i + 1..4).filter(|&j| order[i] > order[j]).count()).sum::<usize>();
        order.sort_unstable();
        let at = order.partition_point(|&i| i < 131_072 - i32::from(u16::MAX));
        let mut ids = order.map(|i| i as u16);
        for i in at..4 {
            ids[i] = (131_072 - order[i]) as u16;
        }
        ids[at..].reverse();
        Vertex {
            create: Lines::from_sorted(&ids[..at]),
            destroy: Lines::from_sorted(&ids[at..]),
            value: if inversions.is_multiple_of(2) { value } else { -value },
        }
    }
}

pub(super) fn coupling(p: &Multiplet, h: &Multiplet, j: i32, projection: i32) -> Vec<f64> {
    let nh = h.components.first().map_or(0, |x| x.lines.len());
    // A coupled hole state's adjoint uses reverse annihilator order.
    let reversed = (nh * nh.saturating_sub(1) / 2) as f64;
    (-p.j..=p.j)
        .step_by(2)
        .map(|m| {
            let mh = m - projection;
            if mh.abs() > h.j {
                return 0.;
            }
            cg(p.j, m, h.j, -mh, j) * phase(0.5 * f64::from(h.j - mh) + reversed)
        })
        .collect()
}

pub(super) fn coupled(
    p: &Multiplet,
    h: &Multiplet,
    projection: i32,
    weights: &[f64],
    mut emit: impl FnMut(Lines, f64),
) {
    for a in &p.components {
        let mh = a.m - projection;
        let w = weights[((a.m + p.j) / 2) as usize];
        if w != 0. {
            let i = h.components.partition_point(|b| b.m < mh);
            for b in h.components[i..].iter().take_while(|b| b.m == mh) {
                emit(a.lines.append(b.lines), w * a.weight * b.weight);
            }
        }
    }
}

pub(super) fn accumulate(
    p: &Multiplet,
    h: &Multiplet,
    j: i32,
    projection: i32,
    value: f64,
    out: &mut Amplitudes,
) {
    if value != 0. {
        coupled(p, h, projection, &coupling(p, h, j, projection), |lines, w| {
            *out.entry(lines).or_default() += value * w;
        });
    }
}
