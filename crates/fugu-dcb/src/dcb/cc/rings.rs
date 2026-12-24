//! Particle-hole ring in a pair of coupled particle-hole tensors. One tensor
//! is the spectator column of a dense multiply by the converged ring vertex.

use super::basis::Basis;
use super::ea::hamiltonian::EaPair;
use super::hbar::RadialHBar;
use super::tensor::{hat, pair_norm, phase};
use crate::angular::{wigner6j, wigner9j};
use crate::linalg::{matmul, matmul_tr_a};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

struct Leg {
    index: u32,
    row: u32,
    weight: f64,
}
struct RingBlock {
    rank: usize,
    parity: usize,
    columns: Vec<Vec<Leg>>,
}

type Columns<S> = BTreeMap<(usize, usize), BTreeMap<S, Vec<Leg>>>;

pub(super) struct Rings(Vec<RingBlock>);

impl Rings {
    pub(super) fn new(h: &RadialHBar<'_>, basis: &Basis) -> Self {
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        assert!(basis.doubles.len() <= u32::MAX as usize);
        let mut blocks = Columns::new();
        let mut angular = HashMap::new();
        let k = basis.k;
        for (index, d) in basis.doubles.iter().enumerate() {
            let p = d.jp as f64;
            let q = d.jh as f64;
            let norm = pair_norm(d.a, d.b) * pair_norm(d.i, d.j);
            let p_swap = -phase(cs.orbs[d.a].j + cs.orbs[d.b].j - p);
            let h_swap = -phase(cs.orbs[d.i].j + cs.orbs[d.j].j - q);
            for (a, b, wp) in [(d.a, d.b, 1.), (d.b, d.a, p_swap)] {
                for (i, j, wh) in [(d.i, d.j, 1.), (d.j, d.i, h_swap)] {
                    let [ja, jb, ji, jj] = [a, b, i, j].map(|o| cs.orbs[o].j);
                    let par = (cs.orbs[a].l + cs.orbs[i].l) % 2;
                    for r in (ja - ji).abs() as usize..=(ja + ji) as usize {
                        let row = h.core.hbar.w_ph_bar[r][par].row_of()[h.pos[i] * nv + h.pos[a]];
                        assert!(row <= u32::MAX as usize);
                        for s in ((jb - jj).abs() as usize).max(r.abs_diff(k))
                            ..=((jb + jj) as usize).min(r + k)
                        {
                            let key =
                                ([ja, jb, ji, jj].map(|v| (v * 2.) as usize), d.jp, d.jh, r, s);
                            let w = *angular.entry(key).or_insert_with(|| {
                                let (r, s) = (r as f64, s as f64);
                                hat(p)
                                    * hat(q)
                                    * hat(r)
                                    * hat(s)
                                    * wigner9j(ja, jb, p, ji, jj, q, r, s, k as f64)
                            });
                            if w.abs() > 1e-16 {
                                blocks
                                    .entry((r, par))
                                    .or_default()
                                    .entry((b, j, s))
                                    .or_default()
                                    .push(Leg {
                                        index: index as u32,
                                        row: row as u32,
                                        weight: norm * wp * wh * w,
                                    });
                            }
                        }
                    }
                }
            }
        }
        Self::from_columns(blocks)
    }

    /// Recouple (ab)J, i to spectator a and particle-hole pair (bi)k.
    /// The same leg is used on both sides of the directional ring matrix.
    pub(super) fn attachment(h: &RadialHBar<'_>, pairs: &[EaPair], jv: f64) -> Self {
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        assert!(pairs.len() <= u32::MAX as usize);
        let mut blocks = Columns::new();
        let mut angular = HashMap::new();
        for (index, &d) in pairs.iter().enumerate() {
            let jp = d.jp as f64;
            let ji = cs.orbs[d.i].j;
            let sign = phase(jp + ji - jv + 1.);
            let swap = -phase(cs.orbs[d.a].j + cs.orbs[d.b].j - jp);
            for (a, b, exchange) in [(d.a, d.b, 1.), (d.b, d.a, swap)] {
                let [ja, jb] = [a, b].map(|p| cs.orbs[p].j);
                let par = (cs.orbs[b].l + cs.orbs[d.i].l) % 2;
                let lo = (jb - ji).abs().max((ja - jv).abs()) as usize;
                let hi = (jb + ji).min(ja + jv) as usize;
                for k in lo..=hi {
                    let key = ([ja, jb, ji].map(|j| (2. * j) as usize), d.jp, k);
                    let recouple = *angular.entry(key).or_insert_with(|| {
                        let k = k as f64;
                        phase(jb + jv + jp + k) * hat(jp) * hat(k) * wigner6j(ja, jb, jp, ji, jv, k)
                    });
                    if recouple != 0. {
                        let ph = &h.core.hbar.w_ph_bar[k][par];
                        let row = ph.row_of()[h.pos[d.i] * nv + h.pos[b]];
                        assert!(row <= u32::MAX as usize);
                        let weight = pair_norm(a, b) * exchange * sign * recouple;
                        blocks.entry((k, par)).or_default().entry(a).or_default().push(Leg {
                            index: index as u32,
                            row: row as u32,
                            weight,
                        });
                    }
                }
            }
        }
        Self::from_columns(blocks)
    }

    fn from_columns<S>(blocks: Columns<S>) -> Self {
        Self(
            blocks
                .into_iter()
                .map(|((rank, parity), cols)| RingBlock {
                    rank,
                    parity,
                    columns: cols
                        .into_values()
                        .map(|mut col| {
                            col.shrink_to_fit();
                            col
                        })
                        .collect(),
                })
                .collect(),
        )
    }
    pub(super) fn apply(&self, h: &RadialHBar<'_>, x: &[f64], y: &mut [f64], transpose: bool) {
        let apply_block = |block: &RingBlock, acc: &mut [f64]| {
            let ph = &h.core.hbar.w_ph_bar[block.rank][block.parity];
            let w = ph.mat();
            for columns in block.columns.chunks(64) {
                let mut panel = Mat::zeros(ph.rows().len(), columns.len());
                for (c, col) in columns.iter().enumerate() {
                    for leg in col {
                        panel[(leg.row as usize, c)] += leg.weight * x[leg.index as usize];
                    }
                }
                let panel = if transpose { matmul_tr_a(w, &panel) } else { matmul(w, &panel) };
                for (c, col) in columns.iter().enumerate() {
                    for leg in col {
                        acc[leg.index as usize] += leg.weight * panel[(leg.row as usize, c)];
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let total = self
                .0
                .par_iter()
                .fold(
                    || vec![0.0_f64; y.len()],
                    |mut acc, block| {
                        apply_block(block, &mut acc);
                        acc
                    },
                )
                .reduce(
                    || vec![0.0_f64; y.len()],
                    |mut a, b| {
                        for (ai, bi) in a.iter_mut().zip(b) {
                            *ai += bi;
                        }
                        a
                    },
                );
            for (yi, ti) in y.iter_mut().zip(total) {
                *yi += ti;
            }
        }
        #[cfg(target_arch = "wasm32")]
        for block in &self.0 {
            apply_block(block, y);
        }
    }
}
