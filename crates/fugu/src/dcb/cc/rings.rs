//! Particle-hole ring in a pair of coupled particle-hole tensors. One tensor
//! is the spectator column of a dense multiply by the converged ring vertex.

use super::basis::Basis;
use super::hbar::RadialHBar;
use super::tensor::{hat, pair_norm, phase};
use crate::angular::wigner9j;
use crate::linalg::{matmul, matmul_tr_a};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};

struct Leg {
    index: usize,
    row: usize,
    weight: f64,
}
struct RingBlock {
    rank: usize,
    parity: usize,
    columns: Vec<Vec<Leg>>,
}

pub(super) struct Rings(Vec<RingBlock>);

impl Rings {
    pub(super) fn new(h: &RadialHBar<'_>, basis: &Basis) -> Self {
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let mut blocks =
            BTreeMap::<(usize, usize), BTreeMap<(usize, usize, usize), Vec<Leg>>>::new();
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
                                    .push(Leg { index, row, weight: norm * wp * wh * w });
                            }
                        }
                    }
                }
            }
        }
        Self(
            blocks
                .into_iter()
                .map(|((rank, parity), cols)| RingBlock {
                    rank,
                    parity,
                    columns: cols.into_values().collect(),
                })
                .collect(),
        )
    }
    pub(super) fn apply(&self, h: &RadialHBar<'_>, x: &[f64], y: &mut [f64], transpose: bool) {
        let run_block = |block: &RingBlock| -> Vec<(usize, f64)> {
            let ph = &h.core.hbar.w_ph_bar[block.rank][block.parity];
            let w = ph.mat();
            let mut out = Vec::new();
            for columns in block.columns.chunks(64) {
                let mut panel = Mat::zeros(ph.rows().len(), columns.len());
                for (c, col) in columns.iter().enumerate() {
                    for leg in col {
                        panel[(leg.row, c)] += leg.weight * x[leg.index];
                    }
                }
                let panel = if transpose { matmul_tr_a(w, &panel) } else { matmul(w, &panel) };
                for (c, col) in columns.iter().enumerate() {
                    for leg in col {
                        out.push((leg.index, leg.weight * panel[(leg.row, c)]));
                    }
                }
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let partials: Vec<_> = self.0.par_iter().map(run_block).collect();
        #[cfg(target_arch = "wasm32")]
        let partials: Vec<_> = self.0.iter().map(run_block).collect();
        for part in partials {
            for (idx, val) in part {
                y[idx] += val;
            }
        }
    }
}
