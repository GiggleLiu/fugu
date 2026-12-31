//! Rectangular EE Jacobian blocks in a pair-coupled basis.
//!
//! Given a one-body tensor R, its two-particle matrix element between
//! (ab)P and (ij)H follows from one 6j and a Kronecker delta on the
//! spectator. Holding (ij)H fixed gives W(VV,OV) R(OV,HH). Holding
//! (ab)P fixed gives −R(VV,OV) W(OV,HH). The reverse blocks use the
//! de-excitation vertices and the same reduced spectator maps.

#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/mixed.rs"]
mod tests;
mod vertices;

use super::basis::{Basis, Single};
use super::hbar::RadialHBar;
use super::tensor::{lift, pair_norm, phase};
use super::traces::TracePlan;
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::cc::dea::FastMap as HashMap;
use crate::linalg::{matmul, matmul_tr_a, matmul_tr_a_add};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::sync::Arc;
pub(super) use vertices::Vertices;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Pair(usize, usize);

impl Pair {
    fn norm(self) -> f64 {
        pair_norm(self.0, self.1)
    }
    fn orderings(self, cs: &CoulombSpace, j: usize) -> [(Pair, f64); 2] {
        let swap = -phase(cs.orbs[self.0].j + cs.orbs[self.1].j - j as f64);
        [(self, 1.), (Pair(self.1, self.0), swap)]
    }
}

struct Panel {
    doubles: Vec<(u32, u32)>,
    singles: Vec<(u32, u32, f64)>,
}

struct Group {
    particle_pair: bool,
    channel: usize,
    panels: Vec<Panel>,
}

struct SingleTrace {
    pairs: Vec<(usize, usize)>,
    kernel: Mat<f64>,
}

pub(super) struct Mixed<'a> {
    v: Arc<Vertices<'a>>,
    groups: Vec<Group>,
    particle_trace: SingleTrace,
    hole_trace: SingleTrace,
    n_singles: usize,
}

impl<'a> Mixed<'a> {
    pub(super) fn new(hbar: &RadialHBar<'a>, basis: &Basis) -> Self {
        let v = hbar.mixed.clone();
        let cs = hbar.cs;
        let single_ids: HashMap<_, _> =
            basis.singles.iter().copied().enumerate().map(|(z, s)| (s, z)).collect();
        let channel = |p: Pair, j: usize| 2 * j + (cs.orbs[p.0].l + cs.orbs[p.1].l) % 2;
        let pair_ids: Vec<_> = v
            .channels
            .iter()
            .map(|ch| {
                let lookup = |pairs: &[Pair]| -> HashMap<Pair, usize> {
                    pairs.iter().copied().enumerate().map(|(z, p)| (p, z)).collect()
                };
                [lookup(&ch.hh), lookup(&ch.vv)]
            })
            .collect();
        let mut plan = BTreeMap::<_, BTreeMap<_, Vec<(usize, usize)>>>::new();
        for (d, row) in basis.doubles.iter().enumerate() {
            let hh = Pair(row.i, row.j);
            let vv = Pair(row.a, row.b);
            for (pp, pair, rank, fixed, fixed_rank) in
                [(true, vv, row.jp, hh, row.jh), (false, hh, row.jh, vv, row.jp)]
            {
                let c = channel(pair, rank);
                let double_pair_id = pair_ids[c][usize::from(pp)][&pair];
                plan.entry((pp, c))
                    .or_default()
                    .entry((fixed, fixed_rank))
                    .or_default()
                    .push((double_pair_id, d));
            }
        }
        let k = basis.k;
        let mut angular = HashMap::default();
        let groups = plan
            .into_iter()
            .map(|((pp, c), parts)| {
                let ch = &v.channels[c];
                let m_rank = c / 2;
                let mut ov_by_spec: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); cs.orbs.len()];
                for (s, &mixed) in ch.ov.iter().enumerate() {
                    let m_norm = mixed.norm();
                    for (Pair(active, spec), wm) in mixed.orderings(cs, m_rank) {
                        ov_by_spec[spec].push((s, active, m_norm * wm));
                    }
                }
                let panels = parts
                    .into_iter()
                    .map(|((fixed, j), mut doubles)| {
                        doubles.sort_unstable_by_key(|&(row, _)| row);
                        let mut doubles: Vec<(u32, u32)> = doubles
                            .into_iter()
                            .map(|(row, d)| {
                                assert!(row <= u32::MAX as usize && d <= u32::MAX as usize);
                                (row as u32, d as u32)
                            })
                            .collect();
                        doubles.shrink_to_fit();
                        let mut singles: Vec<(u32, u32, f64)> = Vec::new();
                        let f_norm = fixed.norm();
                        if pp {
                            // The hole-spectator operator is +W R.
                            let (p, h) = (m_rank, j);
                            for (Pair(i, t), wi) in fixed.orderings(cs, h) {
                                let jt = cs.orbs[t].j;
                                let ji = cs.orbs[i].j;
                                for &(s, a, mw) in &ov_by_spec[t] {
                                    let Some(&col) = single_ids.get(&Single { i, a }) else {
                                        continue;
                                    };
                                    let ja = cs.orbs[a].j;
                                    let key = ([ja, jt, ji].map(|x| (2. * x) as usize), p, h);
                                    let w = *angular.entry(key).or_insert_with(|| {
                                        lift(ja, ji, jt, p as f64, h as f64, k as f64)
                                    });
                                    if w != 0. {
                                        assert!(s <= u32::MAX as usize && col <= u32::MAX as usize);
                                        singles.push((s as u32, col as u32, f_norm * wi * mw * w));
                                    }
                                }
                            }
                        } else {
                            // The particle-spectator contribution is −R W in the EE commutator.
                            let (p, h) = (j, m_rank);
                            for (Pair(a, u), wa) in fixed.orderings(cs, p) {
                                let ja = cs.orbs[a].j;
                                let ju = cs.orbs[u].j;
                                for &(s, i, mw) in &ov_by_spec[u] {
                                    let Some(&col) = single_ids.get(&Single { i, a }) else {
                                        continue;
                                    };
                                    let ji = cs.orbs[i].j;
                                    let key = ([ja, ju, ji].map(|x| (2. * x) as usize), p, h);
                                    let w = *angular.entry(key).or_insert_with(|| {
                                        lift(ja, ji, ju, p as f64, h as f64, k as f64)
                                    });
                                    if w != 0. {
                                        assert!(s <= u32::MAX as usize && col <= u32::MAX as usize);
                                        singles.push((s as u32, col as u32, -f_norm * wa * mw * w));
                                    }
                                }
                            }
                        }
                        singles.shrink_to_fit();
                        Panel { doubles, singles }
                    })
                    .collect();
                Group { particle_pair: pp, channel: c, panels }
            })
            .collect();
        let build_trace = |particles: bool| -> SingleTrace {
            let ids = if particles { &cs.virt_indices } else { &cs.core_indices };
            let rank = k as f64;
            let pairs_full: Vec<_> = ids
                .iter()
                .enumerate()
                .flat_map(|(a, &p)| {
                    ids.iter().enumerate().filter_map(move |(b, &q)| {
                        let (op, oq) = (&cs.orbs[p], &cs.orbs[q]);
                        ((op.l + oq.l) % 2 == usize::from(basis.parity)
                            && (op.j - oq.j).abs() <= rank
                            && rank <= op.j + oq.j)
                            .then_some((a, b, p, q))
                    })
                })
                .collect();
            let rows: Vec<_> = pairs_full
                .iter()
                .map(|&(_, _, a, e)| if particles { Pair(a, e) } else { Pair(e, a) })
                .collect();
            let cols: Vec<_> = basis.singles.iter().map(|s| Pair(s.a, s.i)).collect();
            let mut kernel = v.ph_matrix(k, &rows, &cols);
            if !particles {
                for (r, &(_, _, a, e)) in pairs_full.iter().enumerate() {
                    let sign = -phase(1. + cs.orbs[a].j + cs.orbs[e].j + rank);
                    for s in 0..cols.len() {
                        kernel[(r, s)] *= sign;
                    }
                }
            }
            let pairs = pairs_full.into_iter().map(|(a, b, _, _)| (a, b)).collect();
            SingleTrace { pairs, kernel }
        };
        let particle_trace = build_trace(true);
        let hole_trace = build_trace(false);
        Self { v, groups, particle_trace, hole_trace, n_singles: basis.singles.len() }
    }

    pub(super) fn apply(&self, traces: &TracePlan, x: &[f64], y: &mut [f64], transpose: bool) {
        let ns = self.n_singles;
        let (xs, xd) = x.split_at(ns);
        let (ys, yd) = y.split_at_mut(ns);
        #[cfg(not(target_arch = "wasm32"))]
        {
            let nd = yd.len();
            let (s_tot, d_tot) = self
                .groups
                .par_iter()
                .fold(
                    || (vec![0.0_f64; ns], vec![0.0_f64; nd]),
                    |mut acc, group| {
                        self.pair_action_into(group, xs, xd, transpose, &mut acc.0, &mut acc.1);
                        acc
                    },
                )
                .reduce(
                    || (vec![0.0_f64; ns], vec![0.0_f64; nd]),
                    |mut a, b| {
                        for (ai, bi) in a.0.iter_mut().zip(b.0) {
                            *ai += bi;
                        }
                        for (ai, bi) in a.1.iter_mut().zip(b.1) {
                            *ai += bi;
                        }
                        a
                    },
                );
            for (yi, ti) in ys.iter_mut().zip(s_tot) {
                *yi += ti;
            }
            for (yi, ti) in yd.iter_mut().zip(d_tot) {
                *yi += ti;
            }
        }
        #[cfg(target_arch = "wasm32")]
        for group in &self.groups {
            self.pair_action_into(group, xs, xd, transpose, ys, yd);
        }
        let (mut zp, mut zh) = if transpose {
            traces.one_body_adjoint(xd)
        } else {
            let cs = self.v.cs;
            (
                Mat::zeros(cs.virt_indices.len(), cs.virt_indices.len()),
                Mat::zeros(cs.core_indices.len(), cs.core_indices.len()),
            )
        };
        self.apply_single_trace(&self.particle_trace, &mut zp, xs, ys, transpose);
        self.apply_single_trace(&self.hole_trace, &mut zh, xs, ys, transpose);
        if !transpose {
            traces.add_from_one_body(&zp, &zh, yd);
        }
    }

    fn pair_action_into(
        &self,
        g: &Group,
        xs: &[f64],
        xd: &[f64],
        tr: bool,
        ys: &mut [f64],
        yd: &mut [f64],
    ) {
        let ch = &self.v.channels[g.channel];
        let (ds, sd) =
            if g.particle_pair { (&ch.vv_ov, &ch.ov_vv) } else { (&ch.ov_hh_tr, &ch.hh_ov) };
        let (right, left) = if tr { (sd, ds) } else { (ds, sd) };
        let rows = right.nrows();
        let columns = if g.particle_pair { g.panels.len().max(1) } else { 64 };
        for panels in g.panels.chunks(columns) {
            let n = panels.len();
            let mut sr = Mat::zeros(ch.ov.len(), n);
            for (col, p) in panels.iter().enumerate() {
                for &(row, s, w) in &p.singles {
                    sr[(row as usize, col)] += w * xs[s as usize];
                }
            }
            let dl = matmul(right, &sr);
            let mut dr = Mat::zeros(rows, n);
            for (col, p) in panels.iter().enumerate() {
                for &(row, d) in &p.doubles {
                    dr[(row as usize, col)] = xd[d as usize];
                    yd[d as usize] += dl[(row as usize, col)];
                }
            }
            let mut sl = Mat::zeros(ch.ov.len(), n);
            matmul_tr_a_add(&mut sl, 1., left, &dr);
            for (col, p) in panels.iter().enumerate() {
                for &(row, s, w) in &p.singles {
                    ys[s as usize] += w * sl[(row as usize, col)];
                }
            }
        }
    }

    fn apply_single_trace(
        &self,
        trace: &SingleTrace,
        z: &mut Mat<f64>,
        xs: &[f64],
        ys: &mut [f64],
        tr: bool,
    ) {
        if trace.pairs.is_empty() || xs.is_empty() {
            return;
        }
        if tr {
            let one =
                Mat::from_fn(trace.pairs.len(), 1, |r, _| z[(trace.pairs[r].0, trace.pairs[r].1)]);
            let projected = matmul_tr_a(&trace.kernel, &one);
            for (s, v) in ys.iter_mut().enumerate() {
                *v += projected[(s, 0)];
            }
        } else {
            let one = Mat::from_fn(xs.len(), 1, |s, _| xs[s]);
            let projected = matmul(&trace.kernel, &one);
            for (r, &(a, b)) in trace.pairs.iter().enumerate() {
                z[(a, b)] += projected[(r, 0)];
            }
        }
    }
}
