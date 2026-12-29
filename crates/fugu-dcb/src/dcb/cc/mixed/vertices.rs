//! Mixed radial pair vertices of Hbar. Rows with three virtual legs are
//! evaluated in tiles. The closed particle-hole loop is a matrix product
//! over the internal (virtual, occupied) pair at fixed multipole.

use super::super::ladders::Ladders;
use super::{phase, Pair};
use crate::dcb::all_order::signed_matmul_tr_b;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::linalg::{matmul, matmul_add, matmul_tr_a_add};
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

pub(super) struct Channel {
    pub(super) hh: Vec<Pair>,
    pub(super) ov: Vec<Pair>,
    pub(super) vv: Vec<Pair>,
    hh_index: HashMap<Pair, usize>,
    ov_index: HashMap<Pair, usize>,
    vv_index: HashMap<Pair, usize>,
    pub(super) hh_ov: Mat<f64>,
    pub(super) ov_hh_tr: Mat<f64>,
    pub(super) vv_ov: Mat<f64>,
    pub(super) ov_vv: Mat<f64>,
}

struct Ring {
    ph: Vec<Pair>,
    index: BTreeMap<Pair, usize>,
    amplitudes: Mat<f64>,
}

struct RingTile {
    index: BTreeMap<Pair, usize>,
    values: Mat<f64>,
}

pub(in crate::dcb::cc) struct Vertices<'a> {
    pub(super) cs: &'a CoulombSpace,
    pub(super) core: &'a CcsdCore,
    pos: Vec<usize>,
    ladders: Arc<Ladders<'a>>,
    rings: Vec<Ring>,
    pub(super) channels: Vec<Channel>,
}

fn supports(cs: &CoulombSpace, Pair(p, q): Pair, k: usize, parity: usize) -> bool {
    let (p, q) = (&cs.orbs[p], &cs.orbs[q]);
    (p.l + q.l) % 2 == parity && (p.j - q.j).abs() <= k as f64 && k as f64 <= p.j + q.j
}

impl<'a> Vertices<'a> {
    /// Build mixed `Hbar` vertices restricted to external `(active_core, active_virt)` pairs
    /// and `ov` pairs with at least one active leg, keeping all internal contractions full-space.
    pub(in crate::dcb::cc) fn new_active(
        cs: &'a CoulombSpace,
        core: &'a CcsdCore,
        ladders: Arc<Ladders<'a>>,
        active_core: &[usize],
        active_virt: &[usize],
    ) -> Self {
        let mut pos = vec![0; cs.orbs.len()];
        for ids in [&cs.core_indices, &cs.virt_indices] {
            for (j, &id) in ids.iter().enumerate() {
                pos[id] = j;
            }
        }
        let validate_subset = |active: &[usize], full: &[usize], label: &str| -> Vec<bool> {
            let mut is_full_orb = vec![false; cs.orbs.len()];
            for &id in full {
                is_full_orb[id] = true;
            }
            let mut is_act = vec![false; cs.orbs.len()];
            let mut prev_pos: Option<usize> = None;
            for &id in active {
                assert!(
                    id < cs.orbs.len() && is_full_orb[id],
                    "Vertices::new_active: active {label} orbital {id} is not in full {label} space"
                );
                assert!(!is_act[id], "Vertices::new_active: duplicate active {label} orbital {id}");
                let p = pos[id];
                if let Some(prev) = prev_pos {
                    assert!(
                        p > prev,
                        "Vertices::new_active: active {label} orbitals must follow full-space order"
                    );
                }
                prev_pos = Some(p);
                is_act[id] = true;
            }
            is_act
        };
        let is_act_c = validate_subset(active_core, &cs.core_indices, "core");
        let is_act_v = validate_subset(active_virt, &cs.virt_indices, "virt");
        let full_core = cs.core_indices.iter().all(|&h| is_act_c[h]);
        let full_virt = cs.virt_indices.iter().all(|&v| is_act_v[v]);
        let rings = (0..2 * (cs.k_max + 1))
            .map(|channel| {
                let k = channel / 2;
                let ph: Vec<_> = cs
                    .virt_indices
                    .iter()
                    .flat_map(|&a| cs.core_indices.iter().map(move |&i| Pair(a, i)))
                    .filter(|&p| supports(cs, p, k, channel % 2))
                    .collect();
                let index = ph.iter().copied().enumerate().map(|(n, p)| (p, n)).collect();
                let amplitudes = Mat::from_fn(ph.len(), ph.len(), |i, j| {
                    let Pair(f, n) = ph[i];
                    let Pair(q, s) = ph[j];
                    core.core.t2_tilde.get(k, pos[s], pos[n], pos[q], pos[f])
                });
                Ring { ph, index, amplitudes }
            })
            .collect();
        let mut vertex = Self { cs, core, pos, ladders, rings, channels: Vec::new() };
        let hh_lines =
            cs.core_indices.iter().flat_map(|&p| active_core.iter().map(move |&q| Pair(p, q)));
        let vv_lines =
            active_virt.iter().flat_map(|&p| cs.virt_indices.iter().map(move |&q| Pair(p, q)));
        let ring_hh = vertex.ring_tile(hh_lines.collect());
        let ring_vv = vertex.ring_tile(vv_lines.collect());
        let n_channels = 2 * (cs.k_max + 1);
        #[cfg(not(target_arch = "wasm32"))]
        let channels: Vec<_> = (0..n_channels)
            .into_par_iter()
            .map(|channel| {
                vertex.channel_active(
                    channel,
                    &ring_hh,
                    &ring_vv,
                    active_core,
                    active_virt,
                    &is_act_c,
                    &is_act_v,
                    full_core,
                    full_virt,
                )
            })
            .collect();
        #[cfg(target_arch = "wasm32")]
        let channels: Vec<_> = (0..n_channels)
            .map(|channel| {
                vertex.channel_active(
                    channel,
                    &ring_hh,
                    &ring_vv,
                    active_core,
                    active_virt,
                    &is_act_c,
                    &is_act_v,
                    full_core,
                    full_virt,
                )
            })
            .collect();
        vertex.channels = channels;
        vertex
    }

    fn t(&self, k: usize, Pair(a, b): Pair, Pair(i, j): Pair) -> f64 {
        self.ladders.t2(k, a, b, i, j)
    }

    fn g(&self, k: usize, Pair(a, b): Pair, Pair(i, j): Pair) -> f64 {
        self.ladders.g(k, a, b, i, j)
    }

    fn f(&self, h: usize, p: usize) -> f64 {
        if self.cs.orbs[h].kappa != self.cs.orbs[p].kappa {
            return 0.;
        }
        self.core.hbar.f_ar[self.pos[h] * self.cs.virt_indices.len() + self.pos[p]]
    }

    #[allow(clippy::too_many_arguments)]
    fn channel_active(
        &self,
        c: usize,
        ring_hh: &[RingTile],
        ring_vv: &[RingTile],
        active_core: &[usize],
        active_virt: &[usize],
        is_act_c: &[bool],
        is_act_v: &[bool],
        full_core: bool,
        full_virt: bool,
    ) -> Channel {
        let cs = self.cs;
        let k = c / 2;
        let is_full = full_core && full_virt;
        let same = |ids: &[usize]| -> Vec<Pair> {
            ids.iter()
                .enumerate()
                .flat_map(|(j, &p)| ids[j..].iter().map(move |&q| Pair(p, q)))
                .filter(|&pair| {
                    supports(cs, pair, k, c % 2) && (pair.0 != pair.1 || k.is_multiple_of(2))
                })
                .collect()
        };
        let hh = same(active_core);
        let vv = same(active_virt);
        let ov: Vec<_> = cs
            .core_indices
            .iter()
            .flat_map(|&h| cs.virt_indices.iter().map(move |&p| Pair(h, p)))
            .filter(|&pair| {
                supports(cs, pair, k, c % 2) && (is_full || is_act_c[pair.0] || is_act_v[pair.1])
            })
            .collect();
        let hh_index = hh.iter().copied().enumerate().map(|(z, p)| (p, z)).collect();
        let ov_index = ov.iter().copied().enumerate().map(|(z, p)| (p, z)).collect();
        let vv_index = vv.iter().copied().enumerate().map(|(z, p)| (p, z)).collect();
        let hh_ov = Mat::from_fn(hh.len(), ov.len(), |i, s| self.g(k, hh[i], ov[s]));
        let g_ov_vv = Mat::from_fn(vv.len(), ov.len(), |v, s| self.g(k, ov[s], vv[v]));
        let amp = Mat::from_fn(vv.len(), hh.len(), |p, i| self.t(k, vv[p], hh[i]));

        let mut ov_hh = Mat::from_fn(ov.len(), hh.len(), |s, h| {
            let Pair(m, b) = ov[s];
            let Pair(i, j) = hh[h];
            let exchange = phase(cs.orbs[i].j + cs.orbs[j].j - k as f64);
            let mut correction =
                self.ring(ring_hh, k, m, b, i, j) - exchange * self.ring(ring_hh, k, m, b, j, i);
            for &e in cs.virt_by_kap.get(&cs.orbs[m].kappa).into_iter().flatten() {
                correction += self.f(m, e) * self.t(k, Pair(e, b), hh[h])
                    / (Pair(e, b).norm() * hh[h].norm());
            }
            self.g(k, ov[s], hh[h]) + hh[h].norm() * correction
        });
        if full_virt {
            matmul_tr_a_add(&mut ov_hh, 1., &g_ov_vv, &amp);
        } else {
            let vv_full = same(&cs.virt_indices);
            let g_full = Mat::from_fn(vv_full.len(), ov.len(), |v, s| self.g(k, ov[s], vv_full[v]));
            let t_full = Mat::from_fn(vv_full.len(), hh.len(), |p, i| self.t(k, vv_full[p], hh[i]));
            matmul_tr_a_add(&mut ov_hh, 1., &g_full, &t_full);
        }
        let ov_hh_tr = Mat::from_fn(hh.len(), ov.len(), |h, s| ov_hh[(s, h)]);

        let mut vv_ov = Mat::from_fn(vv.len(), ov.len(), |v, s| {
            let Pair(a, b) = vv[v];
            let Pair(j, e) = ov[s];
            let exchange = phase(cs.orbs[a].j + cs.orbs[b].j - k as f64);
            let ket_exchange = phase(cs.orbs[j].j + cs.orbs[e].j - k as f64);
            let mut correction = ket_exchange
                * (exchange * self.ring(ring_vv, k, b, a, e, j)
                    - self.ring(ring_vv, k, a, b, e, j));
            for &m in cs.core_by_kap.get(&cs.orbs[e].kappa).into_iter().flatten() {
                correction -= self.f(m, e) * self.t(k, vv[v], Pair(j, m))
                    / (vv[v].norm() * Pair(j, m).norm());
            }
            self.g(k, vv[v], ov[s]) + vv[v].norm() * correction
        });
        if full_core {
            matmul_add(&mut vv_ov, 1., &amp, &hh_ov);
        } else {
            let hh_full = same(&cs.core_indices);
            let hh_full_ov =
                Mat::from_fn(hh_full.len(), ov.len(), |i, s| self.g(k, hh_full[i], ov[s]));
            let t_full = Mat::from_fn(vv.len(), hh_full.len(), |p, i| self.t(k, vv[p], hh_full[i]));
            matmul_add(&mut vv_ov, 1., &t_full, &hh_full_ov);
        }

        let ov_vv = Mat::from_fn(vv.len(), ov.len(), |v, s| {
            let Pair(a, b) = vv[v];
            let Pair(m, e) = ov[s];
            let exchange = phase(cs.orbs[a].j + cs.orbs[b].j - k as f64);
            let fa = if b == e { self.f(m, a) } else { 0. };
            let fb = if a == e { self.f(m, b) } else { 0. };
            g_ov_vv[(v, s)] + vv[v].norm() * (fa - exchange * fb)
        });
        Channel { hh, ov, vv, hh_index, ov_index, vv_index, hh_ov, ov_hh_tr, vv_ov, ov_vv }
    }

    fn ring_tile(&self, outputs: BTreeSet<Pair>) -> Vec<RingTile> {
        let cs = self.cs;
        #[cfg(not(target_arch = "wasm32"))]
        let iter = self.rings.par_iter().enumerate();
        #[cfg(target_arch = "wasm32")]
        let iter = self.rings.iter().enumerate();
        iter.map(|(channel, ring)| {
            let k = channel / 2;
            let rows: Vec<_> =
                outputs.iter().copied().filter(|&p| supports(cs, p, k, channel % 2)).collect();
            let index = rows.iter().copied().enumerate().map(|(n, p)| (p, n)).collect();
            let coul = self.ph_matrix(k, &rows, &ring.ph);
            RingTile { index, values: matmul(&coul, &ring.amplitudes) }
        })
        .collect()
    }

    /// C[(p,r),(f,n)] contracts the time-reversed single f←n into
    /// (p n || r f). Each direct product sums over the Coulomb factors
    /// with one GEMM. Exchange fixes p,n, multiplies B(n,r) by B(p,f)^T,
    /// and recouples each resulting rectangle to external rank k.
    pub(super) fn ph_matrix(&self, k: usize, rows: &[Pair], cols: &[Pair]) -> Mat<f64> {
        let cs = self.cs;
        let factors = &self.core.hbar.t1_coul;
        let pack = |ch: usize, lines: &[Pair]| {
            Mat::from_fn(lines.len(), cs.rank_ch(ch), |r, alpha| {
                let Pair(p, q) = lines[r];
                factors.b_factor_ch(ch, p, q).map_or(0., |v| v[alpha])
            })
        };
        let reversed: Vec<_> = cols.iter().map(|&Pair(f, n)| Pair(n, f)).collect();
        let mut out = Mat::zeros(rows.len(), cols.len());
        for ch in [2 * k, 2 * k + 1] {
            if cs.rank_ch(ch) == 0 {
                continue;
            }
            let bra = pack(ch, rows);
            let mut ket = pack(ch, &reversed);
            for (j, &Pair(f, n)) in cols.iter().enumerate() {
                let weight = phase(cs.orbs[n].j - cs.orbs[f].j) / (2 * k + 1) as f64;
                for alpha in 0..ket.ncols() {
                    ket[(j, alpha)] *= weight;
                }
            }
            let direct = signed_matmul_tr_b(cs.rank_pos(ch), &bra, &ket);
            out += &direct;
        }
        let mut by_p = BTreeMap::<usize, Vec<(usize, usize)>>::new();
        let mut by_n = BTreeMap::<usize, Vec<(usize, usize)>>::new();
        for (row, &Pair(p, r)) in rows.iter().enumerate() {
            by_p.entry(p).or_default().push((row, r));
        }
        for (col, &Pair(f, n)) in cols.iter().enumerate() {
            by_n.entry(n).or_default().push((col, f));
        }
        for (&p, rs) in &by_p {
            for (&n, fs) in &by_n {
                for ch in cs.channels() {
                    let l = ch / 2;
                    let rn: Vec<_> = rs
                        .iter()
                        .copied()
                        .filter(|&(_, r)| factors.b_factor_ch(ch, n, r).is_some())
                        .collect();
                    let fp: Vec<_> = fs
                        .iter()
                        .copied()
                        .filter(|&(_, f)| factors.b_factor_ch(ch, p, f).is_some())
                        .collect();
                    if rn.is_empty() || fp.is_empty() {
                        continue;
                    }
                    let left = pack(ch, &rn.iter().map(|&(_, r)| Pair(n, r)).collect::<Vec<_>>());
                    let right = pack(ch, &fp.iter().map(|&(_, f)| Pair(p, f)).collect::<Vec<_>>());
                    let exchange = signed_matmul_tr_b(cs.rank_pos(ch), &left, &right);
                    for (a, &(row, r)) in rn.iter().enumerate() {
                        let sign = phase(cs.orbs[n].j + cs.orbs[r].j);
                        for (b, &(col, f)) in fp.iter().enumerate() {
                            let w = self.ladders.coefficients([p, r, f, n], k)[l];
                            out[(row, col)] += sign * w * exchange[(a, b)];
                        }
                    }
                }
            }
        }
        if let Some(term) = factors.signed_k1().filter(|t| !t.is_zero()) {
            for (row, &Pair(p, r)) in rows.iter().enumerate() {
                for (col, &Pair(f, n)) in cols.iter().enumerate() {
                    if k == 1 {
                        let dir1 = -term.x_k(1, p, n, r, f);
                        if dir1 != 0.0 {
                            out[(row, col)] += dir1 * phase(cs.orbs[n].j - cs.orbs[f].j) / 3.0;
                        }
                    }
                    let ex1 = -term.x_k(1, n, p, r, f);
                    if ex1 != 0.0 {
                        if let Some(&w) = self.ladders.coefficients([p, r, f, n], k).get(1) {
                            out[(row, col)] += phase(cs.orbs[n].j + cs.orbs[r].j) * w * ex1;
                        }
                    }
                }
            }
        }
        out
    }

    fn ring(&self, tiles: &[RingTile], rank: usize, p: usize, q: usize, r: usize, s: usize) -> f64 {
        let cs = self.cs;
        let parity = (cs.orbs[p].l + cs.orbs[r].l) % 2;
        self.ladders
            .coefficients([p, q, r, s], rank)
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.)
            .map(|(k, w)| {
                let c = 2 * k + parity;
                let tile = &tiles[c];
                match (tile.index.get(&Pair(p, r)), self.rings[c].index.get(&Pair(q, s))) {
                    (Some(&x), Some(&y)) => w * tile.values[(x, y)],
                    _ => 0.,
                }
            })
            .sum()
    }

    /// The normalized (ab) ↔ (ix) pair vertices, including the
    /// occupied-virtual Fock terms in the de-excitation block.
    pub(in crate::dcb::cc) fn attachment(
        &self,
        rank: usize,
        a: usize,
        b: usize,
        i: usize,
        x: usize,
    ) -> (f64, f64) {
        let parity = (self.cs.orbs[a].l + self.cs.orbs[b].l) % 2;
        let ch = &self.channels[2 * rank + parity];
        let row = ch.vv_index[&Pair(a, b)];
        let col = ch.ov_index[&Pair(i, x)];
        (ch.vv_ov[(row, col)], ch.ov_vv[(row, col)])
    }

    /// Dressed excitation vertex in particle-hole electron order.
    pub(in crate::dcb::cc) fn excite_holes(
        &self,
        rank: usize,
        particle: usize,
        hole: usize,
        i: usize,
        j: usize,
    ) -> f64 {
        let o = &self.cs.orbs;
        let ch = &self.channels[2 * rank + (o[i].l + o[j].l) % 2];
        let row = ch.hh_index[&Pair(i, j)];
        let col = ch.ov_index[&Pair(hole, particle)];
        -phase(o[particle].j + o[hole].j - rank as f64) * ch.ov_hh_tr[(row, col)]
    }

    /// Precomputed bare `g(rank, (i, d), (a, b))` for occupied `i`, virtual `d`, and `a <= b` virtual.
    pub(in crate::dcb::cc) fn g_ov_vv(
        &self,
        rank: usize,
        i: usize,
        d: usize,
        a: usize,
        b: usize,
    ) -> f64 {
        let cs = self.cs;
        let par_ov = (cs.orbs[i].l + cs.orbs[d].l) % 2;
        if (cs.orbs[a].l + cs.orbs[b].l) % 2 != par_ov {
            return 0.0;
        }
        let Some(ch) = self.channels.get(2 * rank + par_ov) else {
            return 0.0;
        };
        let (Some(&v), Some(&s)) = (ch.vv_index.get(&Pair(a, b)), ch.ov_index.get(&Pair(i, d)))
        else {
            return 0.0;
        };
        let exchange = phase(cs.orbs[a].j + cs.orbs[b].j - rank as f64);
        let fa = if b == d { self.f(i, a) } else { 0. };
        let fb = if a == d { self.f(i, b) } else { 0. };
        ch.ov_vv[(v, s)] - Pair(a, b).norm() * (fa - exchange * fb)
    }

    /// Precomputed bare `g(rank, (h0, h1), (p, h2))` for `h0 <= h1` occupied, `p` virtual, `h2` occupied.
    pub(in crate::dcb::cc) fn g_hh_vo(
        &self,
        rank: usize,
        h0: usize,
        h1: usize,
        p: usize,
        h2: usize,
    ) -> f64 {
        let cs = self.cs;
        let par_hh = (cs.orbs[h0].l + cs.orbs[h1].l) % 2;
        if (cs.orbs[p].l + cs.orbs[h2].l) % 2 != par_hh {
            return 0.0;
        }
        let Some(ch) = self.channels.get(2 * rank + par_hh) else {
            return 0.0;
        };
        let (Some(&h), Some(&s)) = (ch.hh_index.get(&Pair(h0, h1)), ch.ov_index.get(&Pair(h2, p)))
        else {
            return 0.0;
        };
        let swap = -phase(cs.orbs[p].j + cs.orbs[h2].j - rank as f64);
        swap * ch.hh_ov[(h, s)]
    }
}
