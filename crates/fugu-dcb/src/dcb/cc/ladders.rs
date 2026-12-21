//! Scalar pair vertices acting on normalized, angular-coupled doubles.
//! For a rectangular amplitude X (particle pairs by hole pairs), the ladders
//! contribute Wpp X + X Whh. All ranks of the excitation use the same vertices.

use super::basis::Basis;
use crate::dcb::all_order::{CcsdCore, CoulombSpace, T1CoulombFactors};
use crate::dcb::ip_ccsd::Recoupling;
use crate::linalg::{matmul, matmul_add, matmul_tr_a, matmul_tr_a_add, matmul_tr_b};
use colmat::linalg::matmul::matmul as gemm;
use colmat::{Accum, Mat, MatMut, MatRef, Par};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::OnceLock;

fn exchange(cs: &CoulombSpace, a: usize, b: usize, j: usize) -> f64 {
    let exponent = (cs.orbs[a].j + cs.orbs[b].j) as usize - j;
    if exponent.is_multiple_of(2) {
        -1.0
    } else {
        1.0
    }
}

fn norm(a: usize, b: usize) -> f64 {
    if a == b {
        FRAC_1_SQRT_2
    } else {
        1.0
    }
}

fn allowed(cs: &CoulombSpace, a: usize, b: usize, j: usize) -> bool {
    let (ja, jb) = (cs.orbs[a].j, cs.orbs[b].j);
    (ja - jb).abs() <= j as f64 && j as f64 <= ja + jb && (a != b || j.is_multiple_of(2))
}

struct Pairs {
    j: usize,
    ids: Vec<(usize, usize)>,
    // Triangular index in the core or virtual radial list.
    index: Vec<usize>,
}

impl Pairs {
    fn new(cs: &CoulombSpace, space: &[usize], j: usize, parity: usize) -> Self {
        let mut ids = Vec::new();
        let mut index = vec![usize::MAX; space.len() * (space.len() + 1) / 2];
        for (ia, &a) in space.iter().enumerate() {
            for (ib, &b) in space.iter().enumerate().skip(ia) {
                let (oa, ob) = (&cs.orbs[a], &cs.orbs[b]);
                if (oa.l + ob.l) % 2 != parity || !allowed(cs, a, b, j) {
                    continue;
                }
                index[ib * (ib + 1) / 2 + ia] = ids.len();
                ids.push((a, b));
            }
        }
        Self { j, ids, index }
    }

    fn locate(&self, cs: &CoulombSpace, pos: &[usize], a: usize, b: usize) -> Option<(usize, f64)> {
        let (ia, ib) = (pos[a], pos[b]);
        let (lo, hi) = (ia.min(ib), ia.max(ib));
        let row = self.index[hi * (hi + 1) / 2 + lo];
        (row != usize::MAX).then(|| (row, if ia <= ib { 1.0 } else { exchange(cs, a, b, self.j) }))
    }
}

// X[s, r + nr*h] for every spectator h and ordered pair of kappa channels (r,s).
struct OrderedBlock {
    first: i32,
    second: i32,
    nr: usize,
    ns: usize,
    // (canonical pair row, ordered pair position, amplitude of the isometry).
    map: Vec<(usize, usize, f64)>,
}

impl OrderedBlock {
    fn build(cs: &CoulombSpace, pos: &[usize], pairs: &Pairs) -> Vec<Self> {
        let mut out = Vec::new();
        for (&first, rs) in &cs.virt_by_kap {
            for (&second, ss) in &cs.virt_by_kap {
                let mut map = Vec::new();
                for (ir, &r) in rs.iter().enumerate() {
                    for (is, &s) in ss.iter().enumerate() {
                        if let Some((row, sign)) = pairs.locate(cs, pos, r, s) {
                            let weight = if r == s { 1.0 } else { FRAC_1_SQRT_2 * sign };
                            map.push((row, ir * ss.len() + is, weight));
                        }
                    }
                }
                if !map.is_empty() {
                    out.push(Self { first, second, nr: rs.len(), ns: ss.len(), map });
                }
            }
        }
        out
    }

    fn zeros(&self, nh: usize) -> Mat<f64> {
        Mat::zeros(self.ns, self.nr * nh)
    }
}

struct FirstLeg<'a> {
    block: usize,
    factors: &'a Mat<f64>,
}

struct SecondLeg<'a> {
    block: usize,
    factors: &'a Mat<f64>,
    terms: Vec<(usize, f64)>,
}

// For fixed (k, kappa_m, kappa_s), all first GEMMs produce the same shape
// T[s, alpha, m, h]. Sum over kappa_r before applying B[n,s,alpha].
struct Contraction<'a> {
    first: Vec<FirstLeg<'a>>,
    second: Vec<SecondLeg<'a>>,
    ns: usize,
    nm: usize,
    rank: usize,
}

#[derive(Default)]
struct Scratch {
    stage: Vec<f64>,
    sum: Vec<f64>,
}

impl<'a> Contraction<'a> {
    fn build(
        cs: &CoulombSpace,
        coul: &'a T1CoulombFactors,
        racah: &Recoupling,
        j: usize,
        blocks: &[OrderedBlock],
    ) -> Vec<Self> {
        let mut plans = Vec::new();
        for (&km, ms) in &cs.virt_by_kap {
            for (&ks, ss) in &cs.virt_by_kap {
                for ch in cs.channels() {
                    let k = ch / 2;
                    let first: Vec<_> = blocks
                        .iter()
                        .enumerate()
                        .filter_map(|(block, x)| {
                            if x.second != ks {
                                return None;
                            }
                            Some(FirstLeg { block, factors: coul.b_vv_col(ch, km, x.first)? })
                        })
                        .collect();
                    if first.is_empty() {
                        continue;
                    }
                    let mut second = Vec::new();
                    for (block, y) in blocks.iter().enumerate().filter(|(_, y)| y.first == km) {
                        let Some(factors) = coul.b_vv_row(ch, y.second, ks) else {
                            continue;
                        };
                        let n = cs.virt_by_kap[&y.second][0];
                        let mut terms = Vec::new();
                        for (idx, leg) in first.iter().enumerate() {
                            let r = cs.virt_by_kap[&blocks[leg.block].first][0];
                            // X_k = (-1)^k B_mr . B_ns. The remaining phase is
                            // the Racah coefficient from transfer rank k to pair j.
                            let w = racah.coefficients(cs, [ms[0], n, r, ss[0]], j)[k]
                                * if k.is_multiple_of(2) { 1.0 } else { -1.0 };
                            if w != 0.0 {
                                terms.push((idx, w));
                            }
                        }
                        if !terms.is_empty() {
                            second.push(SecondLeg { block, factors, terms });
                        }
                    }
                    if !second.is_empty() {
                        plans.push(Self {
                            first,
                            second,
                            ns: ss.len(),
                            nm: ms.len(),
                            rank: cs.rank_ch(ch),
                        });
                    }
                }
            }
        }
        plans
    }

    fn apply(
        &self,
        x: &[Mat<f64>],
        y: &mut [Mat<f64>],
        nh: usize,
        transpose: bool,
        scratch: &mut Scratch,
    ) {
        let nsr = self.ns * self.rank;
        let nrm = self.rank * self.nm;
        let panel = nsr * self.nm;
        let size = panel * nh;
        scratch.stage.resize(self.first.len() * size, 0.0);
        scratch.sum.resize(size, 0.0);
        let stage = &mut scratch.stage;
        let sum = &mut scratch.sum;
        if !transpose {
            for (leg, t) in self.first.iter().zip(stage.chunks_exact_mut(size)) {
                let nr = leg.factors.nrows();
                for (h, dst) in t.chunks_exact_mut(panel).enumerate() {
                    gemm(
                        MatMut::from_column_major_slice_mut(dst, self.ns, nrm),
                        Accum::Replace,
                        x[leg.block].as_ref().subcols(h * nr, nr),
                        leg.factors.as_ref(),
                        1.0,
                        Par::Seq,
                    );
                }
            }
            for leg in &self.second {
                let (data, weight) = if let [(r, w)] = *leg.terms {
                    (&stage[r * size..(r + 1) * size], w)
                } else {
                    sum.fill(0.0);
                    for &(r, weight) in &leg.terms {
                        for (dst, src) in sum.iter_mut().zip(&stage[r * size..(r + 1) * size]) {
                            *dst += weight * src;
                        }
                    }
                    (&sum[..], 1.0)
                };
                gemm(
                    y[leg.block].as_mut(),
                    Accum::Add,
                    leg.factors.as_ref(),
                    MatRef::from_column_major_slice(data, nsr, self.nm * nh),
                    weight,
                    Par::Seq,
                );
            }
        } else {
            // Reverse the two GEMMs and the weighted intermediate sum. T1
            // dressing makes each density factor directional.
            stage.fill(0.0);
            for leg in &self.second {
                gemm(
                    MatMut::from_column_major_slice_mut(sum, nsr, self.nm * nh),
                    Accum::Replace,
                    leg.factors.as_ref().transpose(),
                    x[leg.block].as_ref(),
                    1.0,
                    Par::Seq,
                );
                for &(r, weight) in &leg.terms {
                    for (dst, src) in stage[r * size..(r + 1) * size].iter_mut().zip(sum.iter()) {
                        *dst += weight * src;
                    }
                }
            }
            for (leg, t) in self.first.iter().zip(stage.chunks_exact(size)) {
                let nr = leg.factors.nrows();
                for (h, src) in t.chunks_exact(panel).enumerate() {
                    gemm(
                        y[leg.block].as_mut().subcols_mut(h * nr, nr),
                        Accum::Add,
                        MatRef::from_column_major_slice(src, self.ns, nrm),
                        leg.factors.as_ref().transpose(),
                        1.0,
                        Par::Seq,
                    );
                }
            }
        }
    }
}

struct PairChannel<'a> {
    holes: Pairs,
    particles: Pairs,
    hh: Mat<f64>,
    t: Mat<f64>,
    oovv: Mat<f64>,
    ordered: Vec<OrderedBlock>,
    coulomb: Vec<Contraction<'a>>,
}

struct VertexBuilder<'a> {
    cs: &'a CoulombSpace,
    cc: &'a CcsdCore,
    pos: &'a [usize],
    racah: &'a Recoupling,
}

impl VertexBuilder<'_> {
    fn direct(&self, ids: [usize; 4], j: usize, amp: bool) -> f64 {
        let [p, q, r, s] = ids;
        self.racah
            .coefficients(self.cs, ids, j)
            .iter()
            .enumerate()
            .filter(|(_, w)| **w != 0.0)
            .map(|(k, w)| {
                w * if amp {
                    self.cc.core.t2_tilde.get(k, self.pos[r], self.pos[s], self.pos[p], self.pos[q])
                } else {
                    self.cc.hbar.t1_coul.x_k(k, p, q, r, s)
                }
            })
            .sum()
    }

    fn element(&self, j: usize, [p, q, r, s]: [usize; 4], amp: bool) -> f64 {
        let mut g = self.direct([p, q, r, s], j, amp);
        if !amp {
            g += exchange(self.cs, r, s, j) * self.direct([p, q, s, r], j, false);
        }
        norm(p, q) * norm(r, s) * g
    }

    fn matrix(&self, left: &Pairs, right: &Pairs, amp: bool) -> Mat<f64> {
        Mat::from_fn(left.ids.len(), right.ids.len(), |row, col| {
            let (p, q) = left.ids[row];
            let (r, s) = right.ids[col];
            self.element(left.j, [p, q, r, s], amp)
        })
    }

    fn f(&self, p: usize, q: usize) -> f64 {
        let (op, oq) = (&self.cs.orbs[p], &self.cs.orbs[q]);
        if op.kappa != oq.kappa {
            return 0.0;
        }
        let (i, j) = (self.pos[p], self.pos[q]);
        let h = &self.cc.hbar;
        let corr = if op.is_core {
            h.f_ca_bar[i * self.cs.core_indices.len() + j]
        } else {
            h.f_mr_bar[i * self.cs.virt_indices.len() + j]
        };
        corr + if p == q { op.energy_au } else { 0.0 }
    }

    fn build<'b>(&self, coul: &'b T1CoulombFactors, j: usize, parity: usize) -> PairChannel<'b> {
        let cs = self.cs;
        let holes = Pairs::new(cs, &cs.core_indices, j, parity);
        let particles = Pairs::new(cs, &cs.virt_indices, j, parity);
        let t = self.matrix(&particles, &holes, true);
        let oovv = self.matrix(&holes, &particles, false);
        let mut hh = self.matrix(&holes, &holes, false);
        matmul_add(&mut hh, 1.0, &oovv, &t);
        for (row, &(p, q)) in holes.ids.iter().enumerate() {
            for (col, &(r, s)) in holes.ids.iter().enumerate() {
                let ordered = |r, s| {
                    (if q == s { self.f(p, r) } else { 0.0 })
                        + (if p == r { self.f(q, s) } else { 0.0 })
                };
                hh[(row, col)] -= norm(p, q)
                    * norm(r, s)
                    * (ordered(r, s) + exchange(cs, r, s, j) * ordered(s, r));
            }
        }
        let ordered = OrderedBlock::build(cs, self.pos, &particles);
        let coulomb = Contraction::build(cs, coul, self.racah, j, &ordered);
        PairChannel { holes, particles, hh, t, oovv, ordered, coulomb }
    }
}

struct Panel {
    h: usize,
    p: usize,
    // (sector coordinate, particle-pair row, hole-pair column).
    entries: Vec<(usize, usize, usize)>,
}

pub(crate) struct LadderPlan {
    panels: Vec<Panel>,
}

pub(crate) struct Ladders<'a> {
    cs: &'a CoulombSpace,
    cc: &'a CcsdCore,
    racah: Recoupling,
    pos: Vec<usize>,
    channels: Vec<PairChannel<'a>>,
    fvv: BTreeMap<i32, Mat<f64>>,
    virtual_matrices: OnceLock<Vec<Mat<f64>>>,
}

impl<'a> Ladders<'a> {
    pub(crate) fn new(cs: &'a CoulombSpace, cc: &'a CcsdCore) -> Self {
        let mut pos = vec![0; cs.orbs.len()];
        for ids in [&cs.core_indices, &cs.virt_indices] {
            for (i, &p) in ids.iter().enumerate() {
                pos[p] = i;
            }
        }
        let racah = Recoupling::new(cs);
        let build = VertexBuilder { cs, cc, pos: &pos, racah: &racah };
        let nj = cs.orbs.iter().map(|o| 2 * o.kappa.unsigned_abs() as usize).max().unwrap_or(0);
        #[cfg(not(target_arch = "wasm32"))]
        let ranks = (0..2 * nj).into_par_iter();
        #[cfg(target_arch = "wasm32")]
        let ranks = 0..2 * nj;
        let channels = ranks.map(|c| build.build(&cc.hbar.t1_coul, c / 2, c % 2)).collect();
        let fvv = cs
            .virt_by_kap
            .iter()
            .map(|(&k, v)| (k, Mat::from_fn(v.len(), v.len(), |i, j| build.f(v[i], v[j]))))
            .collect();
        Self { cs, cc, racah, pos, channels, fvv, virtual_matrices: OnceLock::new() }
    }

    fn channel(&self, j: usize, a: usize, b: usize) -> usize {
        2 * j + (self.cs.orbs[a].l + self.cs.orbs[b].l) % 2
    }

    pub(super) fn coefficients(&self, ids: [usize; 4], rank: usize) -> &[f64] {
        self.racah.coefficients(self.cs, ids, rank)
    }

    /// Normalized antisymmetric T1-dressed Coulomb matrix element for any
    /// four orbital labels, including mixed core-virtual pairs.
    pub(crate) fn g(&self, rank: usize, p: usize, q: usize, r: usize, s: usize) -> f64 {
        if !allowed(self.cs, p, q, rank)
            || !allowed(self.cs, r, s, rank)
            || !(self.cs.orbs[p].l + self.cs.orbs[q].l + self.cs.orbs[r].l + self.cs.orbs[s].l)
                .is_multiple_of(2)
        {
            return 0.0;
        }
        let b = VertexBuilder { cs: self.cs, cc: self.cc, pos: &self.pos, racah: &self.racah };
        b.element(rank, [p, q, r, s], false)
    }

    /// Antisymmetrized normalized particle-pair to hole-pair T2 element.
    pub(crate) fn t2(&self, rank: usize, a: usize, b: usize, i: usize, j: usize) -> f64 {
        self.element(rank, (a, b), (i, j), true)
    }

    /// Antisymmetrized normalized hole-pair to particle-pair Coulomb element.
    pub(crate) fn oovv(&self, rank: usize, i: usize, j: usize, a: usize, b: usize) -> f64 {
        self.element(rank, (a, b), (i, j), false)
    }

    fn element(&self, rank: usize, (a, b): (usize, usize), (i, j): (usize, usize), t: bool) -> f64 {
        let Some(c) = self.channels.get(self.channel(rank, a, b)) else {
            return 0.0;
        };
        let Some((p, ps)) = c.particles.locate(self.cs, &self.pos, a, b) else {
            return 0.0;
        };
        let Some((h, hs)) = c.holes.locate(self.cs, &self.pos, i, j) else {
            return 0.0;
        };
        ps * hs * if t { c.t[(p, h)] } else { c.oovv[(h, p)] }
    }

    /// Channel, pair row and number of normalized particle pairs in the channel.
    pub(super) fn particle_row(&self, rank: usize, a: usize, b: usize) -> (usize, usize, usize) {
        let channel = self.channel(rank, a, b);
        let pp = &self.channels[channel].particles;
        let (row, _) = pp.locate(self.cs, &self.pos, a, b).expect("allowed particle pair");
        (channel, row, pp.ids.len())
    }

    /// For a frequency sweep, amortize the four-virtual contraction across
    /// hundreds of actions. Keep the factorized path for large spaces.
    pub(super) fn prepare_virtual_matrices(&self) {
        const MAX_ELEMENTS: usize = 384 * 1024 * 1024 / size_of::<f64>();
        let mut budget = MAX_ELEMENTS;
        for channel in &self.channels {
            let n = channel.particles.ids.len();
            let Some(remaining) = budget.checked_sub(n.saturating_mul(n)) else { return };
            budget = remaining;
        }
        self.virtual_matrices.get_or_init(|| {
            let builder =
                VertexBuilder { cs: self.cs, cc: self.cc, pos: &self.pos, racah: &self.racah };
            #[cfg(not(target_arch = "wasm32"))]
            let channels = self.channels.par_iter();
            #[cfg(target_arch = "wasm32")]
            let channels = self.channels.iter();
            channels
                .map(|channel| {
                    let pairs = &channel.particles;
                    let mut matrix = builder.matrix(pairs, pairs, false);
                    for (u, &(a, b)) in pairs.ids.iter().enumerate() {
                        for (v, &(r, s)) in pairs.ids.iter().enumerate() {
                            let f = |r, s| {
                                (if a == r { builder.f(b, s) } else { 0.0 })
                                    + if b == s { builder.f(a, r) } else { 0.0 }
                            };
                            matrix[(u, v)] += norm(a, b)
                                * norm(r, s)
                                * (f(r, s) + exchange(self.cs, r, s, pairs.j) * f(s, r));
                        }
                    }
                    matrix
                })
                .collect()
        });
    }

    /// Add the dressed particle ladder and both virtual Fock lines, with
    /// independent spectator columns shared by neutral and attachment sectors.
    pub(super) fn particle_action(
        &self,
        channel: usize,
        x: &Mat<f64>,
        y: &mut Mat<f64>,
        transpose: bool,
    ) {
        let p = &self.channels[channel];
        if transpose {
            matmul_tr_a_add(y, 1.0, &p.oovv, &matmul_tr_a(&p.t, x));
        } else {
            matmul_add(y, 1.0, &p.t, &matmul(&p.oovv, x));
        }
        if let Some(matrices) = self.virtual_matrices.get() {
            if transpose {
                matmul_tr_a_add(y, 1.0, &matrices[channel], x);
            } else {
                matmul_add(y, 1.0, &matrices[channel], x);
            }
            return;
        }
        for start in (0..x.ncols()).step_by(8) {
            self.virtual_ladder(p, x, y, start, 8.min(x.ncols() - start), transpose);
        }
    }

    /// Replace `y` with the dressed particle ladder and both virtual Fock lines acting on `x`,
    /// reusing `tmp` for the low-rank `T_2 g_oovv` intermediate when dense pair matrices are ready.
    pub(super) fn particle_action_replace(
        &self,
        channel: usize,
        x: MatRef<'_, f64>,
        mut y: MatMut<'_, f64>,
        tmp: &mut Vec<f64>,
        transpose: bool,
    ) {
        let p = &self.channels[channel];
        let ncols = x.ncols();
        if let Some(matrices) = self.virtual_matrices.get() {
            let m = matrices[channel].as_ref();
            gemm(
                y.as_mut(),
                Accum::Replace,
                if transpose { m.transpose() } else { m },
                x,
                1.0,
                Par::Seq,
            );
            let nh = p.holes.ids.len();
            if nh > 0 {
                let need = nh * ncols;
                if tmp.len() < need {
                    tmp.resize(need, 0.0);
                }
                let mut mid = MatMut::from_column_major_slice_mut(&mut tmp[..need], nh, ncols);
                if transpose {
                    gemm(mid.as_mut(), Accum::Replace, p.t.as_ref().transpose(), x, 1.0, Par::Seq);
                    gemm(
                        y.as_mut(),
                        Accum::Add,
                        p.oovv.as_ref().transpose(),
                        mid.as_ref(),
                        1.0,
                        Par::Seq,
                    );
                } else {
                    gemm(mid.as_mut(), Accum::Replace, p.oovv.as_ref(), x, 1.0, Par::Seq);
                    gemm(y.as_mut(), Accum::Add, p.t.as_ref(), mid.as_ref(), 1.0, Par::Seq);
                }
            }
            return;
        }
        let x_owned = x.to_owned();
        let mut y_owned = Mat::zeros(y.nrows(), ncols);
        self.particle_action(channel, &x_owned, &mut y_owned, transpose);
        y.copy_from(y_owned.as_ref());
    }

    pub(crate) fn plan(&self, basis: &Basis) -> LadderPlan {
        let mut channels = BTreeMap::<(usize, usize), Vec<(usize, usize, usize)>>::new();
        for (idx, d) in basis.doubles.iter().enumerate() {
            let h = self.channel(d.jh, d.i, d.j);
            let p = self.channel(d.jp, d.a, d.b);
            let (row, _) = self.channels[p].particles.locate(self.cs, &self.pos, d.a, d.b).unwrap();
            let (col, _) = self.channels[h].holes.locate(self.cs, &self.pos, d.i, d.j).unwrap();
            channels.entry((h, p)).or_default().push((idx, row, col));
        }
        LadderPlan {
            panels: channels.into_iter().map(|((h, p), entries)| Panel { h, p, entries }).collect(),
        }
    }

    /// Accumulate the two ladders or their Euclidean transpose on doubles.
    pub(crate) fn apply(&self, plan: &LadderPlan, input: &[f64], out: &mut [f64], transpose: bool) {
        if input.iter().all(|&v| v == 0.0) {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        let panels = plan.panels.par_iter();
        #[cfg(target_arch = "wasm32")]
        let panels = plan.panels.iter();
        let products: Vec<_> = panels
            .map(|panel| {
                let (p, h) = (&self.channels[panel.p], &self.channels[panel.h]);
                let n = h.holes.ids.len();
                let mut x = Mat::zeros(p.particles.ids.len(), n);
                for &(idx, row, col) in &panel.entries {
                    x[(row, col)] = input[idx];
                }
                let mut y = if transpose { matmul_tr_b(&x, &h.hh) } else { matmul(&x, &h.hh) };
                self.particle_action(panel.p, &x, &mut y, transpose);
                y
            })
            .collect();
        for (panel, y) in plan.panels.iter().zip(products) {
            for &(idx, row, col) in &panel.entries {
                out[idx] += y[(row, col)];
            }
        }
    }

    fn virtual_ladder(
        &self,
        p: &PairChannel<'_>,
        x: &Mat<f64>,
        y: &mut Mat<f64>,
        start: usize,
        count: usize,
        transpose: bool,
    ) {
        let mut input = Vec::with_capacity(p.ordered.len());
        let mut output = Vec::with_capacity(p.ordered.len());
        for b in &p.ordered {
            let mut block = b.zeros(count);
            for &(pair, flat, w) in &b.map {
                let (r, s) = (flat / b.ns, flat % b.ns);
                for h in 0..count {
                    block[(s, r + b.nr * h)] = w * x[(pair, start + h)];
                }
            }
            // F(2) acts on all spectators in one GEMM. F(1) acts on the
            // right-hand radial index of each spectator slice.
            let f1 = self.fvv[&b.first].as_ref();
            let f2 = self.fvv[&b.second].as_ref();
            let mut product = b.zeros(count);
            gemm(
                product.as_mut(),
                Accum::Replace,
                if transpose { f2.transpose() } else { f2 },
                block.as_ref(),
                1.0,
                Par::Seq,
            );
            for h in 0..count {
                gemm(
                    product.as_mut().subcols_mut(h * b.nr, b.nr),
                    Accum::Add,
                    block.as_ref().subcols(h * b.nr, b.nr),
                    if transpose { f1 } else { f1.transpose() },
                    1.0,
                    Par::Seq,
                );
            }
            input.push(block);
            output.push(product);
        }
        let mut scratch = Scratch::default();
        for c in &p.coulomb {
            c.apply(&input, &mut output, count, transpose, &mut scratch);
        }
        if let Some(term) = self.cc.hbar.t1_coul.signed_k1().filter(|t| !t.is_zero()) {
            for (dst_idx, dst) in p.ordered.iter().enumerate() {
                let ms = &self.cs.virt_by_kap[&dst.first];
                let ns = &self.cs.virt_by_kap[&dst.second];
                let (lm, ln) = (self.cs.orbs[ms[0]].l, self.cs.orbs[ns[0]].l);
                for (src_idx, src) in p.ordered.iter().enumerate() {
                    let rs = &self.cs.virt_by_kap[&src.first];
                    let ss = &self.cs.virt_by_kap[&src.second];
                    if (lm + self.cs.orbs[rs[0]].l).is_multiple_of(2)
                        || (ln + self.cs.orbs[ss[0]].l).is_multiple_of(2)
                    {
                        continue;
                    }
                    let Some(&w) = self
                        .racah
                        .coefficients(self.cs, [ms[0], ns[0], rs[0], ss[0]], p.particles.j)
                        .get(1)
                    else {
                        continue;
                    };
                    let scale = w * term.coupling;
                    if scale == 0.0 {
                        continue;
                    }
                    let u_mr =
                        Mat::from_fn(rs.len(), ms.len(), |r, m| term.reduced_me(ms[m], rs[r]));
                    let u_ns =
                        Mat::from_fn(ns.len(), ss.len(), |n, s| term.reduced_me(ns[n], ss[s]));
                    if !transpose {
                        let x_blk = &input[src_idx];
                        let y_blk = &mut output[dst_idx];
                        for h in 0..count {
                            let mut mid = Mat::zeros(ns.len(), rs.len());
                            gemm(
                                mid.as_mut(),
                                Accum::Replace,
                                u_ns.as_ref(),
                                x_blk.as_ref().subcols(h * src.nr, src.nr),
                                1.0,
                                Par::Seq,
                            );
                            gemm(
                                y_blk.as_mut().subcols_mut(h * dst.nr, dst.nr),
                                Accum::Add,
                                mid.as_ref(),
                                u_mr.as_ref(),
                                scale,
                                Par::Seq,
                            );
                        }
                    } else {
                        let x_blk = &input[dst_idx];
                        let y_blk = &mut output[src_idx];
                        for h in 0..count {
                            let mut mid = Mat::zeros(ss.len(), ms.len());
                            gemm(
                                mid.as_mut(),
                                Accum::Replace,
                                u_ns.as_ref().transpose(),
                                x_blk.as_ref().subcols(h * dst.nr, dst.nr),
                                1.0,
                                Par::Seq,
                            );
                            gemm(
                                y_blk.as_mut().subcols_mut(h * src.nr, src.nr),
                                Accum::Add,
                                mid.as_ref(),
                                u_mr.as_ref().transpose(),
                                scale,
                                Par::Seq,
                            );
                        }
                    }
                }
            }
        }
        for (b, block) in p.ordered.iter().zip(output) {
            for &(pair, flat, w) in &b.map {
                let (r, s) = (flat / b.ns, flat % b.ns);
                for h in 0..count {
                    y[(pair, start + h)] += w * block[(s, r + b.nr * h)];
                }
            }
        }
    }
}

#[cfg(test)]
#[path = "../../unit_tests/dcb/cc/ladders.rs"]
mod tests;
