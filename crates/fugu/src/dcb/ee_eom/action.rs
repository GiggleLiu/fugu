//! Connected EE-CCSD action, using the antisymmetrized spin-orbital equations
//! of Wang, Tu & Wang, JCTC 10, 5567 (2014), Eqs. 9 and 10.
//! Scalar double substitutions are radial pair contractions. A spectator stays
//! on the same line on both sides; the transpose reverses each contraction.
//! The induced three-body terms factor through two residual one-body tensors.

use super::basis::{Excitation, SpinBasis};
use crate::angular::clebsch_gordan;
use crate::dcb::all_order::{CcsdCore, CoulombSpace};
use crate::linalg::{matmul, matmul_add, matmul_tr_a, matmul_tr_a_add};
use colmat::Mat;
use std::collections::BTreeMap;
mod folded;
mod integrals;
mod pairs;
mod traces;
use integrals::phase;
pub(super) use integrals::SpinIntegrals;
use pairs::{Channel, Component, Vertices};

pub(super) struct EeAction<'a> {
    pub(super) v: SpinIntegrals<'a>,
    w: Vertices,
    traces: [traces::TraceSpace; 2],
    ph: Vec<Vec<Component>>,
}

/// Fixed incidence lists for a given sector's magnetic excitations.
pub(super) struct ActionPlan {
    groups: [Vec<Box<[Leg]>>; 3],
    traces: [traces::TracePlan; 2],
    singles: Vec<usize>,
    oo: Vec<Vec<(usize, f64)>>,
    vv: Vec<Vec<(usize, f64)>>,
    ov: Vec<f64>,
}

// Encode the two Boolean properties in the low bits of the projection index.
// Two machine words per leg matter for millions of magnetic doubles.
#[derive(Clone, Copy)]
struct Leg {
    det: usize,
    pair_and_flags: usize,
}

impl Leg {
    fn new(det: usize, pair: usize, single: bool, weight: f64) -> Self {
        Self { det, pair_and_flags: 4 * pair + 2 * usize::from(single) + usize::from(weight < 0.) }
    }
    fn pair(self) -> usize {
        self.pair_and_flags >> 2
    }
    fn single(self) -> bool {
        self.pair_and_flags & 2 != 0
    }
    fn weight(self) -> f64 {
        if self.pair_and_flags & 1 != 0 {
            -1.
        } else {
            1.
        }
    }
}

#[derive(Clone, Copy)]
enum Spectator {
    Holes,
    Particles,
    ParticleHole,
}

impl<'a> EeAction<'a> {
    pub(super) fn new(cs: &'a CoulombSpace, core: &'a CcsdCore, spin: &SpinBasis) -> Self {
        let v = SpinIntegrals::new(cs, core, spin);
        let w = Vertices::new(&v);
        let mut ph = Vec::with_capacity(v.no * v.nv);
        for h in &spin.occ {
            for p in &spin.vir {
                let (a, i) = (&cs.orbs[p.orb], &cs.orbs[h.orb]);
                let m = (p.m2 - h.m2) / 2;
                let mut components = Vec::new();
                for k in (m.unsigned_abs() as usize).max((a.j - i.j).abs() as usize)
                    ..=(a.j + i.j) as usize
                {
                    let par = (a.l + i.l) % 2;
                    let row = core.hbar.w_ph_bar[k][par].row_of
                        [v.pos[h.orb] * cs.virt_indices.len() + v.pos[p.orb]];
                    let weight = phase(i.j - h.m2 as f64 / 2.)
                        * clebsch_gordan(
                            a.j,
                            p.m2 as f64 / 2.,
                            i.j,
                            -0.5 * h.m2 as f64,
                            k as f64,
                            m as f64,
                        );
                    if weight != 0. {
                        components.push(Component { channel: 2 * k + par, row, weight });
                    }
                }
                ph.push(components);
            }
        }
        let folded = folded::Folded::new(&v, &w);
        let traces = [true, false].map(|particles| traces::TraceSpace::new(&v, &folded, particles));
        Self { v, w, ph, traces }
    }

    pub(super) fn reference_row(&self, dets: &[Excitation]) -> Vec<f64> {
        dets.iter()
            .map(|&ex| match ex {
                Excitation::Single { i, a } => self.v.f(i, self.v.no + a),
                Excitation::Double { i, j, a, b } => {
                    self.v.bare(i, j, self.v.no + a, self.v.no + b)
                }
            })
            .collect()
    }

    pub(super) fn plan(&self, dets: &[Excitation]) -> ActionPlan {
        let v = &self.v;
        let mut singles = vec![usize::MAX; v.no * v.nv];
        for (idx, &d) in dets.iter().enumerate() {
            if let Excitation::Single { i, a } = d {
                singles[i * v.nv + a] = idx;
            }
        }
        let kinds = [Spectator::Holes, Spectator::Particles, Spectator::ParticleHole];
        let groups = kinds.map(|kind| self.groups(kind, dets));
        let ov = (0..v.no).flat_map(|i| (0..v.nv).map(move |a| v.f(i, v.no + a))).collect();
        let oo: Vec<Vec<_>> = (0..v.no)
            .map(|j| {
                (0..v.no)
                    .filter_map(|i| {
                        let f = v.f(i, j);
                        (f != 0.).then_some((i, f))
                    })
                    .collect()
            })
            .collect();
        let vv: Vec<Vec<_>> = (0..v.nv)
            .map(|a| {
                (0..v.nv)
                    .filter_map(|b| {
                        let f = v.f(v.no + a, v.no + b);
                        (f != 0.).then_some((b, f))
                    })
                    .collect()
            })
            .collect();
        let traces = self.traces.each_ref().map(|trace| trace.plan(dets, self));
        ActionPlan { groups, singles, oo, vv, ov, traces }
    }

    pub(super) fn apply(
        &self,
        plan: &ActionPlan,
        dets: &[Excitation],
        x: &[f64],
        transpose: bool,
    ) -> Vec<f64> {
        assert_eq!(dets.len(), x.len());
        let mut y = vec![0.; x.len()];
        self.one_body(plan, dets, x, &mut y, transpose);
        let run = |stage: usize, out: &mut [f64]| match [
            Spectator::Holes,
            Spectator::Particles,
            Spectator::ParticleHole,
        ]
        .get(stage)
        {
            Some(&kind) => self.two_body(kind, &plan.groups[stage], x, out, transpose),
            None => self.three_body(plan, x, out, transpose),
        };
        // Independent PP, HH, PH and induced-three-body contractions share
        // the immutable vertices. Reduce in the same order on every run.
        #[cfg(not(target_arch = "wasm32"))]
        if x.len() >= 4096 && rayon::current_num_threads() > 1 {
            use crate::par::*;
            let parts: Vec<_> = (0..4)
                .into_par_iter()
                .map(|stage| {
                    let mut out = vec![0.; x.len()];
                    run(stage, &mut out);
                    out
                })
                .collect();
            for part in parts {
                for (dest, term) in y.iter_mut().zip(part) {
                    *dest += term;
                }
            }
            return y;
        }
        for stage in 0..4 {
            run(stage, &mut y);
        }
        y
    }

    fn one_body(
        &self,
        plan: &ActionPlan,
        dets: &[Excitation],
        x: &[f64],
        y: &mut [f64],
        transpose: bool,
    ) {
        use Excitation::*;
        let nv = self.v.nv;
        for (row, &d) in dets.iter().enumerate() {
            match d {
                Single { i, a } => {
                    let mut term = |col, g| {
                        if col != usize::MAX {
                            if transpose {
                                y[col] += g * x[row];
                            } else {
                                y[row] += g * x[col];
                            }
                        }
                    };
                    for &(e, f) in &plan.vv[a] {
                        term(plan.singles[i * nv + e], f);
                    }
                    for &(m, f) in &plan.oo[i] {
                        term(plan.singles[m * nv + a], -f);
                    }
                }
                Double { i, j, a, b } => {
                    // F_me r_im^ae connects doubles to singles.
                    for (si, sa, m, e, sgn) in
                        [(i, a, j, b, 1.), (j, b, i, a, 1.), (i, b, j, a, -1.), (j, a, i, b, -1.)]
                    {
                        let s = plan.singles[si * nv + sa];
                        if s != usize::MAX {
                            let g = sgn * plan.ov[m * nv + e];
                            if transpose {
                                y[row] += g * x[s];
                            } else {
                                y[s] += g * x[row];
                            }
                        }
                    }
                }
            }
        }
    }

    fn groups(&self, kind: Spectator, dets: &[Excitation]) -> Vec<Box<[Leg]>> {
        let v = &self.v;
        let mut groups = BTreeMap::<_, Vec<Leg>>::new();
        for (det, &d) in dets.iter().enumerate() {
            let single = matches!(d, Excitation::Single { .. });
            let mut add = |key: (usize, usize), p: usize, q: usize, weight: f64| {
                let m = match kind {
                    Spectator::ParticleHole => v.spins[q].m2 - v.spins[p].m2,
                    _ => v.spins[q].m2 + v.spins[p].m2,
                };
                let (pair, is_single) = match kind {
                    Spectator::ParticleHole => (p * v.nv + q - v.no, false),
                    _ => (q * (q - 1) / 2 + p, single),
                };
                groups
                    .entry((key.0, key.1, m))
                    .or_default()
                    .push(Leg::new(det, pair, is_single, weight));
            };
            match d {
                Excitation::Single { i, a } => match kind {
                    Spectator::Holes => {
                        for j in 0..v.no {
                            if i != j {
                                add(
                                    (i.min(j), i.max(j)),
                                    j,
                                    v.no + a,
                                    if i < j { -1. } else { 1. },
                                );
                            }
                        }
                    }
                    Spectator::Particles => {
                        for b in 0..v.nv {
                            if b != a {
                                add(
                                    (a.min(b), a.max(b)),
                                    i,
                                    v.no + b,
                                    if a < b { -1. } else { 1. },
                                );
                            }
                        }
                    }
                    Spectator::ParticleHole => add((usize::MAX, usize::MAX), i, v.no + a, 1.),
                },
                Excitation::Double { i, j, a, b } => match kind {
                    Spectator::Holes => add((i, j), v.no + a, v.no + b, 1.),
                    Spectator::Particles => add((a, b), i, j, 1.),
                    Spectator::ParticleHole => {
                        add((i, a), j, v.no + b, 1.);
                        add((i, b), j, v.no + a, -1.);
                        add((j, a), i, v.no + b, -1.);
                        add((j, b), i, v.no + a, 1.);
                    }
                },
            }
        }
        groups.into_values().map(Vec::into_boxed_slice).collect()
    }

    fn comps(&self, kind: Spectator, leg: &Leg) -> &[Component] {
        if matches!(kind, Spectator::ParticleHole) {
            &self.ph[leg.pair()]
        } else {
            &self.w.components[leg.pair()]
        }
    }

    fn two_body(
        &self,
        kind: Spectator,
        groups: &[Box<[Leg]>],
        x: &[f64],
        y: &mut [f64],
        transpose: bool,
    ) {
        // Gather all angular ranks in a single traversal, then contract a tile
        // of spectator columns. The radial matrices are shared by all sectors.
        for batch in groups.chunks(64) {
            let n = batch.len();
            let mut panels: Vec<_> = self
                .w
                .channels
                .iter()
                .enumerate()
                .map(|(c, w)| {
                    let (d, s) = match kind {
                        Spectator::Holes => (w.vv.nrows(), w.ov_vv.nrows()),
                        Spectator::Particles => (w.hh.nrows(), w.hh_ov.ncols()),
                        Spectator::ParticleHole => {
                            (self.v.core.hbar.w_ph_bar[c / 2][c % 2].mat.nrows(), 0)
                        }
                    };
                    (Mat::zeros(d, n), Mat::zeros(s, n), false)
                })
                .collect();
            for (col, legs) in batch.iter().enumerate() {
                for leg in legs.iter() {
                    let value = leg.weight() * x[leg.det];
                    if value == 0. {
                        continue;
                    }
                    for comp in self.comps(kind, leg) {
                        let (d, s, active) = &mut panels[comp.channel];
                        *active = true;
                        let out = if leg.single() { s } else { d };
                        out[(comp.row, col)] += comp.weight * value;
                    }
                }
            }
            for (c, (d, s, active)) in panels.iter_mut().enumerate() {
                if !*active {
                    continue;
                }
                let w = &self.w.channels[c];
                (*d, *s) = match kind {
                    Spectator::ParticleHole => {
                        let ph = &self.v.core.hbar.w_ph_bar[c / 2][c % 2].mat;
                        (
                            if transpose { matmul_tr_a(ph, d) } else { matmul(ph, d) },
                            Mat::zeros(0, 0),
                        )
                    }
                    Spectator::Holes => couple(&w.vv, &w.vv_ov, &w.ov_vv, d, s, transpose),
                    Spectator::Particles => couple(&w.hh, &w.hh_ov, &w.ov_hh, d, s, !transpose),
                };
            }
            for (col, legs) in batch.iter().enumerate() {
                for leg in legs.iter() {
                    let mut value = 0.;
                    for comp in self.comps(kind, leg) {
                        let (d, s, active) = &panels[comp.channel];
                        if *active {
                            let src = if leg.single() { s } else { d };
                            value += comp.weight * src[(comp.row, col)];
                        }
                    }
                    y[leg.det] += leg.weight() * value;
                }
            }
        }
    }

    fn element(
        &self,
        mut p: usize,
        mut q: usize,
        mut r: usize,
        mut s: usize,
        block: fn(&Channel) -> &Mat<f64>,
    ) -> f64 {
        if p == q || r == s || !self.v.compatible(p, q, r, s) {
            return 0.;
        }
        let sign = if (p < q) == (r < s) { 1. } else { -1. };
        if p > q {
            std::mem::swap(&mut p, &mut q);
        }
        if r > s {
            std::mem::swap(&mut r, &mut s);
        }
        let right = self.w.projection(r, s);
        let mut acc = 0.;
        for a in self.w.projection(p, q) {
            if let Some(b) = right.iter().find(|b| b.channel == a.channel) {
                acc += a.weight * b.weight * block(&self.w.channels[a.channel])[(a.row, b.row)];
            }
        }
        sign * acc
    }

    fn three_body(&self, plan: &ActionPlan, x: &[f64], y: &mut [f64], transpose: bool) {
        for (trace, packing) in self.traces.iter().zip(&plan.traces) {
            trace.apply(packing, x, y, transpose);
        }
    }
}

/// Apply the square pair block and its two rectangular singles/doubles couplings.
/// Only the double/single cross terms use the mixed (occupied, virtual) pair.
fn couple(
    dd: &Mat<f64>,
    ds: &Mat<f64>,
    sd: &Mat<f64>,
    d: &Mat<f64>,
    s: &Mat<f64>,
    transpose: bool,
) -> (Mat<f64>, Mat<f64>) {
    if transpose {
        let mut yd = matmul_tr_a(dd, d);
        matmul_tr_a_add(&mut yd, 1., sd, s);
        (yd, matmul_tr_a(ds, d))
    } else {
        let mut yd = matmul(dd, d);
        matmul_add(&mut yd, 1., ds, s);
        (yd, matmul(sd, d))
    }
}
