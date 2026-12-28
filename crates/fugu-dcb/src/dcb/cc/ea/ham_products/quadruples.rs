//! Factored two-step `J`-coupled contractions for the `4p3h` diagram
//! `Diagram { vertex: Scalar(1), left: 1, field: 1, right: 1 }`.
//!
//! Replaces the six unfactored 7-line `panels::vector` scans with exact binary
//! contractions across the six `(particles, holes)` topologies for all three
//! open orientations (`FIELD`, `LEFT`, and `RIGHT`).

use crate::dcb::cc::dea::FastMap as HashMap;
use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;
use std::sync::Arc;

use super::{EaHRows, Row, FIELD, H, LEFT, RIGHT};
use crate::angular::{hat, wigner6j, wigner9j};
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::dea::FastMap;
use crate::dcb::cc::ea::panels::Shape;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::phase;
use crate::linalg::{matmul, matmul_tr_a, matmul_tr_a_add, matmul_tr_b};

type PairLookup = FastMap<(usize, usize, usize), Vec<(usize, usize, f64)>>;
type HByHpLookup = FastMap<(usize, usize, usize, usize), Vec<(usize, f64)>>;
type HoleLookup = FastMap<(usize, usize, usize), Vec<(usize, usize, usize, f64)>>;
type PhMatLookup = HashMap<usize, HashMap<(usize, usize), Vec<(usize, usize, f64)>>>;
type PhVecLookup = HashMap<usize, HashMap<(usize, usize), Vec<(usize, f64)>>>;
type Ph4Lookup = HashMap<(usize, usize, usize, usize), HashMap<(usize, usize), f64>>;

/// Unpacked canonical double row from `scalar_rows` (`H`) or `core_rows` (`X`).
#[derive(Clone, Copy)]
struct DoubleEntry {
    a: usize,
    b: usize,
    jp: usize,
    i: usize,
    j: usize,
    jh: usize,
    k: usize,
    w: f64,
    index: usize,
}

/// Unpacked canonical `2p1h` row from `ea_rows` (`L` or `R`).
#[derive(Clone, Copy)]
struct EaEntry {
    a: usize,
    b: usize,
    jp: usize,
    i: usize,
    w: f64,
    index: usize,
}

#[inline]
fn pair_ranks(shape: &Shape) -> (usize, usize, usize) {
    let Shape::Coupled(children, k) = shape else { unreachable!() };
    let Shape::Coupled(_, jp) = &children.0 else { unreachable!() };
    let Shape::Coupled(_, jh) = &children.1 else { unreachable!() };
    ((*jp / 2) as usize, (*jh / 2) as usize, (*k / 2) as usize)
}

#[inline]
fn ea_pair_rank(shape: &Shape) -> usize {
    let Shape::Coupled(children, _) = shape else { unreachable!() };
    let Shape::Coupled(_, jp) = &children.0 else { unreachable!() };
    (*jp / 2) as usize
}

#[inline]
fn kappa_of_leaf(shape: &Shape) -> i32 {
    let Shape::Orbital(kap, _) = shape else { unreachable!() };
    *kap
}

fn orb_j_from_rows(rows: &[&[Row]], n_orbs: usize) -> Vec<f64> {
    let mut js = vec![0.0_f64; n_orbs];
    for &list in rows {
        for r in list {
            let mut leaves = Vec::with_capacity(4);
            collect_leaves(&r.angular, &mut leaves);
            for (slot, kap) in leaves.into_iter().enumerate() {
                let id = r.ids[slot];
                if id != usize::MAX {
                    js[id] = j_from_kappa(kap);
                }
            }
        }
    }
    js
}

fn orb_par_from_rows(rows: &[&[Row]], n_orbs: usize) -> Vec<usize> {
    let mut par = vec![0usize; n_orbs];
    for &list in rows {
        for r in list {
            let mut leaves = Vec::with_capacity(4);
            collect_leaves(&r.angular, &mut leaves);
            for (slot, kap) in leaves.into_iter().enumerate() {
                let id = r.ids[slot];
                if id != usize::MAX {
                    par[id] = l_from_kappa(kap) % 2;
                }
            }
        }
    }
    par
}

fn collect_leaves(shape: &Shape, out: &mut Vec<i32>) {
    match shape {
        Shape::Orbital(kap, _) => out.push(*kap),
        Shape::Coupled(children, _) => {
            collect_leaves(&children.0, out);
            collect_leaves(&children.1, out);
        }
    }
}

fn n_orbs_in(rows: [&[Row]; 4]) -> usize {
    let mut mx = 0usize;
    for list in rows {
        for r in list {
            for &id in &r.ids {
                if id != usize::MAX {
                    mx = mx.max(id + 1);
                }
            }
        }
    }
    mx
}

fn unpack_doubles(rows: &[Row]) -> Vec<DoubleEntry> {
    rows.iter()
        .map(|r| {
            let (jp, jh, k) = pair_ranks(&r.angular);
            DoubleEntry {
                a: r.ids[0],
                b: r.ids[1],
                jp,
                i: r.ids[2],
                j: r.ids[3],
                jh,
                k,
                w: r.weight,
                index: r.index,
            }
        })
        .collect()
}

fn unpack_ea(rows: &[Row]) -> Vec<EaEntry> {
    rows.iter()
        .map(|r| EaEntry {
            a: r.ids[0],
            b: r.ids[1],
            jp: ea_pair_rank(&r.angular),
            i: r.ids[2],
            w: r.weight,
            index: r.index,
        })
        .collect()
}

#[inline]
fn ea_j_tot(rows: &[Row]) -> f64 {
    rows.first()
        .map(|r| {
            let Shape::Coupled(_, j2) = r.angular else { unreachable!() };
            0.5 * f64::from(j2)
        })
        .unwrap_or(0.0)
}

/// Ordered pair iteration `(p1, p2, s * w)` over an antisymmetric canonical pair `(a <= b, J)`.
/// Note `pair_norm(a, a) = 1/sqrt(2)`, so equal-orbital intact/split pairs carry factor `2.0`.
#[inline]
fn pair_legs(a: usize, b: usize, j: usize, w: f64, js: &[f64]) -> [(usize, usize, f64); 2] {
    if a == b {
        [(a, b, 2.0 * w), (0, 0, 0.0)]
    } else {
        let ex = -phase(js[a] + js[b] - j as f64);
        [(a, b, w), (b, a, ex * w)]
    }
}

#[inline]
fn intact_mult(a: usize, b: usize) -> f64 {
    if a == b {
        2.0
    } else {
        1.0
    }
}

#[inline]
fn pair_leg_count(a: usize, b: usize) -> usize {
    if a == b {
        1
    } else {
        2
    }
}

/// Exact `<((a, b)_e, c)_j | (a, (b, c)_f)_j>`.
#[inline]
fn f6(a: f64, b: f64, c: f64, j: f64, e: f64, f: f64) -> f64 {
    let w = wigner6j(a, b, e, c, j, f);
    if w == 0.0 {
        0.0
    } else {
        phase(a + b + c + j) * hat(e) * hat(f) * w
    }
}

/// Exact `<((a, c)_q, (b, d)_q)_0 | ((a, b)_j, (c, d)_j)_0>`.
#[inline]
fn h_pp_to_ph(a: f64, b: f64, c: f64, d: f64, j: f64, q: f64) -> f64 {
    let w = wigner6j(a, b, j, d, c, q);
    if w == 0.0 {
        0.0
    } else {
        phase(b + c + j + q) * hat(j) * hat(q) * w
    }
}

/// Exact `<((a, h)_q, d)_jtot | ((a, d)_jp, h)_jtot>`.
#[inline]
fn ea_pp_to_ph(a: f64, d: f64, h: f64, jp: f64, jtot: f64, q: f64) -> f64 {
    let w = wigner6j(d, a, jp, h, jtot, q);
    if w == 0.0 {
        0.0
    } else {
        phase(d + h + q - jp) * hat(jp) * hat(q) * w
    }
}

/// Exact `<((h3, h3)_0, (p, h6)_jb)_jb | ((h3, h6)_k, (p, h3)_jk)_jb>` (with `h3` paired to `0`).
/// Derived from `sum_{m} (-1)^{h3-m}/hat(h3) <(h3 m, h6 m6)K, (p Mp, h3 -m)Jk; jb M | (p Mp, h6 m6)jb M>`.
#[inline]
fn t2_hh_overlap(h3: f64, h6: f64, p: f64, k: f64, jb: f64, jk: f64) -> f64 {
    let w = wigner6j(h6, p, jb, jk, k, h3);
    if w == 0.0 {
        0.0
    } else {
        phase(p + jk + h6 + k) * (hat(k) * hat(jk) / hat(h3)) * w
    }
}

/// Exact `<((q1, q2)_0, (r, p5)_jb)_jb | ((q1, r)_k, (q2, p5)_jk)_jb>` (`q1, q2 = q` integer).
#[inline]
fn t6_ph_overlap(q: f64, r: f64, p5: f64, k: f64, jb: f64, jk: f64) -> f64 {
    let w = wigner6j(r, p5, jb, jk, k, q);
    if w == 0.0 {
        0.0
    } else {
        phase(jb + p5 + k + q) * (hat(k) * hat(jk) / hat(q)) * w
    }
}

/// Build an unrestricted antisymmetric `(h2, h3)`-indexed map of `H` entries grouped by `jp`.
/// Key: `(jp, p0, p1)` -> `Vec<(h2, h3, w)>` (canonical `p0 <= p1`, unrestricted ordered `(h2, h3)`).
/// Wait: for direct BLAS/sparse contractions, keep focused maps per topology.
#[derive(Clone, Copy)]
struct OrbInfo<'a> {
    js: &'a [f64],
    par: &'a [usize],
    jb: f64,
    jk: f64,
}

/// Precomputed particle-hole matrices of `H` and orbital metadata reused across `EaHProduct` calls.
pub(super) struct QuadCache {
    nv: usize,
    nc: usize,
    orb_pos: Vec<usize>,
    orb_j: Vec<f64>,
    orb_par: Vec<usize>,
    virt_j: Vec<f64>,
    ph_idx: [Vec<u32>; 2],
    ph_len: [usize; 2],
    h_unpacked: Vec<DoubleEntry>,
    h_ph: Vec<[Option<Mat<f64>>; 2]>,
    h_by_p_legs: PairLookup,
    h_by_p_holes: HoleLookup,
    h_by_h_legs: HByHpLookup,
}

fn build_h_by_p_legs(h_rows: &[DoubleEntry], js: &[f64]) -> PairLookup {
    let mut h_by_p: PairLookup = FastMap::default();
    for h in h_rows {
        let hlegs = pair_legs(h.i, h.j, h.jh, h.w, js);
        let cnt = pair_leg_count(h.i, h.j);
        let e = h_by_p.entry((h.a, h.b, h.jp)).or_default();
        for &(h2_id, h3_id, hw) in &hlegs[..cnt] {
            e.push((h2_id, h3_id, hw));
        }
    }
    h_by_p
}

fn build_h_by_p_holes(h_rows: &[DoubleEntry]) -> HoleLookup {
    let mut h_by_p: HoleLookup = FastMap::default();
    for h in h_rows {
        h_by_p.entry((h.a, h.b, h.jp)).or_default().push((h.i, h.j, h.jh, h.w));
    }
    h_by_p
}

fn build_h_by_h_legs(h_rows: &[DoubleEntry], js: &[f64]) -> HByHpLookup {
    let mut h_by_h: HByHpLookup = FastMap::default();
    for h in h_rows {
        let plegs = pair_legs(h.a, h.b, h.jp, h.w, js);
        let cnt = pair_leg_count(h.a, h.b);
        for &(p0, p1, hw) in &plegs[..cnt] {
            h_by_h.entry((h.i, h.j, h.jh, p0)).or_default().push((p1, hw));
        }
    }
    h_by_h
}

impl QuadCache {
    pub(super) fn new(h: &RadialHBar<'_>, scalar_doubles: &[Row]) -> Self {
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let orb_pos = h.pos.clone();
        let orb_j: Vec<f64> = cs.orbs.iter().map(|o| o.j).collect();
        let orb_par: Vec<usize> = cs.orbs.iter().map(|o| o.l % 2).collect();
        let virt_j: Vec<f64> = cs.virt_indices.iter().map(|&v| cs.orbs[v].j).collect();
        let mut ph_idx = [vec![u32::MAX; nv * nc], vec![u32::MAX; nv * nc]];
        let mut ph_len = [0usize; 2];
        for (vp, &v_orb) in cs.virt_indices.iter().enumerate() {
            for (cp, &c_orb) in cs.core_indices.iter().enumerate() {
                let p = orb_par[v_orb] ^ orb_par[c_orb];
                let slot = ph_len[p] as u32;
                ph_idx[p][vp * nc + cp] = slot;
                ph_len[p] += 1;
            }
        }
        let max_v = cs.virt_indices.iter().map(|&v| orb_j[v]).fold(0.0_f64, f64::max);
        let max_c = cs.core_indices.iter().map(|&c| orb_j[c]).fold(0.0_f64, f64::max);
        let q_max = (max_v + max_c).round() as usize;
        let h_unpacked = unpack_doubles(scalar_doubles);
        let mut h_ph: Vec<[Option<Mat<f64>>; 2]> = (0..=q_max).map(|_| [None, None]).collect();
        let j2_u8 = |orb: usize| (2.0 * orb_j[orb]).round() as u8;
        let mut w6_cache: FastMap<u64, f64> = FastMap::default();
        for hd in &h_unpacked {
            let plegs = pair_legs(hd.a, hd.b, hd.jp, hd.w, &orb_j);
            let pcnt = pair_leg_count(hd.a, hd.b);
            let hlegs = pair_legs(hd.i, hd.j, hd.jh, 1.0, &orb_j);
            let hcnt = pair_leg_count(hd.i, hd.j);
            let jhf = hd.jp as f64;
            for &(p0, p1, hw_p) in &plegs[..pcnt] {
                let (j0, j1) = (orb_j[p0], orb_j[p1]);
                let (p0p, p1p) = (orb_pos[p0], orb_pos[p1]);
                for &(h2, h3, hw_h) in &hlegs[..hcnt] {
                    let (j2, j3) = (orb_j[h2], orb_j[h3]);
                    let par = orb_par[p0] ^ orb_par[h2];
                    let row = ph_idx[par][p0p * nc + orb_pos[h2]] as usize;
                    let col = ph_idx[par][p1p * nc + orb_pos[h3]] as usize;
                    let w = hw_p * hw_h;
                    let q_lo = (j0 - j2).abs().max((j1 - j3).abs()).round() as usize;
                    let q_hi = (j0 + j2).min(j1 + j3).round() as usize;
                    for q in q_lo..=q_hi.min(q_max) {
                        let key = (u64::from(j2_u8(p0)) << 56)
                            | (u64::from(j2_u8(p1)) << 48)
                            | (u64::from(j2_u8(h2)) << 40)
                            | (u64::from(j2_u8(h3)) << 32)
                            | (u64::from(hd.jp as u16) << 16)
                            | u64::from(q as u16);
                        let c = *w6_cache
                            .entry(key)
                            .or_insert_with(|| h_pp_to_ph(j0, j1, j2, j3, jhf, q as f64));
                        if c != 0.0 {
                            let n = ph_len[par];
                            let m = h_ph[q][par].get_or_insert_with(|| Mat::zeros(n, n));
                            m[(row, col)] += w * c;
                        }
                    }
                }
            }
        }
        let h_by_p_legs = build_h_by_p_legs(&h_unpacked, &orb_j);
        let h_by_p_holes = build_h_by_p_holes(&h_unpacked);
        let h_by_h_legs = build_h_by_h_legs(&h_unpacked, &orb_j);
        Self {
            nv,
            nc,
            orb_pos,
            orb_j,
            orb_par,
            virt_j,
            ph_idx,
            ph_len,
            h_unpacked,
            h_ph,
            h_by_p_legs,
            h_by_p_holes,
            h_by_h_legs,
        }
    }
}

/// Evaluate the exact `4p3h` diagram contraction for `out` in `{FIELD, LEFT, RIGHT}`.
///
/// The input `rows` correspond to `[LEFT, FIELD, RIGHT, H]`, where the output slot carries
/// unit amplitudes (`r.weight == ±pair_norm`).
pub(super) fn apply(
    rows: [&[Row]; 4],
    out: usize,
    len: usize,
    cache: Option<&QuadCache>,
) -> Vec<f64> {
    let mut result = vec![0.0_f64; len];
    if rows.iter().any(|r| r.is_empty()) || len == 0 {
        return result;
    }
    let owned_js;
    let owned_par;
    let owned_h;
    let (js, par, h_rows): (&[f64], &[usize], &[DoubleEntry]) = match cache {
        Some(c) => (&c.orb_j, &c.orb_par, &c.h_unpacked),
        None => {
            let n_orbs = n_orbs_in(rows);
            owned_js = orb_j_from_rows(&[rows[LEFT], rows[FIELD], rows[RIGHT], rows[H]], n_orbs);
            owned_par = orb_par_from_rows(&[rows[LEFT], rows[FIELD], rows[RIGHT], rows[H]], n_orbs);
            owned_h = unpack_doubles(rows[H]);
            (&owned_js, &owned_par, &owned_h)
        }
    };
    let jb = ea_j_tot(rows[LEFT]);
    let jk = ea_j_tot(rows[RIGHT]);
    let info = OrbInfo { js, par, jb, jk };

    let l_rows = unpack_ea(rows[LEFT]);
    let x_rows = unpack_doubles(rows[FIELD]);
    let r_rows = unpack_ea(rows[RIGHT]);

    let k_val = x_rows[0].k;

    // 1. P=[0,1,4,5], H=[2,3,6] (sig=+1, wt=1/8): nonzero only for K=0 and jb==jk
    if k_val == 0 && (jb - jk).abs() < 1.0e-9 {
        run_t1(&l_rows, &x_rows, &r_rows, h_rows, out, &mut result);
    }
    let run_topo = |id: u8, dst: &mut [f64]| match id {
        // 2. P=[0,1,4,5], H=[2,6,3] (sig=-1, wt=1/4)
        2 => run_t2(&l_rows, &x_rows, &r_rows, h_rows, &info, k_val, out, dst, cache),
        // 3. P=[4,5,0,1], H=[2,3,6] (sig=+1, wt=1/8)
        3 => run_t3(&l_rows, &x_rows, &r_rows, h_rows, &info, k_val, out, dst, cache),
        // 4. P=[4,5,0,1], H=[2,6,3] (sig=-1, wt=1/4)
        4 => run_t4(&l_rows, &x_rows, &r_rows, h_rows, &info, k_val, out, dst),
        // 5. P=[0,4,1,5], H=[2,3,6] (sig=-1, wt=1/2)
        5 => run_t5(&l_rows, &x_rows, &r_rows, h_rows, &info, k_val, out, dst, cache),
        // 6. P=[0,4,1,5], H=[2,6,3] (sig=+1, wt=1)
        _ => run_t6(&l_rows, &x_rows, &r_rows, h_rows, &info, k_val, out, dst, cache),
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        let partials: Vec<Vec<f64>> = [2u8, 3, 4, 5, 6]
            .into_par_iter()
            .map(|id| {
                let mut local = vec![0.0_f64; len];
                run_topo(id, &mut local);
                local
            })
            .collect();
        for p in partials {
            for (dst, v) in result.iter_mut().zip(p) {
                *dst += v;
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    for id in [2u8, 3, 4, 5, 6] {
        run_topo(id, &mut result);
    }

    let _ = kappa_of_leaf;
    result
}

// --- Topology 1: P=[0,1,4,5], H=[2,3,6] ---
// X=(p0,p1,JH; h2,h3,JH; K=0), H=(p0,p1,JH; h2,h3,JH; 0), L=(p4,p5,JL; h6), R=(p4,p5,JL; h6).
// Unrestricted sum: (+1/8) sum H * X * L * R = (+1) sum_{canon} (H*X) * sum_{canon} (L*R).
// Wait: in canonical basis with `weight = pair_norm * amp`, `H` and `X` share both pairs!
fn run_t1(
    l_rows: &[EaEntry],
    x_rows: &[DoubleEntry],
    r_rows: &[EaEntry],
    h_rows: &[DoubleEntry],
    out: usize,
    result: &mut [f64],
) {
    match out {
        FIELD => {
            let mut r_map: HashMap<(usize, usize, usize, usize), f64> =
                HashMap::with_capacity_and_hasher(r_rows.len(), Default::default());
            for r in r_rows {
                r_map.insert((r.a, r.b, r.jp, r.i), r.w);
            }
            let lr: f64 = l_rows
                .iter()
                .filter_map(|l| {
                    r_map.get(&(l.a, l.b, l.jp, l.i)).map(|&rw| intact_mult(l.a, l.b) * l.w * rw)
                })
                .sum();
            if lr == 0.0 {
                return;
            }
            let mut h_map: HashMap<(usize, usize, usize, usize, usize, usize), f64> =
                HashMap::with_capacity_and_hasher(h_rows.len(), Default::default());
            for h in h_rows {
                h_map.insert((h.a, h.b, h.jp, h.i, h.j, h.jh), h.w);
            }
            for x in x_rows {
                if x.jp == x.jh {
                    if let Some(&hw) = h_map.get(&(x.a, x.b, x.jp, x.i, x.j, x.jh)) {
                        result[x.index] +=
                            intact_mult(x.a, x.b) * intact_mult(x.i, x.j) * hw * x.w * lr;
                    }
                }
            }
        }
        LEFT => {
            let mut h_map: HashMap<(usize, usize, usize, usize, usize, usize), f64> =
                HashMap::with_capacity_and_hasher(h_rows.len(), Default::default());
            for h in h_rows {
                h_map.insert((h.a, h.b, h.jp, h.i, h.j, h.jh), h.w);
            }
            let hx: f64 = x_rows
                .iter()
                .filter(|x| x.jp == x.jh)
                .filter_map(|x| {
                    h_map
                        .get(&(x.a, x.b, x.jp, x.i, x.j, x.jh))
                        .map(|&hw| intact_mult(x.a, x.b) * intact_mult(x.i, x.j) * hw * x.w)
                })
                .sum();
            if hx == 0.0 {
                return;
            }
            let mut r_map: HashMap<(usize, usize, usize, usize), f64> =
                HashMap::with_capacity_and_hasher(r_rows.len(), Default::default());
            for r in r_rows {
                r_map.insert((r.a, r.b, r.jp, r.i), r.w);
            }
            for l in l_rows {
                if let Some(&rw) = r_map.get(&(l.a, l.b, l.jp, l.i)) {
                    result[l.index] += intact_mult(l.a, l.b) * hx * l.w * rw;
                }
            }
        }
        RIGHT => {
            let mut h_map: HashMap<(usize, usize, usize, usize, usize, usize), f64> =
                HashMap::with_capacity_and_hasher(h_rows.len(), Default::default());
            for h in h_rows {
                h_map.insert((h.a, h.b, h.jp, h.i, h.j, h.jh), h.w);
            }
            let hx: f64 = x_rows
                .iter()
                .filter(|x| x.jp == x.jh)
                .filter_map(|x| {
                    h_map
                        .get(&(x.a, x.b, x.jp, x.i, x.j, x.jh))
                        .map(|&hw| intact_mult(x.a, x.b) * intact_mult(x.i, x.j) * hw * x.w)
                })
                .sum();
            if hx == 0.0 {
                return;
            }
            let mut l_map: HashMap<(usize, usize, usize, usize), f64> =
                HashMap::with_capacity_and_hasher(l_rows.len(), Default::default());
            for l in l_rows {
                l_map.insert((l.a, l.b, l.jp, l.i), l.w);
            }
            for r in r_rows {
                if let Some(&lw) = l_map.get(&(r.a, r.b, r.jp, r.i)) {
                    result[r.index] += intact_mult(r.a, r.b) * hx * lw * r.w;
                }
            }
        }
        _ => unreachable!(),
    }
}

// --- Topology 2: P=[0,1,4,5], H=[2,6,3] (sig=-1, wt=1/4) ---
// Since (p0,p1) is canonical intact in BOTH H and X, `sum_{p0,p1} (1/2) U_H U_X = sum_{p0<=p1} H_w X_w`
// (exact factor 1!). Same for (p4,p5) between L and R!
// Remaining factor: `sig = -1`, lines h2, h6, h3 distinct!
#[allow(clippy::too_many_arguments)]
fn run_t2(
    l_rows: &[EaEntry],
    x_rows: &[DoubleEntry],
    r_rows: &[EaEntry],
    h_rows: &[DoubleEntry],
    info: &OrbInfo<'_>,
    k_val: usize,
    out: usize,
    result: &mut [f64],
    cache: Option<&QuadCache>,
) {
    let kf = k_val as f64;
    let js = info.js;
    let owned_h_by_p;
    let h_by_p = match cache {
        Some(c) => &c.h_by_p_legs,
        None => {
            owned_h_by_p = build_h_by_p_legs(h_rows, js);
            &owned_h_by_p
        }
    };
    // Key: (p4, p5, jp) -> R rows? Better: (h6, h3) -> M_hh
    match out {
        FIELD => {
            let mut r_by_pair: HashMap<(usize, usize, usize), Vec<(usize, f64)>> =
                HashMap::default();
            for r in r_rows {
                r_by_pair.entry((r.a, r.b, r.jp)).or_default().push((r.i, r.w));
            }
            let mut m_hh: HashMap<(usize, usize), f64> = HashMap::default();
            for l in l_rows {
                let Some(rs) = r_by_pair.get(&(l.a, l.b, l.jp)) else { continue };
                let p = l.jp as f64;
                let h6 = js[l.i];
                let mult = intact_mult(l.a, l.b);
                for &(h3_id, rw) in rs {
                    let h3 = js[h3_id];
                    let c = t2_hh_overlap(h3, h6, p, kf, info.jb, info.jk);
                    if c != 0.0 {
                        *m_hh.entry((l.i, h3_id)).or_default() -= mult * l.w * rw * c;
                    }
                }
            }
            if m_hh.is_empty() {
                return;
            }
            // Contract M_hh(h6, h3) with H(p0,p1,jh; h2,h3) -> hx(p0,p1,jh; h2,h6)
            let mut f6_cache: HashMap<(u8, u8, u8, u8, u8), f64> = HashMap::default();
            let j2_u8 = |j: f64| (2.0 * j).round() as u8;
            for x in x_rows {
                let Some(hs) = h_by_p.get(&(x.a, x.b, x.jp)) else { continue };
                let jhf = x.jp as f64;
                let jxh = x.jh as f64;
                let xlegs = pair_legs(x.i, x.j, x.jh, x.w, js);
                let xcnt = pair_leg_count(x.i, x.j);
                let mult = intact_mult(x.a, x.b);
                let mut acc = 0.0;
                for &(h2_id, h3_id, hw) in hs {
                    let j2 = js[h2_id];
                    let j3 = js[h3_id];
                    for &(xi, xj, xw) in &xlegs[..xcnt] {
                        if xi != h2_id {
                            continue;
                        }
                        if let Some(&mv) = m_hh.get(&(xj, h3_id)) {
                            let j6 = js[xj];
                            let key = (x.jp as u8, j2_u8(j2), j2_u8(j6), j2_u8(j3), x.jh as u8);
                            let cf = *f6_cache
                                .entry(key)
                                .or_insert_with(|| f6(jhf, j2, j6, kf, j3, jxh));
                            acc += hw * xw * mv * cf;
                        }
                    }
                }
                result[x.index] += mult * acc;
            }
        }
        LEFT | RIGHT => {
            // Contract H(p0,p1,jh; h2,h3) with X(p0,p1,jh; h2,h6, jxh) -> m_hh_x(h6, h3)
            let mut m_hh_x: HashMap<(usize, usize), f64> = HashMap::default();
            let mut f6_cache: HashMap<(u8, u8, u8, u8, u8), f64> = HashMap::default();
            let j2_u8 = |j: f64| (2.0 * j).round() as u8;
            for x in x_rows {
                let Some(hs) = h_by_p.get(&(x.a, x.b, x.jp)) else { continue };
                let jhf = x.jp as f64;
                let jxh = x.jh as f64;
                let xlegs = pair_legs(x.i, x.j, x.jh, x.w, js);
                let xcnt = pair_leg_count(x.i, x.j);
                let mult = intact_mult(x.a, x.b);
                for &(h2_id, h3_id, hw) in hs {
                    let j2 = js[h2_id];
                    let j3 = js[h3_id];
                    for &(xi, xj, xw) in &xlegs[..xcnt] {
                        if xi != h2_id {
                            continue;
                        }
                        let j6 = js[xj];
                        let key = (x.jp as u8, j2_u8(j2), j2_u8(j6), j2_u8(j3), x.jh as u8);
                        let cf =
                            *f6_cache.entry(key).or_insert_with(|| f6(jhf, j2, j6, kf, j3, jxh));
                        if cf != 0.0 {
                            *m_hh_x.entry((xj, h3_id)).or_default() -= mult * hw * xw * cf;
                        }
                    }
                }
            }
            if m_hh_x.is_empty() {
                return;
            }
            if out == LEFT {
                let mut r_by_pair: HashMap<(usize, usize, usize), Vec<(usize, f64)>> =
                    HashMap::default();
                for r in r_rows {
                    r_by_pair.entry((r.a, r.b, r.jp)).or_default().push((r.i, r.w));
                }
                for l in l_rows {
                    let Some(rs) = r_by_pair.get(&(l.a, l.b, l.jp)) else { continue };
                    let p = l.jp as f64;
                    let h6 = js[l.i];
                    let mut acc = 0.0;
                    for &(h3_id, rw) in rs {
                        if let Some(&mv) = m_hh_x.get(&(l.i, h3_id)) {
                            acc += rw * mv * t2_hh_overlap(js[h3_id], h6, p, kf, info.jb, info.jk);
                        }
                    }
                    result[l.index] += intact_mult(l.a, l.b) * l.w * acc;
                }
            } else {
                let mut l_by_pair: HashMap<(usize, usize, usize), Vec<(usize, f64)>> =
                    HashMap::default();
                for l in l_rows {
                    l_by_pair.entry((l.a, l.b, l.jp)).or_default().push((l.i, l.w));
                }
                for r in r_rows {
                    let Some(ls) = l_by_pair.get(&(r.a, r.b, r.jp)) else { continue };
                    let p = r.jp as f64;
                    let h3 = js[r.i];
                    let mut acc = 0.0;
                    for &(h6_id, lw) in ls {
                        if let Some(&mv) = m_hh_x.get(&(h6_id, r.i)) {
                            acc += lw * mv * t2_hh_overlap(h3, js[h6_id], p, kf, info.jb, info.jk);
                        }
                    }
                    result[r.index] += intact_mult(r.a, r.b) * r.w * acc;
                }
            }
        }
        _ => unreachable!(),
    }
}

// --- Topology 3: P=[4,5,0,1], H=[2,3,6] (sig=+1, wt=1/8) ---
// Intact pairs: (p4,p5) between X & L; (p0,p1) between H & R; (h2,h3) between H & X.
// `JH == JR` and `JL == J_p`, `J_h == JH`!
// Angular overlap `<((p0p1)_JH (h2h3)_JH)_0, ((p4p5)_JL h6)_Jb | ((p4p5)_JL (h2h3)_JH)_K, ((p0p1)_JH h6)_Jk>`:
//   Just recouple `((JL JH)_K, (JH h6)_Jk)_Jb` vs `((JL h6)_Jb)` with `(JH_p, JH_h)_0`!
//   `= f6(...)`: swap `(JL JH)_K` -> `(JH JL)_K` (`phase(JL+JH-K)`), then same `t2_hh_overlap(JH, JL, h6, K, Jb, Jk)`!
#[inline]
fn t3_overlap(jh: f64, jl: f64, h6: f64, k: f64, jb: f64, jk: f64) -> f64 {
    phase(jl + jh - k) * t6_ph_overlap(jh, jl, h6, k, jb, jk)
}

#[allow(clippy::too_many_arguments)]
fn run_t3(
    l_rows: &[EaEntry],
    x_rows: &[DoubleEntry],
    r_rows: &[EaEntry],
    h_rows: &[DoubleEntry],
    info: &OrbInfo<'_>,
    k_val: usize,
    out: usize,
    result: &mut [f64],
    cache: Option<&QuadCache>,
) {
    let kf = k_val as f64;
    let js = info.js;
    // Key `(h2, h3, jh, h6)` -> `m_hr = sum_{p0<=p1} H * R`
    let mut r_by_p: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
    for r in r_rows {
        r_by_p.entry((r.a, r.b, r.jp)).or_default().push((r.i, r.w));
    }
    match out {
        FIELD => {
            let mut m_hr: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for h in h_rows {
                let Some(rs) = r_by_p.get(&(h.a, h.b, h.jp)) else { continue };
                let mult = intact_mult(h.a, h.b);
                for &(h6, rw) in rs {
                    *m_hr.entry((h.i, h.j, h.jh, h6)).or_default() += mult * h.w * rw;
                }
            }
            if m_hr.is_empty() {
                return;
            }
            let mut l_by_p: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
            for l in l_rows {
                l_by_p.entry((l.a, l.b, l.jp)).or_default().push((l.i, l.w));
            }
            for x in x_rows {
                let Some(ls) = l_by_p.get(&(x.a, x.b, x.jp)) else { continue };
                let jl = x.jp as f64;
                let jh = x.jh as f64;
                let mut acc = 0.0;
                for &(h6, lw) in ls {
                    if let Some(&hv) = m_hr.get(&(x.i, x.j, x.jh, h6)) {
                        acc += lw * hv * t3_overlap(jh, jl, js[h6], kf, info.jb, info.jk);
                    }
                }
                result[x.index] += intact_mult(x.a, x.b) * intact_mult(x.i, x.j) * x.w * acc;
            }
        }
        LEFT => {
            let mut m_hr: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for h in h_rows {
                let Some(rs) = r_by_p.get(&(h.a, h.b, h.jp)) else { continue };
                let mult = intact_mult(h.a, h.b);
                for &(h6, rw) in rs {
                    *m_hr.entry((h.i, h.j, h.jh, h6)).or_default() += mult * h.w * rw;
                }
            }
            if m_hr.is_empty() {
                return;
            }
            let mut x_by_p: HoleLookup = FastMap::default();
            for x in x_rows {
                x_by_p.entry((x.a, x.b, x.jp)).or_default().push((x.i, x.j, x.jh, x.w));
            }
            for l in l_rows {
                let Some(xs) = x_by_p.get(&(l.a, l.b, l.jp)) else { continue };
                let jl = l.jp as f64;
                let h6 = js[l.i];
                let mut acc = 0.0;
                for &(i, j, jh, xw) in xs {
                    if let Some(&hv) = m_hr.get(&(i, j, jh, l.i)) {
                        acc += intact_mult(i, j)
                            * xw
                            * hv
                            * t3_overlap(jh as f64, jl, h6, kf, info.jb, info.jk);
                    }
                }
                result[l.index] += intact_mult(l.a, l.b) * l.w * acc;
            }
        }
        RIGHT => {
            let mut l_by_p: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
            for l in l_rows {
                l_by_p.entry((l.a, l.b, l.jp)).or_default().push((l.i, l.w));
            }
            // Contract L and X over (p4, p5, JL) -> m_lx(h2, h3, JH, h6)
            let mut m_lx: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for x in x_rows {
                let Some(ls) = l_by_p.get(&(x.a, x.b, x.jp)) else { continue };
                let jl = x.jp as f64;
                let jh = x.jh as f64;
                let mult = intact_mult(x.a, x.b) * intact_mult(x.i, x.j);
                for &(h6, lw) in ls {
                    let c = t3_overlap(jh, jl, js[h6], kf, info.jb, info.jk);
                    if c != 0.0 {
                        *m_lx.entry((x.i, x.j, x.jh, h6)).or_default() += mult * x.w * lw * c;
                    }
                }
            }
            if m_lx.is_empty() {
                return;
            }
            let owned_h_by_p;
            let h_by_p = match cache {
                Some(c) => &c.h_by_p_holes,
                None => {
                    owned_h_by_p = build_h_by_p_holes(h_rows);
                    &owned_h_by_p
                }
            };
            for r in r_rows {
                let Some(hs) = h_by_p.get(&(r.a, r.b, r.jp)) else { continue };
                let mut acc = 0.0;
                for &(i, j, jh, hw) in hs {
                    if let Some(&lv) = m_lx.get(&(i, j, jh, r.i)) {
                        acc += hw * lv;
                    }
                }
                result[r.index] += intact_mult(r.a, r.b) * r.w * acc;
            }
        }
        _ => unreachable!(),
    }
}

// --- Topology 4: P=[4,5,0,1], H=[2,6,3] (sig=-1, wt=1/4) ---
// Intact pairs: (p4,p5) in X & L (`JL=Jp`), (p0,p1) in H & R (`JH=JR`).
// In H & R: `v_h(h2) = sum_{p0<=p1, JH, h3} H(p0,p1,JH; h2,h3) * R(p0,p1,JH; h3)` (recoupled to `(h2)` with `j_h2 == jk`!).
// Check angular: `((p0p1)_JH, h3)_Jk` paired with `((p0p1)_JH, (h2 h3)_JH)_0` forces **`j_h2 == Jk`**!
// And remaining coupling: `<(JL h6)_Jb | ((JL (h2 h6)_Jx)_K, h2)_Jb>` where `j_h2 == jk`!
// Exact overlap = `(-1) * f6(JL, h6, h2, Jb, ?, ?)`:
//   Let's write both factors cleanly:
//   1. `h_r_proj(JH, h2, h3, jk)`: `<((p0p1)_JH, (h2 h3)_JH)_0 | ((p0p1)_JH, h3)_jk, h2>`
//      = `hat(JH) / hat(jk)` (wait: `phase(JH + h2 + h3)`? Check: `f6(JH, h3, h2, 0, jk, JH)` = `+1`!)
//      Actually `<((Q h3)_h2, h2)_0 | (Q, (h2 h3)_JH)_0>`: swap `(h2, h3)` = `phase(h2 + h3 - JH)`, then `f6 = +1`!
//      So `h_r_proj = phase(h2 + h3 - JH) * (hat(JH) / hat(h2))`? Check with `Q=0, h2=h3=1/2, JH=0`: `phase(1) * 1/sqrt(2)`!
//      (Multiply by `sum` over `m_2`: `1/hat(h2)` matches `<((h2, h2)_0) | ...>` = `(-1)^{h2-m}/hat(h2)`!)
//   2. `x_l_proj(JL, h6, h2, jx, K, Jb)`: `<(JL, h6)_Jb | ((JL, (h2, h6)_jx)_K, h2)_Jb>`
//      = `f6(JL, h6, h2, Jb, Jb, jx)`? No, `((JL, (h2, h6)_jx)_K, h2)_Jb` has `h2` at `Jk`!
//      So we literally reuse `t2_hh_overlap(h2, h6, JL, K, Jb, Jk)` with `h3 -> h2`!
//      Wait: here `h2` is coupled to `(JL, (h2, h6)_jx)_K` to `Jb`, whereas in T2 `h2` was inside `(Q, h2)_h3`!
//      So T4 is even simpler:
//      Swap `(h2, h6)_jx` -> `(h6, h2)_jx` (`phase(h2+h6-jx)`).
//      Recouple `(JL, (h6, h2)_jx)_K` -> `((JL, h6)_Jb, h2)_K` (`f6(JL, h6, h2, K, Jb, jx)`).
//      Then `((JL, h6)_Jb, h2)_K` couples with `h2` (`= Jk`) to `Jb`!
//      And `<((Jb, h2)_K, h2)_Jb | Jb>` = `phase(Jb + h2 + K) * hat(K) / hat(Jb)`?
//      Check: `hat(K) / hat(Jb)` matches `sum_m (2K+1)/(2Jb+1)`!
//      Wait: `sum_{m_2} <((Jb, h2)_K, h2)_Jb | Jb>`! Use `f6(Jb, h2, h2, Jb, K, 0)`:
//      `phase(Jb + 2*h2 + Jb) * hat(K) * hat(0) * {Jb h2 K; h2 Jb 0} = phase(2*Jb+2*h2)*hat(K)*phase(Jb+h2+K)/(hat(Jb)*hat(h2))`!
#[inline]
fn t4_hr_factor(h2: f64, h3: f64, jh: f64) -> f64 {
    -phase(h2 + h3 - jh) / hat(h2)
}

#[inline]
fn t4_xl_factor(jl: f64, h6: f64, h2: f64, jx: f64, k: f64, jb: f64) -> f64 {
    let w = wigner6j(jl, h6, jb, h2, k, jx);
    if w == 0.0 {
        0.0
    } else {
        phase(h2 + h6 - jx)
            * phase(jl + h6 + h2 + k)
            * hat(jb)
            * hat(jx)
            * w
            * phase(jb + h2 + k)
            * (hat(k) / hat(jb))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_t4(
    l_rows: &[EaEntry],
    x_rows: &[DoubleEntry],
    r_rows: &[EaEntry],
    h_rows: &[DoubleEntry],
    info: &OrbInfo<'_>,
    k_val: usize,
    out: usize,
    result: &mut [f64],
) {
    let kf = k_val as f64;
    let js = info.js;
    // Collect v_h(h2) for h2 with j[h2] == jk
    let build_vh = || -> HashMap<usize, f64> {
        let mut r_by_ph: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
        for r in r_rows {
            *r_by_ph.entry((r.a, r.b, r.jp, r.i)).or_default() += r.w;
        }
        let mut v_h: HashMap<usize, f64> = HashMap::default();
        for h in h_rows {
            let hlegs = pair_legs(h.i, h.j, h.jh, h.w, js);
            let cnt = pair_leg_count(h.i, h.j);
            let jhf = h.jh as f64;
            let mult = intact_mult(h.a, h.b);
            for &(h2_id, h3_id, hw) in &hlegs[..cnt] {
                if (js[h2_id] - info.jk).abs() > 1.0e-9 {
                    continue;
                }
                if let Some(&rw) = r_by_ph.get(&(h.a, h.b, h.jp, h3_id)) {
                    *v_h.entry(h2_id).or_default() -=
                        mult * hw * rw * t4_hr_factor(js[h2_id], js[h3_id], jhf);
                }
            }
        }
        v_h
    };
    match out {
        FIELD => {
            let v_h = build_vh();
            if v_h.is_empty() {
                return;
            }
            let mut l_by_p: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
            for l in l_rows {
                l_by_p.entry((l.a, l.b, l.jp)).or_default().push((l.i, l.w));
            }
            for x in x_rows {
                let Some(ls) = l_by_p.get(&(x.a, x.b, x.jp)) else { continue };
                let jl = x.jp as f64;
                let jx = x.jh as f64;
                let xlegs = pair_legs(x.i, x.j, x.jh, x.w, js);
                let xcnt = pair_leg_count(x.i, x.j);
                let mut acc = 0.0;
                for &(h6_id, lw) in ls {
                    let h6 = js[h6_id];
                    for &(xi, xj, xw) in &xlegs[..xcnt] {
                        if xj != h6_id {
                            continue;
                        }
                        if let Some(&vh) = v_h.get(&xi) {
                            acc += lw * xw * vh * t4_xl_factor(jl, h6, js[xi], jx, kf, info.jb);
                        }
                    }
                }
                result[x.index] += intact_mult(x.a, x.b) * acc;
            }
        }
        LEFT => {
            let v_h = build_vh();
            if v_h.is_empty() {
                return;
            }
            let mut x_by_p: HoleLookup = FastMap::default();
            for x in x_rows {
                x_by_p.entry((x.a, x.b, x.jp)).or_default().push((x.i, x.j, x.jh, x.w));
            }
            for l in l_rows {
                let Some(xs) = x_by_p.get(&(l.a, l.b, l.jp)) else { continue };
                let jl = l.jp as f64;
                let h6 = js[l.i];
                let mut acc = 0.0;
                for &(i, j, jh, xw) in xs {
                    let xlegs = pair_legs(i, j, jh, xw, js);
                    let xcnt = pair_leg_count(i, j);
                    for &(xi, xj, xlw) in &xlegs[..xcnt] {
                        if xj != l.i {
                            continue;
                        }
                        if let Some(&vh) = v_h.get(&xi) {
                            acc += xlw * vh * t4_xl_factor(jl, h6, js[xi], jh as f64, kf, info.jb);
                        }
                    }
                }
                result[l.index] += intact_mult(l.a, l.b) * l.w * acc;
            }
        }
        RIGHT => {
            let mut l_by_p: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
            for l in l_rows {
                l_by_p.entry((l.a, l.b, l.jp)).or_default().push((l.i, l.w));
            }
            let mut u_h: HashMap<usize, f64> = HashMap::default();
            for x in x_rows {
                let Some(ls) = l_by_p.get(&(x.a, x.b, x.jp)) else { continue };
                let jl = x.jp as f64;
                let jx = x.jh as f64;
                let xlegs = pair_legs(x.i, x.j, x.jh, x.w, js);
                let xcnt = pair_leg_count(x.i, x.j);
                let mult = intact_mult(x.a, x.b);
                for &(h6_id, lw) in ls {
                    let h6 = js[h6_id];
                    for &(xi, xj, xw) in &xlegs[..xcnt] {
                        if xj != h6_id || (js[xi] - info.jk).abs() > 1.0e-9 {
                            continue;
                        }
                        let c = t4_xl_factor(jl, h6, js[xi], jx, kf, info.jb);
                        if c != 0.0 {
                            *u_h.entry(xi).or_default() -= mult * lw * xw * c;
                        }
                    }
                }
            }
            if u_h.is_empty() {
                return;
            }
            let mut h_by_ph: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for h in h_rows {
                let hlegs = pair_legs(h.i, h.j, h.jh, h.w, js);
                let cnt = pair_leg_count(h.i, h.j);
                let jhf = h.jh as f64;
                for &(h2_id, h3_id, hw) in &hlegs[..cnt] {
                    if let Some(&uh) = u_h.get(&h2_id) {
                        *h_by_ph.entry((h.a, h.b, h.jp, h3_id)).or_default() +=
                            hw * uh * t4_hr_factor(js[h2_id], js[h3_id], jhf);
                    }
                }
            }
            for r in r_rows {
                if let Some(&hv) = h_by_ph.get(&(r.a, r.b, r.jp, r.i)) {
                    result[r.index] += intact_mult(r.a, r.b) * r.w * hv;
                }
            }
        }
        _ => unreachable!(),
    }
}

// --- Topology 5: P=[0,4,1,5], H=[2,3,6] (sig=-1, wt=1/2) ---
// Intact hole pair: (h2, h3) in H & X (`JH = J_h`).
// Particle lines: p0 (in H,X), p4 (in L,X), p1 (in H,R), p5 (in L,R), hole h6 (in L,R).
// Contract L(p4,p5,JL;h6) with R(p1,p5,JR;h6) over (p5, h6) into a small rank-K matrix `M_pp(p4, p1)`:
//   Recouple L: `((p4,p5)_JL, h6)_Jb -> (p4, (p5,h6)_x)_Jb` via `f6(p4,p5,h6,Jb,JL,x)`.
//   Recouple R: `((p1,p5)_JR, h6)_Jk -> (p1, (p5,h6)_x)_Jk` via `f6(p1,p5,h6,Jk,JR,x)`.
//   Contract `(p5, h6)_x` using `t2_hh_overlap(p1, p4, x, K, Jb, Jk)`? Wait, EXACT same identity:
//   `<((p4, x)_Jb) | ((p4, p1)_K, (p1, x)_Jk)_Jb>` where `(p1, p1)` is contracted via `JH`!
//   Even simpler: keep `x` summed inside `M_pp(p4, p1; x)`? Wait: `t2_hh_overlap` already has `p = x` inside it!
//   So `M_pp(p4, p1) = sum_{p5, h6, x} L_rec(p4, p5, h6, x) * R_rec(p1, p5, h6, x) * c_5(p1, p4, x, K, Jb, Jk)`!
//   Then contract `M_pp(p4, p1)` with `H(p0,p1,JH; h2,h3)` and `X(p0,p4,Jp; h2,h3, K)` via `f6(JH, p0, p1, p4, K, Jp)`!
#[inline]
fn t5_pp_factor(p0: f64, p1: f64, p4: f64, jh: f64, jp: f64, k: f64) -> f64 {
    phase(3.0 * jh + jp - k) * f6(jh, p0, p4, k, p1, jp)
}

#[inline]
fn t5_m_factor(p1: f64, p4: f64, x: f64, k: f64, jb: f64, jk: f64) -> f64 {
    phase(p4 + p1 - jb - jk + 2.0 * x) * t2_hh_overlap(p1, p4, x, k, jb, jk)
}

#[allow(clippy::too_many_arguments)]
fn run_t5(
    l_rows: &[EaEntry],
    x_rows: &[DoubleEntry],
    r_rows: &[EaEntry],
    h_rows: &[DoubleEntry],
    info: &OrbInfo<'_>,
    k_val: usize,
    out: usize,
    result: &mut [f64],
    cache: Option<&QuadCache>,
) {
    let kf = k_val as f64;
    let js = info.js;
    let par = info.par;
    let owned_h_by_h;
    let h_by_h = match cache {
        Some(c) => &c.h_by_h_legs,
        None => {
            owned_h_by_h = build_h_by_h_legs(h_rows, js);
            &owned_h_by_h
        }
    };
    let owned_pos: Vec<usize>;
    let (pos, nv): (&[usize], usize) = match cache {
        Some(c) => (&c.orb_pos, c.nv),
        None => {
            owned_pos = (0..js.len()).collect();
            (&owned_pos, js.len())
        }
    };
    let j2_u8 = |j: f64| (2.0 * j).round() as u8;
    let x_par = if x_rows.is_empty() {
        return;
    } else {
        par[x_rows[0].a] ^ par[x_rows[0].b] ^ par[x_rows[0].i] ^ par[x_rows[0].j]
    };
    // Key `(p5, h6, x)` -> Vec<(p_id, w_rec)>
    let recouple_ea =
        |entries: &[EaEntry], jtot: f64| -> HashMap<(usize, usize, usize), Vec<(usize, f64)>> {
            let mut map: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
            for e in entries {
                let legs = pair_legs(e.a, e.b, e.jp, e.w, js);
                let cnt = pair_leg_count(e.a, e.b);
                let h6 = js[e.i];
                let jpf = e.jp as f64;
                for &(p_act, p5, ew) in &legs[..cnt] {
                    let jp_act = js[p_act];
                    let j5 = js[p5];
                    let x_lo = (j5 - h6).abs().round() as usize;
                    let x_hi = (j5 + h6).round() as usize;
                    for x in x_lo..=x_hi {
                        let c = f6(jp_act, j5, h6, jtot, jpf, x as f64);
                        if c != 0.0 {
                            map.entry((p5, e.i, x)).or_default().push((p_act, ew * c));
                        }
                    }
                }
            }
            map
        };

    match out {
        FIELD => {
            let l_rec = recouple_ea(l_rows, info.jb);
            let r_rec = recouple_ea(r_rows, info.jk);
            let mut m_pp = vec![0.0_f64; nv * nv];
            let mut any_m = false;
            for (&(p5, h6, x), ls) in &l_rec {
                let Some(rs) = r_rec.get(&(p5, h6, x)) else { continue };
                let xf = x as f64;
                for &(p4, lw) in ls {
                    let j4 = js[p4];
                    let p4p = pos[p4];
                    let p4_par = par[p4];
                    let row = p4p * nv;
                    for &(p1, rw) in rs {
                        let j1 = js[p1];
                        if par[p1] != (p4_par ^ x_par) || (j4 - j1).abs() > kf + 1e-9 {
                            continue;
                        }
                        let c = t5_m_factor(j1, j4, xf, kf, info.jb, info.jk);
                        if c != 0.0 {
                            m_pp[row + pos[p1]] -= lw * rw * c;
                            any_m = true;
                        }
                    }
                }
            }
            if !any_m {
                return;
            }
            let mut t5_cache: HashMap<(u8, u8, u8, u8, u8), f64> = HashMap::default();
            // Key H by (h2, h3, jh, p0) -> Vec<(p1, hw)>
            for x in x_rows {
                let jhf = x.jh as f64;
                let jpf = x.jp as f64;
                let xlegs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let xcnt = pair_leg_count(x.a, x.b);
                let mut acc = 0.0;
                for &(xp0, xp4, xw) in &xlegs[..xcnt] {
                    let Some(hs) = h_by_h.get(&(x.i, x.j, x.jh, xp0)) else { continue };
                    let j0 = js[xp0];
                    let j4 = js[xp4];
                    let j0_2 = j2_u8(j0);
                    let j4_2 = j2_u8(j4);
                    let p4_par = par[xp4];
                    let row = pos[xp4] * nv;
                    for &(p1, hw) in hs {
                        let j1 = js[p1];
                        if par[p1] != (p4_par ^ x_par) || (j4 - j1).abs() > kf + 1e-9 {
                            continue;
                        }
                        let mv = m_pp[row + pos[p1]];
                        if mv == 0.0 {
                            continue;
                        }
                        let key = (j0_2, j2_u8(j1), j4_2, x.jh as u8, x.jp as u8);
                        let c = *t5_cache
                            .entry(key)
                            .or_insert_with(|| t5_pp_factor(j0, j1, j4, jhf, jpf, kf));
                        acc += hw * xw * mv * c;
                    }
                }
                result[x.index] += intact_mult(x.i, x.j) * acc;
            }
        }
        LEFT | RIGHT => {
            // Contract H with X over (h2, h3, jh, p0) -> m_pp_x(p4, p1)
            let mut m_pp_x = vec![0.0_f64; nv * nv];
            let mut any_m = false;
            let mut t5_cache: HashMap<(u8, u8, u8, u8, u8), f64> = HashMap::default();
            for x in x_rows {
                let jhf = x.jh as f64;
                let jpf = x.jp as f64;
                let xlegs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let xcnt = pair_leg_count(x.a, x.b);
                let mult = intact_mult(x.i, x.j);
                for &(xp0, xp4, xw) in &xlegs[..xcnt] {
                    let Some(hs) = h_by_h.get(&(x.i, x.j, x.jh, xp0)) else { continue };
                    let j0 = js[xp0];
                    let j4 = js[xp4];
                    let j0_2 = j2_u8(j0);
                    let j4_2 = j2_u8(j4);
                    let p4_par = par[xp4];
                    let row = pos[xp4] * nv;
                    for &(p1, hw) in hs {
                        let j1 = js[p1];
                        if par[p1] != (p4_par ^ x_par) || (j4 - j1).abs() > kf + 1e-9 {
                            continue;
                        }
                        let key = (j0_2, j2_u8(j1), j4_2, x.jh as u8, x.jp as u8);
                        let c = *t5_cache
                            .entry(key)
                            .or_insert_with(|| t5_pp_factor(j0, j1, j4, jhf, jpf, kf));
                        if c != 0.0 {
                            m_pp_x[row + pos[p1]] -= mult * hw * xw * c;
                            any_m = true;
                        }
                    }
                }
            }
            if !any_m {
                return;
            }
            if out == LEFT {
                let r_rec = recouple_ea(r_rows, info.jk);
                for l in l_rows {
                    let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let cnt = pair_leg_count(l.a, l.b);
                    let h6 = js[l.i];
                    let jpf = l.jp as f64;
                    let mut acc = 0.0;
                    for &(p4, p5, lw) in &legs[..cnt] {
                        let j4 = js[p4];
                        let j5 = js[p5];
                        let p4_par = par[p4];
                        let row = pos[p4] * nv;
                        let x_lo = (j5 - h6).abs().round() as usize;
                        let x_hi = (j5 + h6).round() as usize;
                        for x in x_lo..=x_hi {
                            let Some(rs) = r_rec.get(&(p5, l.i, x)) else { continue };
                            let xf = x as f64;
                            let cl = f6(j4, j5, h6, info.jb, jpf, xf);
                            if cl == 0.0 {
                                continue;
                            }
                            for &(p1, rw) in rs {
                                let j1 = js[p1];
                                if par[p1] != (p4_par ^ x_par) || (j4 - j1).abs() > kf + 1e-9 {
                                    continue;
                                }
                                let mv = m_pp_x[row + pos[p1]];
                                if mv != 0.0 {
                                    let c = t5_m_factor(j1, j4, xf, kf, info.jb, info.jk);
                                    acc += lw * cl * rw * mv * c;
                                }
                            }
                        }
                    }
                    result[l.index] += acc;
                }
            } else {
                let l_rec = recouple_ea(l_rows, info.jb);
                for r in r_rows {
                    let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
                    let cnt = pair_leg_count(r.a, r.b);
                    let h6 = js[r.i];
                    let jpf = r.jp as f64;
                    let mut acc = 0.0;
                    for &(p1, p5, rw) in &legs[..cnt] {
                        let j1 = js[p1];
                        let j5 = js[p5];
                        let p1_par = par[p1];
                        let p1p = pos[p1];
                        let x_lo = (j5 - h6).abs().round() as usize;
                        let x_hi = (j5 + h6).round() as usize;
                        for x in x_lo..=x_hi {
                            let Some(ls) = l_rec.get(&(p5, r.i, x)) else { continue };
                            let xf = x as f64;
                            let cr = f6(j1, j5, h6, info.jk, jpf, xf);
                            if cr == 0.0 {
                                continue;
                            }
                            for &(p4, lw) in ls {
                                let j4 = js[p4];
                                if par[p4] != (p1_par ^ x_par) || (j4 - j1).abs() > kf + 1e-9 {
                                    continue;
                                }
                                let mv = m_pp_x[pos[p4] * nv + p1p];
                                if mv != 0.0 {
                                    let c = t5_m_factor(j1, j4, xf, kf, info.jb, info.jk);
                                    acc += rw * cr * lw * mv * c;
                                }
                            }
                        }
                    }
                    result[r.index] += acc;
                }
            }
        }
        _ => unreachable!(),
    }
}

// --- Topology 6: P=[0,4,1,5], H=[2,6,3] (sig=+1, wt=1) ---
// All 7 lines distinct!
// H_ph(q; p0,h2; p1,h3) = sum_{JH} U_H(p0,p1,h2,h3;JH) * h_pp_to_ph(p0,p1,h2,h3,JH,q)
// R_ph(q; p1,h3; p5)    = sum_{JR} U_R(p1,p5,h3;JR) * ea_pp_to_ph(p1,p5,h3,JR,Jk,q)
// L_ph(r; p4,h6; p5)    = sum_{JL} U_L(p4,p5,h6;JL) * ea_pp_to_ph(p4,p5,h6,JL,Jb,r)
// W_ph(q; p0,h2; p5)    = sum_{p1,h3} H_ph(q; p0,h2; p1,h3) * R_ph(q; p1,h3; p5)
// G_ph(q,r; p0,h2; p4,h6) = sum_{p5} W_ph(q; p0,h2; p5) * L_ph(r; p4,h6; p5) * t6_ph_overlap(q,r,p5,K,Jb,Jk)
// Transform ((p0,h2)_q, (p4,h6)_r)_K <-> ((p0,p4)_Jp, (h2,h6)_Jh)_K via 9j!
fn build_h_ph(h_rows: &[DoubleEntry], info: &OrbInfo<'_>) -> PhMatLookup {
    let js = info.js;
    let mut map: PhMatLookup = HashMap::default();
    for h in h_rows {
        let plegs = pair_legs(h.a, h.b, h.jp, h.w, js);
        let pcnt = pair_leg_count(h.a, h.b);
        let hlegs = pair_legs(h.i, h.j, h.jh, 1.0, js);
        let hcnt = pair_leg_count(h.i, h.j);
        let jhf = h.jp as f64;
        for &(p0, p1, hw_p) in &plegs[..pcnt] {
            let (j0, j1) = (js[p0], js[p1]);
            for &(h2, h3, hw_h) in &hlegs[..hcnt] {
                let (j2, j3) = (js[h2], js[h3]);
                let w = hw_p * hw_h;
                let q_lo = (j0 - j2).abs().max((j1 - j3).abs()).round() as usize;
                let q_hi = (j0 + j2).min(j1 + j3).round() as usize;
                for q in q_lo..=q_hi {
                    let c = h_pp_to_ph(j0, j1, j2, j3, jhf, q as f64);
                    if c != 0.0 {
                        map.entry(q).or_default().entry((p0, h2)).or_default().push((
                            p1,
                            h3,
                            w * c,
                        ));
                    }
                }
            }
        }
    }
    // Deduplicate (p1, h3) entries
    for inner in map.values_mut() {
        for vec in inner.values_mut() {
            let mut acc: HashMap<(usize, usize), f64> =
                HashMap::with_capacity_and_hasher(vec.len(), Default::default());
            for (p1, h3, v) in vec.drain(..) {
                *acc.entry((p1, h3)).or_default() += v;
            }
            vec.extend(acc.into_iter().filter(|&(_, v)| v != 0.0).map(|((a, b), v)| (a, b, v)));
        }
    }
    map
}

fn build_ea_ph(entries: &[EaEntry], jtot: f64, info: &OrbInfo<'_>) -> PhVecLookup {
    let js = info.js;
    let mut map: PhVecLookup = HashMap::default();
    for e in entries {
        let plegs = pair_legs(e.a, e.b, e.jp, e.w, js);
        let pcnt = pair_leg_count(e.a, e.b);
        let h_orb = e.i;
        let jh = js[h_orb];
        let jpf = e.jp as f64;
        for &(pa, pd, ew) in &plegs[..pcnt] {
            let (ja, jd) = (js[pa], js[pd]);
            let q_lo = (ja - jh).abs().round() as usize;
            let q_hi = (ja + jh).round() as usize;
            for q in q_lo..=q_hi {
                let c = ea_pp_to_ph(ja, jd, jh, jpf, jtot, q as f64);
                if c != 0.0 {
                    map.entry(q).or_default().entry((pa, h_orb)).or_default().push((pd, ew * c));
                }
            }
        }
    }
    for inner in map.values_mut() {
        for vec in inner.values_mut() {
            let mut acc: HashMap<usize, f64> =
                HashMap::with_capacity_and_hasher(vec.len(), Default::default());
            for (pd, v) in vec.drain(..) {
                *acc.entry(pd).or_default() += v;
            }
            vec.extend(acc.into_iter().filter(|&(_, v)| v != 0.0));
        }
    }
    map
}

fn build_ea_ph_mats(
    entries: &[EaEntry],
    jtot: f64,
    cache: &QuadCache,
    q_len: usize,
) -> Vec<[Option<Mat<f64>>; 2]> {
    let nc = cache.nc;
    let nv = cache.nv;
    let j2_u8 = |orb: usize| (2.0 * cache.orb_j[orb]).round() as u8;
    let mut mats: Vec<[Option<Mat<f64>>; 2]> = (0..q_len).map(|_| [None, None]).collect();
    let mut w6_cache: FastMap<u64, f64> = FastMap::default();
    for e in entries {
        let plegs = pair_legs(e.a, e.b, e.jp, e.w, &cache.orb_j);
        let pcnt = pair_leg_count(e.a, e.b);
        let h_orb = e.i;
        let hp = cache.orb_pos[h_orb];
        let jh = cache.orb_j[h_orb];
        let hpar = cache.orb_par[h_orb];
        let jpf = e.jp as f64;
        for &(pa, pd, ew) in &plegs[..pcnt] {
            let (ja, jd) = (cache.orb_j[pa], cache.orb_j[pd]);
            let par = cache.orb_par[pa] ^ hpar;
            let row = cache.ph_idx[par][cache.orb_pos[pa] * nc + hp] as usize;
            let col = cache.orb_pos[pd];
            let q_lo = (ja - jh).abs().round() as usize;
            let q_hi = (ja + jh).round() as usize;
            for q in q_lo..=q_hi.min(q_len - 1) {
                let key = (u64::from(j2_u8(pa)) << 48)
                    | (u64::from(j2_u8(pd)) << 40)
                    | (u64::from(j2_u8(h_orb)) << 32)
                    | (u64::from(e.jp as u16) << 16)
                    | u64::from(q as u16);
                let c = *w6_cache
                    .entry(key)
                    .or_insert_with(|| ea_pp_to_ph(ja, jd, jh, jpf, jtot, q as f64));
                if c != 0.0 {
                    let n_ph = cache.ph_len[par];
                    let m = mats[q][par].get_or_insert_with(|| Mat::zeros(n_ph, nv));
                    m[(row, col)] += ew * c;
                }
            }
        }
    }
    mats
}

#[allow(clippy::too_many_arguments)]
fn run_t6_gemm(
    l_rows: &[EaEntry],
    x_rows: &[DoubleEntry],
    r_rows: &[EaEntry],
    info: &OrbInfo<'_>,
    k_val: usize,
    out: usize,
    result: &mut [f64],
    cache: &QuadCache,
) {
    if x_rows.is_empty() || l_rows.is_empty() || r_rows.is_empty() {
        return;
    }
    let kf = k_val as f64;
    let nv = cache.nv;
    let nc = cache.nc;
    let js = &cache.orb_j;
    let par_of = &cache.orb_par;
    let pos = &cache.orb_pos;
    let q_len = cache.h_ph.len();
    let j2_u8 = |orb: usize| (2.0 * js[orb]).round() as u8;
    let x_par =
        par_of[x_rows[0].a] ^ par_of[x_rows[0].b] ^ par_of[x_rows[0].i] ^ par_of[x_rows[0].j];

    // Precompute `t6_ph_overlap(q, r, virt_j[p5], k, jb, jk)` for all `(q, r, p5_pos)`.
    let mut t6_w6: HashMap<(u16, u16, u8), f64> = HashMap::default();
    let t6_col_scale = |t6_w6: &mut HashMap<(u16, u16, u8), f64>, q: usize, r: usize| -> Vec<f64> {
        let (qf, rf) = (q as f64, r as f64);
        cache
            .virt_j
            .iter()
            .map(|&j5| {
                let j5_2 = (2.0 * j5).round() as u8;
                *t6_w6
                    .entry((q as u16, r as u16, j5_2))
                    .or_insert_with(|| t6_ph_overlap(qf, rf, j5, kf, info.jb, info.jk))
            })
            .collect()
    };

    let build_w_mats = |r_mats: &[[Option<Mat<f64>>; 2]]| -> Vec<[Option<Mat<f64>>; 2]> {
        let mut w_mats: Vec<[Option<Mat<f64>>; 2]> = (0..q_len).map(|_| [None, None]).collect();
        for q in 0..q_len {
            for pq in 0..2 {
                if let (Some(hm), Some(rm)) = (&cache.h_ph[q][pq], &r_mats[q][pq]) {
                    w_mats[q][pq] = Some(matmul(hm, rm));
                }
            }
        }
        w_mats
    };

    match out {
        FIELD => {
            let r_mats = build_ea_ph_mats(r_rows, info.jk, cache, q_len);
            let l_mats = build_ea_ph_mats(l_rows, info.jb, cache, q_len);
            let w_mats = build_w_mats(&r_mats);
            let mut g_mats: Vec<Option<Mat<f64>>> = vec![None; q_len * q_len * 2];
            let mut any_g = false;
            for q in 0..q_len {
                for pq in 0..2 {
                    let Some(wm) = &w_mats[q][pq] else { continue };
                    let pr = pq ^ x_par;
                    let r_lo = q.abs_diff(k_val);
                    let r_hi = (q + k_val).min(q_len - 1);
                    for r in r_lo..=r_hi {
                        let Some(lm) = &l_mats[r][pr] else { continue };
                        let scales = t6_col_scale(&mut t6_w6, q, r);
                        let nr = lm.nrows();
                        let mut l_scaled = Mat::<f64>::zeros(nr, nv);
                        for c in 0..nv {
                            let s = scales[c];
                            if s != 0.0 {
                                for ri in 0..nr {
                                    l_scaled[(ri, c)] = lm[(ri, c)] * s;
                                }
                            }
                        }
                        g_mats[(q * q_len + r) * 2 + pq] = Some(matmul_tr_b(&l_scaled, wm));
                        any_g = true;
                    }
                }
            }
            if !any_g {
                return;
            }
            let mut w9_cache: HashMap<u64, f64> = HashMap::default();
            for x in x_rows {
                let plegs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let pcnt = pair_leg_count(x.a, x.b);
                let hlegs = pair_legs(x.i, x.j, x.jh, 1.0, js);
                let hcnt = pair_leg_count(x.i, x.j);
                let jpf = x.jp as f64;
                let jhf = x.jh as f64;
                let mut acc = 0.0;
                for &(p0, p4, xw_p) in &plegs[..pcnt] {
                    let (j0, j4) = (js[p0], js[p4]);
                    let (j0_2, j4_2) = (j2_u8(p0), j2_u8(p4));
                    for &(h2, h6, xw_h) in &hlegs[..hcnt] {
                        let (j2, j6) = (js[h2], js[h6]);
                        let (j2_2, j6_2) = (j2_u8(h2), j2_u8(h6));
                        let pq = par_of[p0] ^ par_of[h2];
                        let pr = pq ^ x_par;
                        let q_col = cache.ph_idx[pq][pos[p0] * nc + pos[h2]] as usize;
                        let r_row = cache.ph_idx[pr][pos[p4] * nc + pos[h6]] as usize;
                        let xw = xw_p * xw_h;
                        let q_lo = (j0 - j2).abs().round() as usize;
                        let q_hi = (j0 + j2).round() as usize;
                        let r_lo = (j4 - j6).abs().round() as usize;
                        let r_hi = (j4 + j6).round() as usize;
                        for q in q_lo..=q_hi.min(q_len - 1) {
                            let lo = r_lo.max(q.abs_diff(k_val));
                            let hi = r_hi.min(q + k_val).min(q_len - 1);
                            let q_base = q * q_len;
                            for r in lo..=hi {
                                let Some(gm) = &g_mats[(q_base + r) * 2 + pq] else { continue };
                                let key = u64::from_ne_bytes([
                                    j0_2, j4_2, x.jp as u8, j2_2, j6_2, x.jh as u8, q as u8,
                                    r as u8,
                                ]);
                                let c9 = *w9_cache.entry(key).or_insert_with(|| {
                                    hat(jpf)
                                        * hat(jhf)
                                        * hat(q as f64)
                                        * hat(r as f64)
                                        * wigner9j(j0, j4, jpf, j2, j6, jhf, q as f64, r as f64, kf)
                                });
                                if c9 != 0.0 {
                                    acc += xw * gm[(r_row, q_col)] * c9;
                                }
                            }
                        }
                    }
                }
                result[x.index] += acc;
            }
        }
        LEFT => {
            let r_mats = build_ea_ph_mats(r_rows, info.jk, cache, q_len);
            let w_mats = build_w_mats(&r_mats);
            let mut x_mats: Vec<Option<Mat<f64>>> = vec![None; q_len * q_len * 2];
            let mut any_x = false;
            let mut w9_cache: HashMap<u64, f64> = HashMap::default();
            for x in x_rows {
                let plegs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let pcnt = pair_leg_count(x.a, x.b);
                let hlegs = pair_legs(x.i, x.j, x.jh, 1.0, js);
                let hcnt = pair_leg_count(x.i, x.j);
                let jpf = x.jp as f64;
                let jhf = x.jh as f64;
                for &(p0, p4, xw_p) in &plegs[..pcnt] {
                    let (j0, j4) = (js[p0], js[p4]);
                    let (j0_2, j4_2) = (j2_u8(p0), j2_u8(p4));
                    for &(h2, h6, xw_h) in &hlegs[..hcnt] {
                        let (j2, j6) = (js[h2], js[h6]);
                        let (j2_2, j6_2) = (j2_u8(h2), j2_u8(h6));
                        let pq = par_of[p0] ^ par_of[h2];
                        let pr = pq ^ x_par;
                        let q_col = cache.ph_idx[pq][pos[p0] * nc + pos[h2]] as usize;
                        let r_row = cache.ph_idx[pr][pos[p4] * nc + pos[h6]] as usize;
                        let xw = xw_p * xw_h;
                        let q_lo = (j0 - j2).abs().round() as usize;
                        let q_hi = (j0 + j2).round() as usize;
                        let r_lo = (j4 - j6).abs().round() as usize;
                        let r_hi = (j4 + j6).round() as usize;
                        for q in q_lo..=q_hi.min(q_len - 1) {
                            if w_mats[q][pq].is_none() {
                                continue;
                            }
                            let lo = r_lo.max(q.abs_diff(k_val));
                            let hi = r_hi.min(q + k_val).min(q_len - 1);
                            let q_base = q * q_len;
                            for r in lo..=hi {
                                let key = u64::from_ne_bytes([
                                    j0_2, j4_2, x.jp as u8, j2_2, j6_2, x.jh as u8, q as u8,
                                    r as u8,
                                ]);
                                let c9 = *w9_cache.entry(key).or_insert_with(|| {
                                    hat(jpf)
                                        * hat(jhf)
                                        * hat(q as f64)
                                        * hat(r as f64)
                                        * wigner9j(j0, j4, jpf, j2, j6, jhf, q as f64, r as f64, kf)
                                });
                                if c9 != 0.0 {
                                    let xm =
                                        x_mats[(q_base + r) * 2 + pq].get_or_insert_with(|| {
                                            Mat::zeros(cache.ph_len[pr], cache.ph_len[pq])
                                        });
                                    xm[(r_row, q_col)] += xw * c9;
                                    any_x = true;
                                }
                            }
                        }
                    }
                }
            }
            if !any_x {
                return;
            }
            let mut g_l: Vec<[Option<Mat<f64>>; 2]> = (0..q_len).map(|_| [None, None]).collect();
            for q in 0..q_len {
                let q_base = q * q_len;
                for r in 0..q_len {
                    for pq in 0..2 {
                        let Some(xm) = x_mats[(q_base + r) * 2 + pq].take() else { continue };
                        let Some(wm) = &w_mats[q][pq] else { continue };
                        let pr = pq ^ x_par;
                        let m = matmul(&xm, wm);
                        let scales = t6_col_scale(&mut t6_w6, q, r);
                        let nr = m.nrows();
                        let dst = g_l[r][pr].get_or_insert_with(|| Mat::zeros(nr, nv));
                        for c in 0..nv {
                            let s = scales[c];
                            if s != 0.0 {
                                for ri in 0..nr {
                                    dst[(ri, c)] += m[(ri, c)] * s;
                                }
                            }
                        }
                    }
                }
            }
            let mut ea_w6: HashMap<(u8, u8, u8, u16, u16), f64> = HashMap::default();
            for l in l_rows {
                let plegs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let pcnt = pair_leg_count(l.a, l.b);
                let h6 = l.i;
                let h6p = pos[h6];
                let j6 = js[h6];
                let h6_par = par_of[h6];
                let j6_2 = j2_u8(h6);
                let jpf = l.jp as f64;
                let mut acc = 0.0;
                for &(p4, p5, lw) in &plegs[..pcnt] {
                    let (j4, j5) = (js[p4], js[p5]);
                    let pr = par_of[p4] ^ h6_par;
                    let r_row = cache.ph_idx[pr][pos[p4] * nc + h6p] as usize;
                    let p5p = pos[p5];
                    let r_lo = (j4 - j6).abs().round() as usize;
                    let r_hi = (j4 + j6).round() as usize;
                    for r in r_lo..=r_hi.min(q_len - 1) {
                        if let Some(gm) = &g_l[r][pr] {
                            let c = *ea_w6
                                .entry((j2_u8(p4), j2_u8(p5), j6_2, l.jp as u16, r as u16))
                                .or_insert_with(|| ea_pp_to_ph(j4, j5, j6, jpf, info.jb, r as f64));
                            acc += lw * gm[(r_row, p5p)] * c;
                        }
                    }
                }
                result[l.index] += acc;
            }
        }
        RIGHT => {
            let l_mats = build_ea_ph_mats(l_rows, info.jb, cache, q_len);
            let mut x_mats: Vec<Option<Mat<f64>>> = vec![None; q_len * q_len * 2];
            let mut any_x = false;
            let mut w9_cache: HashMap<u64, f64> = HashMap::default();
            for x in x_rows {
                let plegs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let pcnt = pair_leg_count(x.a, x.b);
                let hlegs = pair_legs(x.i, x.j, x.jh, 1.0, js);
                let hcnt = pair_leg_count(x.i, x.j);
                let jpf = x.jp as f64;
                let jhf = x.jh as f64;
                for &(p0, p4, xw_p) in &plegs[..pcnt] {
                    let (j0, j4) = (js[p0], js[p4]);
                    let (j0_2, j4_2) = (j2_u8(p0), j2_u8(p4));
                    for &(h2, h6, xw_h) in &hlegs[..hcnt] {
                        let (j2, j6) = (js[h2], js[h6]);
                        let (j2_2, j6_2) = (j2_u8(h2), j2_u8(h6));
                        let pq = par_of[p0] ^ par_of[h2];
                        let pr = pq ^ x_par;
                        let q_col = cache.ph_idx[pq][pos[p0] * nc + pos[h2]] as usize;
                        let r_row = cache.ph_idx[pr][pos[p4] * nc + pos[h6]] as usize;
                        let xw = xw_p * xw_h;
                        let q_lo = (j0 - j2).abs().round() as usize;
                        let q_hi = (j0 + j2).round() as usize;
                        let r_lo = (j4 - j6).abs().round() as usize;
                        let r_hi = (j4 + j6).round() as usize;
                        for r in r_lo..=r_hi.min(q_len - 1) {
                            if l_mats[r][pr].is_none() {
                                continue;
                            }
                            let lo = q_lo.max(r.abs_diff(k_val));
                            let hi = q_hi.min(r + k_val).min(q_len - 1);
                            for q in lo..=hi {
                                if cache.h_ph[q][pq].is_none() {
                                    continue;
                                }
                                let key = u64::from_ne_bytes([
                                    j0_2, j4_2, x.jp as u8, j2_2, j6_2, x.jh as u8, q as u8,
                                    r as u8,
                                ]);
                                let c9 = *w9_cache.entry(key).or_insert_with(|| {
                                    hat(jpf)
                                        * hat(jhf)
                                        * hat(q as f64)
                                        * hat(r as f64)
                                        * wigner9j(j0, j4, jpf, j2, j6, jhf, q as f64, r as f64, kf)
                                });
                                if c9 != 0.0 {
                                    let xm =
                                        x_mats[(q * q_len + r) * 2 + pq].get_or_insert_with(|| {
                                            Mat::zeros(cache.ph_len[pr], cache.ph_len[pq])
                                        });
                                    xm[(r_row, q_col)] += xw * c9;
                                    any_x = true;
                                }
                            }
                        }
                    }
                }
            }
            if !any_x {
                return;
            }
            let mut w_adj: Vec<[Option<Mat<f64>>; 2]> = (0..q_len).map(|_| [None, None]).collect();
            for q in 0..q_len {
                let q_base = q * q_len;
                for r in 0..q_len {
                    for pq in 0..2 {
                        let Some(xm) = x_mats[(q_base + r) * 2 + pq].take() else { continue };
                        let pr = pq ^ x_par;
                        let Some(lm) = &l_mats[r][pr] else { continue };
                        let scales = t6_col_scale(&mut t6_w6, q, r);
                        let nr = lm.nrows();
                        let mut l_scaled = Mat::<f64>::zeros(nr, nv);
                        for c in 0..nv {
                            let s = scales[c];
                            if s != 0.0 {
                                for ri in 0..nr {
                                    l_scaled[(ri, c)] = lm[(ri, c)] * s;
                                }
                            }
                        }
                        let dst =
                            w_adj[q][pq].get_or_insert_with(|| Mat::zeros(cache.ph_len[pq], nv));
                        matmul_tr_a_add(dst, 1.0, &xm, &l_scaled);
                    }
                }
            }
            let mut g_r: Vec<[Option<Mat<f64>>; 2]> = (0..q_len).map(|_| [None, None]).collect();
            for q in 0..q_len {
                for pq in 0..2 {
                    if let (Some(hm), Some(wa)) = (&cache.h_ph[q][pq], &w_adj[q][pq]) {
                        g_r[q][pq] = Some(matmul_tr_a(hm, wa));
                    }
                }
            }
            let mut ea_w6: HashMap<(u8, u8, u8, u16, u16), f64> = HashMap::default();
            for r in r_rows {
                let plegs = pair_legs(r.a, r.b, r.jp, r.w, js);
                let pcnt = pair_leg_count(r.a, r.b);
                let h3 = r.i;
                let h3p = pos[h3];
                let j3 = js[h3];
                let h3_par = par_of[h3];
                let j3_2 = j2_u8(h3);
                let jpf = r.jp as f64;
                let mut acc = 0.0;
                for &(p1, p5, rw) in &plegs[..pcnt] {
                    let (j1, j5) = (js[p1], js[p5]);
                    let pq = par_of[p1] ^ h3_par;
                    let q_col = cache.ph_idx[pq][pos[p1] * nc + h3p] as usize;
                    let p5p = pos[p5];
                    let q_lo = (j1 - j3).abs().round() as usize;
                    let q_hi = (j1 + j3).round() as usize;
                    for q in q_lo..=q_hi.min(q_len - 1) {
                        if let Some(gm) = &g_r[q][pq] {
                            let c = *ea_w6
                                .entry((j2_u8(p1), j2_u8(p5), j3_2, r.jp as u16, q as u16))
                                .or_insert_with(|| ea_pp_to_ph(j1, j5, j3, jpf, info.jk, q as f64));
                            acc += rw * gm[(q_col, p5p)] * c;
                        }
                    }
                }
                result[r.index] += acc;
            }
        }
        _ => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_t6(
    l_rows: &[EaEntry],
    x_rows: &[DoubleEntry],
    r_rows: &[EaEntry],
    h_rows: &[DoubleEntry],
    info: &OrbInfo<'_>,
    k_val: usize,
    out: usize,
    result: &mut [f64],
    cache: Option<&QuadCache>,
) {
    if let Some(c) = cache {
        run_t6_gemm(l_rows, x_rows, r_rows, info, k_val, out, result, c);
        return;
    }
    let kf = k_val as f64;
    let js = info.js;
    let par = info.par;
    let h_ph = build_h_ph(h_rows, info);
    let l_ph = build_ea_ph(l_rows, info.jb, info);

    match out {
        FIELD => {
            let r_ph = build_ea_ph(r_rows, info.jk, info);
            // Build W_ph[q][(p0, h2)] -> Vec<(p5, val)>
            let mut w_ph: PhVecLookup = HashMap::default();
            for (&q, h_q) in &h_ph {
                let Some(r_q) = r_ph.get(&q) else { continue };
                let w_q = w_ph.entry(q).or_default();
                for (&(p0, h2), h_list) in h_q {
                    let mut acc: HashMap<usize, f64> = HashMap::default();
                    for &(p1, h3, hv) in h_list {
                        let Some(r_list) = r_q.get(&(p1, h3)) else { continue };
                        for &(p5, rv) in r_list {
                            *acc.entry(p5).or_default() += hv * rv;
                        }
                    }
                    let v: Vec<(usize, f64)> =
                        acc.into_iter().filter(|&(_, val)| val.abs() > 1.0e-30).collect();
                    if !v.is_empty() {
                        w_q.insert((p0, h2), v);
                    }
                }
            }
            if w_ph.is_empty() {
                return;
            }
            // Group L_ph by p5: l_by_p5[p5] -> Vec<(r, p4, h6, lv)>
            let mut l_by_p5: HashMap<usize, Vec<(usize, usize, usize, f64)>> = HashMap::default();
            for (&r, l_r) in &l_ph {
                for (&(p4, h6), l_list) in l_r {
                    for &(p5, lv) in l_list {
                        l_by_p5.entry(p5).or_default().push((r, p4, h6, lv));
                    }
                }
            }
            // Contract W_ph and L_ph over p5 -> g_ph[(p0, h2, p4, h6)] -> Vec<(q, r, val)>
            let x_par = par[x_rows[0].a] ^ par[x_rows[0].b] ^ par[x_rows[0].i] ^ par[x_rows[0].j];
            let mut g_ph: Ph4Lookup = HashMap::default();
            for (&q, w_q) in &w_ph {
                let qf = q as f64;
                for (&(p0, h2), w_list) in w_q {
                    let par_q = par[p0] ^ par[h2];
                    for &(p5, wv) in w_list {
                        let Some(ls) = l_by_p5.get(&p5) else { continue };
                        let j5 = js[p5];
                        for &(r, p4, h6, lv) in ls {
                            if (par_q ^ par[p4] ^ par[h6]) != x_par {
                                continue;
                            }
                            let c = t6_ph_overlap(qf, r as f64, j5, kf, info.jb, info.jk);
                            if c != 0.0 {
                                *g_ph
                                    .entry((p0, h2, p4, h6))
                                    .or_default()
                                    .entry((q, r))
                                    .or_default() += wv * lv * c;
                            }
                        }
                    }
                }
            }
            if g_ph.is_empty() {
                return;
            }
            for x in x_rows {
                let plegs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let pcnt = pair_leg_count(x.a, x.b);
                let hlegs = pair_legs(x.i, x.j, x.jh, 1.0, js);
                let hcnt = pair_leg_count(x.i, x.j);
                let jpf = x.jp as f64;
                let jhf = x.jh as f64;
                let mut acc = 0.0;
                for &(p0, p4, xw_p) in &plegs[..pcnt] {
                    let (j0, j4) = (js[p0], js[p4]);
                    for &(h2, h6, xw_h) in &hlegs[..hcnt] {
                        let Some(qr_map) = g_ph.get(&(p0, h2, p4, h6)) else { continue };
                        let (j2, j6) = (js[h2], js[h6]);
                        let xw = xw_p * xw_h;
                        for (&(q, r), &gv) in qr_map {
                            let (qf, rf) = (q as f64, r as f64);
                            let w9 = wigner9j(j0, j4, jpf, j2, j6, jhf, qf, rf, kf);
                            if w9 != 0.0 {
                                acc += xw * gv * hat(jpf) * hat(jhf) * hat(qf) * hat(rf) * w9;
                            }
                        }
                    }
                }
                result[x.index] += acc;
            }
        }
        LEFT | RIGHT => {
            // Transform X -> x_ph[(p0, h2, p4, h6)] -> Vec<(q, r, val)>
            let mut x_ph: Ph4Lookup = HashMap::default();
            for x in x_rows {
                let plegs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let pcnt = pair_leg_count(x.a, x.b);
                let hlegs = pair_legs(x.i, x.j, x.jh, 1.0, js);
                let hcnt = pair_leg_count(x.i, x.j);
                let jpf = x.jp as f64;
                let jhf = x.jh as f64;
                for &(p0, p4, xw_p) in &plegs[..pcnt] {
                    let (j0, j4) = (js[p0], js[p4]);
                    for &(h2, h6, xw_h) in &hlegs[..hcnt] {
                        let (j2, j6) = (js[h2], js[h6]);
                        let xw = xw_p * xw_h;
                        let q_lo = (j0 - j2).abs().round() as usize;
                        let q_hi = (j0 + j2).round() as usize;
                        let r_lo = (j4 - j6).abs().round() as usize;
                        let r_hi = (j4 + j6).round() as usize;
                        for q in q_lo..=q_hi {
                            let qf = q as f64;
                            for r in r_lo..=r_hi {
                                let rf = r as f64;
                                if k_val < (q as isize - r as isize).unsigned_abs() || k_val > q + r
                                {
                                    continue;
                                }
                                let w9 = wigner9j(j0, j4, jpf, j2, j6, jhf, qf, rf, kf);
                                if w9 != 0.0 {
                                    *x_ph
                                        .entry((p0, h2, p4, h6))
                                        .or_default()
                                        .entry((q, r))
                                        .or_default() +=
                                        xw * hat(jpf) * hat(jhf) * hat(qf) * hat(rf) * w9;
                                }
                            }
                        }
                    }
                }
            }
            if x_ph.is_empty() {
                return;
            }
            if out == LEFT {
                let r_ph = build_ea_ph(r_rows, info.jk, info);
                let mut w_ph: PhVecLookup = HashMap::default();
                for (&q, h_q) in &h_ph {
                    let Some(r_q) = r_ph.get(&q) else { continue };
                    let w_q = w_ph.entry(q).or_default();
                    for (&(p0, h2), h_list) in h_q {
                        let mut acc: HashMap<usize, f64> = HashMap::default();
                        for &(p1, h3, hv) in h_list {
                            let Some(r_list) = r_q.get(&(p1, h3)) else { continue };
                            for &(p5, rv) in r_list {
                                *acc.entry(p5).or_default() += hv * rv;
                            }
                        }
                        let v: Vec<(usize, f64)> =
                            acc.into_iter().filter(|&(_, val)| val.abs() > 1.0e-30).collect();
                        if !v.is_empty() {
                            w_q.insert((p0, h2), v);
                        }
                    }
                }
                let mut g_l: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
                for (&(p0, h2, p4, h6), qr_map) in &x_ph {
                    for (&(q, r), &xv) in qr_map {
                        let Some(w_list) = w_ph.get(&q).and_then(|m| m.get(&(p0, h2))) else {
                            continue;
                        };
                        for &(p5, wv) in w_list {
                            let c = t6_ph_overlap(q as f64, r as f64, js[p5], kf, info.jb, info.jk);
                            if c != 0.0 {
                                *g_l.entry((r, p4, h6, p5)).or_default() += xv * wv * c;
                            }
                        }
                    }
                }
                for l in l_rows {
                    let plegs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let pcnt = pair_leg_count(l.a, l.b);
                    let h6 = l.i;
                    let j6 = js[h6];
                    let jpf = l.jp as f64;
                    let mut acc = 0.0;
                    for &(p4, p5, lw) in &plegs[..pcnt] {
                        let (j4, j5) = (js[p4], js[p5]);
                        let r_lo = (j4 - j6).abs().round() as usize;
                        let r_hi = (j4 + j6).round() as usize;
                        for r in r_lo..=r_hi {
                            if let Some(&gv) = g_l.get(&(r, p4, h6, p5)) {
                                acc += lw * gv * ea_pp_to_ph(j4, j5, j6, jpf, info.jb, r as f64);
                            }
                        }
                    }
                    result[l.index] += acc;
                }
            } else {
                // RIGHT: contract x_ph with l_ph over (p4, h6) -> w_adj[q][(p0, h2, p5)]
                let mut w_adj: HashMap<usize, HashMap<(usize, usize, usize), f64>> =
                    HashMap::default();
                for (&(p0, h2, p4, h6), qr_map) in &x_ph {
                    for (&(q, r), &xv) in qr_map {
                        let Some(l_list) = l_ph.get(&r).and_then(|m| m.get(&(p4, h6))) else {
                            continue;
                        };
                        let qf = q as f64;
                        let rf = r as f64;
                        let entry = w_adj.entry(q).or_default();
                        for &(p5, lv) in l_list {
                            let c = t6_ph_overlap(qf, rf, js[p5], kf, info.jb, info.jk);
                            if c != 0.0 {
                                *entry.entry((p0, h2, p5)).or_default() += xv * lv * c;
                            }
                        }
                    }
                }
                // Contract w_adj with h_ph over (p0, h2) -> g_r[(q, p1, h3, p5)]
                let mut g_r: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
                for (&q, w_q) in &w_adj {
                    let Some(h_q) = h_ph.get(&q) else { continue };
                    for (&(p0, h2, p5), &wv) in w_q {
                        let Some(h_list) = h_q.get(&(p0, h2)) else { continue };
                        for &(p1, h3, hv) in h_list {
                            *g_r.entry((q, p1, h3, p5)).or_default() += wv * hv;
                        }
                    }
                }
                for r in r_rows {
                    let plegs = pair_legs(r.a, r.b, r.jp, r.w, js);
                    let pcnt = pair_leg_count(r.a, r.b);
                    let h3 = r.i;
                    let j3 = js[h3];
                    let jpf = r.jp as f64;
                    let mut acc = 0.0;
                    for &(p1, p5, rw) in &plegs[..pcnt] {
                        let (j1, j5) = (js[p1], js[p5]);
                        let q_lo = (j1 - j3).abs().round() as usize;
                        let q_hi = (j1 + j3).round() as usize;
                        for q in q_lo..=q_hi {
                            if let Some(&gv) = g_r.get(&(q, p1, h3, p5)) {
                                acc += rw * gv * ea_pp_to_ph(j1, j5, j3, jpf, info.jk, q as f64);
                            }
                        }
                    }
                    result[r.index] += acc;
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Reusable factored `4p3h` linear map for `EaHProduct::into_drive` / `into_ket`.
pub(in crate::dcb::cc) struct QuadrupleMap {
    left: [Vec<Row>; 2],
    core: [Vec<Row>; 2],
    ket: [Vec<Row>; 2],
    h: Arc<EaHRows>,
    ea: usize,
    out_len: usize,
    component: f64,
}

impl QuadrupleMap {
    pub(super) fn new(
        left: [Vec<Row>; 2],
        core: [Vec<Row>; 2],
        ket: [Vec<Row>; 2],
        h: Arc<EaHRows>,
        ea: usize,
        out_len: usize,
        component: f64,
    ) -> Self {
        Self { left, core, ket, h, ea, out_len, component }
    }

    pub(super) fn apply(&self, x: &[f64], out: &mut [f64]) {
        if self.component == 0.0 || self.left[1].is_empty() || self.ket[1].is_empty() {
            return;
        }
        let field: Vec<Row> = self.core[1]
            .iter()
            .filter(|r| x[r.index] != 0.0)
            .map(|r| {
                let mut row = r.clone();
                row.weight *= x[r.index];
                row
            })
            .collect();
        if field.is_empty() {
            return;
        }
        let vals = apply(
            [&self.left[1], &field, &self.ket[1], &self.h.scalar[1]],
            self.ea,
            self.out_len,
            self.h.quad_cache.as_ref(),
        );
        for (dst, v) in out.iter_mut().zip(vals) {
            *dst += self.component * v;
        }
    }
}
