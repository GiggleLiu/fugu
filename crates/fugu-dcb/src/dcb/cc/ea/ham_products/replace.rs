//! Factored `J`-coupled contractions for the six `Replace(0, 1, 2)` mixed-vertex
//! diagrams in `EaHProduct::vector`.
//!
//! Replaces unfactored `panels::contract_groups` Cartesian products over `self.h.mixed`
//! with exact binary contractions across all three open orientations (`LEFT`, `RIGHT`,
//! `FIELD`) and all tensor ranks `K`.

#![allow(clippy::type_complexity)]

use crate::dcb::cc::dea::FastMap as HashMap;
use colmat::Mat;

use super::panels::Shape;
use super::{Row, FIELD, LEFT, RIGHT};
use crate::angular::{hat, wigner6j, wigner9j};
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::{pair_norm, phase};
use crate::linalg::{matmul, matmul_tr_a, matmul_tr_a_add, matmul_tr_b_add};

use std::sync::atomic::{AtomicU64, Ordering};

/// Compact nonzero mixed Coulomb vertex (`g_ovvv` for `vp`, `g_hhvo` for `vh`).
#[derive(Clone, Copy)]
struct MixedEntry {
    a: u16, // canonical c0 (vp) or k0 (vh)
    b: u16, // canonical c1 (vp) or k1 (vh)
    p: u8,
    k: u16, // k (vp) or c (vh)
    d: u16, // d (vp) or i (vh)
    w: f64,
}

static NEXT_MIXED_CACHE_ID: AtomicU64 = AtomicU64::new(1);

/// Precomputed nonzero `V_p` (`vv-o -> v`) and `V_h` (`oo-v -> o`) tables stored once on `EaHRows`.
pub(super) struct MixedCache {
    pub(super) id: u64,
    nv: usize,
    nc: usize,
    orb_pos: Vec<usize>,
    orb_j: Vec<f64>,
    orb_kap: Vec<i32>,
    orb_is_core: Vec<bool>,
    orb_par: Vec<u8>,
    virt_orbs: Vec<usize>,
    core_orbs: Vec<usize>,
    nv_p: [usize; 2],
    v_par_slot: Vec<usize>,
    vc_len: [usize; 2],
    vc_slot: Vec<usize>,
    j2_max: usize,
    vp: Vec<MixedEntry>,
    vh: Vec<MixedEntry>,
}

/// Cached field-only (`X_2`) factored matrices for `apply_vp_x2_r1` (`LEFT` orientation).
pub(super) struct Vp2XCache {
    cache_id: u64,
    k_val: usize,
    x_par: usize,
    x_mats: Vec<Option<Mat<f64>>>,
}

impl Vp2XCache {
    pub(super) fn matches(&self, cache_id: u64, k_val: usize, x_par: usize) -> bool {
        self.cache_id == cache_id && self.k_val == k_val && self.x_par == x_par
    }

    pub(super) fn build(cache: &MixedCache, field_rows: &[Row], k_val: usize) -> Self {
        let j2_max = cache.j2_max;
        let x_len = j2_max + 1;
        let y2_max = j2_max + 2 * k_val;
        let y_len = y2_max.div_ceil(2);
        if field_rows.is_empty() {
            return Self { cache_id: cache.id, k_val, x_par: 0, x_mats: Vec::new() };
        }
        let js = &cache.orb_j;
        let nc = cache.nc;
        let pos = &cache.orb_pos;
        let par = &cache.orb_par;
        let kf = k_val as f64;
        let vc_len = cache.vc_len;
        let vc_slot = &cache.vc_slot;
        let x_rows = unpack_doubles(field_rows);
        let x_par =
            (par[x_rows[0].a] ^ par[x_rows[0].b] ^ par[x_rows[0].i] ^ par[x_rows[0].j]) as usize;
        let mut ang = AngCache::default();
        let mut cx_cache: HashMap<u64, f64> = HashMap::default();
        let mut x_mats: Vec<Option<Mat<f64>>> = (0..x_len * y_len * 2).map(|_| None).collect();
        for x_row in &x_rows {
            let plegs = pair_legs(x_row.a, x_row.b, x_row.jp, x_row.w, js);
            let pcnt = pair_leg_count(x_row.a, x_row.b);
            let hlegs = pair_legs(x_row.i, x_row.j, x_row.jh, 1.0, js);
            let hcnt = pair_leg_count(x_row.i, x_row.j);
            let jpf = x_row.jp as f64;
            for &(e_orb, f_orb, pw) in &plegs[..pcnt] {
                let (je, jf) = (js[e_orb], js[f_orb]);
                let (ep, fp) = (pos[e_orb], pos[f_orb]);
                let pe = par[e_orb] as usize;
                for &(k_orb, i_orb, hw) in &hlegs[..hcnt] {
                    let (jk_o, ji) = (js[k_orb], js[i_orb]);
                    let p_ek = pe ^ (par[k_orb] as usize);
                    let p_fi = p_ek ^ x_par;
                    let ek_row = vc_slot[ep * nc + pos[k_orb]];
                    let fi_col = vc_slot[fp * nc + pos[i_orb]];
                    let x_lo = (je - jk_o).abs().round() as usize;
                    let x_hi = (je + jk_o).round() as usize;
                    let y2_base_lo =
                        ((ji - kf).abs().max((jk_o - jpf).abs()) * 2.0).round() as usize;
                    let y2_base_hi = ((ji + kf).min(jk_o + jpf) * 2.0).round() as usize;
                    let xw = pw * hw;
                    for x in x_lo..=x_hi.min(j2_max) {
                        let xf = x as f64;
                        let y2_lo = y2_base_lo.max(((jf - xf).abs() * 2.0).round() as usize);
                        let y2_hi = y2_base_hi.min(((jf + xf) * 2.0).round() as usize);
                        for y2 in (y2_lo..=y2_hi.min(y2_max)).step_by(2) {
                            let key = u64::from_ne_bytes([
                                j2_u8(je),
                                j2_u8(jk_o),
                                j2_u8(jf),
                                j2_u8(ji),
                                x_row.jp as u8,
                                x_row.jh as u8,
                                x as u8,
                                y2 as u8,
                            ]);
                            let cx = *cx_cache.entry(key).or_insert_with(|| {
                                let (yf, jhf) = (0.5 * y2 as f64, x_row.jh as f64);
                                -phase(je + jk_o - xf)
                                    * phase(jk_o + jpf - yf)
                                    * ang.f6(jk_o, je, jf, yf, xf, jpf)
                                    * ang.f6(jpf, jk_o, ji, kf, yf, jhf)
                            });
                            if cx != 0.0 {
                                let y_idx = y2 / 2;
                                let xm = x_mats[(x * y_len + y_idx) * 2 + p_ek]
                                    .get_or_insert_with(|| Mat::zeros(vc_len[p_ek], vc_len[p_fi]));
                                xm[(ek_row, fi_col)] += xw * cx;
                            }
                        }
                    }
                }
            }
        }
        Self { cache_id: cache.id, k_val, x_par, x_mats }
    }
}

impl MixedCache {
    pub(super) fn new(h: &RadialHBar<'_>) -> Self {
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let orb_pos = h.pos.clone();
        let orb_j: Vec<f64> = cs.orbs.iter().map(|o| o.j).collect();
        let orb_kap: Vec<i32> = cs.orbs.iter().map(|o| o.kappa).collect();
        let orb_is_core: Vec<bool> = cs.orbs.iter().map(|o| o.is_core).collect();
        let orb_par: Vec<u8> = cs.orbs.iter().map(|o| (o.l & 1) as u8).collect();
        let virt_orbs = cs.virt_indices.clone();
        let core_orbs = cs.core_indices.clone();

        let mut nv_p = [0usize; 2];
        let mut v_par_slot = vec![0usize; nv];
        for (vp, &vo) in virt_orbs.iter().enumerate() {
            let p = orb_par[vo] as usize;
            v_par_slot[vp] = nv_p[p];
            nv_p[p] += 1;
        }
        let mut vc_len = [0usize; 2];
        let mut vc_slot = vec![0usize; nv * nc];
        for (vp, &vo) in virt_orbs.iter().enumerate() {
            let pv = orb_par[vo] as usize;
            for (cp, &co) in core_orbs.iter().enumerate() {
                let p = pv ^ (orb_par[co] as usize);
                vc_slot[vp * nc + cp] = vc_len[p];
                vc_len[p] += 1;
            }
        }
        let j2_max = orb_j.iter().map(|&j| (2.0 * j).round() as usize).max().unwrap_or(0);

        let build = |hole: bool| -> Vec<MixedEntry> {
            let (same, other) = if hole {
                (&cs.core_indices, &cs.virt_indices)
            } else {
                (&cs.virt_indices, &cs.core_indices)
            };
            let build_chunk = |incoming: &[usize]| -> Vec<MixedEntry> {
                let mut out = Vec::new();
                for &d in incoming {
                    let jd = cs.orbs[d].j;
                    let ld = cs.orbs[d].l;
                    for (start, &a) in same.iter().enumerate() {
                        let ja = cs.orbs[a].j;
                        let la = cs.orbs[a].l;
                        for &b in &same[start..] {
                            let jb = cs.orbs[b].j;
                            let lab = la + cs.orbs[b].l;
                            let pn = pair_norm(a, b);
                            for &k in other {
                                if !(lab + cs.orbs[k].l + ld).is_multiple_of(2) {
                                    continue;
                                }
                                let jk = cs.orbs[k].j;
                                let low = (ja - jb).abs().max((jd - jk).abs()).round() as usize;
                                let high = (ja + jb).min(jd + jk).round() as usize;
                                for p in (low..=high).filter(|p| a != b || p.is_multiple_of(2)) {
                                    let g = match (hole, p > cs.k_max) {
                                        (true, false) => h.mixed.g_hh_vo(p, a, b, k, d),
                                        (true, true) => h.ladders.g(p, a, b, k, d),
                                        (false, false) => -h.mixed.g_ov_vv(p, k, d, a, b),
                                        (false, true) => -h.ladders.g(p, k, d, a, b),
                                    };
                                    if g != 0.0 {
                                        let w = hat(p as f64) / hat(jd) * pn * g;
                                        out.push(MixedEntry {
                                            a: a as u16,
                                            b: b as u16,
                                            p: p as u8,
                                            k: k as u16,
                                            d: d as u16,
                                            w,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
                out
            };
            let chunk = same.len().div_ceil(4).max(1);
            #[cfg(not(target_arch = "wasm32"))]
            let batches: Vec<_> = {
                use rayon::prelude::*;
                same.par_chunks(chunk).map(build_chunk).collect()
            };
            #[cfg(target_arch = "wasm32")]
            let batches: Vec<_> = same.chunks(chunk).map(build_chunk).collect();
            let mut out = Vec::with_capacity(batches.iter().map(Vec::len).sum());
            for mut batch in batches {
                out.append(&mut batch);
            }
            out
        };
        Self {
            id: NEXT_MIXED_CACHE_ID.fetch_add(1, Ordering::Relaxed),
            nv,
            nc,
            orb_pos,
            orb_j,
            orb_kap,
            orb_is_core,
            orb_par,
            virt_orbs,
            core_orbs,
            nv_p,
            v_par_slot,
            vc_len,
            vc_slot,
            j2_max,
            vp: build(false),
            vh: build(true),
        }
    }

    pub(super) fn to_rows(&self) -> [Vec<Row>; 2] {
        let leaf = |p: usize| Shape::orbital(self.orb_kap[p], self.orb_is_core[p]);
        let build = |entries: &[MixedEntry]| -> Vec<Row> {
            let mut rows = Vec::with_capacity(entries.len());
            let mut shapes: HashMap<([i32; 4], usize), Shape> = HashMap::default();
            for (index, e) in entries.iter().enumerate() {
                let (a, b, k, d) = (e.a as usize, e.b as usize, e.k as usize, e.d as usize);
                let p = e.p as usize;
                let jd2 = (2.0 * self.orb_j[d]).round() as i32;
                let key = ([a, b, k, d].map(|q| self.orb_kap[q]), p);
                let angular = shapes.entry(key).or_insert_with(|| {
                    let pair = Shape::pair(leaf(a), leaf(b), 2 * p as i32);
                    Shape::pair(pair, leaf(k), jd2)
                });
                rows.push(Row { ids: [a, b, k, d], angular: angular.clone(), weight: e.w, index });
            }
            rows
        };
        [build(&self.vp), build(&self.vh)]
    }
}

#[derive(Clone, Copy)]
struct EaEntry {
    a: usize,
    b: usize,
    jp: usize,
    i: usize,
    w: f64,
    index: usize,
}

#[derive(Clone, Copy)]
struct SingleEntry {
    a: usize,
    i: usize,
    w: f64,
    index: usize,
}

#[derive(Clone, Copy)]
struct DoubleEntry {
    a: usize,
    b: usize,
    jp: usize,
    i: usize,
    j: usize,
    jh: usize,
    w: f64,
    index: usize,
}

#[derive(Clone, Copy)]
struct OrbEntry {
    p: usize,
    w: f64,
    index: usize,
}

#[inline]
fn pair_ranks(shape: &crate::dcb::cc::ea::panels::Shape) -> (usize, usize) {
    use crate::dcb::cc::ea::panels::Shape;
    let Shape::Coupled(children, _) = shape else { unreachable!() };
    let Shape::Coupled(_, jp) = &children.0 else { unreachable!() };
    let Shape::Coupled(_, jh) = &children.1 else { unreachable!() };
    ((*jp / 2) as usize, (*jh / 2) as usize)
}

#[inline]
fn ea_pair_rank(shape: &crate::dcb::cc::ea::panels::Shape) -> usize {
    use crate::dcb::cc::ea::panels::Shape;
    let Shape::Coupled(children, _) = shape else { unreachable!() };
    let Shape::Coupled(_, jp) = &children.0 else { unreachable!() };
    (*jp / 2) as usize
}

#[inline]
fn ea_j_tot(rows: &[Row]) -> f64 {
    use crate::dcb::cc::ea::panels::Shape;
    rows.first()
        .map(|r| {
            let Shape::Coupled(_, j2) = r.angular else { unreachable!() };
            0.5 * f64::from(j2)
        })
        .unwrap_or(0.0)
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

fn unpack_singles(rows: &[Row]) -> Vec<SingleEntry> {
    rows.iter()
        .map(|r| SingleEntry { a: r.ids[0], i: r.ids[1], w: r.weight, index: r.index })
        .collect()
}

fn unpack_doubles(rows: &[Row]) -> Vec<DoubleEntry> {
    rows.iter()
        .map(|r| {
            let (jp, jh) = pair_ranks(&r.angular);
            DoubleEntry {
                a: r.ids[0],
                b: r.ids[1],
                jp,
                i: r.ids[2],
                j: r.ids[3],
                jh,
                w: r.weight,
                index: r.index,
            }
        })
        .collect()
}

fn unpack_orbs(rows: &[Row]) -> Vec<OrbEntry> {
    rows.iter().map(|r| OrbEntry { p: r.ids[0], w: r.weight, index: r.index }).collect()
}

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
fn pair_leg_count(a: usize, b: usize) -> usize {
    if a == b {
        1
    } else {
        2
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
fn f6(a: f64, b: f64, c: f64, j: f64, e: f64, f: f64) -> f64 {
    let w = wigner6j(a, b, e, c, j, f);
    if w == 0.0 {
        0.0
    } else {
        phase(a + b + c + j) * hat(e) * hat(f) * w
    }
}

#[inline]
fn j2_u8(j: f64) -> u8 {
    (2.0 * j).round() as u8
}

#[derive(Default)]
struct AngCache {
    w6: HashMap<(u8, u8, u8, u8, u8, u8), f64>,
    w9: HashMap<(u8, u8, u8, u8, u8, u8, u8, u8, u8), f64>,
}

impl AngCache {
    #[inline]
    fn f6(&mut self, a: f64, b: f64, c: f64, j: f64, e: f64, f: f64) -> f64 {
        let key = (j2_u8(a), j2_u8(b), j2_u8(c), j2_u8(j), j2_u8(e), j2_u8(f));
        *self.w6.entry(key).or_insert_with(|| f6(a, b, c, j, e, f))
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn w9(
        &mut self,
        a: f64,
        b: f64,
        c: f64,
        d: f64,
        e: f64,
        f: f64,
        g: f64,
        h: f64,
        i: f64,
    ) -> f64 {
        let key = (
            j2_u8(a),
            j2_u8(b),
            j2_u8(c),
            j2_u8(d),
            j2_u8(e),
            j2_u8(f),
            j2_u8(g),
            j2_u8(h),
            j2_u8(i),
        );
        *self.w9.entry(key).or_insert_with(|| wigner9j(a, b, c, d, e, f, g, h, i))
    }
}

/// Dispatch `Replace(0) + Replace(1)` (`V_p`) for either `(X_1, R_2)` or `(X_2, R_1)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_vp(
    cache: &MixedCache,
    left_rows: &[Row],
    field_rows: &[Row],
    right_rows: &[Row],
    field_order: usize,
    k_val: usize,
    out: usize,
    len: usize,
    vp2_cache: Option<&std::sync::OnceLock<Vp2XCache>>,
) -> Vec<f64> {
    let mut result = vec![0.0_f64; len];
    if left_rows.is_empty() || field_rows.is_empty() || right_rows.is_empty() || len == 0 {
        return result;
    }
    if field_order == 0 {
        apply_vp_x1_r2(cache, left_rows, field_rows, right_rows, k_val, out, &mut result);
    } else {
        apply_vp_x2_r1(
            cache,
            left_rows,
            field_rows,
            right_rows,
            k_val,
            out,
            &mut result,
            vp2_cache,
        );
    }
    result
}

/// Dispatch `Replace(2)` (`V_h`) for either `(X_1, R_2)` or `(X_2, R_1)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_vh(
    cache: &MixedCache,
    left_rows: &[Row],
    field_rows: &[Row],
    right_rows: &[Row],
    field_order: usize,
    k_val: usize,
    out: usize,
    len: usize,
) -> Vec<f64> {
    let mut result = vec![0.0_f64; len];
    if left_rows.is_empty() || field_rows.is_empty() || right_rows.is_empty() || len == 0 {
        return result;
    }
    if field_order == 0 {
        apply_vh_x1_r2(cache, left_rows, field_rows, right_rows, k_val, out, &mut result);
    } else {
        apply_vh_x2_r1(cache, left_rows, field_rows, right_rows, k_val, out, &mut result);
    }
    result
}

// ---------------------------------------------------------------------------
// Case 1: `Replace(0) + Replace(1)` with `(X_1, R_2)`
// Bra: `((d, s_p)_JL, i)_Jb` where `d = ((c0, c1)_p, k)_jd`
// Ket: `((e, m)_K, ((a', b')_JR, n)_Jk)_Jb`
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn apply_vp_x1_r2(
    cache: &MixedCache,
    left_rows: &[Row],
    field_rows: &[Row],
    right_rows: &[Row],
    k_val: usize,
    out: usize,
    result: &mut [f64],
) {
    let js = &cache.orb_j;
    let nv = cache.nv;
    let nc = cache.nc;
    let pos = &cache.orb_pos;
    let kf = k_val as f64;
    let l_rows = unpack_ea(left_rows);
    let x_rows = unpack_singles(field_rows);
    let r_rows = unpack_ea(right_rows);
    let jb = ea_j_tot(left_rows);
    let jk = ea_j_tot(right_rows);
    let mut ang = AngCache::default();

    let mut x1_mat = vec![0.0_f64; nv * nc];
    let mut x1_idx = vec![usize::MAX; nv * nc];
    for x in &x_rows {
        let slot = pos[x.a] * nc + pos[x.i];
        x1_mat[slot] = x.w;
        x1_idx[slot] = x.index;
    }

    let mut r_intact: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
    let mut r_split_by_bn: HashMap<(usize, usize), Vec<(usize, usize, f64)>> = HashMap::default();
    for r in &r_rows {
        r_intact.entry((r.a, r.b, r.jp)).or_default().push((r.i, r.w));
        let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
        let cnt = pair_leg_count(r.a, r.b);
        for &(ap, bp, rw) in &legs[..cnt] {
            r_split_by_bn.entry((bp, r.i)).or_default().push((ap, r.jp, rw));
        }
    }

    let mut l_by_db: HashMap<(usize, usize), Vec<(usize, usize, f64)>> = HashMap::default();
    for l in &l_rows {
        let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
        let cnt = pair_leg_count(l.a, l.b);
        for &(d, sp, lw) in &legs[..cnt] {
            l_by_db.entry((d, sp)).or_default().push((l.i, l.jp, lw));
        }
    }

    // 1A-dir: intact `(c0,c1)=(a',b')`, `p=JR`, `sp=e`, `k=n`, `i=m`, `j_d == Jk`.
    match out {
        LEFT | FIELD => {
            let mut r_sum = vec![0.0_f64; nv];
            for vp in &cache.vp {
                let (c0, c1, p, k_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                if (js[d_orb] - jk).abs() > 1e-9 {
                    continue;
                }
                let Some(rs) = r_intact.get(&(c0, c1, p)) else { continue };
                let vw = intact_mult(c0, c1) * vp.w;
                let dp = pos[d_orb];
                for &(n_orb, rw) in rs {
                    if n_orb == k_orb {
                        r_sum[dp] += vw * rw;
                    }
                }
            }
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let jl = l.jp as f64;
                let jm = js[l.i];
                let mp = pos[l.i];
                for &(d_orb, e_orb, lw) in &legs[..cnt] {
                    let rs = r_sum[pos[d_orb]];
                    if rs == 0.0 {
                        continue;
                    }
                    let slot = pos[e_orb] * nc + mp;
                    let xv = x1_mat[slot];
                    if xv == 0.0 {
                        continue;
                    }
                    let c = phase(kf + jk - jb) * ang.f6(jk, js[e_orb], jm, jb, jl, kf);
                    if out == LEFT {
                        result[l.index] += lw * xv * c * rs;
                    } else {
                        result[x1_idx[slot]] += lw * c * rs;
                    }
                }
            }
        }
        RIGHT => {
            let mut lx_sum = vec![0.0_f64; nv];
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let jl = l.jp as f64;
                let jm = js[l.i];
                let mp = pos[l.i];
                for &(d_orb, e_orb, lw) in &legs[..cnt] {
                    let xv = x1_mat[pos[e_orb] * nc + mp];
                    if xv == 0.0 {
                        continue;
                    }
                    let c = phase(kf + jk - jb) * ang.f6(jk, js[e_orb], jm, jb, jl, kf);
                    lx_sum[pos[d_orb]] += lw * xv * c;
                }
            }
            let mut r_idx: HashMap<(usize, usize, usize, usize), (usize, f64)> = HashMap::default();
            for r in &r_rows {
                r_idx.insert((r.a, r.b, r.jp, r.i), (r.index, r.w));
            }
            for vp in &cache.vp {
                let (c0, c1, p, k_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                if (js[d_orb] - jk).abs() > 1e-9 {
                    continue;
                }
                let lxv = lx_sum[pos[d_orb]];
                if lxv == 0.0 {
                    continue;
                }
                if let Some(&(ri, rn)) = r_idx.get(&(c0, c1, p, k_orb)) {
                    result[ri] += intact_mult(c0, c1) * vp.w * lxv * rn;
                }
            }
        }
        _ => unreachable!(),
    }

    // 1A-ex: intact `(c0,c1)=(a',b')`, `p=JR`, `sp=e`, `k=m`, `i=n`.
    match out {
        LEFT | FIELD => {
            let mut t_dmn: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
            for vp in &cache.vp {
                let (c0, c1, p, m_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let Some(rs) = r_intact.get(&(c0, c1, p)) else { continue };
                let vw = intact_mult(c0, c1) * vp.w;
                for &(n_orb, rw) in rs {
                    let list = t_dmn.entry((d_orb, m_orb, n_orb)).or_default();
                    if let Some((_, sum)) = list.iter_mut().find(|(jr, _)| *jr == p) {
                        *sum += vw * rw;
                    } else {
                        list.push((p, vw * rw));
                    }
                }
            }
            if !t_dmn.is_empty() {
                let mut t_by_dn: HashMap<(usize, usize), Vec<(usize, usize, f64)>> =
                    HashMap::default();
                for ((d_orb, m_orb, n_orb), list) in t_dmn {
                    let dst = t_by_dn.entry((d_orb, n_orb)).or_default();
                    for (jr, v) in list {
                        if v != 0.0 {
                            dst.push((m_orb, jr, v));
                        }
                    }
                }
                for l in &l_rows {
                    let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let cnt = pair_leg_count(l.a, l.b);
                    let jl = l.jp as f64;
                    let n_orb = l.i;
                    let jn = js[n_orb];
                    for &(d_orb, e_orb, lw) in &legs[..cnt] {
                        let Some(list) = t_by_dn.get(&(d_orb, n_orb)) else { continue };
                        let (jd, je) = (js[d_orb], js[e_orb]);
                        let ep = pos[e_orb];
                        for &(m_orb, jr, tv) in list {
                            let slot = ep * nc + pos[m_orb];
                            let xv = x1_mat[slot];
                            if xv == 0.0 {
                                continue;
                            }
                            let (jrf, jm) = (jr as f64, js[m_orb]);
                            let c = -phase(jm + je - kf)
                                * phase(jrf + kf - jl)
                                * ang.f6(jrf, jm, je, jl, jd, kf)
                                * ang.f6(kf, jrf, jn, jb, jl, jk);
                            if out == LEFT {
                                result[l.index] += lw * xv * tv * c;
                            } else {
                                result[x1_idx[slot]] += lw * tv * c;
                            }
                        }
                    }
                }
            }
        }
        RIGHT => {
            let mut u_dmnr: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            let mut jrs_present: Vec<usize> = r_rows.iter().map(|r| r.jp).collect();
            jrs_present.sort_unstable();
            jrs_present.dedup();
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let jl = l.jp as f64;
                let n_orb = l.i;
                let jn = js[n_orb];
                for &(d_orb, e_orb, lw) in &legs[..cnt] {
                    let (jd, je) = (js[d_orb], js[e_orb]);
                    let ep = pos[e_orb];
                    for &m_orb in &cache.core_orbs {
                        let xv = x1_mat[ep * nc + pos[m_orb]];
                        if xv == 0.0 {
                            continue;
                        }
                        let jm = js[m_orb];
                        let ph1 = -phase(jm + je - kf);
                        for &jr in &jrs_present {
                            let jrf = jr as f64;
                            let c = ph1
                                * phase(jrf + kf - jl)
                                * ang.f6(jrf, jm, je, jl, jd, kf)
                                * ang.f6(kf, jrf, jn, jb, jl, jk);
                            if c != 0.0 {
                                *u_dmnr.entry((d_orb, m_orb, n_orb, jr)).or_insert(0.0) +=
                                    lw * xv * c;
                            }
                        }
                    }
                }
            }
            if !u_dmnr.is_empty() {
                let mut r_idx: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> =
                    HashMap::default();
                for r in &r_rows {
                    r_idx.entry((r.a, r.b, r.jp)).or_default().push((r.i, r.index, r.w));
                }
                for vp in &cache.vp {
                    let (c0, c1, p, m_orb, d_orb) =
                        (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                    let Some(rs) = r_idx.get(&(c0, c1, p)) else { continue };
                    let vw = intact_mult(c0, c1) * vp.w;
                    for &(n_orb, ri, rn) in rs {
                        if let Some(&uv) = u_dmnr.get(&(d_orb, m_orb, n_orb, p)) {
                            result[ri] += vw * uv * rn;
                        }
                    }
                }
            }
        }
        _ => unreachable!(),
    }

    // 1B-dir: split `(c0,c1)=(e,a')`, `sp=b'`, `k=m`, `i=n`.
    match out {
        LEFT | RIGHT => {
            let mut w_da = vec![0.0_f64; nv * nv]; // [d_pos * nv + ap_pos]
            for vp in &cache.vp {
                let (c0, c1, p, m_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let (pf, jm, jd) = (p as f64, js[m_orb], js[d_orb]);
                let (dp, mp) = (pos[d_orb], pos[m_orb]);
                let legs = pair_legs(c0, c1, p, vp.w, js);
                let cnt = pair_leg_count(c0, c1);
                for &(e_orb, ap_orb, vw) in &legs[..cnt] {
                    let xv = x1_mat[pos[e_orb] * nc + mp];
                    if xv == 0.0 {
                        continue;
                    }
                    let (je, jap) = (js[e_orb], js[ap_orb]);
                    let c = -phase(je + jap - pf)
                        * phase(jap + kf - jd)
                        * ang.f6(jap, je, jm, jd, pf, kf);
                    if c != 0.0 {
                        w_da[dp * nv + pos[ap_orb]] += vw * xv * c;
                    }
                }
            }
            if out == LEFT {
                for l in &l_rows {
                    let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let cnt = pair_leg_count(l.a, l.b);
                    let jl = l.jp as f64;
                    let n_orb = l.i;
                    let jn = js[n_orb];
                    let mut acc = 0.0;
                    for &(d_orb, bp_orb, lw) in &legs[..cnt] {
                        let Some(rs) = r_split_by_bn.get(&(bp_orb, n_orb)) else { continue };
                        let (jd, jbp) = (js[d_orb], js[bp_orb]);
                        let dp = pos[d_orb];
                        for &(ap_orb, jr, rw) in rs {
                            let wv = w_da[dp * nv + pos[ap_orb]];
                            if wv == 0.0 {
                                continue;
                            }
                            let (jap, jrf) = (js[ap_orb], jr as f64);
                            let c =
                                ang.f6(kf, jap, jbp, jl, jd, jrf) * ang.f6(kf, jrf, jn, jb, jl, jk);
                            acc += lw * wv * rw * c;
                        }
                    }
                    result[l.index] += acc;
                }
            } else {
                for r in &r_rows {
                    let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
                    let cnt = pair_leg_count(r.a, r.b);
                    let jr = r.jp as f64;
                    let n_orb = r.i;
                    let jn = js[n_orb];
                    let mut acc = 0.0;
                    for &(ap_orb, bp_orb, rw) in &legs[..cnt] {
                        let (jap, jbp) = (js[ap_orb], js[bp_orb]);
                        let app = pos[ap_orb];
                        for (dp, &d_orb) in cache.virt_orbs.iter().enumerate() {
                            let wv = w_da[dp * nv + app];
                            if wv == 0.0 {
                                continue;
                            }
                            let Some(ls) = l_by_db.get(&(d_orb, bp_orb)) else { continue };
                            let jd = js[d_orb];
                            for &(li, jl, lw) in ls {
                                if li != n_orb {
                                    continue;
                                }
                                let jlf = jl as f64;
                                let c = ang.f6(kf, jap, jbp, jlf, jd, jr)
                                    * ang.f6(kf, jr, jn, jb, jlf, jk);
                                acc += rw * wv * lw * c;
                            }
                        }
                    }
                    result[r.index] += acc;
                }
            }
        }
        FIELD => {
            let mut lr_da = vec![0.0_f64; nv * nv]; // [d_pos * nv + ap_pos]
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let jl = l.jp as f64;
                let n_orb = l.i;
                let jn = js[n_orb];
                for &(d_orb, bp_orb, lw) in &legs[..cnt] {
                    let Some(rs) = r_split_by_bn.get(&(bp_orb, n_orb)) else { continue };
                    let (jd, jbp) = (js[d_orb], js[bp_orb]);
                    let dp = pos[d_orb];
                    for &(ap_orb, jr, rw) in rs {
                        let (jap, jrf) = (js[ap_orb], jr as f64);
                        let c = ang.f6(kf, jap, jbp, jl, jd, jrf) * ang.f6(kf, jrf, jn, jb, jl, jk);
                        lr_da[dp * nv + pos[ap_orb]] += lw * rw * c;
                    }
                }
            }
            for vp in &cache.vp {
                let (c0, c1, p, m_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let (pf, jm, jd) = (p as f64, js[m_orb], js[d_orb]);
                let (dp, mp) = (pos[d_orb], pos[m_orb]);
                let legs = pair_legs(c0, c1, p, vp.w, js);
                let cnt = pair_leg_count(c0, c1);
                for &(e_orb, ap_orb, vw) in &legs[..cnt] {
                    let slot = pos[e_orb] * nc + mp;
                    let xi = x1_idx[slot];
                    if xi == usize::MAX {
                        continue;
                    }
                    let lrv = lr_da[dp * nv + pos[ap_orb]];
                    if lrv == 0.0 {
                        continue;
                    }
                    let (je, jap) = (js[e_orb], js[ap_orb]);
                    let c = -phase(je + jap - pf)
                        * phase(jap + kf - jd)
                        * ang.f6(jap, je, jm, jd, pf, kf);
                    result[xi] += vw * lrv * c;
                }
            }
        }
        _ => unreachable!(),
    }

    // 1B-ex: split `(c0,c1)=(e,a')`, `sp=b'`, `k=n`, `i=m`.
    // Parity-split BLAS factorization over `(a', n)` and `x`.
    let par = &cache.orb_par;
    let r_par = (par[r_rows[0].a] ^ par[r_rows[0].b] ^ par[r_rows[0].i]) as usize;
    let x_par = (par[x_rows[0].a] ^ par[x_rows[0].i]) as usize;
    let l_par = (par[l_rows[0].a] ^ par[l_rows[0].b] ^ par[l_rows[0].i]) as usize;
    if l_par != (x_par ^ r_par) {
        return;
    }
    let x_max = cache.j2_max;
    let x_len = x_max + 1;
    let mut active_e = vec![false; nv];
    let mut active_e_by_m: Vec<[Vec<(usize, usize, f64, usize)>; 2]> =
        (0..nc).map(|_| [Vec::new(), Vec::new()]).collect();
    for x in &x_rows {
        let ep = pos[x.a];
        let mp = pos[x.i];
        active_e[ep] = true;
        active_e_by_m[mp][par[x.a] as usize].push((x.a, ep, x.w, x.index));
    }
    let v_par_slot = &cache.v_par_slot;
    let vc_slot = &cache.vc_slot;
    let nv_p = cache.nv_p;
    let vc_len = cache.vc_len;

    match out {
        LEFT | FIELD => {
            // `r_ex_mats[x * 2 + p_an]` of shape `(vc_len[p_an], nv_p[p_an ^ r_par])`.
            let mut r_ex_mats: Vec<Option<Mat<f64>>> = (0..x_len * 2).map(|_| None).collect();
            for r in &r_rows {
                let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
                let cnt = pair_leg_count(r.a, r.b);
                let jr = r.jp as f64;
                let n_orb = r.i;
                let jn = js[n_orb];
                let np = pos[n_orb];
                let p_n = par[n_orb] as usize;
                for &(ap_orb, bp_orb, rw) in &legs[..cnt] {
                    let (jap, jbp) = (js[ap_orb], js[bp_orb]);
                    let p_an = (par[ap_orb] as usize) ^ p_n;
                    let an_row = vc_slot[pos[ap_orb] * nc + np];
                    let bp_col = v_par_slot[pos[bp_orb]];
                    let x_lo = (jap - jn).abs().max((jbp - jk).abs()).round() as usize;
                    let x_hi = (jap + jn).min(jbp + jk).round() as usize;
                    for x in x_lo..=x_hi.min(x_max) {
                        let xf = x as f64;
                        let c = -phase(jap + jbp - jr)
                            * phase(jbp + xf - jk)
                            * ang.f6(jbp, jap, jn, jk, jr, xf);
                        if c != 0.0 {
                            let rm = r_ex_mats[x * 2 + p_an].get_or_insert_with(|| {
                                Mat::zeros(vc_len[p_an], nv_p[p_an ^ r_par])
                            });
                            rm[(an_row, bp_col)] += rw * c;
                        }
                    }
                }
            }
            if r_ex_mats.iter().any(Option::is_some) {
                // `a_mats[(e_pos * x_len + x) * 2 + p_an]` of shape `(nv_p[p_e ^ p_an], vc_len[p_an])`.
                let mut a_mats: Vec<Option<Mat<f64>>> = (0..nv * x_len * 2).map(|_| None).collect();
                for vp in &cache.vp {
                    let (c0, c1, p, n_orb, d_orb) =
                        (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                    let (pf, jd, jn) = (p as f64, js[d_orb], js[n_orb]);
                    let np = pos[n_orb];
                    let p_n = par[n_orb] as usize;
                    let d_row = v_par_slot[pos[d_orb]];
                    let legs = pair_legs(c0, c1, p, vp.w, js);
                    let cnt = pair_leg_count(c0, c1);
                    for &(e_orb, ap_orb, vw) in &legs[..cnt] {
                        let ep = pos[e_orb];
                        if !active_e[ep] {
                            continue;
                        }
                        let p_an = (par[ap_orb] as usize) ^ p_n;
                        let an_col = vc_slot[pos[ap_orb] * nc + np];
                        let (je, jap) = (js[e_orb], js[ap_orb]);
                        let x_lo = (je - jd).abs().max((jap - jn).abs()).round() as usize;
                        let x_hi = (je + jd).min(jap + jn).round() as usize;
                        let p_d = (par[e_orb] as usize) ^ p_an;
                        for x in x_lo..=x_hi.min(x_max) {
                            if r_ex_mats[x * 2 + p_an].is_none() {
                                continue;
                            }
                            let c = ang.f6(je, jap, jn, jd, pf, x as f64);
                            if c != 0.0 {
                                let am = a_mats[(ep * x_len + x) * 2 + p_an]
                                    .get_or_insert_with(|| Mat::zeros(nv_p[p_d], vc_len[p_an]));
                                am[(d_row, an_col)] += vw * c;
                            }
                        }
                    }
                }
                let mut m_ex_mats: Vec<Option<Mat<f64>>> =
                    (0..nv * x_len * 2).map(|_| None).collect();
                let mut any_m = false;
                for ep in 0..nv {
                    for x in 0..x_len {
                        for p_an in 0..2 {
                            let idx = (ep * x_len + x) * 2 + p_an;
                            if let (Some(am), Some(rm)) =
                                (a_mats[idx].take(), r_ex_mats[x * 2 + p_an].as_ref())
                            {
                                m_ex_mats[idx] = Some(matmul(&am, rm));
                                any_m = true;
                            }
                        }
                    }
                }
                drop(a_mats);
                drop(r_ex_mats);
                if any_m {
                    for l in &l_rows {
                        let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                        let cnt = pair_leg_count(l.a, l.b);
                        let jl = l.jp as f64;
                        let m_orb = l.i;
                        let jm = js[m_orb];
                        let mp = pos[m_orb];
                        for &(d_orb, bp_orb, lw) in &legs[..cnt] {
                            let p_an = (par[bp_orb] as usize) ^ r_par;
                            let e_par = (par[d_orb] as usize) ^ p_an;
                            let e_list = &active_e_by_m[mp][e_par];
                            if e_list.is_empty() {
                                continue;
                            }
                            let (jd, jbp) = (js[d_orb], js[bp_orb]);
                            let d_row = v_par_slot[pos[d_orb]];
                            let bp_col = v_par_slot[pos[bp_orb]];
                            for &(e_orb, ep, xv, xi) in e_list {
                                let je = js[e_orb];
                                let f_jb = -phase(je + jk - jl)
                                    * phase(jk + kf - jb)
                                    * ang.f6(jk, je, jm, jb, jl, kf);
                                if f_jb == 0.0 {
                                    continue;
                                }
                                let x_lo = (je - jd).abs().max((jbp - jk).abs()).round() as usize;
                                let x_hi = (je + jd).min(jbp + jk).round() as usize;
                                let mut s = 0.0;
                                for x in x_lo..=x_hi.min(x_max) {
                                    let Some(mm) = &m_ex_mats[(ep * x_len + x) * 2 + p_an] else {
                                        continue;
                                    };
                                    let mv = mm[(d_row, bp_col)];
                                    if mv != 0.0 {
                                        s += mv * ang.f6(je, x as f64, jbp, jl, jd, jk);
                                    }
                                }
                                if s != 0.0 {
                                    if out == LEFT {
                                        result[l.index] += lw * xv * f_jb * s;
                                    } else {
                                        result[xi] += lw * f_jb * s;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        RIGHT => {
            // `lx_ex_mats[(e_pos * x_len + x) * 2 + p_an]` of shape `(nv_p[p_e ^ p_an], nv_p[p_an ^ r_par])`.
            let mut lx_ex_mats: Vec<Option<Mat<f64>>> = (0..nv * x_len * 2).map(|_| None).collect();
            let mut any_lx = false;
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let jl = l.jp as f64;
                let m_orb = l.i;
                let jm = js[m_orb];
                let mp = pos[m_orb];
                for &(d_orb, bp_orb, lw) in &legs[..cnt] {
                    let p_an = (par[bp_orb] as usize) ^ r_par;
                    let e_par = (par[d_orb] as usize) ^ p_an;
                    let e_list = &active_e_by_m[mp][e_par];
                    if e_list.is_empty() {
                        continue;
                    }
                    let (jd, jbp) = (js[d_orb], js[bp_orb]);
                    let d_row = v_par_slot[pos[d_orb]];
                    let bp_col = v_par_slot[pos[bp_orb]];
                    let p_d = par[d_orb] as usize;
                    let p_bp = par[bp_orb] as usize;
                    for &(e_orb, ep, xv, _) in e_list {
                        let je = js[e_orb];
                        let f_jb = -phase(je + jk - jl)
                            * phase(jk + kf - jb)
                            * ang.f6(jk, je, jm, jb, jl, kf);
                        if f_jb == 0.0 {
                            continue;
                        }
                        let x_lo = (je - jd).abs().max((jbp - jk).abs()).round() as usize;
                        let x_hi = (je + jd).min(jbp + jk).round() as usize;
                        for x in x_lo..=x_hi.min(x_max) {
                            let c = f_jb * ang.f6(je, x as f64, jbp, jl, jd, jk);
                            if c != 0.0 {
                                let lxm = lx_ex_mats[(ep * x_len + x) * 2 + p_an]
                                    .get_or_insert_with(|| Mat::zeros(nv_p[p_d], nv_p[p_bp]));
                                lxm[(d_row, bp_col)] += lw * xv * c;
                                any_lx = true;
                            }
                        }
                    }
                }
            }
            if any_lx {
                let mut a_mats: Vec<Option<Mat<f64>>> = (0..nv * x_len * 2).map(|_| None).collect();
                for vp in &cache.vp {
                    let (c0, c1, p, n_orb, d_orb) =
                        (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                    let (pf, jd, jn) = (p as f64, js[d_orb], js[n_orb]);
                    let np = pos[n_orb];
                    let p_n = par[n_orb] as usize;
                    let d_row = v_par_slot[pos[d_orb]];
                    let legs = pair_legs(c0, c1, p, vp.w, js);
                    let cnt = pair_leg_count(c0, c1);
                    for &(e_orb, ap_orb, vw) in &legs[..cnt] {
                        let ep = pos[e_orb];
                        if !active_e[ep] {
                            continue;
                        }
                        let p_an = (par[ap_orb] as usize) ^ p_n;
                        let an_col = vc_slot[pos[ap_orb] * nc + np];
                        let (je, jap) = (js[e_orb], js[ap_orb]);
                        let x_lo = (je - jd).abs().max((jap - jn).abs()).round() as usize;
                        let x_hi = (je + jd).min(jap + jn).round() as usize;
                        let p_d = (par[e_orb] as usize) ^ p_an;
                        for x in x_lo..=x_hi.min(x_max) {
                            let idx = (ep * x_len + x) * 2 + p_an;
                            if lx_ex_mats[idx].is_none() {
                                continue;
                            }
                            let c = ang.f6(je, jap, jn, jd, pf, x as f64);
                            if c != 0.0 {
                                let am = a_mats[idx]
                                    .get_or_insert_with(|| Mat::zeros(nv_p[p_d], vc_len[p_an]));
                                am[(d_row, an_col)] += vw * c;
                            }
                        }
                    }
                }
                let mut v_ex_mats: Vec<Option<Mat<f64>>> = (0..x_len * 2).map(|_| None).collect();
                for ep in 0..nv {
                    for x in 0..x_len {
                        for p_an in 0..2 {
                            let idx = (ep * x_len + x) * 2 + p_an;
                            if let (Some(am), Some(lxm)) =
                                (a_mats[idx].take(), lx_ex_mats[idx].take())
                            {
                                let dst = v_ex_mats[x * 2 + p_an].get_or_insert_with(|| {
                                    Mat::zeros(vc_len[p_an], nv_p[p_an ^ r_par])
                                });
                                matmul_tr_a_add(dst, 1.0, &am, &lxm);
                            }
                        }
                    }
                }
                drop(a_mats);
                drop(lx_ex_mats);
                for r in &r_rows {
                    let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
                    let cnt = pair_leg_count(r.a, r.b);
                    let jr = r.jp as f64;
                    let n_orb = r.i;
                    let jn = js[n_orb];
                    let np = pos[n_orb];
                    let p_n = par[n_orb] as usize;
                    let mut acc = 0.0;
                    for &(ap_orb, bp_orb, rw) in &legs[..cnt] {
                        let p_an = (par[ap_orb] as usize) ^ p_n;
                        let an_row = vc_slot[pos[ap_orb] * nc + np];
                        let bp_col = v_par_slot[pos[bp_orb]];
                        let (jap, jbp) = (js[ap_orb], js[bp_orb]);
                        let x_lo = (jap - jn).abs().max((jbp - jk).abs()).round() as usize;
                        let x_hi = (jap + jn).min(jbp + jk).round() as usize;
                        for x in x_lo..=x_hi.min(x_max) {
                            let Some(vm) = &v_ex_mats[x * 2 + p_an] else { continue };
                            let vv = vm[(an_row, bp_col)];
                            if vv == 0.0 {
                                continue;
                            }
                            let xf = x as f64;
                            let c = -phase(jap + jbp - jr)
                                * phase(jbp + xf - jk)
                                * ang.f6(jbp, jap, jn, jk, jr, xf);
                            acc += rw * vv * c;
                        }
                    }
                    result[r.index] += acc;
                }
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Case 2: `Replace(2)` (`V_h`) with `(X_1, R_2)`
// Bra: `((a, b)_JL, ((m, n)_p, c)_ji)_Jb`
// Ket: `((e, m)_K, ((a', b')_JR, n)_Jk)_Jb`
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn apply_vh_x1_r2(
    cache: &MixedCache,
    left_rows: &[Row],
    field_rows: &[Row],
    right_rows: &[Row],
    k_val: usize,
    out: usize,
    result: &mut [f64],
) {
    let js = &cache.orb_j;
    let nv = cache.nv;
    let nc = cache.nc;
    let pos = &cache.orb_pos;
    let kf = k_val as f64;
    let l_rows = unpack_ea(left_rows);
    let x_rows = unpack_singles(field_rows);
    let r_rows = unpack_ea(right_rows);
    let jb = ea_j_tot(left_rows);
    let jk = ea_j_tot(right_rows);
    let mut ang = AngCache::default();

    let mut x1_mat = vec![0.0_f64; nv * nc];
    let mut x1_idx = vec![usize::MAX; nv * nc];
    for x in &x_rows {
        let slot = pos[x.a] * nc + pos[x.i];
        x1_mat[slot] = x.w;
        x1_idx[slot] = x.index;
    }

    let mut r_intact: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::default();
    let mut l_intact: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> = HashMap::default();
    for r in &r_rows {
        r_intact.entry((r.a, r.b, r.jp)).or_default().push((r.i, r.w));
    }
    for l in &l_rows {
        l_intact.entry((l.a, l.b, l.jp)).or_default().push((l.i, l.index, l.w));
    }

    // 2A: intact `(a,b)=(a',b')`, `JL=JR`, `c=e`, `(k0,k1)=(m,n)` split.
    match out {
        LEFT | RIGHT => {
            let mut m_2a: HashMap<(usize, usize), f64> = HashMap::default(); // (i, n) -> summed over p? NO, f6(jl, jn, K, jb, jk, ji) has no p!
            for vh in &cache.vh {
                let (k0, k1, p, e_orb, i_orb) =
                    (vh.a as usize, vh.b as usize, vh.p as usize, vh.k as usize, vh.d as usize);
                let (pf, je, ji) = (p as f64, js[e_orb], js[i_orb]);
                let ep = pos[e_orb];
                let legs = pair_legs(k0, k1, p, vh.w, js);
                let cnt = pair_leg_count(k0, k1);
                for &(m_orb, n_orb, vw) in &legs[..cnt] {
                    let xv = x1_mat[ep * nc + pos[m_orb]];
                    if xv == 0.0 {
                        continue;
                    }
                    let (jm, jn) = (js[m_orb], js[n_orb]);
                    let c = phase(jm + jn - pf)
                        * phase(jm + je - kf)
                        * phase(jk + kf - jb)
                        * ang.f6(jn, jm, je, ji, pf, kf);
                    if c != 0.0 {
                        *m_2a.entry((i_orb, n_orb)).or_insert(0.0) += vw * xv * c;
                    }
                }
            }
            if out == LEFT {
                for l in &l_rows {
                    let Some(rs) = r_intact.get(&(l.a, l.b, l.jp)) else { continue };
                    let (jl, ji) = (l.jp as f64, js[l.i]);
                    let mult = intact_mult(l.a, l.b);
                    let mut acc = 0.0;
                    for &(n_orb, rw) in rs {
                        if let Some(&mv) = m_2a.get(&(l.i, n_orb)) {
                            acc += rw * mv * ang.f6(jl, js[n_orb], kf, jb, jk, ji);
                        }
                    }
                    result[l.index] += mult * l.w * acc;
                }
            } else {
                for r in &r_rows {
                    let Some(ls) = l_intact.get(&(r.a, r.b, r.jp)) else { continue };
                    let (jl, jn) = (r.jp as f64, js[r.i]);
                    let mult = intact_mult(r.a, r.b);
                    let mut acc = 0.0;
                    for &(i_orb, _, lw) in ls {
                        if let Some(&mv) = m_2a.get(&(i_orb, r.i)) {
                            acc += lw * mv * ang.f6(jl, jn, kf, jb, jk, js[i_orb]);
                        }
                    }
                    result[r.index] += mult * r.w * acc;
                }
            }
        }
        FIELD => {
            let mut lr_2a: HashMap<(usize, usize), f64> = HashMap::default(); // (i, n)
            for l in &l_rows {
                let Some(rs) = r_intact.get(&(l.a, l.b, l.jp)) else { continue };
                let (jl, ji) = (l.jp as f64, js[l.i]);
                let mult = intact_mult(l.a, l.b);
                for &(n_orb, rw) in rs {
                    let c = ang.f6(jl, js[n_orb], kf, jb, jk, ji);
                    if c != 0.0 {
                        *lr_2a.entry((l.i, n_orb)).or_insert(0.0) += mult * l.w * rw * c;
                    }
                }
            }
            for vh in &cache.vh {
                let (k0, k1, p, e_orb, i_orb) =
                    (vh.a as usize, vh.b as usize, vh.p as usize, vh.k as usize, vh.d as usize);
                let (pf, je, ji) = (p as f64, js[e_orb], js[i_orb]);
                let ep = pos[e_orb];
                let legs = pair_legs(k0, k1, p, vh.w, js);
                let cnt = pair_leg_count(k0, k1);
                for &(m_orb, n_orb, vw) in &legs[..cnt] {
                    let slot = ep * nc + pos[m_orb];
                    let xi = x1_idx[slot];
                    if xi == usize::MAX {
                        continue;
                    }
                    let Some(&lrv) = lr_2a.get(&(i_orb, n_orb)) else { continue };
                    let (jm, jn) = (js[m_orb], js[n_orb]);
                    let c = phase(jm + jn - pf)
                        * phase(jm + je - kf)
                        * phase(jk + kf - jb)
                        * ang.f6(jn, jm, je, ji, pf, kf);
                    result[xi] += vw * lrv * c;
                }
            }
        }
        _ => unreachable!(),
    }

    // 2B: split `(a,b)=(e,b')` in `L`, `(a',b')` in `R`, `c=a'` in `V_h`, `(k0,k1)=(m,n)` split.
    match out {
        LEFT | FIELD => {
            let par = &cache.orb_par;
            let vc_slot = &cache.vc_slot;
            let vc_len = &cache.vc_len;
            let x_len = cache.j2_max + 1;
            let im_len = nc * nc;
            let max_vc_len = vc_len[0].max(vc_len[1]);
            // Bound dense `(r_mats, v_mats, vr_by_x)` scratch across angular ranks.
            const VH1_BATCH_BYTES: usize = 32 * 1024 * 1024;
            let per_x_bytes = max_vc_len
                .saturating_mul(nv.saturating_add(im_len))
                .saturating_mul(2)
                .saturating_add(im_len.saturating_mul(nv))
                .saturating_mul(std::mem::size_of::<f64>());
            let x_batch = (VH1_BATCH_BYTES / per_x_bytes.max(1)).max(1).min(x_len.max(1));

            let mut x1_by_e: Vec<Vec<(usize, f64, usize)>> = vec![Vec::new(); nv];
            let mut m_used = vec![false; nc];
            for e_pos in 0..nv {
                let base = e_pos * nc;
                for m_pos in 0..nc {
                    let slot = base + m_pos;
                    if out == LEFT {
                        let xv = x1_mat[slot];
                        if xv != 0.0 {
                            x1_by_e[e_pos].push((m_pos, xv, slot));
                            m_used[m_pos] = true;
                        }
                    } else {
                        let xi = x1_idx[slot];
                        if xi != usize::MAX {
                            x1_by_e[e_pos].push((m_pos, 1.0, xi));
                            m_used[m_pos] = true;
                        }
                    }
                }
            }

            let mut x_start = 0;
            while x_start < x_len {
                let x_end = (x_start + x_batch).min(x_len);
                let b_len = x_end - x_start;
                let mut r_mats: Vec<Option<Mat<f64>>> = (0..b_len * 2).map(|_| None).collect();
                for r in &r_rows {
                    let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
                    let cnt = pair_leg_count(r.a, r.b);
                    let (jrf, jn) = (r.jp as f64, js[r.i]);
                    let np = pos[r.i];
                    let pn = par[r.i] as usize;
                    for &(ap, bp, rw) in &legs[..cnt] {
                        let (jap, jbp) = (js[ap], js[bp]);
                        let x_lo = ((jap - jn).abs().round() as usize).max(x_start);
                        let x_hi = ((jap + jn).round() as usize).min(x_end - 1);
                        if x_lo > x_hi {
                            continue;
                        }
                        let par_an = (par[ap] as usize) ^ pn;
                        let an_row = vc_slot[pos[ap] * nc + np];
                        let bp_col = pos[bp];
                        let ph_r = phase(jap + jbp - jrf);
                        for x in x_lo..=x_hi {
                            let xf = x as f64;
                            let c = ph_r * phase(jap + jn - xf) * ang.f6(jbp, jap, jn, jk, jrf, xf);
                            if c != 0.0 {
                                let rm = r_mats[(x - x_start) * 2 + par_an]
                                    .get_or_insert_with(|| Mat::zeros(vc_len[par_an], nv));
                                rm[(an_row, bp_col)] += rw * c;
                            }
                        }
                    }
                }
                let mut v_mats: Vec<Option<Mat<f64>>> = (0..b_len * 2).map(|_| None).collect();
                for vh in &cache.vh {
                    let (k0, k1, p, ap_orb, i_orb) =
                        (vh.a as usize, vh.b as usize, vh.p as usize, vh.k as usize, vh.d as usize);
                    let (pf, jap, ji) = (p as f64, js[ap_orb], js[i_orb]);
                    let (ip_base, ap_base, p_ap) =
                        (pos[i_orb] * nc, pos[ap_orb] * nc, par[ap_orb] as usize);
                    let legs = pair_legs(k0, k1, p, vh.w, js);
                    let cnt = pair_leg_count(k0, k1);
                    for &(m_orb, n_orb, vw) in &legs[..cnt] {
                        let mp = pos[m_orb];
                        if !m_used[mp] {
                            continue;
                        }
                        let (jm, jn) = (js[m_orb], js[n_orb]);
                        let x_lo = ((jap - jn).abs().round() as usize).max(x_start);
                        let x_hi = ((jap + jn).round() as usize).min(x_end - 1);
                        if x_lo > x_hi {
                            continue;
                        }
                        let np = pos[n_orb];
                        let par_an = p_ap ^ (par[n_orb] as usize);
                        let im_row = ip_base + mp;
                        let an_col = vc_slot[ap_base + np];
                        for x in x_lo..=x_hi {
                            let local = (x - x_start) * 2 + par_an;
                            if r_mats[local].is_none() {
                                continue;
                            }
                            let c = ang.f6(jm, jn, jap, ji, pf, x as f64);
                            if c != 0.0 {
                                let vm = v_mats[local]
                                    .get_or_insert_with(|| Mat::zeros(im_len, vc_len[par_an]));
                                vm[(im_row, an_col)] += vw * c;
                            }
                        }
                    }
                }
                let mut vr_by_x: Vec<Option<Mat<f64>>> = (0..b_len).map(|_| None).collect();
                for lx in 0..b_len {
                    for par_an in 0..2 {
                        let idx = lx * 2 + par_an;
                        if let (Some(vm), Some(rm)) = (v_mats[idx].take(), r_mats[idx].take()) {
                            let prod = matmul(&vm, &rm);
                            match &mut vr_by_x[lx] {
                                Some(dst) => {
                                    for r in 0..im_len {
                                        for c in 0..nv {
                                            dst[(r, c)] += prod[(r, c)];
                                        }
                                    }
                                }
                                slot @ None => *slot = Some(prod),
                            }
                        }
                    }
                }
                for l in &l_rows {
                    let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let cnt = pair_leg_count(l.a, l.b);
                    let (jl, ji) = (l.jp as f64, js[l.i]);
                    let ip_base = pos[l.i] * nc;
                    let h_pref = -hat(jl) * hat(ji) * hat(kf) * hat(jk);
                    for &(e_orb, bp_orb, lw) in &legs[..cnt] {
                        let e_list = &x1_by_e[pos[e_orb]];
                        if e_list.is_empty() {
                            continue;
                        }
                        let (je, jbp) = (js[e_orb], js[bp_orb]);
                        let x_lo = ((jbp - jk).abs().round() as usize).max(x_start);
                        let x_hi = ((jbp + jk).round() as usize).min(x_end - 1);
                        if x_lo > x_hi {
                            continue;
                        }
                        let bp_col = pos[bp_orb];
                        for x in x_lo..=x_hi {
                            let Some(vrm) = &vr_by_x[x - x_start] else { continue };
                            let xf = x as f64;
                            for &(m_pos, xv, x_slot) in e_list {
                                let vrv = vrm[(ip_base + m_pos, bp_col)];
                                if vrv == 0.0 {
                                    continue;
                                }
                                let jm = js[cache.core_orbs[m_pos]];
                                let c = h_pref * ang.w9(je, jbp, jl, jm, xf, ji, kf, jk, jb);
                                if out == LEFT {
                                    result[l.index] += lw * xv * vrv * c;
                                } else {
                                    result[x_slot] += lw * vrv * c;
                                }
                            }
                        }
                    }
                }
                x_start = x_end;
            }
        }
        RIGHT => {
            let mut lx: HashMap<(usize, usize), HashMap<(usize, usize), f64>> = HashMap::default(); // (i, m) -> (bp, x)
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let (jl, ji) = (l.jp as f64, js[l.i]);
                let h_pref = -hat(jl) * hat(ji) * hat(kf) * hat(jk);
                for &(e_orb, bp_orb, lw) in &legs[..cnt] {
                    let (je, jbp) = (js[e_orb], js[bp_orb]);
                    let ep = pos[e_orb];
                    let x_lo = (jbp - jk).abs().round() as usize;
                    let x_hi = (jbp + jk).round() as usize;
                    for &m_orb in &cache.core_orbs {
                        let xv = x1_mat[ep * nc + pos[m_orb]];
                        if xv == 0.0 {
                            continue;
                        }
                        let jm = js[m_orb];
                        let dst = lx.entry((l.i, m_orb)).or_default();
                        for x in x_lo..=x_hi {
                            let c = h_pref * ang.w9(je, jbp, jl, jm, x as f64, ji, kf, jk, jb);
                            if c != 0.0 {
                                *dst.entry((bp_orb, x)).or_insert(0.0) += lw * xv * c;
                            }
                        }
                    }
                }
            }
            if !lx.is_empty() {
                let mut lv_an: HashMap<(usize, usize), HashMap<(usize, usize), f64>> =
                    HashMap::default(); // (ap, n) -> (bp, x)
                for vh in &cache.vh {
                    let (k0, k1, p, ap_orb, i_orb) =
                        (vh.a as usize, vh.b as usize, vh.p as usize, vh.k as usize, vh.d as usize);
                    let (pf, jap, ji) = (p as f64, js[ap_orb], js[i_orb]);
                    let legs = pair_legs(k0, k1, p, vh.w, js);
                    let cnt = pair_leg_count(k0, k1);
                    for &(m_orb, n_orb, vw) in &legs[..cnt] {
                        let Some(bx_map) = lx.get(&(i_orb, m_orb)) else { continue };
                        let (jm, jn) = (js[m_orb], js[n_orb]);
                        let dst = lv_an.entry((ap_orb, n_orb)).or_default();
                        for (&(bp_orb, x), &lxv) in bx_map {
                            let c = ang.f6(jm, jn, jap, ji, pf, x as f64);
                            if c != 0.0 {
                                *dst.entry((bp_orb, x)).or_insert(0.0) += vw * lxv * c;
                            }
                        }
                    }
                }
                for r in &r_rows {
                    let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
                    let cnt = pair_leg_count(r.a, r.b);
                    let (jrf, jn) = (r.jp as f64, js[r.i]);
                    let mut acc = 0.0;
                    for &(ap_orb, bp_orb, rw) in &legs[..cnt] {
                        let Some(bx_map) = lv_an.get(&(ap_orb, r.i)) else { continue };
                        let (jap, jbp) = (js[ap_orb], js[bp_orb]);
                        for (&(bb, x), &vv) in bx_map {
                            if bb != bp_orb {
                                continue;
                            }
                            let xf = x as f64;
                            let c = phase(jap + jbp - jrf)
                                * phase(jap + jn - xf)
                                * ang.f6(jbp, jap, jn, jk, jrf, xf);
                            acc += rw * vv * c;
                        }
                    }
                    result[r.index] += acc;
                }
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Case 3: `Replace(0) + Replace(1)` with `(X_2, R_1)`
// Bra: `((d, s_p)_JL, i)_Jb` where `d = ((c0, c1)_p, k)_jd`
// Ket: `(((e, f)_Jp, (k, i)_Jh)_K, v)_Jb`
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn apply_vp_x2_r1(
    cache: &MixedCache,
    left_rows: &[Row],
    field_rows: &[Row],
    right_rows: &[Row],
    k_val: usize,
    out: usize,
    result: &mut [f64],
    vp2_cache: Option<&std::sync::OnceLock<Vp2XCache>>,
) {
    let js = &cache.orb_j;
    let nv = cache.nv;
    let nc = cache.nc;
    let pos = &cache.orb_pos;
    let kf = k_val as f64;
    let l_rows = unpack_ea(left_rows);
    let x_rows = unpack_doubles(field_rows);
    let r_rows = unpack_orbs(right_rows);
    let jb = ea_j_tot(left_rows);
    let jk = r_rows.first().map(|r| js[r.p]).unwrap_or(0.0);
    let mut ang = AngCache::default();

    let mut r1_vec = vec![0.0_f64; nv];
    let mut r1_idx = vec![usize::MAX; nv];
    for r in &r_rows {
        let rp = pos[r.p];
        r1_vec[rp] = r.w;
        r1_idx[rp] = r.index;
    }

    // 3A: intact `(c0,c1)=(e,f)`, `p=Jp`, `sp=v`, `(k,i)` split from `X_2`.
    let mut x_intact: HashMap<(usize, usize, usize), Vec<(usize, usize, usize, usize, f64)>> =
        HashMap::default(); // (e, f, Jp) -> (k, i, Jh, x_idx, xw_leg)
    for x in &x_rows {
        let legs = pair_legs(x.i, x.j, x.jh, x.w, js);
        let cnt = pair_leg_count(x.i, x.j);
        let dst = x_intact.entry((x.a, x.b, x.jp)).or_default();
        for &(k_orb, i_orb, xw) in &legs[..cnt] {
            dst.push((k_orb, i_orb, x.jh, x.index, xw));
        }
    }
    match out {
        LEFT | RIGHT => {
            let mut w_di = vec![0.0_f64; nv * nc];
            for vp in &cache.vp {
                let (c0, c1, p, k_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let Some(xs) = x_intact.get(&(c0, c1, p)) else { continue };
                let (pf, jd, jk_o) = (p as f64, js[d_orb], js[k_orb]);
                let dp = pos[d_orb];
                let vw = intact_mult(c0, c1) * vp.w;
                for &(xk, i_orb, jh, _, xw) in xs {
                    if xk != k_orb {
                        continue;
                    }
                    let c = ang.f6(pf, jk_o, js[i_orb], kf, jd, jh as f64);
                    w_di[dp * nc + pos[i_orb]] += vw * xw * c;
                }
            }
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let (jl, ji) = (l.jp as f64, js[l.i]);
                let ip = pos[l.i];
                for &(d_orb, v_orb, lw) in &legs[..cnt] {
                    let vp_pos = pos[v_orb];
                    let rv = r1_vec[vp_pos];
                    if rv == 0.0 {
                        continue;
                    }
                    let wv = w_di[pos[d_orb] * nc + ip];
                    if wv == 0.0 {
                        continue;
                    }
                    let jd = js[d_orb];
                    let c =
                        -phase(jd + jk - jl) * phase(jk + kf - jb) * ang.f6(jk, jd, ji, jb, jl, kf);
                    if out == LEFT {
                        result[l.index] += lw * rv * wv * c;
                    } else {
                        result[r1_idx[vp_pos]] += lw * wv * c;
                    }
                }
            }
        }
        FIELD => {
            let mut lr_di = vec![0.0_f64; nv * nc];
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let (jl, ji) = (l.jp as f64, js[l.i]);
                let ip = pos[l.i];
                for &(d_orb, v_orb, lw) in &legs[..cnt] {
                    let rv = r1_vec[pos[v_orb]];
                    if rv == 0.0 {
                        continue;
                    }
                    let jd = js[d_orb];
                    let c =
                        -phase(jd + jk - jl) * phase(jk + kf - jb) * ang.f6(jk, jd, ji, jb, jl, kf);
                    lr_di[pos[d_orb] * nc + ip] += lw * rv * c;
                }
            }
            for vp in &cache.vp {
                let (c0, c1, p, k_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let Some(xs) = x_intact.get(&(c0, c1, p)) else { continue };
                let (pf, jd, jk_o) = (p as f64, js[d_orb], js[k_orb]);
                let dp = pos[d_orb];
                let vw = intact_mult(c0, c1) * vp.w;
                for &(xk, i_orb, jh, xi, xw) in xs {
                    if xk != k_orb {
                        continue;
                    }
                    let lrv = lr_di[dp * nc + pos[i_orb]];
                    if lrv == 0.0 {
                        continue;
                    }
                    let c = ang.f6(pf, jk_o, js[i_orb], kf, jd, jh as f64);
                    result[xi] += vw * lrv * c * xw;
                }
            }
        }
        _ => unreachable!(),
    }

    // 3B: split `(c0,c1)=(v,e)`, `(e,f)` in `X_2`, `(k,i)` in `X_2`, `sp=f` in `L`.
    // Parity-split BLAS factorization over `d` and `(e, k), (f, i)`.
    // Note: `x` is integer (`0..=j2_max`, `x2 = 2*x`), `y` is half-integer (`y2 = 2*y_idx + 1`).
    let par = &cache.orb_par;
    let r_par = par[r_rows[0].p] as usize;
    let x_par =
        (par[x_rows[0].a] ^ par[x_rows[0].b] ^ par[x_rows[0].i] ^ par[x_rows[0].j]) as usize;
    let l_par = (par[l_rows[0].a] ^ par[l_rows[0].b] ^ par[l_rows[0].i]) as usize;
    if l_par != (x_par ^ r_par) {
        return;
    }
    let j2_max = cache.j2_max;
    let x_len = j2_max + 1;
    let y2_max = j2_max + 2 * k_val;
    let y_len = y2_max.div_ceil(2);
    let nv_p = cache.nv_p;
    let v_par_slot = &cache.v_par_slot;
    let vc_len = cache.vc_len;
    let vc_slot = &cache.vc_slot;

    let build_g_mats = |ang: &mut AngCache| -> Vec<Option<Mat<f64>>> {
        let mut g_mats: Vec<Option<Mat<f64>>> = (0..x_len * 2).map(|_| None).collect();
        for vp in &cache.vp {
            let (c0, c1, p, k_orb, d_orb) =
                (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
            let (pf, jk_o, jd) = (p as f64, js[k_orb], js[d_orb]);
            let kp = pos[k_orb];
            let p_k = par[k_orb] as usize;
            let d_col = v_par_slot[pos[d_orb]];
            let legs = pair_legs(c0, c1, p, vp.w, js);
            let cnt = pair_leg_count(c0, c1);
            for &(v_orb, e_orb, vw) in &legs[..cnt] {
                let rv = r1_vec[pos[v_orb]];
                if rv == 0.0 {
                    continue;
                }
                let je = js[e_orb];
                let p_ek = (par[e_orb] as usize) ^ p_k;
                let ek_row = vc_slot[pos[e_orb] * nc + kp];
                let x_lo = (je - jk_o).abs().max((jk - jd).abs()).round() as usize;
                let x_hi = (je + jk_o).min(jk + jd).round() as usize;
                let p_d = p_ek ^ r_par;
                for x in x_lo..=x_hi.min(j2_max) {
                    let c = ang.f6(jk, je, jk_o, jd, pf, x as f64);
                    if c != 0.0 {
                        let gm = g_mats[x * 2 + p_ek]
                            .get_or_insert_with(|| Mat::zeros(vc_len[p_ek], nv_p[p_d]));
                        gm[(ek_row, d_col)] += vw * rv * c;
                    }
                }
            }
        }
        g_mats
    };

    let build_l_mats = |ang: &mut AngCache, g_active: Option<&[bool]>| -> Vec<Option<Mat<f64>>> {
        let mut l_mats: Vec<Option<Mat<f64>>> = (0..x_len * y_len * 2).map(|_| None).collect();
        for l in &l_rows {
            let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
            let cnt = pair_leg_count(l.a, l.b);
            let (jl, ji) = (l.jp as f64, js[l.i]);
            let ip = pos[l.i];
            let p_i = par[l.i] as usize;
            let y2_lo = ((ji - kf).abs().max((jk - jl).abs()) * 2.0).round() as usize;
            let y2_hi = ((ji + kf).min(jk + jl) * 2.0).round() as usize;
            debug_assert!(y2_lo % 2 == 1);
            for &(d_orb, f_orb, lw) in &legs[..cnt] {
                let (jd, jf) = (js[d_orb], js[f_orb]);
                let p_d = par[d_orb] as usize;
                let p_ek = p_d ^ r_par;
                let p_fi = p_ek ^ x_par;
                debug_assert_eq!(p_fi, (par[f_orb] as usize) ^ p_i);
                let d_row = v_par_slot[pos[d_orb]];
                let fi_col = vc_slot[pos[f_orb] * nc + ip];
                for y2 in (y2_lo..=y2_hi.min(y2_max)).step_by(2) {
                    let y_idx = y2 / 2;
                    let yf = 0.5 * y2 as f64;
                    let c1 = phase(jk + kf - jb) * ang.f6(jk, yf, ji, jb, jl, kf);
                    if c1 == 0.0 {
                        continue;
                    }
                    let x_lo = (jk - jd).abs().max((jf - yf).abs()).round() as usize;
                    let x_hi = (jk + jd).min(jf + yf).round() as usize;
                    for x in x_lo..=x_hi.min(j2_max) {
                        if g_active.is_some_and(|a| !a[x * 2 + p_ek]) {
                            continue;
                        }
                        let c2 = ang.f6(jk, x as f64, jf, jl, jd, yf);
                        if c2 != 0.0 {
                            let lm = l_mats[(x * y_len + y_idx) * 2 + p_ek]
                                .get_or_insert_with(|| Mat::zeros(nv_p[p_d], vc_len[p_fi]));
                            lm[(d_row, fi_col)] += lw * c1 * c2;
                        }
                    }
                }
            }
        }
        l_mats
    };

    let mut cx_cache: HashMap<u64, f64> = HashMap::default();
    let cx_val = |cache: &mut HashMap<u64, f64>,
                  ang: &mut AngCache,
                  je: f64,
                  jk_o: f64,
                  jf: f64,
                  ji: f64,
                  jp: usize,
                  jh: usize,
                  x: usize,
                  y2: usize|
     -> f64 {
        let key = u64::from_ne_bytes([
            j2_u8(je),
            j2_u8(jk_o),
            j2_u8(jf),
            j2_u8(ji),
            jp as u8,
            jh as u8,
            x as u8,
            y2 as u8,
        ]);
        *cache.entry(key).or_insert_with(|| {
            let (xf, yf, jpf, jhf) = (x as f64, 0.5 * y2 as f64, jp as f64, jh as f64);
            -phase(je + jk_o - xf)
                * phase(jk_o + jpf - yf)
                * ang.f6(jk_o, je, jf, yf, xf, jpf)
                * ang.f6(jpf, jk_o, ji, kf, yf, jhf)
        })
    };

    match out {
        FIELD => {
            let g_mats = build_g_mats(&mut ang);
            let g_active: Vec<bool> = g_mats.iter().map(Option::is_some).collect();
            if !g_active.iter().any(|&a| a) {
                return;
            }
            let l_mats = build_l_mats(&mut ang, Some(&g_active));
            let mut m_mats: Vec<Option<Mat<f64>>> = (0..x_len * y_len * 2).map(|_| None).collect();
            let mut any_m = false;
            for x in 0..x_len {
                for y_idx in 0..y_len {
                    for p_ek in 0..2 {
                        let idx = (x * y_len + y_idx) * 2 + p_ek;
                        if let (Some(gm), Some(lm)) =
                            (g_mats[x * 2 + p_ek].as_ref(), l_mats[idx].as_ref())
                        {
                            m_mats[idx] = Some(matmul(gm, lm));
                            any_m = true;
                        }
                    }
                }
            }
            drop(g_mats);
            drop(l_mats);
            if !any_m {
                return;
            }
            for x_row in &x_rows {
                let plegs = pair_legs(x_row.a, x_row.b, x_row.jp, x_row.w, js);
                let pcnt = pair_leg_count(x_row.a, x_row.b);
                let hlegs = pair_legs(x_row.i, x_row.j, x_row.jh, 1.0, js);
                let hcnt = pair_leg_count(x_row.i, x_row.j);
                let jpf = x_row.jp as f64;
                let mut acc = 0.0;
                for &(e_orb, f_orb, pw) in &plegs[..pcnt] {
                    let (je, jf) = (js[e_orb], js[f_orb]);
                    let (ep, fp) = (pos[e_orb], pos[f_orb]);
                    let (pe, pf_par) = (par[e_orb] as usize, par[f_orb] as usize);
                    for &(k_orb, i_orb, hw) in &hlegs[..hcnt] {
                        let (jk_o, ji) = (js[k_orb], js[i_orb]);
                        let p_ek = pe ^ (par[k_orb] as usize);
                        let ek_row = vc_slot[ep * nc + pos[k_orb]];
                        let fi_col = vc_slot[fp * nc + pos[i_orb]];
                        debug_assert_eq!(p_ek ^ x_par, pf_par ^ (par[i_orb] as usize));
                        let x_lo = (je - jk_o).abs().round() as usize;
                        let x_hi = (je + jk_o).round() as usize;
                        let y2_base_lo =
                            ((ji - kf).abs().max((jk_o - jpf).abs()) * 2.0).round() as usize;
                        let y2_base_hi = ((ji + kf).min(jk_o + jpf) * 2.0).round() as usize;
                        debug_assert!(y2_base_lo % 2 == 1);
                        let xw = pw * hw;
                        for x in x_lo..=x_hi.min(j2_max) {
                            let xf = x as f64;
                            let y2_lo = y2_base_lo.max(((jf - xf).abs() * 2.0).round() as usize);
                            let y2_hi = y2_base_hi.min(((jf + xf) * 2.0).round() as usize);
                            for y2 in (y2_lo..=y2_hi.min(y2_max)).step_by(2) {
                                let y_idx = y2 / 2;
                                let Some(mm) = &m_mats[(x * y_len + y_idx) * 2 + p_ek] else {
                                    continue;
                                };
                                let mv = mm[(ek_row, fi_col)];
                                if mv != 0.0 {
                                    let cx = cx_val(
                                        &mut cx_cache,
                                        &mut ang,
                                        je,
                                        jk_o,
                                        jf,
                                        ji,
                                        x_row.jp,
                                        x_row.jh,
                                        x,
                                        y2,
                                    );
                                    acc += xw * mv * cx;
                                }
                            }
                        }
                    }
                }
                result[x_row.index] += acc;
            }
        }
        LEFT => {
            let g_mats = build_g_mats(&mut ang);
            let g_active: Vec<bool> = g_mats.iter().map(Option::is_some).collect();
            if !g_active.iter().any(|&a| a) {
                return;
            }
            let owned_x_mats: Option<Vec<Option<Mat<f64>>>>;
            let x_mats: &[Option<Mat<f64>>] = match vp2_cache
                .map(|cell| cell.get_or_init(|| Vp2XCache::build(cache, field_rows, k_val)))
                .filter(|c| c.matches(cache.id, k_val, x_par))
            {
                Some(cached) => {
                    owned_x_mats = None;
                    &cached.x_mats
                }
                None => {
                    let mut built: Vec<Option<Mat<f64>>> =
                        (0..x_len * y_len * 2).map(|_| None).collect();
                    let mut any_x = false;
                    for x_row in &x_rows {
                        let plegs = pair_legs(x_row.a, x_row.b, x_row.jp, x_row.w, js);
                        let pcnt = pair_leg_count(x_row.a, x_row.b);
                        let hlegs = pair_legs(x_row.i, x_row.j, x_row.jh, 1.0, js);
                        let hcnt = pair_leg_count(x_row.i, x_row.j);
                        let jpf = x_row.jp as f64;
                        for &(e_orb, f_orb, pw) in &plegs[..pcnt] {
                            let (je, jf) = (js[e_orb], js[f_orb]);
                            let (ep, fp) = (pos[e_orb], pos[f_orb]);
                            let pe = par[e_orb] as usize;
                            for &(k_orb, i_orb, hw) in &hlegs[..hcnt] {
                                let (jk_o, ji) = (js[k_orb], js[i_orb]);
                                let p_ek = pe ^ (par[k_orb] as usize);
                                let p_fi = p_ek ^ x_par;
                                let ek_row = vc_slot[ep * nc + pos[k_orb]];
                                let fi_col = vc_slot[fp * nc + pos[i_orb]];
                                let x_lo = (je - jk_o).abs().round() as usize;
                                let x_hi = (je + jk_o).round() as usize;
                                let y2_base_lo = ((ji - kf).abs().max((jk_o - jpf).abs()) * 2.0)
                                    .round()
                                    as usize;
                                let y2_base_hi = ((ji + kf).min(jk_o + jpf) * 2.0).round() as usize;
                                let xw = pw * hw;
                                for x in x_lo..=x_hi.min(j2_max) {
                                    if !g_active[x * 2 + p_ek] {
                                        continue;
                                    }
                                    let xf = x as f64;
                                    let y2_lo =
                                        y2_base_lo.max(((jf - xf).abs() * 2.0).round() as usize);
                                    let y2_hi = y2_base_hi.min(((jf + xf) * 2.0).round() as usize);
                                    for y2 in (y2_lo..=y2_hi.min(y2_max)).step_by(2) {
                                        let cx = cx_val(
                                            &mut cx_cache,
                                            &mut ang,
                                            je,
                                            jk_o,
                                            jf,
                                            ji,
                                            x_row.jp,
                                            x_row.jh,
                                            x,
                                            y2,
                                        );
                                        if cx != 0.0 {
                                            let y_idx = y2 / 2;
                                            let xm = built[(x * y_len + y_idx) * 2 + p_ek]
                                                .get_or_insert_with(|| {
                                                    Mat::zeros(vc_len[p_ek], vc_len[p_fi])
                                                });
                                            xm[(ek_row, fi_col)] += xw * cx;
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
                    owned_x_mats = Some(built);
                    owned_x_mats.as_deref().unwrap()
                }
            };
            let mut m_left: Vec<Option<Mat<f64>>> = (0..x_len * y_len * 2).map(|_| None).collect();
            for x in 0..x_len {
                for y_idx in 0..y_len {
                    for p_ek in 0..2 {
                        let idx = (x * y_len + y_idx) * 2 + p_ek;
                        if let (Some(gm), Some(xm)) =
                            (g_mats[x * 2 + p_ek].as_ref(), x_mats[idx].as_ref())
                        {
                            m_left[idx] = Some(matmul_tr_a(gm, xm));
                        }
                    }
                }
            }
            drop(g_mats);
            drop(owned_x_mats);
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let (jl, ji) = (l.jp as f64, js[l.i]);
                let ip = pos[l.i];
                let y2_lo = ((ji - kf).abs().max((jk - jl).abs()) * 2.0).round() as usize;
                let y2_hi = ((ji + kf).min(jk + jl) * 2.0).round() as usize;
                let mut acc = 0.0;
                for &(d_orb, f_orb, lw) in &legs[..cnt] {
                    let (jd, jf) = (js[d_orb], js[f_orb]);
                    let p_ek = (par[d_orb] as usize) ^ r_par;
                    let d_row = v_par_slot[pos[d_orb]];
                    let fi_col = vc_slot[pos[f_orb] * nc + ip];
                    for y2 in (y2_lo..=y2_hi.min(y2_max)).step_by(2) {
                        let y_idx = y2 / 2;
                        let yf = 0.5 * y2 as f64;
                        let c1 = phase(jk + kf - jb) * ang.f6(jk, yf, ji, jb, jl, kf);
                        if c1 == 0.0 {
                            continue;
                        }
                        let x_lo = (jk - jd).abs().max((jf - yf).abs()).round() as usize;
                        let x_hi = (jk + jd).min(jf + yf).round() as usize;
                        for x in x_lo..=x_hi.min(j2_max) {
                            let Some(ml) = &m_left[(x * y_len + y_idx) * 2 + p_ek] else {
                                continue;
                            };
                            let mv = ml[(d_row, fi_col)];
                            if mv != 0.0 {
                                let c2 = ang.f6(jk, x as f64, jf, jl, jd, yf);
                                acc += lw * c1 * c2 * mv;
                            }
                        }
                    }
                }
                result[l.index] += acc;
            }
        }
        RIGHT => {
            let l_mats = build_l_mats(&mut ang, None);
            if !l_mats.iter().any(Option::is_some) {
                return;
            }
            let mut x_mats: Vec<Option<Mat<f64>>> = (0..x_len * y_len * 2).map(|_| None).collect();
            let mut any_x = false;
            for x_row in &x_rows {
                let plegs = pair_legs(x_row.a, x_row.b, x_row.jp, x_row.w, js);
                let pcnt = pair_leg_count(x_row.a, x_row.b);
                let hlegs = pair_legs(x_row.i, x_row.j, x_row.jh, 1.0, js);
                let hcnt = pair_leg_count(x_row.i, x_row.j);
                let jpf = x_row.jp as f64;
                for &(e_orb, f_orb, pw) in &plegs[..pcnt] {
                    let (je, jf) = (js[e_orb], js[f_orb]);
                    let (ep, fp) = (pos[e_orb], pos[f_orb]);
                    let pe = par[e_orb] as usize;
                    for &(k_orb, i_orb, hw) in &hlegs[..hcnt] {
                        let (jk_o, ji) = (js[k_orb], js[i_orb]);
                        let p_ek = pe ^ (par[k_orb] as usize);
                        let p_fi = p_ek ^ x_par;
                        let ek_row = vc_slot[ep * nc + pos[k_orb]];
                        let fi_col = vc_slot[fp * nc + pos[i_orb]];
                        let x_lo = (je - jk_o).abs().round() as usize;
                        let x_hi = (je + jk_o).round() as usize;
                        let y2_base_lo =
                            ((ji - kf).abs().max((jk_o - jpf).abs()) * 2.0).round() as usize;
                        let y2_base_hi = ((ji + kf).min(jk_o + jpf) * 2.0).round() as usize;
                        let xw = pw * hw;
                        for x in x_lo..=x_hi.min(j2_max) {
                            let xf = x as f64;
                            let y2_lo = y2_base_lo.max(((jf - xf).abs() * 2.0).round() as usize);
                            let y2_hi = y2_base_hi.min(((jf + xf) * 2.0).round() as usize);
                            for y2 in (y2_lo..=y2_hi.min(y2_max)).step_by(2) {
                                let y_idx = y2 / 2;
                                let idx = (x * y_len + y_idx) * 2 + p_ek;
                                if l_mats[idx].is_none() {
                                    continue;
                                }
                                let cx = cx_val(
                                    &mut cx_cache,
                                    &mut ang,
                                    je,
                                    jk_o,
                                    jf,
                                    ji,
                                    x_row.jp,
                                    x_row.jh,
                                    x,
                                    y2,
                                );
                                if cx != 0.0 {
                                    let xm = x_mats[idx].get_or_insert_with(|| {
                                        Mat::zeros(vc_len[p_ek], vc_len[p_fi])
                                    });
                                    xm[(ek_row, fi_col)] += xw * cx;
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
            let mut w_ek: Vec<Option<Mat<f64>>> = (0..x_len * 2).map(|_| None).collect();
            for x in 0..x_len {
                for y_idx in 0..y_len {
                    for p_ek in 0..2 {
                        let idx = (x * y_len + y_idx) * 2 + p_ek;
                        if let (Some(xm), Some(lm)) = (x_mats[idx].take(), l_mats[idx].as_ref()) {
                            let p_d = p_ek ^ r_par;
                            let dst = w_ek[x * 2 + p_ek]
                                .get_or_insert_with(|| Mat::zeros(vc_len[p_ek], nv_p[p_d]));
                            matmul_tr_b_add(dst, 1.0, &xm, lm);
                        }
                    }
                }
            }
            drop(x_mats);
            drop(l_mats);
            for vp in &cache.vp {
                let (c0, c1, p, k_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let (pf, jk_o, jd) = (p as f64, js[k_orb], js[d_orb]);
                let kp = pos[k_orb];
                let p_k = par[k_orb] as usize;
                let d_col = v_par_slot[pos[d_orb]];
                let legs = pair_legs(c0, c1, p, vp.w, js);
                let cnt = pair_leg_count(c0, c1);
                for &(v_orb, e_orb, vw) in &legs[..cnt] {
                    let ri = r1_idx[pos[v_orb]];
                    if ri == usize::MAX {
                        continue;
                    }
                    let je = js[e_orb];
                    let p_ek = (par[e_orb] as usize) ^ p_k;
                    let ek_row = vc_slot[pos[e_orb] * nc + kp];
                    let x_lo = (je - jk_o).abs().max((jk - jd).abs()).round() as usize;
                    let x_hi = (je + jk_o).min(jk + jd).round() as usize;
                    let mut acc = 0.0;
                    for x in x_lo..=x_hi.min(j2_max) {
                        let Some(wm) = &w_ek[x * 2 + p_ek] else { continue };
                        let wv = wm[(ek_row, d_col)];
                        if wv != 0.0 {
                            acc += vw * ang.f6(jk, je, jk_o, jd, pf, x as f64) * wv;
                        }
                    }
                    result[ri] += acc;
                }
            }
        }
        _ => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Case 4: `Replace(2)` (`V_h`) with `(X_2, R_1)`
// Bra: `((a, b)_JL, ((m, n)_p, c)_ji)_Jb`
// Ket: `(((e, f)_Jp, (m, n)_Jh)_K, v)_Jb`
// ---------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn apply_vh_x2_r1(
    cache: &MixedCache,
    left_rows: &[Row],
    field_rows: &[Row],
    right_rows: &[Row],
    k_val: usize,
    out: usize,
    result: &mut [f64],
) {
    let js = &cache.orb_j;
    let nv = cache.nv;
    let pos = &cache.orb_pos;
    let kf = k_val as f64;
    let l_rows = unpack_ea(left_rows);
    let x_rows = unpack_doubles(field_rows);
    let r_rows = unpack_orbs(right_rows);
    let jb = ea_j_tot(left_rows);
    let jk = r_rows.first().map(|r| js[r.p]).unwrap_or(0.0);
    let mut ang = AngCache::default();

    let mut r1_vec = vec![0.0_f64; nv];
    let mut r1_idx = vec![usize::MAX; nv];
    for r in &r_rows {
        let rp = pos[r.p];
        r1_vec[rp] = r.w;
        r1_idx[rp] = r.index;
    }

    // Index `V_h` intact `(m, n, p)` -> `Vec<(c, i, w)>`.
    let mut vh_by_mn: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> = HashMap::default();
    for vh in &cache.vh {
        vh_by_mn.entry((vh.a as usize, vh.b as usize, vh.p as usize)).or_default().push((
            vh.k as usize,
            vh.d as usize,
            vh.w,
        ));
    }

    // 4A: intact `(k0,k1)=(m,n)`, `p=Jh`, `c=v`, intact `(a,b)=(e,f)`, `JL=Jp`.
    let mut l_intact: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> = HashMap::default();
    for l in &l_rows {
        l_intact.entry((l.a, l.b, l.jp)).or_default().push((l.i, l.index, l.w));
    }
    for x in &x_rows {
        let Some(vhs) = vh_by_mn.get(&(x.i, x.j, x.jh)) else { continue };
        let Some(ls) = l_intact.get(&(x.a, x.b, x.jp)) else { continue };
        let mult = intact_mult(x.a, x.b) * intact_mult(x.i, x.j);
        let (jpf, jhf) = (x.jp as f64, x.jh as f64);
        for &(i_orb, li, lw) in ls {
            let c = ang.f6(jpf, jhf, jk, jb, kf, js[i_orb]);
            if c == 0.0 {
                continue;
            }
            for &(v_orb, vi_orb, vw) in vhs {
                if vi_orb != i_orb {
                    continue;
                }
                let vp = pos[v_orb];
                let rv = r1_vec[vp];
                if out != RIGHT && rv == 0.0 {
                    continue;
                }
                if out == RIGHT && r1_idx[vp] == usize::MAX {
                    continue;
                }
                let base = mult * vw * c;
                match out {
                    LEFT => result[li] += base * lw * x.w * rv,
                    FIELD => result[x.index] += base * lw * x.w * rv,
                    RIGHT => result[r1_idx[vp]] += base * lw * x.w,
                    _ => unreachable!(),
                }
            }
        }
    }

    // 4B: intact `(k0,k1)=(m,n)`, `p=Jh`, `c=e` (leg of `X_2`), `(a,b)=(v,f)` (leg of `L_2`).
    match out {
        LEFT | RIGHT => {
            let mut m_if: HashMap<(usize, usize), f64> = HashMap::default();
            for x in &x_rows {
                let Some(vhs) = vh_by_mn.get(&(x.i, x.j, x.jh)) else { continue };
                let mh = intact_mult(x.i, x.j);
                let (jpf, jhf) = (x.jp as f64, x.jh as f64);
                let legs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let cnt = pair_leg_count(x.a, x.b);
                for &(e_orb, f_orb, xw) in &legs[..cnt] {
                    let (je, jf) = (js[e_orb], js[f_orb]);
                    for &(c_orb, i_orb, vw) in vhs {
                        if c_orb != e_orb {
                            continue;
                        }
                        let ji = js[i_orb];
                        let c = -phase(je + jf - jpf)
                            * phase(je + jhf - ji)
                            * ang.f6(jf, je, jhf, kf, jpf, ji);
                        if c != 0.0 {
                            *m_if.entry((i_orb, f_orb)).or_insert(0.0) += mh * vw * xw * c;
                        }
                    }
                }
            }
            if !m_if.is_empty() {
                for l in &l_rows {
                    let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let cnt = pair_leg_count(l.a, l.b);
                    let (jl, ji) = (l.jp as f64, js[l.i]);
                    for &(v_orb, f_orb, lw) in &legs[..cnt] {
                        let vp = pos[v_orb];
                        let rv = r1_vec[vp];
                        if out == LEFT && rv == 0.0 {
                            continue;
                        }
                        if out == RIGHT && r1_idx[vp] == usize::MAX {
                            continue;
                        }
                        let Some(&mv) = m_if.get(&(l.i, f_orb)) else { continue };
                        let c = phase(kf + jk - jb) * ang.f6(jk, js[f_orb], ji, jb, jl, kf);
                        if out == LEFT {
                            result[l.index] += lw * rv * mv * c;
                        } else {
                            result[r1_idx[vp]] += lw * mv * c;
                        }
                    }
                }
            }
        }
        FIELD => {
            let mut lr_if: HashMap<(usize, usize), f64> = HashMap::default();
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let (jl, ji) = (l.jp as f64, js[l.i]);
                for &(v_orb, f_orb, lw) in &legs[..cnt] {
                    let rv = r1_vec[pos[v_orb]];
                    if rv == 0.0 {
                        continue;
                    }
                    let c = phase(kf + jk - jb) * ang.f6(jk, js[f_orb], ji, jb, jl, kf);
                    *lr_if.entry((l.i, f_orb)).or_insert(0.0) += lw * rv * c;
                }
            }
            for x in &x_rows {
                let Some(vhs) = vh_by_mn.get(&(x.i, x.j, x.jh)) else { continue };
                let mh = intact_mult(x.i, x.j);
                let (jpf, jhf) = (x.jp as f64, x.jh as f64);
                let legs = pair_legs(x.a, x.b, x.jp, x.w, js);
                let cnt = pair_leg_count(x.a, x.b);
                let mut acc = 0.0;
                for &(e_orb, f_orb, xw) in &legs[..cnt] {
                    let (je, jf) = (js[e_orb], js[f_orb]);
                    for &(c_orb, i_orb, vw) in vhs {
                        if c_orb != e_orb {
                            continue;
                        }
                        let Some(&lrv) = lr_if.get(&(i_orb, f_orb)) else { continue };
                        let ji = js[i_orb];
                        let c = -phase(je + jf - jpf)
                            * phase(je + jhf - ji)
                            * ang.f6(jf, je, jhf, kf, jpf, ji);
                        acc += mh * vw * xw * lrv * c;
                    }
                }
                result[x.index] += acc;
            }
        }
        _ => unreachable!(),
    }
}
