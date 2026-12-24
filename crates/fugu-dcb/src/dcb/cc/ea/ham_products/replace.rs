//! Factored `J`-coupled contractions for the six `Replace(0, 1, 2)` mixed-vertex
//! diagrams in `EaHProduct::vector`.
//!
//! Replaces unfactored `panels::contract_groups` Cartesian products over `self.h.mixed`
//! with exact binary contractions across all three open orientations (`LEFT`, `RIGHT`,
//! `FIELD`) and all tensor ranks `K`.

#![allow(clippy::type_complexity)]

use std::collections::HashMap;

use super::{Row, FIELD, LEFT, RIGHT};
use crate::angular::{hat, wigner6j, wigner9j};
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::{pair_norm, phase};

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

/// Precomputed nonzero `V_p` (`vv-o -> v`) and `V_h` (`oo-v -> o`) tables stored once on `EaHRows`.
pub(super) struct MixedCache {
    nv: usize,
    nc: usize,
    orb_pos: Vec<usize>,
    orb_j: Vec<f64>,
    virt_orbs: Vec<usize>,
    core_orbs: Vec<usize>,
    vp: Vec<MixedEntry>,
    vh: Vec<MixedEntry>,
}

impl MixedCache {
    pub(super) fn new(h: &RadialHBar<'_>) -> Self {
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let orb_pos = h.pos.clone();
        let orb_j: Vec<f64> = cs.orbs.iter().map(|o| o.j).collect();
        let virt_orbs = cs.virt_indices.clone();
        let core_orbs = cs.core_indices.clone();

        let build = |hole: bool| -> Vec<MixedEntry> {
            let (same, other) = if hole {
                (&cs.core_indices, &cs.virt_indices)
            } else {
                (&cs.virt_indices, &cs.core_indices)
            };
            let mut out = Vec::new();
            for &d in same {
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
        Self { nv, nc, orb_pos, orb_j, virt_orbs, core_orbs, vp: build(false), vh: build(true) }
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
) -> Vec<f64> {
    let mut result = vec![0.0_f64; len];
    if left_rows.is_empty() || field_rows.is_empty() || right_rows.is_empty() || len == 0 {
        return result;
    }
    if field_order == 0 {
        apply_vp_x1_r2(cache, left_rows, field_rows, right_rows, k_val, out, &mut result);
    } else {
        apply_vp_x2_r1(cache, left_rows, field_rows, right_rows, k_val, out, &mut result);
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

    let mut r_intact: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::new();
    let mut r_split_by_a: Vec<Vec<(usize, usize, usize, f64)>> = vec![Vec::new(); nv];
    let mut r_split_by_an: HashMap<(usize, usize), Vec<(usize, usize, f64)>> = HashMap::new();
    for r in &r_rows {
        r_intact.entry((r.a, r.b, r.jp)).or_default().push((r.i, r.w));
        let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
        let cnt = pair_leg_count(r.a, r.b);
        for &(ap, bp, rw) in &legs[..cnt] {
            r_split_by_a[pos[ap]].push((bp, r.i, r.jp, rw));
            r_split_by_an.entry((ap, r.i)).or_default().push((bp, r.jp, rw));
        }
    }

    let mut l_by_db: HashMap<(usize, usize), Vec<(usize, usize, f64)>> = HashMap::new();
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
            let mut r_idx: HashMap<(usize, usize, usize, usize), (usize, f64)> = HashMap::new();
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
            let mut t_dmn: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::new();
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
                let mut t_by_dn: HashMap<(usize, usize), Vec<(usize, usize, f64)>> = HashMap::new();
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
            let mut u_dmnr: HashMap<(usize, usize, usize, usize), f64> = HashMap::new();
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
                    HashMap::new();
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
                        let (jd, jbp) = (js[d_orb], js[bp_orb]);
                        let dp = pos[d_orb];
                        for (ap_pos, &ap_orb) in cache.virt_orbs.iter().enumerate() {
                            let wv = w_da[dp * nv + ap_pos];
                            if wv == 0.0 {
                                continue;
                            }
                            let Some(rs) = r_split_by_an.get(&(ap_orb, n_orb)) else { continue };
                            let jap = js[ap_orb];
                            for &(rb, jr, rw) in rs {
                                if rb != bp_orb {
                                    continue;
                                }
                                let jrf = jr as f64;
                                let c = ang.f6(kf, jap, jbp, jl, jd, jrf)
                                    * ang.f6(kf, jrf, jn, jb, jl, jk);
                                acc += lw * wv * rw * c;
                            }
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
                    let (jd, jbp) = (js[d_orb], js[bp_orb]);
                    let dp = pos[d_orb];
                    for (ap_pos, &ap_orb) in cache.virt_orbs.iter().enumerate() {
                        let Some(rs) = r_split_by_an.get(&(ap_orb, n_orb)) else { continue };
                        let jap = js[ap_orb];
                        let mut s = 0.0;
                        for &(rb, jr, rw) in rs {
                            if rb != bp_orb {
                                continue;
                            }
                            let jrf = jr as f64;
                            s += rw
                                * ang.f6(kf, jap, jbp, jl, jd, jrf)
                                * ang.f6(kf, jrf, jn, jb, jl, jk);
                        }
                        lr_da[dp * nv + ap_pos] += lw * s;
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
    match out {
        LEFT | FIELD => {
            // `r_ex[(ap, n)] -> Vec<(bp, x, rw_ang)>`
            let mut r_ex: HashMap<(usize, usize), Vec<(usize, usize, f64)>> = HashMap::new();
            for r in &r_rows {
                let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
                let cnt = pair_leg_count(r.a, r.b);
                let jr = r.jp as f64;
                let jn = js[r.i];
                for &(ap_orb, bp_orb, rw) in &legs[..cnt] {
                    let (jap, jbp) = (js[ap_orb], js[bp_orb]);
                    let x_lo = (jap - jn).abs().round() as usize;
                    let x_hi = (jap + jn).round() as usize;
                    let e = r_ex.entry((ap_orb, r.i)).or_default();
                    for x in x_lo..=x_hi {
                        let xf = x as f64;
                        let c = -phase(jap + jbp - jr)
                            * phase(jbp + xf - jk)
                            * ang.f6(jbp, jap, jn, jk, jr, xf);
                        if c != 0.0 {
                            if let Some((_, _, sum)) =
                                e.iter_mut().find(|(b, xx, _)| *b == bp_orb && *xx == x)
                            {
                                *sum += rw * c;
                            } else {
                                e.push((bp_orb, x, rw * c));
                            }
                        }
                    }
                }
            }
            let mut m_ex: HashMap<(usize, usize), HashMap<(usize, usize), f64>> = HashMap::new();
            for vp in &cache.vp {
                let (c0, c1, p, n_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let (pf, jd, jn) = (p as f64, js[d_orb], js[n_orb]);
                let legs = pair_legs(c0, c1, p, vp.w, js);
                let cnt = pair_leg_count(c0, c1);
                for &(e_orb, ap_orb, vw) in &legs[..cnt] {
                    let Some(rs) = r_ex.get(&(ap_orb, n_orb)) else { continue };
                    let (je, jap) = (js[e_orb], js[ap_orb]);
                    for &(bp_orb, x, rv) in rs {
                        let c = ang.f6(je, jap, jn, jd, pf, x as f64);
                        if c != 0.0 {
                            *m_ex
                                .entry((d_orb, bp_orb))
                                .or_default()
                                .entry((e_orb, x))
                                .or_insert(0.0) += vw * rv * c;
                        }
                    }
                }
            }
            if !m_ex.is_empty() {
                for l in &l_rows {
                    let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let cnt = pair_leg_count(l.a, l.b);
                    let jl = l.jp as f64;
                    let m_orb = l.i;
                    let jm = js[m_orb];
                    let mp = pos[m_orb];
                    for &(d_orb, bp_orb, lw) in &legs[..cnt] {
                        let Some(ex_map) = m_ex.get(&(d_orb, bp_orb)) else { continue };
                        let (jd, jbp) = (js[d_orb], js[bp_orb]);
                        for (&(e_orb, x), &mv) in ex_map {
                            let slot = pos[e_orb] * nc + mp;
                            let xv = x1_mat[slot];
                            if xv == 0.0 {
                                continue;
                            }
                            let je = js[e_orb];
                            let c = -phase(je + jk - jl)
                                * phase(jk + kf - jb)
                                * ang.f6(je, x as f64, jbp, jl, jd, jk)
                                * ang.f6(jk, je, jm, jb, jl, kf);
                            if out == LEFT {
                                result[l.index] += lw * xv * mv * c;
                            } else {
                                result[x1_idx[slot]] += lw * mv * c;
                            }
                        }
                    }
                }
            }
        }
        RIGHT => {
            let mut lx_ex: HashMap<(usize, usize), HashMap<(usize, usize), f64>> = HashMap::new(); // (d, e) -> (bp, x)
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                let jl = l.jp as f64;
                let m_orb = l.i;
                let jm = js[m_orb];
                let mp = pos[m_orb];
                for &(d_orb, bp_orb, lw) in &legs[..cnt] {
                    let (jd, jbp) = (js[d_orb], js[bp_orb]);
                    for &e_orb in &cache.virt_orbs {
                        let xv = x1_mat[pos[e_orb] * nc + mp];
                        if xv == 0.0 {
                            continue;
                        }
                        let je = js[e_orb];
                        let x_lo = (je - jd).abs().max((jbp - jk).abs()).round() as usize;
                        let x_hi = (je + jd).min(jbp + jk).round() as usize;
                        let f_jb = -phase(je + jk - jl)
                            * phase(jk + kf - jb)
                            * ang.f6(jk, je, jm, jb, jl, kf);
                        if f_jb == 0.0 {
                            continue;
                        }
                        let e_map = lx_ex.entry((d_orb, e_orb)).or_default();
                        for x in x_lo..=x_hi {
                            let c = f_jb * ang.f6(je, x as f64, jbp, jl, jd, jk);
                            if c != 0.0 {
                                *e_map.entry((bp_orb, x)).or_insert(0.0) += lw * xv * c;
                            }
                        }
                    }
                }
            }
            if !lx_ex.is_empty() {
                let mut v_ex: HashMap<(usize, usize), HashMap<(usize, usize), f64>> =
                    HashMap::new(); // (ap, n) -> (bp, x)
                for vp in &cache.vp {
                    let (c0, c1, p, n_orb, d_orb) =
                        (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                    let (pf, jd, jn) = (p as f64, js[d_orb], js[n_orb]);
                    let legs = pair_legs(c0, c1, p, vp.w, js);
                    let cnt = pair_leg_count(c0, c1);
                    for &(e_orb, ap_orb, vw) in &legs[..cnt] {
                        let Some(bx_map) = lx_ex.get(&(d_orb, e_orb)) else { continue };
                        let (je, jap) = (js[e_orb], js[ap_orb]);
                        let dst = v_ex.entry((ap_orb, n_orb)).or_default();
                        for (&(bp_orb, x), &lxv) in bx_map {
                            let c = ang.f6(je, jap, jn, jd, pf, x as f64);
                            if c != 0.0 {
                                *dst.entry((bp_orb, x)).or_insert(0.0) += vw * lxv * c;
                            }
                        }
                    }
                }
                for r in &r_rows {
                    let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
                    let cnt = pair_leg_count(r.a, r.b);
                    let jr = r.jp as f64;
                    let jn = js[r.i];
                    let mut acc = 0.0;
                    for &(ap_orb, bp_orb, rw) in &legs[..cnt] {
                        let Some(bx_map) = v_ex.get(&(ap_orb, r.i)) else { continue };
                        let (jap, jbp) = (js[ap_orb], js[bp_orb]);
                        for (&(bb, x), &vv) in bx_map {
                            if bb != bp_orb {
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

    let mut r_intact: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::new();
    let mut l_intact: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> = HashMap::new();
    for r in &r_rows {
        r_intact.entry((r.a, r.b, r.jp)).or_default().push((r.i, r.w));
    }
    for l in &l_rows {
        l_intact.entry((l.a, l.b, l.jp)).or_default().push((l.i, l.index, l.w));
    }

    // 2A: intact `(a,b)=(a',b')`, `JL=JR`, `c=e`, `(k0,k1)=(m,n)` split.
    match out {
        LEFT | RIGHT => {
            let mut m_2a: HashMap<(usize, usize), f64> = HashMap::new(); // (i, n) -> summed over p? NO, f6(jl, jn, K, jb, jk, ji) has no p!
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
            let mut lr_2a: HashMap<(usize, usize), f64> = HashMap::new(); // (i, n)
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
    let mut r_split_by_an: HashMap<(usize, usize), Vec<(usize, usize, f64)>> = HashMap::new();
    for r in &r_rows {
        let legs = pair_legs(r.a, r.b, r.jp, r.w, js);
        let cnt = pair_leg_count(r.a, r.b);
        for &(ap, bp, rw) in &legs[..cnt] {
            r_split_by_an.entry((ap, r.i)).or_default().push((bp, r.jp, rw));
        }
    }
    match out {
        LEFT | FIELD => {
            let mut vr: HashMap<(usize, usize), HashMap<(usize, usize), f64>> = HashMap::new(); // (i, bp) -> (m, x)
            for vh in &cache.vh {
                let (k0, k1, p, ap_orb, i_orb) =
                    (vh.a as usize, vh.b as usize, vh.p as usize, vh.k as usize, vh.d as usize);
                let (pf, jap, ji) = (p as f64, js[ap_orb], js[i_orb]);
                let legs = pair_legs(k0, k1, p, vh.w, js);
                let cnt = pair_leg_count(k0, k1);
                for &(m_orb, n_orb, vw) in &legs[..cnt] {
                    let Some(rs) = r_split_by_an.get(&(ap_orb, n_orb)) else { continue };
                    let (jm, jn) = (js[m_orb], js[n_orb]);
                    let x_lo = (jap - jn).abs().round() as usize;
                    let x_hi = (jap + jn).round() as usize;
                    for &(bp_orb, jr, rw) in rs {
                        let (jbp, jrf) = (js[bp_orb], jr as f64);
                        for x in x_lo..=x_hi {
                            let xf = x as f64;
                            let c = ang.f6(jm, jn, jap, ji, pf, xf)
                                * phase(jap + jbp - jrf)
                                * phase(jap + jn - xf)
                                * ang.f6(jbp, jap, jn, jk, jrf, xf);
                            if c != 0.0 {
                                *vr.entry((i_orb, bp_orb))
                                    .or_default()
                                    .entry((m_orb, x))
                                    .or_insert(0.0) += vw * rw * c;
                            }
                        }
                    }
                }
            }
            if !vr.is_empty() {
                for l in &l_rows {
                    let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let cnt = pair_leg_count(l.a, l.b);
                    let (jl, ji) = (l.jp as f64, js[l.i]);
                    let h_pref = -hat(jl) * hat(ji) * hat(kf) * hat(jk);
                    for &(e_orb, bp_orb, lw) in &legs[..cnt] {
                        let Some(mx_map) = vr.get(&(l.i, bp_orb)) else { continue };
                        let (je, jbp) = (js[e_orb], js[bp_orb]);
                        let ep = pos[e_orb];
                        for (&(m_orb, x), &vrv) in mx_map {
                            let slot = ep * nc + pos[m_orb];
                            let xv = x1_mat[slot];
                            if xv == 0.0 {
                                continue;
                            }
                            let c =
                                h_pref * ang.w9(je, jbp, jl, js[m_orb], x as f64, ji, kf, jk, jb);
                            if out == LEFT {
                                result[l.index] += lw * xv * vrv * c;
                            } else {
                                result[x1_idx[slot]] += lw * vrv * c;
                            }
                        }
                    }
                }
            }
        }
        RIGHT => {
            let mut lx: HashMap<(usize, usize), HashMap<(usize, usize), f64>> = HashMap::new(); // (i, m) -> (bp, x)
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
                    HashMap::new(); // (ap, n) -> (bp, x)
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
        HashMap::new(); // (e, f, Jp) -> (k, i, Jh, x_idx, xw_leg)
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
    // Contract over `(e, k)`:
    //   `G_v(d, x; e, k) = sum_{v, p} R_1(v) * V_p_split(p, k, d, v, e) * f6(Jk, je, jk, jd, p, x)`
    //   `X_rec(f, i, x, y; e, k) = sum_{Jp, Jh} X_2_split(e, f, Jp; k, i, Jh) * (-phase(je+jk-x)*phase(jk+Jp-y)*f6(jk, je, jf, y, x, Jp)*f6(Jp, jk, ji, K, y, Jh))`
    //   `M_3b(d, f, i, x, y) = sum_{e, k} G_v * X_rec`
    //   `f_L = phase(Jk+K-Jb) * f6(Jk, y, ji, Jb, JL, K) * f6(Jk, x, jf, JL, jd, y)`
    // Note: `2*x` is odd (half-int `x`), `y` is int.
    let mut x_split_by_ek: HashMap<(usize, usize), Vec<(usize, usize, usize, usize, usize, f64)>> =
        HashMap::new(); // (e, k) -> (f, i, Jp, Jh, x_idx, xw_pf_ph)
    for x in &x_rows {
        let plegs = pair_legs(x.a, x.b, x.jp, x.w, js);
        let pcnt = pair_leg_count(x.a, x.b);
        let hlegs = pair_legs(x.i, x.j, x.jh, 1.0, js);
        let hcnt = pair_leg_count(x.i, x.j);
        for &(e_orb, f_orb, pw) in &plegs[..pcnt] {
            for &(k_orb, i_orb, hw) in &hlegs[..hcnt] {
                x_split_by_ek.entry((e_orb, k_orb)).or_default().push((
                    f_orb,
                    i_orb,
                    x.jp,
                    x.jh,
                    x.index,
                    pw * hw,
                ));
            }
        }
    }
    match out {
        LEFT | RIGHT => {
            // `g_by_ek[(e, k)] -> Vec<(d, x2, gw)>` (for LEFT); for RIGHT keep `v_orb` too!
            let mut g_ek: HashMap<(usize, usize), Vec<(usize, u8, usize, f64)>> = HashMap::new();
            for vp in &cache.vp {
                let (c0, c1, p, k_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let (pf, jk_o, jd) = (p as f64, js[k_orb], js[d_orb]);
                let legs = pair_legs(c0, c1, p, vp.w, js);
                let cnt = pair_leg_count(c0, c1);
                for &(v_orb, e_orb, vw) in &legs[..cnt] {
                    let rv = r1_vec[pos[v_orb]];
                    if rv == 0.0 && out == LEFT {
                        continue;
                    }
                    if r1_idx[pos[v_orb]] == usize::MAX {
                        continue;
                    }
                    if !x_split_by_ek.contains_key(&(e_orb, k_orb)) {
                        continue;
                    }
                    let je = js[e_orb];
                    let x2_lo = ((je - jk_o).abs() * 2.0).round() as usize;
                    let x2_hi = ((je + jk_o) * 2.0).round() as usize;
                    let dst = g_ek.entry((e_orb, k_orb)).or_default();
                    for x2 in (x2_lo..=x2_hi).step_by(2) {
                        let xf = 0.5 * x2 as f64;
                        let c = ang.f6(jk, je, jk_o, jd, pf, xf);
                        if c != 0.0 {
                            let val = if out == LEFT { vw * rv * c } else { vw * c };
                            let v_tag = if out == LEFT { 0 } else { v_orb };
                            if let Some((_, _, _, sum)) = dst.iter_mut().find(|(dd, xx, vv, _)| {
                                *dd == d_orb && *xx == x2 as u8 && *vv == v_tag
                            }) {
                                *sum += val;
                            } else {
                                dst.push((d_orb, x2 as u8, v_tag, val));
                            }
                        }
                    }
                }
            }
            // Accumulate `M_3b[(d, f, i)] -> Vec<(x2, y2, v_tag, val)>` via `(e, k)`.
            let mut m_dfi: HashMap<(usize, usize, usize), HashMap<(u8, u8, usize), f64>> =
                HashMap::new();
            for ((e_orb, k_orb), gs) in g_ek {
                let Some(xs) = x_split_by_ek.get(&(e_orb, k_orb)) else { continue };
                let (je, jk_o) = (js[e_orb], js[k_orb]);
                for &(f_orb, i_orb, jp, jh, _, xw) in xs {
                    let (jf, ji, jpf, jhf) = (js[f_orb], js[i_orb], jp as f64, jh as f64);
                    let y2_lo = ((ji - kf).abs() * 2.0).round() as usize;
                    let y2_hi = ((ji + kf) * 2.0).round() as usize;
                    for &(d_orb, x2, v_tag, gv) in &gs {
                        let xf = 0.5 * f64::from(x2);
                        let ph1 = -phase(je + jk_o - xf);
                        for y2 in (y2_lo..=y2_hi).step_by(2) {
                            let yf = 0.5 * y2 as f64;
                            let c = ph1
                                * phase(jk_o + jpf - yf)
                                * ang.f6(jk_o, je, jf, yf, xf, jpf)
                                * ang.f6(jpf, jk_o, ji, kf, yf, jhf);
                            if c != 0.0 {
                                *m_dfi
                                    .entry((d_orb, f_orb, i_orb))
                                    .or_default()
                                    .entry((x2, y2 as u8, v_tag))
                                    .or_insert(0.0) += gv * xw * c;
                            }
                        }
                    }
                }
            }
            if !m_dfi.is_empty() {
                for l in &l_rows {
                    let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                    let cnt = pair_leg_count(l.a, l.b);
                    let (jl, ji) = (l.jp as f64, js[l.i]);
                    for &(d_orb, f_orb, lw) in &legs[..cnt] {
                        let Some(xyv) = m_dfi.get(&(d_orb, f_orb, l.i)) else { continue };
                        let (jd, jf) = (js[d_orb], js[f_orb]);
                        for (&(x2, y2, v_tag), &mv) in xyv {
                            let xf = 0.5 * f64::from(x2);
                            let yf = 0.5 * f64::from(y2);
                            let c = phase(jk + kf - jb)
                                * ang.f6(jk, yf, ji, jb, jl, kf)
                                * ang.f6(jk, xf, jf, jl, jd, yf);
                            if out == LEFT {
                                result[l.index] += lw * mv * c;
                            } else {
                                result[r1_idx[pos[v_tag]]] += lw * mv * c;
                            }
                        }
                    }
                }
            }
        }
        FIELD => {
            // `lx_di[(d, f, i)] -> Vec<(x2, y, w)>`
            let mut l_dfi: HashMap<(usize, usize, usize), Vec<(usize, f64)>> = HashMap::new();
            for l in &l_rows {
                let legs = pair_legs(l.a, l.b, l.jp, l.w, js);
                let cnt = pair_leg_count(l.a, l.b);
                for &(d_orb, f_orb, lw) in &legs[..cnt] {
                    l_dfi.entry((d_orb, f_orb, l.i)).or_default().push((l.jp, lw));
                }
            }
            let mut g_ek: HashMap<(usize, usize), Vec<(usize, u8, f64)>> = HashMap::new();
            for vp in &cache.vp {
                let (c0, c1, p, k_orb, d_orb) =
                    (vp.a as usize, vp.b as usize, vp.p as usize, vp.k as usize, vp.d as usize);
                let (pf, jk_o, jd) = (p as f64, js[k_orb], js[d_orb]);
                let legs = pair_legs(c0, c1, p, vp.w, js);
                let cnt = pair_leg_count(c0, c1);
                for &(v_orb, e_orb, vw) in &legs[..cnt] {
                    let rv = r1_vec[pos[v_orb]];
                    if rv == 0.0 || !x_split_by_ek.contains_key(&(e_orb, k_orb)) {
                        continue;
                    }
                    let je = js[e_orb];
                    let x2_lo = ((je - jk_o).abs() * 2.0).round() as usize;
                    let x2_hi = ((je + jk_o) * 2.0).round() as usize;
                    let dst = g_ek.entry((e_orb, k_orb)).or_default();
                    for x2 in (x2_lo..=x2_hi).step_by(2) {
                        let c = ang.f6(jk, je, jk_o, jd, pf, 0.5 * x2 as f64);
                        if c != 0.0 {
                            if let Some((_, _, sum)) =
                                dst.iter_mut().find(|(dd, xx, _)| *dd == d_orb && *xx == x2 as u8)
                            {
                                *sum += vw * rv * c;
                            } else {
                                dst.push((d_orb, x2 as u8, vw * rv * c));
                            }
                        }
                    }
                }
            }
            for ((e_orb, k_orb), gs) in g_ek {
                let Some(xs) = x_split_by_ek.get(&(e_orb, k_orb)) else { continue };
                let (je, jk_o) = (js[e_orb], js[k_orb]);
                for &(f_orb, i_orb, jp, jh, xi, xw) in xs {
                    let (jf, ji, jpf, jhf) = (js[f_orb], js[i_orb], jp as f64, jh as f64);
                    let mut acc = 0.0;
                    for &(d_orb, x2, gv) in &gs {
                        let Some(ls) = l_dfi.get(&(d_orb, f_orb, i_orb)) else { continue };
                        let (jd, xf) = (js[d_orb], 0.5 * f64::from(x2));
                        let ph1 = -phase(je + jk_o - xf);
                        for &(jl, lw) in ls {
                            let jlf = jl as f64;
                            let y2_lo = ((ji - kf).abs() * 2.0).round() as usize;
                            let y2_hi = ((ji + kf) * 2.0).round() as usize;
                            for y2 in (y2_lo..=y2_hi).step_by(2) {
                                let yf = 0.5 * y2 as f64;
                                let c = ph1
                                    * phase(jk_o + jpf - yf)
                                    * phase(jk + kf - jb)
                                    * ang.f6(jk_o, je, jf, yf, xf, jpf)
                                    * ang.f6(jpf, jk_o, ji, kf, yf, jhf)
                                    * ang.f6(jk, yf, ji, jb, jlf, kf)
                                    * ang.f6(jk, xf, jf, jlf, jd, yf);
                                acc += gv * xw * lw * c;
                            }
                        }
                    }
                    result[xi] += acc;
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
    let mut vh_by_mn: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> = HashMap::new();
    for vh in &cache.vh {
        vh_by_mn.entry((vh.a as usize, vh.b as usize, vh.p as usize)).or_default().push((
            vh.k as usize,
            vh.d as usize,
            vh.w,
        ));
    }

    // 4A: intact `(k0,k1)=(m,n)`, `p=Jh`, `c=v`, intact `(a,b)=(e,f)`, `JL=Jp`.
    let mut l_intact: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> = HashMap::new();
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
            let mut m_if: HashMap<(usize, usize), f64> = HashMap::new();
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
            let mut lr_if: HashMap<(usize, usize), f64> = HashMap::new();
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
