//! Connected response Jacobian `SdtSector` and one-body driving vectors for active-space
//! `CCSDT` (`SD + P_3 3p3h`).
//!
//! All rank-`(K, parity)` contractions reuse `RadialHBar`, `Hbar3`, `Sector`, and `dipole`
//! directly, with exact Euclidean transpose paths verified against independent finite-difference
//! and full determinant oracles across `(K, parity) = (0,0), (1,0), (1,1), (2,0)`.

#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use crate::dcb::cc::dea::FastMap as HashMap;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use anyhow::{ensure, Result};
use colmat::linalg::matmul::matmul as gemm;
use colmat::{Accum, Mat, Par};
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::action3::{
    canon_pair, pair_leg_count, pair_legs, w_vooo, w_vvov, Core33Plan, Hbar3, T3InducedVertices,
};
use super::basis::{ActiveTriplesSpace, CoreT3Basis};
use super::core::CcsdtCore;
use crate::angular::{wigner6j, wigner9j};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::cc::dipole;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::sector_2p2h::Sector;
use crate::dcb::cc::solver;
use crate::dcb::cc::tensor::{hat, lift, pair_norm, phase, triangle};

/// Bare antisymmetrized `g(j, m, a, c, d)` for core `m`, virtual `a`, virtual `c, d`.
/// Handles arbitrary ordering of `(c, d)` and falls back to `ladders.g` when `j > k_max`.
#[inline]
pub(super) fn g_ovvv(h: &RadialHBar<'_>, j: usize, m: usize, a: usize, c: usize, d: usize) -> f64 {
    if c == d && !j.is_multiple_of(2) {
        return 0.0;
    }
    let o = &h.cs.orbs;
    if !(o[m].l + o[a].l + o[c].l + o[d].l).is_multiple_of(2)
        || !triangle(o[m].j, o[a].j, j as f64)
        || !triangle(o[c].j, o[d].j, j as f64)
    {
        return 0.0;
    }
    let (lo, hi, sgn) = canon_pair(h.cs, c, d, j);
    let val = if j > h.cs.k_max {
        h.ladders.g(j, m, a, lo, hi)
    } else {
        h.mixed.g_ov_vv(j, m, a, lo, hi)
    };
    sgn * val
}

/// Bare antisymmetrized `g(j, i, k, e, l)` for core `i, k`, virtual `e`, core `l`.
/// Handles arbitrary ordering of `(i, k)` and falls back to `ladders.g` when `j > k_max`.
#[inline]
pub(super) fn g_hhvo(h: &RadialHBar<'_>, j: usize, i: usize, k: usize, e: usize, l: usize) -> f64 {
    if i == k && !j.is_multiple_of(2) {
        return 0.0;
    }
    let o = &h.cs.orbs;
    if !(o[i].l + o[k].l + o[e].l + o[l].l).is_multiple_of(2)
        || !triangle(o[i].j, o[k].j, j as f64)
        || !triangle(o[e].j, o[l].j, j as f64)
    {
        return 0.0;
    }
    let (lo, hi, sgn) = canon_pair(h.cs, i, k, j);
    let val = if j > h.cs.k_max {
        h.ladders.g(j, lo, hi, e, l)
    } else {
        h.mixed.g_hh_vo(j, lo, hi, e, l)
    };
    sgn * val
}

/// Deduplicated scalar (`0+`) `T_3` peel tables indexed by `(h_idx, (p, q, jp))` and
/// `(p_idx, (i, j, jh))` so one-body contractions run in `O(n3 * peels)` instead of `O(n3 * nt3)`.
struct ScalarT3PeelTables {
    by_h: Vec<HashMap<(usize, usize, usize), Vec<(usize, f64)>>>,
    by_p: Vec<HashMap<(usize, usize, usize), Vec<(usize, f64)>>>,
}

fn build_scalar_t3_peel_tables(core_b: &CoreT3Basis, z3: &[f64]) -> ScalarT3PeelTables {
    let mut by_h_map: Vec<HashMap<(usize, usize, usize), HashMap<usize, f64>>> =
        vec![HashMap::default(); core_b.holes.len()];
    let mut by_p_map: Vec<HashMap<(usize, usize, usize), HashMap<usize, f64>>> =
        vec![HashMap::default(); core_b.particles.len()];
    for (idx, st) in core_b.states.iter().enumerate() {
        let tv = z3[idx];
        if tv == 0.0 {
            continue;
        }
        debug_assert_eq!(core_b.particles[st.p_idx].j2, core_b.holes[st.h_idx].j2);
        let p_c = &core_b.particles[st.p_idx];
        let h_c = &core_b.holes[st.h_idx];
        let hm = &mut by_h_map[st.h_idx];
        for pp in &p_c.peel {
            let w = tv * pp.weight;
            if w != 0.0 {
                *hm.entry((pp.p, pp.q, pp.j)).or_default().entry(pp.spectator).or_insert(0.0) += w;
            }
        }
        let pm = &mut by_p_map[st.p_idx];
        for hh in &h_c.peel {
            let w = tv * hh.weight;
            if w != 0.0 {
                *pm.entry((hh.p, hh.q, hh.j)).or_default().entry(hh.spectator).or_insert(0.0) += w;
            }
        }
    }
    let flatten = |maps: Vec<HashMap<(usize, usize, usize), HashMap<usize, f64>>>| {
        maps.into_iter()
            .map(|m| {
                m.into_iter()
                    .filter_map(|(k, inner)| {
                        let v: Vec<(usize, f64)> =
                            inner.into_iter().filter(|&(_, w)| w != 0.0).collect();
                        (!v.is_empty()).then_some((k, v))
                    })
                    .collect()
            })
            .collect()
    };
    ScalarT3PeelTables { by_h: flatten(by_h_map), by_p: flatten(by_p_map) }
}

struct DwVvvvCoreBlock {
    jp_c: usize,
    par_cd: usize,
    n_orbs: usize,
    sl_flat: Vec<u32>,
    mp_list: Vec<(usize, usize)>,
    mp_map: HashMap<(usize, usize), usize>,
    u_mat: Mat<f64>,
    mn_list: Vec<(usize, usize)>,
    z_mat: Mat<f64>,
}

struct DwVvvvCoreCache {
    blocks: Vec<DwVvvvCoreBlock>,
}

struct KetPhBlock {
    s_list: Vec<SpecKey>,
    s_map: HashMap<SpecKey, usize>,
    dm_list: Vec<(usize, usize)>,
    dm_map: HashMap<(usize, usize), usize>,
    ket_mat: Mat<f64>,
}

struct KetPhCache {
    by_rc: HashMap<usize, KetPhBlock>,
    rc_by_spec: HashMap<SpecKey, Vec<usize>>,
    spec_sr: HashMap<SpecKey, Vec<(usize, u32)>>,
}

struct VpOovvBlock {
    en_list: Vec<(usize, usize)>,
    en_map: HashMap<(usize, usize), usize>,
    vp_mat: Mat<f64>,
}

struct RingVpBlock {
    em_map: HashMap<(usize, usize), usize>,
    ad_list: Vec<(usize, usize)>,
    vp_p: Mat<f64>,
    lj_list: Vec<(usize, usize)>,
    vp_h: Mat<f64>,
}

pub(super) struct IFlatLayout {
    pub(super) nv: usize,
    pub(super) nc: usize,
    #[allow(dead_code)]
    pub(super) max_jp: usize,
    #[allow(dead_code)]
    pub(super) max_jkd: usize,
    pub(super) ab_list: Vec<(usize, usize, usize)>,
    pub(super) ab_flat: Vec<u32>,
    pub(super) kd_list: Vec<(usize, usize, usize)>,
    pub(super) kd_flat: Vec<u32>,
    pub(super) ij_list: Vec<(usize, usize, usize)>,
    pub(super) ij_flat: Vec<u32>,
    pub(super) cl_list: Vec<(usize, usize, usize)>,
    pub(super) cl_flat: Vec<u32>,
    jv_list: Vec<u8>,
    jc_list: Vec<u8>,
    orb_jv_id: Vec<u8>,
    orb_jc_id: Vec<u8>,
}

struct IRingW9Table {
    n_jv: usize,
    n_jc: usize,
    n_r: usize,
    p_table: Vec<Vec<(u8, u8, f64)>>,
    h_table: Vec<Vec<(u8, u8, f64)>>,
}

enum FlatWVovo {
    Packed { nv: usize, nc: usize, max_j: usize, data: Vec<f64> },
    Wide(HashMap<(usize, usize, usize, usize, usize), f64>),
}

impl FlatWVovo {
    fn build(
        nv: usize,
        nc: usize,
        max_j: usize,
        pos: &[usize],
        map: HashMap<(usize, usize, usize, usize, usize), f64>,
    ) -> Self {
        let cap = (max_j + 1)
            .checked_mul(nv)
            .and_then(|x| x.checked_mul(nc))
            .and_then(|x| x.checked_mul(nc))
            .and_then(|x| x.checked_mul(nv));
        if let Some(len) = cap.filter(|&l| l <= 2_000_000) {
            let mut data = vec![0.0_f64; len];
            for ((j, a, m, k, d), v) in map {
                if j <= max_j {
                    let idx = ((((j * nv + pos[a]) * nc + pos[m]) * nc + pos[k]) * nv) + pos[d];
                    data[idx] = v;
                }
            }
            Self::Packed { nv, nc, max_j, data }
        } else {
            Self::Wide(map)
        }
    }

    #[inline]
    fn get(&self, pos: &[usize], j: usize, a: usize, m: usize, k: usize, d: usize) -> f64 {
        match self {
            Self::Packed { nv, nc, max_j, data } => {
                if j > *max_j {
                    return 0.0;
                }
                let idx = ((((j * *nv + pos[a]) * *nc + pos[m]) * *nc + pos[k]) * *nv) + pos[d];
                data[idx]
            }
            Self::Wide(map) => map.get(&(j, a, m, k, d)).copied().unwrap_or(0.0),
        }
    }
}

/// Sector-independent core `CCSDT` intermediates shared via `Arc` across `(K, parity)` sectors.
struct SharedCoreSdt<'a> {
    hbar: Arc<RadialHBar<'a>>,
    h3: Arc<Hbar3<'a>>,
    active: ActiveTriplesSpace,
    core_t3_basis: Arc<CoreT3Basis>,
    t3: Arc<Vec<f64>>,
    t3_v: Arc<T3InducedVertices>,
    /// `W_oooo(jh, m<=l, i<=j) = g_oooo + oovv * T_2` on all `cs.core_indices`.
    w_oooo: HashMap<(usize, usize, usize, usize, usize), f64>,
    /// Pandya-inverted `W_vovo(j, a, m, k, d)` from `h.core.hbar.w_ph_bar` (flat O(1) when <= 16 MB).
    w_vovo: FlatWVovo,
    /// Scalar `T_3` states indexed by `h_idx` -> `Vec<(p_idx, tv)>`.
    t3_by_h: Vec<Vec<(usize, f64)>>,
    /// Scalar `T_3` states indexed by `p_idx` -> `Vec<(h_idx, tv)>`.
    t3_by_p: Vec<Vec<(usize, f64)>>,
    /// Lazily cached particle-hole column table for `apply_dw_ph_t3_{forward,transpose}`.
    ket_ph_col: OnceLock<HashMap<SpecKey, HashMap<(usize, usize, usize), f64>>>,
    /// Lazily cached deduplicated peel tables for `add_1b_on_t3_core{,_adj}`.
    t3_peel_tables: OnceLock<ScalarT3PeelTables>,
    /// Lazily cached `g_ovvv * S` and `oovv * S` matrices for `apply_dw_vvvv_t3_{forward,transpose}`.
    dw_vvvv_cache: OnceLock<DwVvvvCoreCache>,
    /// Lazily cached matrix form of `ket_ph_col` grouped by `rc`.
    ket_ph_blocks: OnceLock<KetPhCache>,
    /// Lazily cached Pandya-coupled `oovv` matrices for `build_dw_ph` Stage C and adjoint.
    vp_oovv_ph: OnceLock<HashMap<(usize, usize), VpOovvBlock>>,
    /// Lazily cached Pandya-coupled `ovvv`/`hhvo` matrices for `build_i_intermediates_x2`.
    ring_vp_blocks: OnceLock<HashMap<(usize, usize), RingVpBlock>>,
    /// Lazily cached flat layout for `I_{vvov}` and `I_{vooo}` intermediates.
    i_flat_layout: OnceLock<IFlatLayout>,
}

impl<'a> SharedCoreSdt<'a> {
    fn new(cs: &'a CoulombSpace, core: &'a CcsdtCore) -> Result<Arc<Self>> {
        let hbar = RadialHBar::checked(cs, &core.ccsd)?;
        let h3 = Arc::new(Hbar3::new(hbar.clone(), &core.active));
        let core_t3_basis = Arc::new(core.t3_basis.clone());
        let t3 = Arc::new(core.t3.clone());
        let t3_v = Arc::new(h3.build_t3_vertices(&core_t3_basis, &t3));
        Ok(Self::from_parts(hbar, h3, core.active.clone(), core_t3_basis, t3, t3_v))
    }

    fn from_parts(
        hbar: Arc<RadialHBar<'a>>,
        h3: Arc<Hbar3<'a>>,
        active: ActiveTriplesSpace,
        core_t3_basis: Arc<CoreT3Basis>,
        t3: Arc<Vec<f64>>,
        t3_v: Arc<T3InducedVertices>,
    ) -> Arc<Self> {
        let cs = hbar.cs;

        // Precompute `W_oooo = g_oooo + oovv * T_2` over all core orbitals.
        let mut w_oooo = HashMap::default();
        let max_jh = cs
            .core_indices
            .iter()
            .map(|&i| (2.0 * cs.orbs[i].j).round() as usize)
            .max()
            .unwrap_or(0);
        for jh in 0..=max_jh {
            for (im, &m) in cs.core_indices.iter().enumerate() {
                for &l in &cs.core_indices[im..] {
                    if m == l && !jh.is_multiple_of(2) {
                        continue;
                    }
                    if !triangle(cs.orbs[m].j, cs.orbs[l].j, jh as f64) {
                        continue;
                    }
                    let par_ml = (cs.orbs[m].l + cs.orbs[l].l) % 2;
                    for (ii, &i) in cs.core_indices.iter().enumerate() {
                        for &j in &cs.core_indices[ii..] {
                            if i == j && !jh.is_multiple_of(2) {
                                continue;
                            }
                            if (cs.orbs[i].l + cs.orbs[j].l) % 2 != par_ml
                                || !triangle(cs.orbs[i].j, cs.orbs[j].j, jh as f64)
                            {
                                continue;
                            }
                            let mut v = hbar.ladders.g(jh, m, l, i, j);
                            for (ia, &a) in cs.virt_indices.iter().enumerate() {
                                for &b in &cs.virt_indices[ia..] {
                                    if a == b && !jh.is_multiple_of(2) {
                                        continue;
                                    }
                                    if (cs.orbs[a].l + cs.orbs[b].l) % 2 != par_ml
                                        || !triangle(cs.orbs[a].j, cs.orbs[b].j, jh as f64)
                                    {
                                        continue;
                                    }
                                    let g = hbar.ladders.oovv(jh, m, l, a, b);
                                    if g != 0.0 {
                                        v += g * hbar.ladders.t2(jh, a, b, i, j);
                                    }
                                }
                            }
                            if v != 0.0 {
                                w_oooo.insert((jh, m, l, i, j), v);
                            }
                        }
                    }
                }
            }
        }

        // Precompute Pandya-inverted `W_vovo(j, a, m, k, d)` from `w_ph_bar`.
        let mut w_vovo = HashMap::default();
        let nv = cs.virt_indices.len();
        let w_ph = &hbar.core.hbar.w_ph_bar;
        let max_j_ph = cs.virt_indices.iter().map(|&a| cs.orbs[a].j).fold(0.0_f64, f64::max)
            + cs.core_indices.iter().map(|&m| cs.orbs[m].j).fold(0.0_f64, f64::max);
        let max_j_vovo = max_j_ph.round() as usize;
        for &a in &cs.virt_indices {
            let ja = cs.orbs[a].j;
            for &m in &cs.core_indices {
                let jm = cs.orbs[m].j;
                let par_am = (cs.orbs[a].l + cs.orbs[m].l) % 2;
                let j_lo = (ja - jm).abs().round() as usize;
                let j_hi = (ja + jm).round() as usize;
                for &k in &cs.core_indices {
                    let jk = cs.orbs[k].j;
                    let par_ak = (cs.orbs[a].l + cs.orbs[k].l) % 2;
                    for &d in &cs.virt_indices {
                        let jd = cs.orbs[d].j;
                        if (cs.orbs[k].l + cs.orbs[d].l) % 2 != par_am {
                            continue;
                        }
                        let lo = j_lo.max((jk - jd).abs().round() as usize);
                        let hi = j_hi.min((jk + jd).round() as usize).min(max_j_vovo);
                        for j in lo..=hi {
                            let mut s = 0.0;
                            for (r, w_r) in w_ph.iter().enumerate() {
                                let ph = &w_r[par_ak];
                                let r_ak = ph.row_of()[hbar.pos[k] * nv + hbar.pos[a]];
                                let c_dm = ph.row_of()[hbar.pos[m] * nv + hbar.pos[d]];
                                if r_ak == usize::MAX || c_dm == usize::MAX {
                                    continue;
                                }
                                let w = ph.mat()[(r_ak, c_dm)];
                                if w != 0.0 {
                                    s += ((2 * r + 1) as f64)
                                        * wigner6j(ja, jm, j as f64, jd, jk, r as f64)
                                        * w;
                                }
                            }
                            let val = phase(jk + jd - j as f64) * s;
                            if val != 0.0 {
                                w_vovo.insert((j, a, m, k, d), val);
                            }
                        }
                    }
                }
            }
        }

        let w_vovo = FlatWVovo::build(nv, cs.core_indices.len(), max_j_vovo, &hbar.pos, w_vovo);

        // Index scalar `T_3` amplitudes by `h_idx` and `p_idx`.
        let mut t3_by_h = vec![Vec::new(); core_t3_basis.holes.len()];
        let mut t3_by_p = vec![Vec::new(); core_t3_basis.particles.len()];
        for (idx, st) in core_t3_basis.states.iter().enumerate() {
            let tv = t3[idx];
            if tv != 0.0 {
                t3_by_h[st.h_idx].push((st.p_idx, tv));
                t3_by_p[st.p_idx].push((st.h_idx, tv));
            }
        }

        Arc::new(Self {
            hbar,
            h3,
            active,
            core_t3_basis,
            t3,
            t3_v,
            w_oooo,
            w_vovo,
            t3_by_h,
            t3_by_p,
            ket_ph_col: OnceLock::new(),
            t3_peel_tables: OnceLock::new(),
            dw_vvvv_cache: OnceLock::new(),
            ket_ph_blocks: OnceLock::new(),
            vp_oovv_ph: OnceLock::new(),
            ring_vp_blocks: OnceLock::new(),
            i_flat_layout: OnceLock::new(),
        })
    }

    fn t3_peel_tables(&self) -> &ScalarT3PeelTables {
        self.t3_peel_tables
            .get_or_init(|| build_scalar_t3_peel_tables(&self.core_t3_basis, &self.t3))
    }

    fn dw_vvvv_cache(&self) -> &DwVvvvCoreCache {
        self.dw_vvvv_cache.get_or_init(|| {
            let h = &self.hbar;
            let cs = h.cs;
            let core_b = &self.core_t3_basis;
            struct SliceGrp {
                cd_map: HashMap<(usize, usize), usize>,
                cd_list: Vec<(usize, usize)>,
                sl_index: HashMap<(usize, usize), usize>,
                n_sl: usize,
                entries: Vec<(usize, usize, f64)>,
            }
            let mut groups: HashMap<(usize, usize), SliceGrp> = HashMap::default();
            for (hi_c, ket_list) in self.t3_by_h.iter().enumerate() {
                if ket_list.is_empty() {
                    continue;
                }
                let mut local_sl: HashMap<(usize, usize), HashMap<(usize, usize), f64>> =
                    HashMap::default();
                for &(pi_c, tv) in ket_list {
                    for pp in &core_b.particles[pi_c].peel {
                        *local_sl
                            .entry((pp.spectator, pp.j))
                            .or_default()
                            .entry((pp.p, pp.q))
                            .or_insert(0.0) += tv * pp.weight;
                    }
                }
                for ((r_c, jp_c), sl) in local_sl {
                    let Some(first) = sl.keys().next().copied() else { continue };
                    let par_cd = (cs.orbs[first.0].l + cs.orbs[first.1].l) % 2;
                    let grp = groups.entry((jp_c, par_cd)).or_insert_with(|| SliceGrp {
                        cd_map: HashMap::default(),
                        cd_list: Vec::new(),
                        sl_index: HashMap::default(),
                        n_sl: 0,
                        entries: Vec::new(),
                    });
                    let sl_i = grp.n_sl;
                    grp.n_sl += 1;
                    grp.sl_index.insert((hi_c, r_c), sl_i);
                    for ((c, d), v) in sl {
                        if v == 0.0 {
                            continue;
                        }
                        let cd_i = *grp.cd_map.entry((c, d)).or_insert_with(|| {
                            let i = grp.cd_list.len();
                            grp.cd_list.push((c, d));
                            i
                        });
                        grp.entries.push((cd_i, sl_i, v));
                    }
                }
            }
            let mut blocks = Vec::with_capacity(groups.len());
            for ((jp_c, par_cd), grp) in groups {
                let n_cd = grp.cd_list.len();
                let n_sl = grp.n_sl;
                if n_cd == 0 || n_sl == 0 {
                    continue;
                }
                let jp_cf = jp_c as f64;
                let mut s_mat = Mat::zeros(n_cd, n_sl);
                for (cd_i, sl_i, v) in grp.entries {
                    s_mat[(cd_i, sl_i)] += v;
                }
                let mut mp_list = Vec::new();
                for &m in &cs.core_indices {
                    let jm = cs.orbs[m].j;
                    let lm = cs.orbs[m].l;
                    for &pb in &cs.virt_indices {
                        if (lm + cs.orbs[pb].l) % 2 == par_cd && triangle(jm, cs.orbs[pb].j, jp_cf)
                        {
                            mp_list.push((m, pb));
                        }
                    }
                }
                let mp_map: HashMap<(usize, usize), usize> =
                    mp_list.iter().enumerate().map(|(r, &k)| (k, r)).collect();
                let mut g_mat = Mat::zeros(mp_list.len(), n_cd);
                for (r, &(m, pb)) in mp_list.iter().enumerate() {
                    for (c_i, &(c, d)) in grp.cd_list.iter().enumerate() {
                        g_mat[(r, c_i)] = g_ovvv(h, jp_c, m, pb, c, d);
                    }
                }
                let u_mat = crate::linalg::matmul(&g_mat, &s_mat);

                let mut mn_list = Vec::new();
                for (im, &m) in cs.core_indices.iter().enumerate() {
                    for &n in &cs.core_indices[im..] {
                        if (m == n && !jp_c.is_multiple_of(2))
                            || (cs.orbs[m].l + cs.orbs[n].l) % 2 != par_cd
                            || !triangle(cs.orbs[m].j, cs.orbs[n].j, jp_cf)
                        {
                            continue;
                        }
                        mn_list.push((m, n));
                    }
                }
                let mut o_mat = Mat::zeros(mn_list.len(), n_cd);
                for (r, &(m, n)) in mn_list.iter().enumerate() {
                    for (c_i, &(c, d)) in grp.cd_list.iter().enumerate() {
                        o_mat[(r, c_i)] = h.ladders.oovv(jp_c, m, n, c, d);
                    }
                }
                let z_mat = crate::linalg::matmul(&o_mat, &s_mat);
                let n_orbs = cs.orbs.len();
                let mut sl_flat = vec![u32::MAX; core_b.holes.len() * n_orbs];
                for (&(hi_c, r_c), &sl_i) in &grp.sl_index {
                    sl_flat[hi_c * n_orbs + r_c] = sl_i as u32;
                }
                blocks.push(DwVvvvCoreBlock {
                    jp_c,
                    par_cd,
                    n_orbs,
                    sl_flat,
                    mp_list,
                    mp_map,
                    u_mat,
                    mn_list,
                    z_mat,
                });
            }
            DwVvvvCoreCache { blocks }
        })
    }

    fn vp_oovv_ph(&self) -> &HashMap<(usize, usize), VpOovvBlock> {
        self.vp_oovv_ph.get_or_init(|| {
            let h = &self.hbar;
            let cs = h.cs;
            let max_v = cs.virt_indices.iter().map(|&e| cs.orbs[e].j).fold(0.0_f64, f64::max);
            let max_c = cs.core_indices.iter().map(|&n| cs.orbs[n].j).fold(0.0_f64, f64::max);
            let max_rc = (max_v + max_c).round() as usize;
            let mut keys = Vec::new();
            for rc in 0..=max_rc {
                for par_en in 0usize..=1 {
                    keys.push((rc, par_en));
                }
            }
            let build_one =
                |(rc, par_en): (usize, usize)| -> Option<((usize, usize), VpOovvBlock)> {
                    let rcf = rc as f64;
                    let mut en_list = Vec::new();
                    for &e in &cs.virt_indices {
                        let je = cs.orbs[e].j;
                        let le = cs.orbs[e].l;
                        for &n in &cs.core_indices {
                            if (le + cs.orbs[n].l) % 2 == par_en && triangle(je, cs.orbs[n].j, rcf)
                            {
                                en_list.push((e, n));
                            }
                        }
                    }
                    if en_list.is_empty() {
                        return None;
                    }
                    let n_en = en_list.len();
                    let en_map: HashMap<(usize, usize), usize> =
                        en_list.iter().enumerate().map(|(i, &k)| (k, i)).collect();
                    let mut vp_mat = Mat::zeros(n_en, n_en);
                    let mut any = false;
                    for (en_i, &(e, n)) in en_list.iter().enumerate() {
                        let (je, jn) = (cs.orbs[e].j, cs.orbs[n].j);
                        for (dm_i, &(d, m)) in en_list.iter().enumerate() {
                            let (jd, jm) = (cs.orbs[d].j, cs.orbs[m].j);
                            let pned = pair_norm(e, d);
                            let pnnm = pair_norm(n, m);
                            let jv_lo = (jn - jm).abs().max((je - jd).abs()).round() as usize;
                            let jv_hi = (jn + jm).min(je + jd).round() as usize;
                            let mut vp = 0.0;
                            for jv in jv_lo..=jv_hi {
                                if (n == m || e == d) && !jv.is_multiple_of(2) {
                                    continue;
                                }
                                let g = h.ladders.oovv(jv, n, m, e, d) / (pnnm * pned);
                                if g != 0.0 {
                                    vp += ((2 * jv + 1) as f64)
                                        * phase(jn + jd + jv as f64 + rcf)
                                        * wigner6j(jn, jm, jv as f64, jd, je, rcf)
                                        * g;
                                }
                            }
                            if vp != 0.0 {
                                vp_mat[(en_i, dm_i)] = vp;
                                any = true;
                            }
                        }
                    }
                    any.then_some(((rc, par_en), VpOovvBlock { en_list, en_map, vp_mat }))
                };
            #[cfg(not(target_arch = "wasm32"))]
            {
                keys.into_par_iter().filter_map(build_one).collect()
            }
            #[cfg(target_arch = "wasm32")]
            {
                keys.into_iter().filter_map(build_one).collect()
            }
        })
    }

    fn ring_vp_blocks(&self) -> &HashMap<(usize, usize), RingVpBlock> {
        self.ring_vp_blocks.get_or_init(|| {
            let h = &self.hbar;
            let cs = h.cs;
            let max_v = cs.virt_indices.iter().map(|&e| cs.orbs[e].j).fold(0.0_f64, f64::max);
            let max_c = cs.core_indices.iter().map(|&m| cs.orbs[m].j).fold(0.0_f64, f64::max);
            let max_r = (max_v + max_c).round() as usize;
            let mut keys = Vec::new();
            for r in 0..=max_r {
                for par_em in 0usize..=1 {
                    keys.push((r, par_em));
                }
            }
            let build_one = |(r, par_em): (usize, usize)| -> Option<((usize, usize), RingVpBlock)> {
                let rf = r as f64;
                let mut em_list = Vec::new();
                for &e in &cs.virt_indices {
                    let je = cs.orbs[e].j;
                    let le = cs.orbs[e].l;
                    for &m in &cs.core_indices {
                        if (le + cs.orbs[m].l) % 2 == par_em && triangle(je, cs.orbs[m].j, rf) {
                            em_list.push((e, m));
                        }
                    }
                }
                if em_list.is_empty() {
                    return None;
                }
                let n_em = em_list.len();
                let em_map: HashMap<(usize, usize), usize> =
                    em_list.iter().enumerate().map(|(i, &k)| (k, i)).collect();

                let mut ad_list = Vec::new();
                for &a_out in &cs.virt_indices {
                    let ja = cs.orbs[a_out].j;
                    let la = cs.orbs[a_out].l;
                    for &d in &cs.virt_indices {
                        if (la + cs.orbs[d].l) % 2 == par_em && triangle(ja, cs.orbs[d].j, rf) {
                            ad_list.push((a_out, d));
                        }
                    }
                }
                let mut vp_p = Mat::zeros(n_em, ad_list.len());
                for (ec, &(e, m)) in em_list.iter().enumerate() {
                    let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                    for (ac, &(a_out, d)) in ad_list.iter().enumerate() {
                        let (ja, jd) = (cs.orbs[a_out].j, cs.orbs[d].j);
                        let jv_lo = (jm - ja).abs().max((je - jd).abs()).round() as usize;
                        let jv_hi = (jm + ja).min(je + jd).round() as usize;
                        let pned = pair_norm(e, d);
                        let mut vp = 0.0;
                        for jv in jv_lo..=jv_hi {
                            if e == d && !jv.is_multiple_of(2) {
                                continue;
                            }
                            let g =
                                -phase(ja + jm - jv as f64) * g_ovvv(h, jv, m, a_out, e, d) / pned;
                            if g != 0.0 {
                                vp += ((2 * jv + 1) as f64)
                                    * wigner6j(ja, jm, jv as f64, je, jd, rf)
                                    * g;
                            }
                        }
                        vp_p[(ec, ac)] = vp;
                    }
                }

                let mut lj_list = Vec::new();
                for &l in &cs.core_indices {
                    let jl = cs.orbs[l].j;
                    let ll = cs.orbs[l].l;
                    for &j_out in &cs.core_indices {
                        if (ll + cs.orbs[j_out].l) % 2 == par_em
                            && triangle(jl, cs.orbs[j_out].j, rf)
                        {
                            lj_list.push((l, j_out));
                        }
                    }
                }
                let mut vp_h = Mat::zeros(n_em, lj_list.len());
                for (ec, &(e, m)) in em_list.iter().enumerate() {
                    let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                    for (lc, &(l, j_out)) in lj_list.iter().enumerate() {
                        let (jl, jj) = (cs.orbs[l].j, cs.orbs[j_out].j);
                        let jv_lo = (jl - jm).abs().max((je - jj).abs()).round() as usize;
                        let jv_hi = (jl + jm).min(je + jj).round() as usize;
                        let pnlm = pair_norm(l, m);
                        let mut vp = 0.0;
                        for jv in jv_lo..=jv_hi {
                            if l == m && !jv.is_multiple_of(2) {
                                continue;
                            }
                            let g = g_hhvo(h, jv, l, m, e, j_out) / pnlm;
                            if g != 0.0 {
                                vp += ((2 * jv + 1) as f64)
                                    * wigner6j(jl, jm, jv as f64, je, jj, rf)
                                    * g;
                            }
                        }
                        vp_h[(ec, lc)] = vp;
                    }
                }
                Some(((r, par_em), RingVpBlock { em_map, ad_list, vp_p, lj_list, vp_h }))
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                keys.into_par_iter().filter_map(build_one).collect()
            }
            #[cfg(target_arch = "wasm32")]
            {
                keys.into_iter().filter_map(build_one).collect()
            }
        })
    }

    fn i_flat_layout(&self) -> &IFlatLayout {
        self.i_flat_layout.get_or_init(|| {
            let h = &self.hbar;
            let cs = h.cs;
            let nv = cs.virt_indices.len();
            let nc = cs.core_indices.len();
            let max_v = cs.virt_indices.iter().map(|&v| cs.orbs[v].j).fold(0.0_f64, f64::max);
            let max_c = cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max);
            let max_jp = (2.0 * max_v).round() as usize;
            let max_jh = (2.0 * max_c).round() as usize;
            let max_jkd = (max_v + max_c).round() as usize;

            let mut ab_list = Vec::new();
            let mut ab_flat = vec![u32::MAX; (max_jp + 1) * nv * nv];
            for jp in 0..=max_jp {
                for (ia, &a) in cs.virt_indices.iter().enumerate() {
                    for &b in &cs.virt_indices[ia..] {
                        if (a == b && !jp.is_multiple_of(2))
                            || !triangle(cs.orbs[a].j, cs.orbs[b].j, jp as f64)
                        {
                            continue;
                        }
                        ab_flat[(jp * nv + h.pos[a]) * nv + h.pos[b]] = ab_list.len() as u32;
                        ab_list.push((jp, a, b));
                    }
                }
            }

            let mut kd_list = Vec::new();
            let mut kd_flat = vec![u32::MAX; (max_jkd + 1) * nc * nv];
            for jkd in 0..=max_jkd {
                for &k in &cs.core_indices {
                    let jk = cs.orbs[k].j;
                    for &d in &cs.virt_indices {
                        if !triangle(jk, cs.orbs[d].j, jkd as f64) {
                            continue;
                        }
                        kd_flat[(jkd * nc + h.pos[k]) * nv + h.pos[d]] = kd_list.len() as u32;
                        kd_list.push((jkd, k, d));
                    }
                }
            }

            let mut ij_list = Vec::new();
            let mut ij_flat = vec![u32::MAX; (max_jh + 1) * nc * nc];
            for jh in 0..=max_jh {
                for (ii, &i) in cs.core_indices.iter().enumerate() {
                    for &j in &cs.core_indices[ii..] {
                        if (i == j && !jh.is_multiple_of(2))
                            || !triangle(cs.orbs[i].j, cs.orbs[j].j, jh as f64)
                        {
                            continue;
                        }
                        ij_flat[(jh * nc + h.pos[i]) * nc + h.pos[j]] = ij_list.len() as u32;
                        ij_list.push((jh, i, j));
                    }
                }
            }

            let mut cl_list = Vec::new();
            let mut cl_flat = vec![u32::MAX; (max_jkd + 1) * nv * nc];
            for jcl in 0..=max_jkd {
                for &c in &cs.virt_indices {
                    let jc = cs.orbs[c].j;
                    for &l in &cs.core_indices {
                        if !triangle(jc, cs.orbs[l].j, jcl as f64) {
                            continue;
                        }
                        cl_flat[(jcl * nv + h.pos[c]) * nc + h.pos[l]] = cl_list.len() as u32;
                        cl_list.push((jcl, c, l));
                    }
                }
            }

            let j2_of = |o: usize| (2.0 * cs.orbs[o].j).round() as u8;
            let mut jv_list: Vec<u8> = cs.virt_indices.iter().map(|&o| j2_of(o)).collect();
            jv_list.sort_unstable();
            jv_list.dedup();
            let mut jc_list: Vec<u8> = cs.core_indices.iter().map(|&o| j2_of(o)).collect();
            jc_list.sort_unstable();
            jc_list.dedup();
            let n_orbs = cs.orbs.len();
            let mut orb_jv_id = vec![u8::MAX; n_orbs];
            for &o in &cs.virt_indices {
                let j2 = j2_of(o);
                orb_jv_id[o] = jv_list.iter().position(|&x| x == j2).unwrap() as u8;
            }
            let mut orb_jc_id = vec![u8::MAX; n_orbs];
            for &o in &cs.core_indices {
                let j2 = j2_of(o);
                orb_jc_id[o] = jc_list.iter().position(|&x| x == j2).unwrap() as u8;
            }

            IFlatLayout {
                nv,
                nc,
                max_jp,
                max_jkd,
                ab_list,
                ab_flat,
                kd_list,
                kd_flat,
                ij_list,
                ij_flat,
                cl_list,
                cl_flat,
                jv_list,
                jc_list,
                orb_jv_id,
                orb_jc_id,
            }
        })
    }

    #[inline]
    fn get_w_oooo(&self, jh: usize, m: usize, l: usize, i: usize, j: usize) -> f64 {
        let (ml_lo, ml_hi, s1) = canon_pair(self.hbar.cs, m, l, jh);
        let (ij_lo, ij_hi, s2) = canon_pair(self.hbar.cs, i, j, jh);
        self.w_oooo.get(&(jh, ml_lo, ml_hi, ij_lo, ij_hi)).map_or(0.0, |&v| s1 * s2 * v)
    }

    #[inline]
    fn get_w_vovo(&self, j: usize, a: usize, m: usize, k: usize, d: usize) -> f64 {
        self.w_vovo.get(&self.hbar.pos, j, a, m, k, d)
    }

    #[inline]
    fn has_t3(&self) -> bool {
        !self.t3.is_empty() && self.t3.iter().any(|&v| v != 0.0)
    }
}

struct Sdt3SdPBlock {
    jp: usize,
    k_orb: usize,
    pq_list: Vec<(usize, usize)>,
    n_cols: usize,
    peel_entries: Vec<(u32, u32, u32, f64)>,
    g_ovvv_mat: Mat<f64>,
    w_vvov_mat: Mat<f64>,
    ang_entries: Vec<(u32, u32, u32, f64)>,
    kd_list: Vec<(usize, usize)>,
    t2_mat: Mat<f64>,
}

struct Sdt3SdHBlock {
    jh: usize,
    c_orb: usize,
    pq_list: Vec<(usize, usize)>,
    n_cols: usize,
    peel_entries: Vec<(u32, u32, u32, f64)>,
    g_hhvo_mat: Mat<f64>,
    w_vooo_mat: Mat<f64>,
    ang_entries: Vec<(u32, u32, u32, f64)>,
    lc_list: Vec<(usize, usize)>,
    t2_mat: Mat<f64>,
}

struct Sdt3SdPlan {
    p_blocks: Vec<Sdt3SdPBlock>,
    h_blocks: Vec<Sdt3SdHBlock>,
    singles_entries: Vec<(u32, u32, f64)>,
    doubles_f_entries: Vec<(u32, u32, f64)>,
}

struct DwPhApplyPlan {
    n_p_pairs: usize,
    n_h_pairs: usize,
    n_h_ang: usize,
    n_rbrc: usize,
    n_jl: usize,
    n_jd: usize,
    n_bigj_h: usize,
    n_bigj_p: usize,
    // (p_pair_id, a_pos, p_ang_id, weight)
    p_pair_ids: Vec<Vec<(u32, u16, u16, f64)>>,
    // (h_pair_id, k_pos, h_ang_id, weight)
    h_pair_ids: Vec<Vec<(u32, u16, u16, f64)>>,
    rbrc_list: Vec<(usize, usize)>,
    rbrc_index: Vec<Vec<u16>>,
    rbrc_by_rc: Vec<Vec<(usize, usize)>>,
    // [p_pair_id * n_h_pairs + h_pair_id] -> Vec<(rc, sr)>
    spec_sr_flat: Vec<Vec<(u16, u32)>>,
    // [(p_ang_id * n_h_ang + h_ang_id) * n_rbrc + rbrc_id]
    w9_table: Vec<f64>,
    // [(p_pair_id * nc + k_pos) * nc + l_pos]
    oov_t2_1_flat: Vec<f64>,
    orb_jl_id: Vec<u8>,
    orb_jd_id: Vec<u8>,
    // [((p_ang_id * n_h_ang + h_ang_id) * n_jl + jl_id) * n_jd + jd_id]
    oov_c9_table: Vec<f64>,
    bigj_h_id_by_h: Vec<u8>,
    bigj_p_id_by_p: Vec<u8>,
    // [(p_ang_id * n_bigj_h + bigj_h_id) * n_jd + jrc_id]
    oneb_p_lift: Vec<f64>,
    // [(h_ang_id * n_bigj_p + bigj_p_id) * n_jl + jhc_id]
    oneb_h_lift: Vec<f64>,
    // [h_idx] -> Vec<(p_pair_id, Vec<(r_c, kv)>)>
    t3_by_h_flat: Vec<Vec<(u32, Vec<(usize, f64)>)>>,
    // [p_idx][h_pair_id] -> Vec<(h_c, kv)>
    t3_by_p_flat: Vec<Vec<Vec<(usize, f64)>>>,
}

struct X2PhBucket {
    r: usize,
    n_sak: usize,
    n_em: usize,
    /// Pre-grouped active `(s, ax, k)` rows.
    sak_list: Vec<(usize, usize, usize)>,
    /// Sparse exact linear map `(di, out_slot = em_col * n_sak + sak_row, coef)` shared by forward & transpose.
    entries: Vec<(u32, usize, f64)>,
    /// Particle ring output pairs `(a_out in V_3, d in ALL virt)`.
    ad_list: Vec<(usize, usize)>,
    /// Rectangular `n_em_full x ad_act.len()`.
    vp_p: Mat<f64>,
    /// Hole ring output pairs `(l in ALL core, j_out in O_3)`.
    lj_list: Vec<(usize, usize)>,
    /// Rectangular `n_em_full x lj_act.len()`.
    vp_h: Mat<f64>,
    /// `dW_ph` Stage C output pairs `(d in core_V_3, m in core_O_3)`.
    dm_list: Vec<(usize, usize)>,
    /// Rectangular `n_em_full x dm_act.len()`.
    vp_oovv: Mat<f64>,
}

enum WVvvvOp {
    /// Exact active-row operator block `w_act` of shape `(n_act, n_used)` where
    /// `w_act[(a, u)] = (L_ch^T e_{active_rows[a]})[used_rows[u]]`.
    Cached(Mat<f64>),
    /// Exact streamed fallback when cached `w_act` or build scratch exceeds budget.
    Streamed {
        ch: usize,
        jp: usize,
        par_vv: usize,
        nrows: usize,
        active_full_rows: Vec<usize>,
        used_full_rows: Vec<usize>,
    },
}

struct WVvvvChannelJob {
    /// Active `ab_id` rows (length `n_act`, typically 5-25).
    active_ab_ids: Vec<usize>,
    /// Distinct `kd_id` columns across all `(d, k, jkd)` in this `(jp, par_vv)` channel.
    col_kd_ids: Vec<usize>,
    n_used: usize,
    op: WVvvvOp,
    /// `(u_loc, col_idx, si, coeff)` mapping `x1` -> `x_mat` (`n_used x col_kd_ids.len()`).
    x1_terms: Vec<(u32, u32, u32, f64)>,
}

struct Sgl2Bucket {
    ab_ids: Vec<usize>,
    kd_ids: Vec<usize>,
    n_m: usize,
    /// `n_m x kd_ids.len()` storing `shared.get_w_vovo(jkd, pa, m, k, d)`.
    w_mat: Mat<f64>,
    /// `(ab_loc, m_loc, si, coeff)` mapping `x1` -> `x_mat` (`ab_ids.len() x n_m`).
    x1_terms: Vec<(u32, u32, u32, f64)>,
}

struct Sgl6Bucket {
    ij_ids: Vec<usize>,
    cl_ids: Vec<usize>,
    n_e: usize,
    /// `n_e x cl_ids.len()` storing `-phase(je + ji - jclf) * shared.get_w_vovo(jcl, c, l, hi, e)`.
    w_mat: Mat<f64>,
    /// `(ij_loc, e_loc, si, coeff)` mapping `x1` -> `x_mat` (`ij_ids.len() x n_e`).
    x1_terms: Vec<(u32, u32, u32, f64)>,
}

struct Df1bPlan {
    nv: usize,
    nc: usize,
    vv_pairs: Vec<(usize, usize)>,
    vv_flat: Vec<u32>,
    hh_pairs: Vec<(usize, usize)>,
    hh_flat: Vec<u32>,
    vv_x1_terms: Vec<(u32, u32, f64)>,
    vv_x2_terms: Vec<(u32, u32, f64)>,
    hh_x1_terms: Vec<(u32, u32, f64)>,
    hh_x2_terms: Vec<(u32, u32, f64)>,
}

/// Precomputed GEMM block for Ladders #3 (`g_hhvo`) and #7 (`g_ovvv`).
struct LadBlock {
    out_ids: Vec<u32>,
    in_ids: Vec<u32>,
    entries: Vec<(u32, u32, u32)>,
    n_cols: usize,
    g_mat: Mat<f64>,
}

/// Checked `(persistent_bytes, scratch_bytes)` estimate for a `LadBlock`, accounting for
/// `g_mat`, `entries`, index vectors, and peak forward/adjoint GEMM scratch matrices.
pub(in crate::dcb::cc) fn lad_block_checked_bytes(
    n_out: usize,
    n_q: usize,
    n_entries: usize,
    n_cols: usize,
) -> Option<(usize, usize)> {
    let g_bytes = n_cols.checked_mul(n_q)?.checked_mul(size_of::<f64>())?;
    let entry_bytes = n_entries.checked_mul(size_of::<(u32, u32, u32)>())?;
    let out_bytes = n_out.checked_mul(size_of::<u32>())?;
    let in_bytes = n_q.checked_mul(size_of::<u32>())?;
    let persistent =
        g_bytes.checked_add(entry_bytes)?.checked_add(out_bytes)?.checked_add(in_bytes)?;
    let scratch = n_out.checked_mul(n_cols.checked_add(n_q)?)?.checked_mul(size_of::<f64>())?;
    Some((persistent, scratch))
}

struct ActiveSdPlan {
    /// Plan-local active-projected `IFlatLayout` (`ab, ij` restricted to `plan.sdt_3sd`, `k` in `O_3`, `c` in `V_3`, `d/l` unrestricted).
    proj_i: IFlatLayout,
    /// Precomputed `X2Ph` linear maps and rectangular ring / Stage C matrices per `(r, par_em)`.
    x2ph_buckets: Vec<X2PhBucket>,
    /// Active `(jp, par_vv)` particle-ladder channel jobs (`ab_id` in `proj_i`, `d` unrestricted) for #1.
    w_vvvv_jobs: Vec<WVvvvChannelJob>,
    /// Precomputed BLAS-3 buckets for #2 `[W_{vovo}, X_1] -> ivvov_flat`.
    sgl2_buckets: Vec<Sgl2Bucket>,
    /// Precomputed sparse linear map `(flat_idx, si, coeff)` for #5 `[W_{oooo}, X_1] -> ivooo_flat`.
    sgl5_terms: Vec<(usize, u32, f64)>,
    /// Precomputed BLAS-3 buckets for #6 `[W_{vovo}, X_1] -> ivooo_flat`.
    sgl6_buckets: Vec<Sgl6Bucket>,
    /// Bounded GEMM blocks for Ladder #3 (`g_hhvo`) when within cache budget.
    lad_hhvo_blocks: Option<Vec<LadBlock>>,
    /// Bounded GEMM blocks for Ladder #7 (`g_ovvv`) when within cache budget.
    lad_ovvv_blocks: Option<Vec<LadBlock>>,
    /// Active `dW_ph` `(k_pos, a_pos)` columns (only `a in V_3, k in O_3`) for Stage A/B.
    dw_ak_jobs: Vec<(usize, usize)>,
    /// Active `dW_ph` `(m_pos, d_pos)` rows (only `d in core_V_3, m in core_O_3`) for Stage A/B.
    dw_dm_rows: Vec<(usize, usize)>,
    /// Precomputed exact sparse linear map `(x1, x2) <-> (o_vv, o_hh)` for `4.4`.
    df1b: Option<Df1bPlan>,
}

/// Reusable stack-scoped plan for repeated `SdtSector` Krylov matvecs.
pub(in crate::dcb::cc) struct SdtSectorPlan {
    core_33: Core33Plan,
    sdt_3sd: Sdt3SdPlan,
    dwph: DwPhApplyPlan,
    active_sd: Option<ActiveSdPlan>,
}

#[derive(Default)]
struct SdtSolveProf {
    sd_ms: f64,
    sd3_ms: f64,
    c33_ms: f64,
    d32_it2_ms: f64,
    x2ph_ms: f64,
    lad_ms: f64,
    ring_ms: f64,
    singles_ms: f64,
    s1_ms: f64,
    s2_ms: f64,
    s5_ms: f64,
    s6_ms: f64,
    proj_ms: f64,
    oov_t2_ms: f64,
    oneb_ms: f64,
    vvvv_ms: f64,
    oooo_ms: f64,
    dwph_ms: f64,
    iters: usize,
}

/// Dense `(a, i) -> single index` lookup table keyed by orbital IDs (`virt x core`).
struct FlatSinglesIdx {
    a_pos: Vec<u32>,
    i_pos: Vec<u32>,
    nc: usize,
    table: Vec<u32>,
}

impl FlatSinglesIdx {
    fn build(cs: &CoulombSpace, singles: &[crate::dcb::cc::basis::Single]) -> Self {
        let n_orbs = cs.orbs.len();
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        assert!(singles.len() < u32::MAX as usize, "singles basis exceeds u32 index limit");
        assert!(nv <= u32::MAX as usize && nc <= u32::MAX as usize, "orbital count exceeds u32");
        let mut a_pos = vec![u32::MAX; n_orbs];
        for (pos, &orb) in cs.virt_indices.iter().enumerate() {
            a_pos[orb] = pos as u32;
        }
        let mut i_pos = vec![u32::MAX; n_orbs];
        for (pos, &orb) in cs.core_indices.iter().enumerate() {
            i_pos[orb] = pos as u32;
        }
        let mut table = vec![u32::MAX; nv * nc];
        for (idx, s) in singles.iter().enumerate() {
            let ap = a_pos[s.a];
            let ip = i_pos[s.i];
            debug_assert!(ap != u32::MAX && ip != u32::MAX);
            table[ap as usize * nc + ip as usize] = idx as u32;
        }
        Self { a_pos, i_pos, nc, table }
    }

    #[inline]
    fn get(&self, a: usize, i: usize) -> Option<usize> {
        let ap = *self.a_pos.get(a)?;
        let ip = *self.i_pos.get(i)?;
        if ap == u32::MAX || ip == u32::MAX {
            return None;
        }
        let idx = self.table[ap as usize * self.nc + ip as usize];
        (idx != u32::MAX).then_some(idx as usize)
    }
}

/// Lookup table `(a, b, jp, i, j, jh) -> double index` using open-addressing packed `u64`
/// keys (10 bits per index, supporting `0..1024`) with a wide `HashMap` fallback if any index
/// reaches `>= 1024`.
enum FlatDoublesIdx {
    Packed { keys: Vec<u64>, vals: Vec<u32> },
    Wide(HashMap<(usize, usize, usize, usize, usize, usize), usize>),
}

impl FlatDoublesIdx {
    #[inline]
    fn pack(a: usize, b: usize, jp: usize, i: usize, j: usize, jh: usize) -> Option<u64> {
        if (a | b | jp | i | j | jh) >= 1024 {
            return None;
        }
        Some(
            ((a as u64) << 50)
                | ((b as u64) << 40)
                | ((jp as u64) << 30)
                | ((i as u64) << 20)
                | ((j as u64) << 10)
                | (jh as u64),
        )
    }

    #[inline]
    fn mix(key: u64) -> u64 {
        let mut h = key ^ (key >> 30);
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^ (h >> 31)
    }

    fn build(doubles: &[crate::dcb::cc::basis::Double]) -> Self {
        if doubles.is_empty() {
            return Self::Packed { keys: Vec::new(), vals: Vec::new() };
        }
        if doubles.len() >= u32::MAX as usize
            || doubles.iter().any(|d| (d.a | d.b | d.jp | d.i | d.j | d.jh) >= 1024)
        {
            return Self::Wide(
                doubles
                    .iter()
                    .enumerate()
                    .map(|(i, d)| ((d.a, d.b, d.jp, d.i, d.j, d.jh), i))
                    .collect(),
            );
        }
        let cap = doubles.len().saturating_mul(2).next_power_of_two().max(16);
        let mask = cap - 1;
        let mut keys = vec![0_u64; cap];
        let mut vals = vec![u32::MAX; cap];
        for (idx, d) in doubles.iter().enumerate() {
            let key = Self::pack(d.a, d.b, d.jp, d.i, d.j, d.jh).expect("checked < 1024 above");
            let mut slot = (Self::mix(key) as usize) & mask;
            loop {
                let v = vals[slot];
                if v == u32::MAX || keys[slot] == key {
                    keys[slot] = key;
                    vals[slot] = idx as u32;
                    break;
                }
                slot = (slot + 1) & mask;
            }
        }
        Self::Packed { keys, vals }
    }

    #[inline]
    fn get(&self, a: usize, b: usize, jp: usize, i: usize, j: usize, jh: usize) -> Option<usize> {
        match self {
            Self::Packed { keys, vals } => {
                if vals.is_empty() {
                    return None;
                }
                let key = Self::pack(a, b, jp, i, j, jh)?;
                let mask = vals.len() - 1;
                let mut slot = (Self::mix(key) as usize) & mask;
                loop {
                    let v = vals[slot];
                    if v == u32::MAX {
                        return None;
                    }
                    if keys[slot] == key {
                        return Some(v as usize);
                    }
                    slot = (slot + 1) & mask;
                }
            }
            Self::Wide(map) => map.get(&(a, b, jp, i, j, jh)).copied(),
        }
    }
}

/// Open-addressing `(u64 -> f64)` cache for angular coupling coefficients (avoids `RandomState`
/// SipHash overhead on hot loops).
struct FastU64F64Cache {
    keys: Vec<u64>,
    vals: Vec<f64>,
    len: usize,
}

impl FastU64F64Cache {
    const EMPTY: u64 = u64::MAX;

    fn new() -> Self {
        Self { keys: Vec::new(), vals: Vec::new(), len: 0 }
    }

    #[inline]
    fn mix(key: u64) -> u64 {
        let mut h = key ^ (key >> 30);
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^ (h >> 31)
    }

    fn grow(&mut self) {
        let new_cap = if self.keys.is_empty() { 256 } else { self.keys.len() * 2 };
        let mask = new_cap - 1;
        let mut new_keys = vec![Self::EMPTY; new_cap];
        let mut new_vals = vec![0.0_f64; new_cap];
        for (&k, &v) in self.keys.iter().zip(self.vals.iter()) {
            if k == Self::EMPTY {
                continue;
            }
            let mut slot = (Self::mix(k) as usize) & mask;
            while new_keys[slot] != Self::EMPTY {
                slot = (slot + 1) & mask;
            }
            new_keys[slot] = k;
            new_vals[slot] = v;
        }
        self.keys = new_keys;
        self.vals = new_vals;
    }

    #[inline]
    fn get_or_insert_with(&mut self, key: u64, compute: impl FnOnce() -> f64) -> f64 {
        if key == Self::EMPTY {
            return compute();
        }
        if !self.keys.is_empty() {
            let mask = self.keys.len() - 1;
            let mut slot = (Self::mix(key) as usize) & mask;
            loop {
                let k = self.keys[slot];
                if k == key {
                    return self.vals[slot];
                }
                if k == Self::EMPTY {
                    if (self.len + 1) * 2 > self.keys.len() {
                        break;
                    }
                    let v = compute();
                    self.keys[slot] = key;
                    self.vals[slot] = v;
                    self.len += 1;
                    return v;
                }
                slot = (slot + 1) & mask;
            }
        }
        self.grow();
        let v = compute();
        let mask = self.keys.len() - 1;
        let mut slot = (Self::mix(key) as usize) & mask;
        while self.keys[slot] != Self::EMPTY {
            slot = (slot + 1) & mask;
        }
        self.keys[slot] = key;
        self.vals[slot] = v;
        self.len += 1;
        v
    }
}

#[cfg(test)]
pub(in crate::dcb::cc) fn flat_doubles_idx_roundtrip(
    doubles: &[crate::dcb::cc::basis::Double],
) -> (bool, Vec<Option<usize>>) {
    let idx = FlatDoublesIdx::build(doubles);
    let is_wide = matches!(idx, FlatDoublesIdx::Wide(_));
    let looked_up = doubles.iter().map(|d| idx.get(d.a, d.b, d.jp, d.i, d.j, d.jh)).collect();
    (is_wide, looked_up)
}

#[cfg(test)]
pub(in crate::dcb::cc) fn flat_w_vovo_packed_wide_roundtrip() -> (bool, bool, Vec<f64>, Vec<f64>) {
    let pos = [0usize, 1, 0, 1, 2];
    let entries = [
        ((0usize, 2usize, 0usize, 1usize, 4usize), 1.25_f64),
        ((1, 4, 1, 0, 2), -2.5),
        ((2, 3, 0, 0, 3), 0.75),
    ];
    let map: HashMap<(usize, usize, usize, usize, usize), f64> = entries.into_iter().collect();
    let packed = FlatWVovo::build(3, 2, 2, &pos, map.clone());
    // Force `Wide` fallback by passing `nv * nc * nc * nv * (max_j + 1) > 2_000_000`.
    let wide = FlatWVovo::build(50, 20, 2, &pos, map);
    let is_packed = matches!(packed, FlatWVovo::Packed { .. });
    let is_wide = matches!(wide, FlatWVovo::Wide(_));
    let queries = [
        (0, 2, 0, 1, 4),
        (1, 4, 1, 0, 2),
        (2, 3, 0, 0, 3),
        (1, 2, 0, 0, 2), // absent
        (3, 2, 0, 1, 4), // j > max_j
    ];
    let got_packed =
        queries.iter().map(|&(j, a, m, k, d)| packed.get(&pos, j, a, m, k, d)).collect();
    let got_wide = queries.iter().map(|&(j, a, m, k, d)| wide.get(&pos, j, a, m, k, d)).collect();
    (is_packed, is_wide, got_packed, got_wide)
}

/// Connected `CCSDT` Jacobian sector in `(K, parity)` acting on `(1p1h, 2p2h, active 3p3h)`.
pub(in crate::dcb::cc) struct SdtSector<'a> {
    pub(in crate::dcb::cc) sd: Sector<'a>,
    pub(in crate::dcb::cc) t3_basis: CoreT3Basis,
    shared: Arc<SharedCoreSdt<'a>>,
    pub(in crate::dcb::cc) diagonal: Vec<f64>,
    s_idx: FlatSinglesIdx,
    d_idx: FlatDoublesIdx,
    i_ring_w9: OnceLock<IRingW9Table>,
    pub(in crate::dcb::cc) k: usize,
    pub(in crate::dcb::cc) parity: u8,
}

impl<'a> SdtSector<'a> {
    pub(in crate::dcb::cc) fn new(
        cs: &'a CoulombSpace,
        core: &'a CcsdtCore,
        k: usize,
        parity: u8,
    ) -> Result<Self> {
        ensure!(parity <= 1, "parity must be 0 (even) or 1 (odd)");
        let shared = SharedCoreSdt::new(cs, core)?;
        let sd = Sector::build(shared.hbar.clone(), k, parity);
        Ok(Self::from_parts(shared, sd, k, parity))
    }

    /// Construct a sector reusing an already-built `RadialHBar`, `Hbar3`, and `T3InducedVertices`.
    pub(in crate::dcb::cc) fn from_shared_hbar3(
        hbar: Arc<RadialHBar<'a>>,
        h3: Arc<Hbar3<'a>>,
        active: ActiveTriplesSpace,
        core_t3_basis: Arc<CoreT3Basis>,
        t3: Arc<Vec<f64>>,
        t3_v: Arc<T3InducedVertices>,
        k: usize,
        parity: u8,
    ) -> Result<Self> {
        ensure!(parity <= 1, "parity must be 0 (even) or 1 (odd)");
        let shared = SharedCoreSdt::from_parts(hbar, h3, active, core_t3_basis, t3, t3_v);
        let sd = Sector::build(shared.hbar.clone(), k, parity);
        Ok(Self::from_parts(shared, sd, k, parity))
    }

    pub(in crate::dcb::cc) fn with_symmetry(&self, k: usize, parity: u8) -> Result<Self> {
        ensure!(parity <= 1, "parity must be 0 (even) or 1 (odd)");
        let sd = self.sd.with_symmetry(k, parity)?;
        Ok(Self::from_parts(self.shared.clone(), sd, k, parity))
    }

    fn from_parts(shared: Arc<SharedCoreSdt<'a>>, sd: Sector<'a>, k: usize, parity: u8) -> Self {
        let t3_basis = if k == 0 && parity == 0 {
            (*shared.core_t3_basis).clone()
        } else {
            shared.core_t3_basis.with_symmetry(k, parity)
        };
        let mut diagonal = sd.basis.diagonal.clone();
        diagonal.extend_from_slice(&t3_basis.diagonal);
        let s_idx = FlatSinglesIdx::build(shared.hbar.cs, &sd.basis.singles);
        let d_idx = FlatDoublesIdx::build(&sd.basis.doubles);
        Self { sd, t3_basis, shared, diagonal, s_idx, d_idx, i_ring_w9: OnceLock::new(), k, parity }
    }

    fn i_ring_w9(&self) -> &IRingW9Table {
        self.i_ring_w9.get_or_init(|| {
            let layout = self.shared.i_flat_layout();
            let kf = self.k as f64;
            let hk = hat(kf);
            let n_jv = layout.jv_list.len();
            let n_jc = layout.jc_list.len();
            let n_r = layout.max_jkd + 1;

            let mut p_table = vec![Vec::new(); n_jv * n_jv * n_jc * n_jv * n_r * n_r];
            for (jax_id, &jax2) in layout.jv_list.iter().enumerate() {
                let jax = 0.5 * f64::from(jax2);
                for (ja_id, &ja2) in layout.jv_list.iter().enumerate() {
                    let ja = 0.5 * f64::from(ja2);
                    let jp_lo = (ja - jax).abs().round() as usize;
                    let jp_hi = (ja + jax).round() as usize;
                    for (jk_id, &jk2) in layout.jc_list.iter().enumerate() {
                        let jk = 0.5 * f64::from(jk2);
                        for (jd_id, &jd2) in layout.jv_list.iter().enumerate() {
                            let jd = 0.5 * f64::from(jd2);
                            let jkd_lo0 = (jk - jd).abs().round() as usize;
                            let jkd_hi0 = (jk + jd).round() as usize;
                            let key_base =
                                (((jax_id * n_jv + ja_id) * n_jc + jk_id) * n_jv + jd_id) * n_r;
                            for r in 0..n_r {
                                let rf = r as f64;
                                let s_lo = r.abs_diff(self.k);
                                let s_hi = (r + self.k).min(n_r - 1);
                                for s in s_lo..=s_hi {
                                    let sf = s as f64;
                                    let base = hk * hat(sf) * hat(rf);
                                    let slot = &mut p_table[(key_base + r) * n_r + s];
                                    for jp in jp_lo..=jp_hi {
                                        let jpf = jp as f64;
                                        let jkd_lo = jkd_lo0.max(jp.abs_diff(self.k));
                                        let jkd_hi = jkd_hi0.min(jp + self.k);
                                        for jkd in jkd_lo..=jkd_hi {
                                            let jkdf = jkd as f64;
                                            let w9 = base
                                                * phase(ja + jax - jpf)
                                                * hat(jpf)
                                                * hat(jkdf)
                                                * wigner9j(jax, ja, jpf, jk, jd, jkdf, sf, rf, kf);
                                            if w9 != 0.0 {
                                                slot.push((jp as u8, jkd as u8, w9));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let mut h_table = vec![Vec::new(); n_jv * n_jc * n_jc * n_jc * n_r * n_r];
            for (jc_id, &jc2) in layout.jv_list.iter().enumerate() {
                let jc = 0.5 * f64::from(jc2);
                for (jl_id, &jl2) in layout.jc_list.iter().enumerate() {
                    let jl = 0.5 * f64::from(jl2);
                    let jcl_lo0 = (jc - jl).abs().round() as usize;
                    let jcl_hi0 = (jc + jl).round() as usize;
                    for (ji_id, &ji2) in layout.jc_list.iter().enumerate() {
                        let ji = 0.5 * f64::from(ji2);
                        for (jj_id, &jj2) in layout.jc_list.iter().enumerate() {
                            let jj = 0.5 * f64::from(jj2);
                            let jh_lo = (ji - jj).abs().round() as usize;
                            let jh_hi = (ji + jj).round() as usize;
                            let key_base =
                                (((jc_id * n_jc + jl_id) * n_jc + ji_id) * n_jc + jj_id) * n_r;
                            for r in 0..n_r {
                                let rf = r as f64;
                                let s_lo = r.abs_diff(self.k);
                                let s_hi = (r + self.k).min(n_r - 1);
                                for s in s_lo..=s_hi {
                                    let sf = s as f64;
                                    let base = hk * hat(sf) * hat(rf);
                                    let slot = &mut h_table[(key_base + r) * n_r + s];
                                    for jh in jh_lo..=jh_hi {
                                        let jhf = jh as f64;
                                        let jcl_lo = jcl_lo0.max(jh.abs_diff(self.k));
                                        let jcl_hi = jcl_hi0.min(jh + self.k);
                                        for jcl in jcl_lo..=jcl_hi {
                                            let jclf = jcl as f64;
                                            let w9 = base
                                                * hat(jhf)
                                                * hat(jclf)
                                                * wigner9j(jc, jl, jclf, ji, jj, jhf, sf, rf, kf);
                                            if w9 != 0.0 {
                                                slot.push((jh as u8, jcl as u8, w9));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            IRingW9Table { n_jv, n_jc, n_r, p_table, h_table }
        })
    }

    #[inline]
    pub(in crate::dcb::cc) fn dimension(&self) -> usize {
        self.diagonal.len()
    }

    #[inline]
    pub(in crate::dcb::cc) fn sd_dim(&self) -> usize {
        self.sd.basis.diagonal.len()
    }

    #[inline]
    pub(super) fn hbar(&self) -> &Arc<RadialHBar<'a>> {
        &self.shared.hbar
    }

    #[inline]
    pub(super) fn h3(&self) -> &Arc<Hbar3<'a>> {
        &self.shared.h3
    }

    #[inline]
    pub(super) fn active(&self) -> &ActiveTriplesSpace {
        &self.shared.active
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn apply_33_core_cross_test(
        &self,
        bra: &CoreT3Basis,
        ket: &CoreT3Basis,
        x: &[f64],
    ) -> Vec<f64> {
        self.shared.h3.apply_33_core_cross(bra, ket, x)
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn apply_33_core_test(
        &self,
        basis: &CoreT3Basis,
        x: &[f64],
    ) -> Vec<f64> {
        self.shared.h3.apply_33_core(basis, x, false)
    }

    #[inline]
    pub(super) fn get_w_oooo(&self, jh: usize, m: usize, l: usize, i: usize, j: usize) -> f64 {
        self.shared.get_w_oooo(jh, m, l, i, j)
    }

    #[inline]
    pub(super) fn s_idx(&self, a: usize, i: usize) -> Option<usize> {
        self.s_idx.get(a, i)
    }

    #[inline]
    pub(super) fn core_t3_basis(&self) -> &CoreT3Basis {
        &self.shared.core_t3_basis
    }

    #[inline]
    pub(super) fn core_t3(&self) -> &[f64] {
        &self.shared.t3
    }

    #[inline]
    pub(super) fn has_core_t3(&self) -> bool {
        self.shared.has_t3()
    }

    #[inline]
    pub(super) fn d_idx(
        &self,
        a: usize,
        b: usize,
        jp: usize,
        i: usize,
        j: usize,
        jh: usize,
    ) -> Option<usize> {
        self.d_idx.get(a, b, jp, i, j, jh)
    }

    pub(in crate::dcb::cc) fn build_plan(&self) -> SdtSectorPlan {
        let core_33 = self.shared.h3.build_core_33_plan(&self.t3_basis);
        let sdt_3sd = self.build_sdt_3sd_plan();
        let dwph = self.build_dwph_apply_plan();
        let active_sd =
            (!self.t3_basis.is_empty()).then(|| self.build_active_sd_plan(&sdt_3sd, &dwph));
        SdtSectorPlan { core_33, sdt_3sd, dwph, active_sd }
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn build_plan_streamed_w_vvvv(&self) -> SdtSectorPlan {
        let core_33 = self.shared.h3.build_core_33_plan(&self.t3_basis);
        let sdt_3sd = self.build_sdt_3sd_plan();
        let dwph = self.build_dwph_apply_plan();
        let active_sd = (!self.t3_basis.is_empty())
            .then(|| self.build_active_sd_plan_with_budget(&sdt_3sd, &dwph, 0, 0));
        SdtSectorPlan { core_33, sdt_3sd, dwph, active_sd }
    }

    fn build_active_sd_plan(&self, sdt_3sd: &Sdt3SdPlan, dwph: &DwPhApplyPlan) -> ActiveSdPlan {
        const MAX_W_VVVV_CACHE_BYTES: usize = 64 * 1024 * 1024;
        const MAX_W_VVVV_SCRATCH_BYTES: usize = 64 * 1024 * 1024;
        self.build_active_sd_plan_with_budget(
            sdt_3sd,
            dwph,
            MAX_W_VVVV_CACHE_BYTES,
            MAX_W_VVVV_SCRATCH_BYTES,
        )
    }

    fn build_active_sd_plan_with_budget(
        &self,
        sdt_3sd: &Sdt3SdPlan,
        dwph: &DwPhApplyPlan,
        max_w_vvvv_cache_bytes: usize,
        max_w_vvvv_scratch_bytes: usize,
    ) -> ActiveSdPlan {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let n_orbs = cs.orbs.len();
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let kf = self.k as f64;
        let par = usize::from(self.parity);
        let j2_of = |o: usize| (2.0 * cs.orbs[o].j).round() as u8;

        // Exact active orbital sets from bra `self.t3_basis` (external `a, b, i, j, k, c`).
        let mut act_v = vec![false; n_orbs];
        let mut act_c = vec![false; n_orbs];
        for p_tr in &self.t3_basis.particles {
            for pp in &p_tr.peel {
                act_v[pp.p] = true;
                act_v[pp.q] = true;
                act_v[pp.spectator] = true;
            }
        }
        for h_tr in &self.t3_basis.holes {
            for hh in &h_tr.peel {
                act_c[hh.p] = true;
                act_c[hh.q] = true;
                act_c[hh.spectator] = true;
            }
        }
        // Ket `core_t3_basis` orbitals for `dW_ph` `(d, m)` rows (sound even if a sector omits an orbital).
        let mut core_act_v = vec![false; n_orbs];
        let mut core_act_c = vec![false; n_orbs];
        for p_tr in &self.shared.core_t3_basis.particles {
            for pp in &p_tr.peel {
                core_act_v[pp.p] = true;
                core_act_v[pp.q] = true;
                core_act_v[pp.spectator] = true;
            }
        }
        for h_tr in &self.shared.core_t3_basis.holes {
            for hh in &h_tr.peel {
                core_act_c[hh.p] = true;
                core_act_c[hh.q] = true;
                core_act_c[hh.spectator] = true;
            }
        }
        // Union `core_act` into `dw_dm` only; keep `proj_i` strictly tied to `sdt_3sd` / `act_v` / `act_c`.
        let max_v = cs.virt_indices.iter().map(|&v| cs.orbs[v].j).fold(0.0_f64, f64::max);
        let max_c = cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max);
        let max_jp = (2.0 * max_v).round() as usize;
        let max_jh = (2.0 * max_c).round() as usize;
        let max_jkd = (max_v + max_c).round() as usize;

        // 1. Plan-local `proj_i`: `ab` from `p_blocks`, `ij` from `h_blocks`, `k` active & `d` FULL, `c` active & `l` FULL.
        let mut ab_list = Vec::new();
        let mut ab_flat = vec![u32::MAX; (max_jp + 1) * nv * nv];
        for blk in &sdt_3sd.p_blocks {
            if blk.kd_list.is_empty() {
                continue;
            }
            for &(a, b) in &blk.pq_list {
                let slot = (blk.jp * nv + h.pos[a]) * nv + h.pos[b];
                if ab_flat[slot] == u32::MAX {
                    ab_flat[slot] = ab_list.len() as u32;
                    ab_list.push((blk.jp, a, b));
                }
            }
        }
        let mut kd_list = Vec::new();
        let mut kd_flat = vec![u32::MAX; (max_jkd + 1) * nc * nv];
        for jkd in 0..=max_jkd {
            for &k in &cs.core_indices {
                if !act_c[k] {
                    continue;
                }
                let jk = cs.orbs[k].j;
                for &d in &cs.virt_indices {
                    if !triangle(jk, cs.orbs[d].j, jkd as f64) {
                        continue;
                    }
                    kd_flat[(jkd * nc + h.pos[k]) * nv + h.pos[d]] = kd_list.len() as u32;
                    kd_list.push((jkd, k, d));
                }
            }
        }
        let mut ij_list = Vec::new();
        let mut ij_flat = vec![u32::MAX; (max_jh + 1) * nc * nc];
        for blk in &sdt_3sd.h_blocks {
            if blk.lc_list.is_empty() {
                continue;
            }
            for &(i, j) in &blk.pq_list {
                let slot = (blk.jh * nc + h.pos[i]) * nc + h.pos[j];
                if ij_flat[slot] == u32::MAX {
                    ij_flat[slot] = ij_list.len() as u32;
                    ij_list.push((blk.jh, i, j));
                }
            }
        }
        let mut cl_list = Vec::new();
        let mut cl_flat = vec![u32::MAX; (max_jkd + 1) * nv * nc];
        for jcl in 0..=max_jkd {
            for &c in &cs.virt_indices {
                if !act_v[c] {
                    continue;
                }
                let jc = cs.orbs[c].j;
                for &l in &cs.core_indices {
                    if !triangle(jc, cs.orbs[l].j, jcl as f64) {
                        continue;
                    }
                    cl_flat[(jcl * nv + h.pos[c]) * nc + h.pos[l]] = cl_list.len() as u32;
                    cl_list.push((jcl, c, l));
                }
            }
        }
        let base_i = self.shared.i_flat_layout();
        let proj_i = IFlatLayout {
            nv,
            nc,
            max_jp,
            max_jkd,
            ab_list,
            ab_flat,
            kd_list,
            kd_flat,
            ij_list,
            ij_flat,
            cl_list,
            cl_flat,
            jv_list: base_i.jv_list.clone(),
            jc_list: base_i.jc_list.clone(),
            orb_jv_id: base_i.orb_jv_id.clone(),
            orb_jc_id: base_i.orb_jc_id.clone(),
        };

        // 2. Precompute exact `X2PhBucket` linear maps + rectangular ring & Stage C matrices.
        let ring_vp = self.shared.ring_vp_blocks();
        let vp_oovv_all = self.shared.vp_oovv_ph();
        let mut bucket_map: HashMap<(usize, usize), usize> = HashMap::default();
        let mut sak_maps: Vec<HashMap<(usize, usize, usize), u32>> = Vec::new();
        let mut sak_lists: Vec<Vec<(usize, usize, usize)>> = Vec::new();
        let mut em_maps: Vec<HashMap<(usize, usize), u32>> = Vec::new();
        let mut em_lists: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut b_entries: Vec<Vec<(u32, u32, u32, f64)>> = Vec::new(); // (di, sak_row, em_col, coef)
        let mut b_meta: Vec<(usize, usize)> = Vec::new();
        let mut c9_cache = FastU64F64Cache::new();

        for (di, d) in self.sd.basis.doubles.iter().enumerate() {
            let (jpx, jhx) = (d.jp as f64, d.jh as f64);
            let h_px = hat(jpx) * hat(jhx);
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(ax, e, wp) in &p_legs[..np] {
                if !act_v[ax] {
                    continue;
                }
                let (jax, je) = (cs.orbs[ax].j, cs.orbs[e].j);
                let (jax2, je2) = (j2_of(ax), j2_of(e));
                let le = cs.orbs[e].l;
                for &(k, m, wh) in &h_legs[..nh] {
                    if !act_c[k] {
                        continue;
                    }
                    let (jk, jm) = (cs.orbs[k].j, cs.orbs[m].j);
                    let (jk2, jm2) = (j2_of(k), j2_of(m));
                    let par_em = (le + cs.orbs[m].l) % 2;
                    let r_lo = (je - jm).abs().round() as usize;
                    let r_hi = (je + jm).round() as usize;
                    let s_lo0 = (jax - jk).abs().round() as usize;
                    let s_hi0 = (jax + jk).round() as usize;
                    let w_base = wp * wh * h_px;
                    for r in r_lo..=r_hi {
                        let s_lo = s_lo0.max(r.abs_diff(self.k));
                        let s_hi = s_hi0.min(r + self.k);
                        if s_lo > s_hi {
                            continue;
                        }
                        let b_id = *bucket_map.entry((r, par_em)).or_insert_with(|| {
                            let id = b_meta.len();
                            b_meta.push((r, par_em));
                            sak_maps.push(HashMap::default());
                            sak_lists.push(Vec::new());
                            em_maps.push(HashMap::default());
                            em_lists.push(Vec::new());
                            b_entries.push(Vec::new());
                            id
                        });
                        for s in s_lo..=s_hi {
                            let key = u64::from_ne_bytes([
                                jax2, je2, d.jp as u8, jk2, jm2, d.jh as u8, s as u8, r as u8,
                            ]);
                            let w9 = c9_cache.get_or_insert_with(key, || {
                                hat(s as f64)
                                    * hat(r as f64)
                                    * wigner9j(jax, je, jpx, jk, jm, jhx, s as f64, r as f64, kf)
                            });
                            if w9 != 0.0 {
                                let sak_row =
                                    *sak_maps[b_id].entry((s, ax, k)).or_insert_with(|| {
                                        let idx = sak_lists[b_id].len() as u32;
                                        sak_lists[b_id].push((s, ax, k));
                                        idx
                                    });
                                let em_col = *em_maps[b_id].entry((e, m)).or_insert_with(|| {
                                    let idx = em_lists[b_id].len() as u32;
                                    em_lists[b_id].push((e, m));
                                    idx
                                });
                                b_entries[b_id].push((di as u32, sak_row, em_col, w_base * w9));
                            }
                        }
                    }
                }
            }
        }

        let has_t3 = self.shared.has_t3();
        let mut x2ph_buckets = Vec::new();
        for (b_id, &(r, par_em)) in b_meta.iter().enumerate() {
            let em_list = &em_lists[b_id];
            let sak_list = std::mem::take(&mut sak_lists[b_id]);
            let n_em = em_list.len();
            let n_sak = sak_list.len();
            if n_em == 0 || n_sak == 0 {
                continue;
            }
            let (ad_list, vp_p, lj_list, vp_h) = match ring_vp.get(&(r, par_em)) {
                Some(vblk) => {
                    let ad_act: Vec<(usize, usize)> =
                        vblk.ad_list.iter().copied().filter(|&(a_out, _d)| act_v[a_out]).collect();
                    let ad_cols: Vec<usize> = vblk
                        .ad_list
                        .iter()
                        .enumerate()
                        .filter_map(|(c, &(a_out, _))| act_v[a_out].then_some(c))
                        .collect();
                    let mut vp_p_mat = Mat::zeros(n_em, ad_act.len());
                    for (ec, &em) in em_list.iter().enumerate() {
                        if let Some(&src_r) = vblk.em_map.get(&em) {
                            for (dc, &sc) in ad_cols.iter().enumerate() {
                                vp_p_mat[(ec, dc)] = vblk.vp_p[(src_r, sc)];
                            }
                        }
                    }
                    let lj_act: Vec<(usize, usize)> =
                        vblk.lj_list.iter().copied().filter(|&(_l, j_out)| act_c[j_out]).collect();
                    let lj_cols: Vec<usize> = vblk
                        .lj_list
                        .iter()
                        .enumerate()
                        .filter_map(|(c, &(_, j_out))| act_c[j_out].then_some(c))
                        .collect();
                    let mut vp_h_mat = Mat::zeros(n_em, lj_act.len());
                    for (ec, &em) in em_list.iter().enumerate() {
                        if let Some(&src_r) = vblk.em_map.get(&em) {
                            for (dc, &sc) in lj_cols.iter().enumerate() {
                                vp_h_mat[(ec, dc)] = vblk.vp_h[(src_r, sc)];
                            }
                        }
                    }
                    (ad_act, vp_p_mat, lj_act, vp_h_mat)
                }
                None => (Vec::new(), Mat::zeros(0, 0), Vec::new(), Mat::zeros(0, 0)),
            };
            let (dm_list, vp_oovv) = if has_t3 {
                match vp_oovv_all.get(&(r, par_em)) {
                    Some(vblk) => {
                        let dm_act: Vec<(usize, usize)> = vblk
                            .en_list
                            .iter()
                            .copied()
                            .filter(|&(d, m)| core_act_v[d] && core_act_c[m])
                            .collect();
                        let dm_cols: Vec<usize> = vblk
                            .en_list
                            .iter()
                            .enumerate()
                            .filter_map(|(c, &(d, m))| {
                                (core_act_v[d] && core_act_c[m]).then_some(c)
                            })
                            .collect();
                        let mut mat = Mat::zeros(n_em, dm_act.len());
                        for (ec, &em) in em_list.iter().enumerate() {
                            if let Some(&src_r) = vblk.en_map.get(&em) {
                                for (dc, &sc) in dm_cols.iter().enumerate() {
                                    mat[(ec, dc)] = vblk.vp_mat[(src_r, sc)];
                                }
                            }
                        }
                        (dm_act, mat)
                    }
                    None => (Vec::new(), Mat::zeros(0, 0)),
                }
            } else {
                (Vec::new(), Mat::zeros(0, 0))
            };
            if ad_list.is_empty() && lj_list.is_empty() && dm_list.is_empty() {
                continue;
            }
            // Deduplicate and pack `(di, out_slot, coef)` using `usize` slots to prevent u32 overflow.
            let mut merged: HashMap<(u32, usize), f64> =
                HashMap::with_capacity_and_hasher(b_entries[b_id].len(), Default::default());
            for &(di, sak_row, em_col, coef) in &b_entries[b_id] {
                let slot = (em_col as usize) * n_sak + (sak_row as usize);
                *merged.entry((di, slot)).or_insert(0.0) += coef;
            }
            let mut entries: Vec<(u32, usize, f64)> = merged
                .into_iter()
                .filter_map(|((di, slot), v)| (v != 0.0).then_some((di, slot, v)))
                .collect();
            entries.sort_unstable_by_key(|&(di, slot, _)| (di, slot));
            x2ph_buckets.push(X2PhBucket {
                r,
                n_sak,
                n_em,
                sak_list,
                entries,
                ad_list,
                vp_p,
                lj_list,
                vp_h,
                dm_list,
                vp_oovv,
            });
        }

        // 3. Active `(jp, par_vv)` channel jobs for #1 `[W_{vvvv}, X_1] -> ivvov_flat`.
        //    Since `L_ch = particle_action(ch) - subtract_fvv_pair(jp, pairs)` is independent
        //    of `d` and only `active_rows` are ever read, extract `w_act` `(n_act x n_used)` ONCE
        //    via one transposed call on `e_act`.
        let hk = hat(kf);
        let n_kd = proj_i.kd_list.len();
        let n_cl = proj_i.cl_list.len();
        let mut cached_w_vvvv_bytes = 0usize;
        let mut w_vvvv_jobs = Vec::new();
        if !proj_i.ab_list.is_empty() && n_kd > 0 {
            for jp in 0..=max_jp {
                for par_vv in 0usize..=1 {
                    let pairs = vv_pairs_for(cs, jp, par_vv);
                    if pairs.is_empty() {
                        continue;
                    }
                    let active_rows: Vec<(usize, usize)> = pairs
                        .iter()
                        .enumerate()
                        .filter_map(|(r_idx, &(a, b))| {
                            let ab_id = proj_i.ab_flat[(jp * nv + h.pos[a]) * nv + h.pos[b]];
                            (ab_id != u32::MAX).then_some((r_idx, ab_id as usize))
                        })
                        .collect();
                    if active_rows.is_empty() {
                        continue;
                    }
                    let pair_row: HashMap<(usize, usize), usize> =
                        pairs.iter().enumerate().map(|(r, &p)| (p, r)).collect();
                    let (ch, _, nrows) = h.ladders.particle_row(jp, pairs[0].0, pairs[0].1);
                    let par_kd = (par + par_vv) % 2;
                    let mut col_kd_ids = Vec::new();
                    let mut raw_terms: Vec<(usize, u32, u32, f64)> = Vec::new();
                    for &d in &cs.virt_indices {
                        let jd = cs.orbs[d].j;
                        let d_pos = h.pos[d];
                        for &k in &cs.core_indices {
                            if !act_c[k] {
                                continue;
                            }
                            let jk = cs.orbs[k].j;
                            if (cs.orbs[k].l + cs.orbs[d].l) % 2 != par_kd {
                                continue;
                            }
                            let lo = (jk - jd).abs().round() as usize;
                            let hi = (jk + jd).round() as usize;
                            for jkd in lo..=hi {
                                if !triangle(jp as f64, jkd as f64, kf) {
                                    continue;
                                }
                                let kd_id = proj_i.kd_flat[(jkd * nc + h.pos[k]) * nv + d_pos];
                                if kd_id == u32::MAX {
                                    continue;
                                }
                                let col_idx = col_kd_ids.len() as u32;
                                let mut col_has_term = false;
                                for &e in &cs.virt_indices {
                                    let Some(si) = self.s_idx.get(e, k) else { continue };
                                    if e == d && !jp.is_multiple_of(2) {
                                        continue;
                                    }
                                    let je = cs.orbs[e].j;
                                    if (cs.orbs[e].l + cs.orbs[d].l) % 2 != par_vv
                                        || !triangle(je, jd, jp as f64)
                                    {
                                        continue;
                                    }
                                    let (lo_e, hi_e, sgn) = canon_pair(cs, e, d, jp);
                                    let row = pair_row[&(lo_e, hi_e)];
                                    let coeff =
                                        sgn * lift(je, jk, jd, jp as f64, jkd as f64, kf) * hk
                                            / pair_norm(e, d);
                                    if coeff != 0.0 {
                                        raw_terms.push((row, col_idx, si as u32, coeff));
                                        col_has_term = true;
                                    }
                                }
                                if col_has_term {
                                    col_kd_ids.push(kd_id as usize);
                                }
                            }
                        }
                    }
                    if raw_terms.is_empty() {
                        continue;
                    }
                    let mut used_rows: Vec<usize> = raw_terms.iter().map(|t| t.0).collect();
                    used_rows.sort_unstable();
                    used_rows.dedup();
                    let mut row_remap = vec![u32::MAX; nrows];
                    for (u_loc, &r_full) in used_rows.iter().enumerate() {
                        row_remap[r_full] = u_loc as u32;
                    }
                    let x1_terms: Vec<(u32, u32, u32, f64)> = raw_terms
                        .into_iter()
                        .map(|(r_full, c, si, coeff)| (row_remap[r_full], c, si, coeff))
                        .collect();
                    let n_act = active_rows.len();
                    let n_used = used_rows.len();
                    let active_ab_ids: Vec<usize> =
                        active_rows.iter().map(|&(_, ab_id)| ab_id).collect();
                    let scratch_bytes =
                        nrows.saturating_mul(n_act).saturating_mul(2 * std::mem::size_of::<f64>());
                    let w_act_bytes =
                        n_act.saturating_mul(n_used).saturating_mul(std::mem::size_of::<f64>());
                    let op = if scratch_bytes <= max_w_vvvv_scratch_bytes
                        && cached_w_vvvv_bytes.saturating_add(w_act_bytes) <= max_w_vvvv_cache_bytes
                    {
                        let mut e_act: Mat<f64> = Mat::zeros(nrows, n_act);
                        for (a, &(r_idx, _)) in active_rows.iter().enumerate() {
                            e_act[(r_idx, a)] = 1.0;
                        }
                        let mut wt: Mat<f64> = Mat::zeros(nrows, n_act);
                        h.ladders.particle_action(ch, &e_act, &mut wt, true);
                        subtract_fvv_pair(h, jp, &pairs, &e_act, &mut wt, true);
                        let mut w_act: Mat<f64> = Mat::zeros(n_act, n_used);
                        for (u, &r_full) in used_rows.iter().enumerate() {
                            for a in 0..n_act {
                                w_act[(a, u)] = wt[(r_full, a)];
                            }
                        }
                        cached_w_vvvv_bytes += w_act_bytes;
                        WVvvvOp::Cached(w_act)
                    } else {
                        WVvvvOp::Streamed {
                            ch,
                            jp,
                            par_vv,
                            nrows,
                            active_full_rows: active_rows.iter().map(|&(r_idx, _)| r_idx).collect(),
                            used_full_rows: used_rows,
                        }
                    };
                    w_vvvv_jobs.push(WVvvvChannelJob {
                        active_ab_ids,
                        col_kd_ids,
                        n_used,
                        op,
                        x1_terms,
                    });
                }
            }
        }

        // 3b. Precomputed BLAS-3 buckets for #2 `[W_{vovo}, X_1] -> ivvov_flat`,
        //     grouped by `(jkd, par_kd, pa)`.
        let mut sgl2_buckets = Vec::new();
        if n_kd > 0 && !proj_i.ab_list.is_empty() {
            let mut kd_groups: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for (kd_id, &(_jkd, k, d)) in proj_i.kd_list.iter().enumerate() {
                let par_kd = (cs.orbs[k].l + cs.orbs[d].l) % 2;
                kd_groups.entry((_jkd, par_kd)).or_default().push(kd_id);
            }
            let mut ab_by_par_pa: BTreeMap<(usize, usize), Vec<(usize, usize, usize, f64)>> =
                BTreeMap::new();
            for (ab_id, &(jp, a, b)) in proj_i.ab_list.iter().enumerate() {
                let par_ab = (cs.orbs[a].l + cs.orbs[b].l) % 2;
                let p_legs = pair_legs(cs, a, b, jp);
                let np = pair_leg_count(a, b);
                for &(pa, pb, wp) in &p_legs[..np] {
                    ab_by_par_pa.entry((par_ab, pa)).or_default().push((ab_id, jp, pb, wp));
                }
            }
            for ((jkd, par_kd), kd_ids) in kd_groups {
                let par_ab = (par + par_kd) % 2;
                let jkdf = jkd as f64;
                for &pa in &cs.virt_indices {
                    if !act_v[pa] {
                        continue;
                    }
                    let Some(ab_legs) = ab_by_par_pa.get(&(par_ab, pa)) else { continue };
                    let ja = cs.orbs[pa].j;
                    // Keep only `m` that have at least one valid `s_idx` with some matching leg AND
                    // at least one nonzero `w_vovo` across `kd_ids`.
                    let mut m_list = Vec::new();
                    for &m in &cs.core_indices {
                        let any_leg = ab_legs.iter().any(|&(_, jp, pb, _)| {
                            triangle(jp as f64, jkdf, kf) && self.s_idx.get(pb, m).is_some()
                        });
                        if !any_leg {
                            continue;
                        }
                        let any_w = kd_ids.iter().any(|&kd_id| {
                            let (_, k, d) = proj_i.kd_list[kd_id];
                            self.shared.get_w_vovo(jkd, pa, m, k, d) != 0.0
                        });
                        if any_w {
                            m_list.push(m);
                        }
                    }
                    if m_list.is_empty() {
                        continue;
                    }
                    let mut ab_loc_map: HashMap<usize, u32> = HashMap::default();
                    let mut ab_ids = Vec::new();
                    let mut x1_terms = Vec::new();
                    for &(ab_id, jp, pb, wp) in ab_legs {
                        if !triangle(jp as f64, jkdf, kf) {
                            continue;
                        }
                        let jb = cs.orbs[pb].j;
                        for (m_loc, &m) in m_list.iter().enumerate() {
                            let Some(si) = self.s_idx.get(pb, m) else { continue };
                            let jm = cs.orbs[m].j;
                            let sw = phase(ja + jm - jkdf + ja + jb - jp as f64);
                            let coeff = -wp * sw * lift(jb, jm, ja, jp as f64, jkdf, kf) * hk;
                            if coeff != 0.0 {
                                let ab_loc = *ab_loc_map.entry(ab_id).or_insert_with(|| {
                                    let idx = ab_ids.len() as u32;
                                    ab_ids.push(ab_id);
                                    idx
                                });
                                x1_terms.push((ab_loc, m_loc as u32, si as u32, coeff));
                            }
                        }
                    }
                    if x1_terms.is_empty() {
                        continue;
                    }
                    let n_m = m_list.len();
                    let mut w_mat = Mat::zeros(n_m, kd_ids.len());
                    for (c, &kd_id) in kd_ids.iter().enumerate() {
                        let (_, k, d) = proj_i.kd_list[kd_id];
                        for (r, &m) in m_list.iter().enumerate() {
                            w_mat[(r, c)] = self.shared.get_w_vovo(jkd, pa, m, k, d);
                        }
                    }
                    sgl2_buckets.push(Sgl2Bucket {
                        ab_ids,
                        kd_ids: kd_ids.clone(),
                        n_m,
                        w_mat,
                        x1_terms,
                    });
                }
            }
        }

        // 3c. Precomputed sparse linear map for #5 `[W_{oooo}, X_1] -> ivooo_flat`.
        let mut sgl5_terms = Vec::new();
        if n_cl > 0 && !proj_i.ij_list.is_empty() {
            for (ij_id, &(jh, i, j)) in proj_i.ij_list.iter().enumerate() {
                let par_ij = (cs.orbs[i].l + cs.orbs[j].l) % 2;
                let jhf = jh as f64;
                let row_off = ij_id * n_cl;
                for (cl_id, &(jcl, c, l)) in proj_i.cl_list.iter().enumerate() {
                    if (par_ij + cs.orbs[c].l + cs.orbs[l].l) % 2 != par
                        || !triangle(jhf, jcl as f64, kf)
                    {
                        continue;
                    }
                    let jc = cs.orbs[c].j;
                    let jl = cs.orbs[l].j;
                    let jclf = jcl as f64;
                    let flat_idx = row_off + cl_id;
                    for &m in &cs.core_indices {
                        let Some(si) = self.s_idx.get(c, m) else { continue };
                        let woo = self.shared.get_w_oooo(jh, m, l, i, j);
                        if woo == 0.0 {
                            continue;
                        }
                        let jm = cs.orbs[m].j;
                        let coeff = (woo / pair_norm(m, l)) * lift(jc, jm, jl, jclf, jhf, kf) * hk;
                        if coeff != 0.0 {
                            sgl5_terms.push((flat_idx, si as u32, coeff));
                        }
                    }
                }
            }
        }

        // 3d. Precomputed BLAS-3 buckets for #6 `[W_{vovo}, X_1] -> ivooo_flat`,
        //     grouped by `(jcl, par_cl, hi)`.
        let mut sgl6_buckets = Vec::new();
        if n_cl > 0 && !proj_i.ij_list.is_empty() {
            let mut cl_groups: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
            for (cl_id, &(jcl, c, l)) in proj_i.cl_list.iter().enumerate() {
                let par_cl = (cs.orbs[c].l + cs.orbs[l].l) % 2;
                cl_groups.entry((jcl, par_cl)).or_default().push(cl_id);
            }
            let mut ij_by_par_hi: BTreeMap<(usize, usize), Vec<(usize, usize, usize, f64)>> =
                BTreeMap::new();
            for (ij_id, &(jh, i, j)) in proj_i.ij_list.iter().enumerate() {
                let par_ij = (cs.orbs[i].l + cs.orbs[j].l) % 2;
                let h_legs = pair_legs(cs, i, j, jh);
                let nh = pair_leg_count(i, j);
                for &(hi, hj, wh) in &h_legs[..nh] {
                    ij_by_par_hi.entry((par_ij, hi)).or_default().push((ij_id, jh, hj, wh));
                }
            }
            for ((jcl, par_cl), cl_ids) in cl_groups {
                let par_ij = (par + par_cl) % 2;
                let jclf = jcl as f64;
                for &hi in &cs.core_indices {
                    if !act_c[hi] {
                        continue;
                    }
                    let Some(ij_legs) = ij_by_par_hi.get(&(par_ij, hi)) else { continue };
                    let ji = cs.orbs[hi].j;
                    let mut e_list = Vec::new();
                    for &e in &cs.virt_indices {
                        let any_leg = ij_legs.iter().any(|&(_, jh, hj, _)| {
                            triangle(jh as f64, jclf, kf) && self.s_idx.get(e, hj).is_some()
                        });
                        if !any_leg {
                            continue;
                        }
                        let any_w = cl_ids.iter().any(|&cl_id| {
                            let (_, c, l) = proj_i.cl_list[cl_id];
                            self.shared.get_w_vovo(jcl, c, l, hi, e) != 0.0
                        });
                        if any_w {
                            e_list.push(e);
                        }
                    }
                    if e_list.is_empty() {
                        continue;
                    }
                    let mut ij_loc_map: HashMap<usize, u32> = HashMap::default();
                    let mut ij_ids = Vec::new();
                    let mut x1_terms = Vec::new();
                    for &(ij_id, jh, hj, wh) in ij_legs {
                        let jhf = jh as f64;
                        if !triangle(jhf, jclf, kf) {
                            continue;
                        }
                        let jj = cs.orbs[hj].j;
                        for (e_loc, &e) in e_list.iter().enumerate() {
                            let Some(si) = self.s_idx.get(e, hj) else { continue };
                            let je = cs.orbs[e].j;
                            let coeff =
                                wh * phase(ji + jj - jhf) * lift(je, jj, ji, jclf, jhf, kf) * hk;
                            if coeff != 0.0 {
                                let ij_loc = *ij_loc_map.entry(ij_id).or_insert_with(|| {
                                    let idx = ij_ids.len() as u32;
                                    ij_ids.push(ij_id);
                                    idx
                                });
                                x1_terms.push((ij_loc, e_loc as u32, si as u32, coeff));
                            }
                        }
                    }
                    if x1_terms.is_empty() {
                        continue;
                    }
                    let n_e = e_list.len();
                    let mut w_mat = Mat::zeros(n_e, cl_ids.len());
                    for (c_idx, &cl_id) in cl_ids.iter().enumerate() {
                        let (_, c, l) = proj_i.cl_list[cl_id];
                        for (r_idx, &e) in e_list.iter().enumerate() {
                            let je = cs.orbs[e].j;
                            let gv =
                                -phase(je + ji - jclf) * self.shared.get_w_vovo(jcl, c, l, hi, e);
                            w_mat[(r_idx, c_idx)] = gv;
                        }
                    }
                    sgl6_buckets.push(Sgl6Bucket {
                        ij_ids,
                        cl_ids: cl_ids.clone(),
                        n_e,
                        w_mat,
                        x1_terms,
                    });
                }
            }
        }

        // 4. Active `dW_ph` jobs (`a in V_3, k in O_3` columns, `d in core_V_3, m in core_O_3` rows).
        let mut dw_ak_jobs = Vec::new();
        for (k_pos, &k_orb) in cs.core_indices.iter().enumerate() {
            if !act_c[k_orb] {
                continue;
            }
            for (a_pos, &a) in cs.virt_indices.iter().enumerate() {
                if act_v[a] {
                    dw_ak_jobs.push((k_pos, a_pos));
                }
            }
        }
        let mut dw_dm_rows = Vec::new();
        for (m_pos, &m) in cs.core_indices.iter().enumerate() {
            if !core_act_c[m] {
                continue;
            }
            for (d_pos, &d) in cs.virt_indices.iter().enumerate() {
                if core_act_v[d] {
                    dw_dm_rows.push((m_pos, d_pos));
                }
            }
        }
        let (lad_hhvo_blocks, lad_ovvv_blocks) = if max_w_vvvv_cache_bytes > cached_w_vvvv_bytes {
            let hk = hat(kf);
            let mut rem = max_w_vvvv_cache_bytes.saturating_sub(cached_w_vvvv_bytes);
            let mut peak_scratch = 0usize;
            let build_hhvo = |rem: &mut usize, peak_scratch: &mut usize| -> Option<Vec<LadBlock>> {
                if proj_i.kd_list.is_empty() {
                    return Some(Vec::new());
                }
                let mut by_key: std::collections::BTreeMap<
                    (usize, usize),
                    (
                        HashMap<u32, u32>,
                        Vec<u32>,
                        HashMap<(usize, usize), u32>,
                        Vec<(usize, usize)>,
                        Vec<(u32, u32, u32)>,
                    ),
                > = std::collections::BTreeMap::new();
                for (di, d_st) in self.sd.basis.doubles.iter().enumerate() {
                    let di_u32 = u32::try_from(di).ok()?;
                    let ab_id = proj_i.ab_flat[(d_st.jp * nv + h.pos[d_st.a]) * nv + h.pos[d_st.b]];
                    if ab_id == u32::MAX {
                        continue;
                    }
                    let par_mn = (cs.orbs[d_st.i].l + cs.orbs[d_st.j].l) % 2;
                    let b = by_key.entry((d_st.jh, par_mn)).or_default();
                    let r = match b.0.get(&ab_id) {
                        Some(&idx) => idx,
                        None => {
                            let idx = u32::try_from(b.1.len()).ok()?;
                            b.1.push(ab_id);
                            b.0.insert(ab_id, idx);
                            idx
                        }
                    };
                    let c = match b.2.get(&(d_st.i, d_st.j)) {
                        Some(&idx) => idx,
                        None => {
                            let idx = u32::try_from(b.3.len()).ok()?;
                            b.3.push((d_st.i, d_st.j));
                            b.2.insert((d_st.i, d_st.j), idx);
                            idx
                        }
                    };
                    b.4.push((di_u32, r, c));
                }
                let mut kd_by_key: HashMap<(usize, usize), Vec<(u32, usize, usize)>> =
                    HashMap::default();
                for (kd_id, &(jkd, k, d)) in proj_i.kd_list.iter().enumerate() {
                    let kd_u32 = u32::try_from(kd_id).ok()?;
                    let p = (cs.orbs[k].l + cs.orbs[d].l) % 2;
                    kd_by_key.entry((jkd, p)).or_default().push((kd_u32, k, d));
                }
                let mut blocks = Vec::new();
                for ((jkd, par_mn), (_, out_ids, _, mn_list, entries)) in by_key {
                    let Some(kd_sub) = kd_by_key.get(&(jkd, par_mn)) else { continue };
                    let n_cols = mn_list.len();
                    let n_q = kd_sub.len();
                    let (persistent, scratch) =
                        lad_block_checked_bytes(out_ids.len(), n_q, entries.len(), n_cols)?;
                    *rem = rem.checked_sub(persistent)?;
                    *peak_scratch = (*peak_scratch).max(scratch);
                    if *peak_scratch > *rem {
                        return None;
                    }
                    let mut g_mat = Mat::zeros(n_cols, n_q);
                    let mut in_ids = Vec::with_capacity(n_q);
                    for (q, &(kd_id, k, d)) in kd_sub.iter().enumerate() {
                        in_ids.push(kd_id);
                        let ph = -hk * phase(cs.orbs[k].j + cs.orbs[d].j - jkd as f64);
                        for (c, &(m, n)) in mn_list.iter().enumerate() {
                            let g = g_hhvo(h, jkd, m, n, d, k);
                            if g != 0.0 {
                                g_mat[(c, q)] = ph * g;
                            }
                        }
                    }
                    blocks.push(LadBlock { out_ids, in_ids, entries, n_cols, g_mat });
                }
                Some(blocks)
            };
            let build_ovvv = |rem: &mut usize, peak_scratch: &mut usize| -> Option<Vec<LadBlock>> {
                if proj_i.cl_list.is_empty() {
                    return Some(Vec::new());
                }
                let mut by_key: std::collections::BTreeMap<
                    (usize, usize),
                    (
                        HashMap<u32, u32>,
                        Vec<u32>,
                        HashMap<(usize, usize), u32>,
                        Vec<(usize, usize)>,
                        Vec<(u32, u32, u32)>,
                    ),
                > = std::collections::BTreeMap::new();
                for (di, d_st) in self.sd.basis.doubles.iter().enumerate() {
                    let di_u32 = u32::try_from(di).ok()?;
                    let ij_id = proj_i.ij_flat[(d_st.jh * nc + h.pos[d_st.i]) * nc + h.pos[d_st.j]];
                    if ij_id == u32::MAX {
                        continue;
                    }
                    let par_ab = (cs.orbs[d_st.a].l + cs.orbs[d_st.b].l) % 2;
                    let b = by_key.entry((d_st.jp, par_ab)).or_default();
                    let r = match b.0.get(&ij_id) {
                        Some(&idx) => idx,
                        None => {
                            let idx = u32::try_from(b.1.len()).ok()?;
                            b.1.push(ij_id);
                            b.0.insert(ij_id, idx);
                            idx
                        }
                    };
                    let c = match b.2.get(&(d_st.a, d_st.b)) {
                        Some(&idx) => idx,
                        None => {
                            let idx = u32::try_from(b.3.len()).ok()?;
                            b.3.push((d_st.a, d_st.b));
                            b.2.insert((d_st.a, d_st.b), idx);
                            idx
                        }
                    };
                    b.4.push((di_u32, r, c));
                }
                let mut cl_by_key: HashMap<(usize, usize), Vec<(u32, usize, usize)>> =
                    HashMap::default();
                for (cl_id, &(jp, c, l)) in proj_i.cl_list.iter().enumerate() {
                    let cl_u32 = u32::try_from(cl_id).ok()?;
                    let p = (cs.orbs[c].l + cs.orbs[l].l) % 2;
                    cl_by_key.entry((jp, p)).or_default().push((cl_u32, c, l));
                }
                let mut blocks = Vec::new();
                for ((jp, par_ab), (_, out_ids, _, ab_list, entries)) in by_key {
                    let Some(cl_sub) = cl_by_key.get(&(jp, par_ab)) else { continue };
                    let n_cols = ab_list.len();
                    let n_q = cl_sub.len();
                    let (persistent, scratch) =
                        lad_block_checked_bytes(out_ids.len(), n_q, entries.len(), n_cols)?;
                    *rem = rem.checked_sub(persistent)?;
                    *peak_scratch = (*peak_scratch).max(scratch);
                    if *peak_scratch > *rem {
                        return None;
                    }
                    let mut g_mat = Mat::zeros(n_cols, n_q);
                    let mut in_ids = Vec::with_capacity(n_q);
                    for (q, &(cl_id, c_orb, l_orb)) in cl_sub.iter().enumerate() {
                        in_ids.push(cl_id);
                        let ph = hk * phase(cs.orbs[c_orb].j + cs.orbs[l_orb].j - jp as f64);
                        for (c, &(a, b)) in ab_list.iter().enumerate() {
                            let g = g_ovvv(h, jp, l_orb, c_orb, a, b);
                            if g != 0.0 {
                                g_mat[(c, q)] = ph * g;
                            }
                        }
                    }
                    blocks.push(LadBlock { out_ids, in_ids, entries, n_cols, g_mat });
                }
                Some(blocks)
            };
            match build_hhvo(&mut rem, &mut peak_scratch)
                .and_then(|hhvo| build_ovvv(&mut rem, &mut peak_scratch).map(|ovvv| (hhvo, ovvv)))
            {
                Some((hhvo, ovvv)) => (Some(hhvo), Some(ovvv)),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let df1b = if self.shared.has_t3() && max_w_vvvv_cache_bytes > 0 {
            self.build_df1b_plan(&act_v, &act_c, &core_act_v, &core_act_c, max_w_vvvv_cache_bytes)
        } else {
            None
        };
        let _ = dwph;
        ActiveSdPlan {
            proj_i,
            x2ph_buckets,
            w_vvvv_jobs,
            sgl2_buckets,
            sgl5_terms,
            sgl6_buckets,
            lad_hhvo_blocks,
            lad_ovvv_blocks,
            dw_ak_jobs,
            dw_dm_rows,
            df1b,
        }
    }

    fn build_df1b_plan(
        &self,
        act_v: &[bool],
        act_c: &[bool],
        core_act_v: &[bool],
        core_act_c: &[bool],
        max_bytes: usize,
    ) -> Option<Df1bPlan> {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let entry_bytes = std::mem::size_of::<(u32, u32, f64)>();
        let map_entry_bytes = 32usize;

        let mut vv_pairs = Vec::new();
        let mut vv_flat = vec![u32::MAX; nv * nv];
        for (ap, &a) in cs.virt_indices.iter().enumerate() {
            if !act_v[a] && !core_act_v[a] {
                continue;
            }
            let ja = cs.orbs[a].j;
            for (bp, &b) in cs.virt_indices.iter().enumerate() {
                if !act_v[b] && !core_act_v[b] {
                    continue;
                }
                let jb = cs.orbs[b].j;
                if (cs.orbs[a].l + cs.orbs[b].l) % 2 == par && triangle(ja, jb, kf) {
                    vv_flat[ap * nv + bp] = vv_pairs.len() as u32;
                    vv_pairs.push((a, b));
                }
            }
        }
        let mut hh_pairs = Vec::new();
        let mut hh_flat = vec![u32::MAX; nc * nc];
        for (ip, &i) in cs.core_indices.iter().enumerate() {
            if !act_c[i] && !core_act_c[i] {
                continue;
            }
            let ji = cs.orbs[i].j;
            for (jp, &j) in cs.core_indices.iter().enumerate() {
                if !act_c[j] && !core_act_c[j] {
                    continue;
                }
                let jj = cs.orbs[j].j;
                if (cs.orbs[i].l + cs.orbs[j].l) % 2 == par && triangle(ji, jj, kf) {
                    hh_flat[ip * nc + jp] = hh_pairs.len() as u32;
                    hh_pairs.push((i, j));
                }
            }
        }
        let mut used_bytes = vv_flat
            .len()
            .saturating_add(hh_flat.len())
            .saturating_mul(std::mem::size_of::<u32>())
            .saturating_add(
                vv_pairs
                    .len()
                    .saturating_add(hh_pairs.len())
                    .saturating_mul(std::mem::size_of::<(usize, usize)>()),
            );
        if used_bytes > max_bytes {
            return None;
        }
        let finalize = |m: HashMap<(u32, u32), f64>| -> Vec<(u32, u32, f64)> {
            let mut v: Vec<(u32, u32, f64)> = m
                .into_iter()
                .filter_map(|((id, sd), c)| (c != 0.0).then_some((id, sd, c)))
                .collect();
            v.sort_unstable_by_key(|&(id, sd, _)| (id, sd));
            v
        };
        let within_budget = |committed: usize, map_len: usize| -> bool {
            committed.saturating_add(map_len.saturating_mul(map_entry_bytes)) <= max_bytes
        };

        // Build and finalize each of the 4 term maps sequentially so at most one map is live.
        let mut vv_x1_map: HashMap<(u32, u32), f64> = HashMap::default();
        for (vv_id, &(a, b)) in vv_pairs.iter().enumerate() {
            let (ja, jb) = (cs.orbs[a].j, cs.orbs[b].j);
            let vv_u = vv_id as u32;
            for &m in &cs.core_indices {
                if cs.orbs[m].kappa == cs.orbs[b].kappa {
                    if let Some(si) = self.s_idx.get(a, m) {
                        let fv = -hk * h.f(m, b);
                        if fv != 0.0 {
                            *vv_x1_map.entry((vv_u, si as u32)).or_insert(0.0) += fv;
                        }
                    }
                }
            }
            for (si, s) in self.sd.basis.singles.iter().enumerate() {
                let (e, m) = (s.a, s.i);
                let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                let lo = (jm - ja).abs().max((je - jb).abs()).round() as usize;
                let hi = (jm + ja).min(je + jb).round() as usize;
                let pneb = pair_norm(e, b);
                let mut vp = 0.0;
                for j in lo..=hi {
                    if e == b && !j.is_multiple_of(2) {
                        continue;
                    }
                    let g = g_ovvv(h, j, m, a, e, b) / pneb;
                    if g != 0.0 {
                        vp += ((2 * j + 1) as f64)
                            * phase(ja + jm + j as f64)
                            * wigner6j(jm, ja, j as f64, jb, je, kf)
                            * g;
                    }
                }
                let coef = hk * vp;
                if coef != 0.0 {
                    *vv_x1_map.entry((vv_u, si as u32)).or_insert(0.0) += coef;
                }
            }
            if !within_budget(used_bytes, vv_x1_map.len()) {
                return None;
            }
        }
        let vv_x1_terms = finalize(vv_x1_map);
        used_bytes = used_bytes.saturating_add(vv_x1_terms.len().saturating_mul(entry_bytes));
        if used_bytes > max_bytes {
            return None;
        }

        let mut vv_x2_map: HashMap<(u32, u32), f64> = HashMap::default();
        for (di, d) in self.sd.basis.doubles.iter().enumerate() {
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            for &(a, c, wp) in &p_legs[..np] {
                if !act_v[a] && !core_act_v[a] {
                    continue;
                }
                let ja = cs.orbs[a].j;
                let ap = h.pos[a];
                let jc = cs.orbs[c].j;
                for (bp, &b) in cs.virt_indices.iter().enumerate() {
                    let vv_u = vv_flat[ap * nv + bp];
                    if vv_u == u32::MAX {
                        continue;
                    }
                    let g = h.ladders.oovv(d.jh, d.i, d.j, b, c) / pair_norm(b, c);
                    if g != 0.0 {
                        let coef =
                            -hk * wp * g * lift(ja, cs.orbs[b].j, jc, d.jp as f64, d.jh as f64, kf);
                        if coef != 0.0 {
                            *vv_x2_map.entry((vv_u, di as u32)).or_insert(0.0) += coef;
                        }
                    }
                }
            }
            if !within_budget(used_bytes, vv_x2_map.len()) {
                return None;
            }
        }
        let vv_x2_terms = finalize(vv_x2_map);
        used_bytes = used_bytes.saturating_add(vv_x2_terms.len().saturating_mul(entry_bytes));
        if used_bytes > max_bytes {
            return None;
        }

        let mut hh_x1_map: HashMap<(u32, u32), f64> = HashMap::default();
        for (hh_id, &(i, j)) in hh_pairs.iter().enumerate() {
            let (ji, jj) = (cs.orbs[i].j, cs.orbs[j].j);
            let hh_u = hh_id as u32;
            for &e in &cs.virt_indices {
                if cs.orbs[e].kappa == cs.orbs[i].kappa {
                    if let Some(si) = self.s_idx.get(e, j) {
                        let fv = hk * h.f(i, e);
                        if fv != 0.0 {
                            *hh_x1_map.entry((hh_u, si as u32)).or_insert(0.0) += fv;
                        }
                    }
                }
            }
            for (si, s) in self.sd.basis.singles.iter().enumerate() {
                let (e, m) = (s.a, s.i);
                let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                let lo = (ji - jm).abs().max((je - jj).abs()).round() as usize;
                let hi = (ji + jm).min(je + jj).round() as usize;
                let pnim = pair_norm(i, m);
                let mut vp = 0.0;
                for jv in lo..=hi {
                    if i == m && !jv.is_multiple_of(2) {
                        continue;
                    }
                    let g = g_hhvo(h, jv, i, m, e, j) / pnim;
                    if g != 0.0 {
                        vp += ((2 * jv + 1) as f64) * wigner6j(jm, ji, jv as f64, jj, je, kf) * g;
                    }
                }
                let coef = -hk * vp;
                if coef != 0.0 {
                    *hh_x1_map.entry((hh_u, si as u32)).or_insert(0.0) += coef;
                }
            }
            if !within_budget(used_bytes, hh_x1_map.len()) {
                return None;
            }
        }
        let hh_x1_terms = finalize(hh_x1_map);
        used_bytes = used_bytes.saturating_add(hh_x1_terms.len().saturating_mul(entry_bytes));
        if used_bytes > max_bytes {
            return None;
        }

        let mut hh_x2_map: HashMap<(u32, u32), f64> = HashMap::default();
        for (di, d) in self.sd.basis.doubles.iter().enumerate() {
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(j, m, wh) in &h_legs[..nh] {
                if !act_c[j] && !core_act_c[j] {
                    continue;
                }
                let jj = cs.orbs[j].j;
                let jp = h.pos[j];
                let jm = cs.orbs[m].j;
                for (ip, &i) in cs.core_indices.iter().enumerate() {
                    let hh_u = hh_flat[ip * nc + jp];
                    if hh_u == u32::MAX {
                        continue;
                    }
                    let g = h.ladders.oovv(d.jp, i, m, d.a, d.b) / pair_norm(i, m);
                    if g != 0.0 {
                        let ji = cs.orbs[i].j;
                        let ph = phase(ji - jj + d.jp as f64 + d.jh as f64);
                        let coef =
                            hk * wh * g * ph * lift(jj, ji, jm, d.jh as f64, d.jp as f64, kf);
                        if coef != 0.0 {
                            *hh_x2_map.entry((hh_u, di as u32)).or_insert(0.0) += coef;
                        }
                    }
                }
            }
            if !within_budget(used_bytes, hh_x2_map.len()) {
                return None;
            }
        }
        let hh_x2_terms = finalize(hh_x2_map);
        used_bytes = used_bytes.saturating_add(hh_x2_terms.len().saturating_mul(entry_bytes));
        if used_bytes > max_bytes {
            return None;
        }
        Some(Df1bPlan {
            nv,
            nc,
            vv_pairs,
            vv_flat,
            hh_pairs,
            hh_flat,
            vv_x1_terms,
            vv_x2_terms,
            hh_x1_terms,
            hh_x2_terms,
        })
    }

    fn build_dwph_apply_plan(&self) -> DwPhApplyPlan {
        if self.t3_basis.is_empty() {
            return DwPhApplyPlan {
                n_p_pairs: 0,
                n_h_pairs: 0,
                n_h_ang: 0,
                n_rbrc: 0,
                n_jl: 0,
                n_jd: 0,
                n_bigj_h: 0,
                n_bigj_p: 0,
                p_pair_ids: Vec::new(),
                h_pair_ids: Vec::new(),
                rbrc_list: Vec::new(),
                rbrc_index: Vec::new(),
                rbrc_by_rc: Vec::new(),
                spec_sr_flat: Vec::new(),
                w9_table: Vec::new(),
                oov_t2_1_flat: Vec::new(),
                orb_jl_id: Vec::new(),
                orb_jd_id: Vec::new(),
                oov_c9_table: Vec::new(),
                bigj_h_id_by_h: Vec::new(),
                bigj_p_id_by_p: Vec::new(),
                oneb_p_lift: Vec::new(),
                oneb_h_lift: Vec::new(),
                t3_by_h_flat: Vec::new(),
                t3_by_p_flat: Vec::new(),
            };
        }
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let nc = cs.core_indices.len();
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

        let mut p_pair_map: HashMap<(usize, usize, usize), u32> = HashMap::default();
        let mut p_pairs: Vec<(usize, usize, usize)> = Vec::new();
        let mut p_ang_map: HashMap<(i32, usize, u8), u16> = HashMap::default();
        let mut p_angs: Vec<(i32, usize, u8)> = Vec::new();
        let mut p_pair_ids: Vec<Vec<(u32, u16, u16, f64)>> =
            Vec::with_capacity(self.t3_basis.particles.len());
        for p_b in &self.t3_basis.particles {
            let mut ids = Vec::with_capacity(p_b.peel.len());
            for pp in &p_b.peel {
                let p_pair_id = *p_pair_map.entry((pp.p, pp.q, pp.j)).or_insert_with(|| {
                    let i = p_pairs.len() as u32;
                    p_pairs.push((pp.p, pp.q, pp.j));
                    i
                });
                let ja2 = j2_of(pp.spectator);
                let p_ang_id = *p_ang_map.entry((p_b.j2, pp.j, ja2)).or_insert_with(|| {
                    let i = p_angs.len() as u16;
                    p_angs.push((p_b.j2, pp.j, ja2));
                    i
                });
                ids.push((p_pair_id, h.pos[pp.spectator] as u16, p_ang_id, pp.weight));
            }
            p_pair_ids.push(ids);
        }

        let mut h_pair_map: HashMap<(usize, usize, usize), u32> = HashMap::default();
        let mut h_pairs: Vec<(usize, usize, usize)> = Vec::new();
        let mut h_ang_map: HashMap<(i32, usize, u8), u16> = HashMap::default();
        let mut h_angs: Vec<(i32, usize, u8)> = Vec::new();
        let mut h_pair_ids: Vec<Vec<(u32, u16, u16, f64)>> =
            Vec::with_capacity(self.t3_basis.holes.len());
        for h_b in &self.t3_basis.holes {
            let mut ids = Vec::with_capacity(h_b.peel.len());
            for hh in &h_b.peel {
                let h_pair_id = *h_pair_map.entry((hh.p, hh.q, hh.j)).or_insert_with(|| {
                    let i = h_pairs.len() as u32;
                    h_pairs.push((hh.p, hh.q, hh.j));
                    i
                });
                let jk2 = j2_of(hh.spectator);
                let h_ang_id = *h_ang_map.entry((h_b.j2, hh.j, jk2)).or_insert_with(|| {
                    let i = h_angs.len() as u16;
                    h_angs.push((h_b.j2, hh.j, jk2));
                    i
                });
                ids.push((h_pair_id, h.pos[hh.spectator] as u16, h_ang_id, hh.weight));
            }
            h_pair_ids.push(ids);
        }

        let max_v = cs.virt_indices.iter().map(|&v| cs.orbs[v].j).fold(0.0_f64, f64::max);
        let max_c = cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max);
        let max_ph_j = (max_v + max_c).round() as usize;
        let mut rbrc_list = Vec::new();
        let mut rbrc_index = vec![vec![u16::MAX; max_ph_j + 1]; max_ph_j + 1];
        let mut rbrc_by_rc = vec![Vec::new(); max_ph_j + 1];
        for rb in 0..=max_ph_j {
            for rc in 0..=max_ph_j {
                if rb.abs_diff(rc) <= self.k && rb + rc >= self.k {
                    let id = rbrc_list.len();
                    rbrc_list.push((rb, rc));
                    rbrc_index[rb][rc] = id as u16;
                    rbrc_by_rc[rc].push((rb, id));
                }
            }
        }
        let n_p_pairs = p_pairs.len();
        let n_h_pairs = h_pairs.len();
        let n_p_ang = p_angs.len();
        let n_h_ang = h_angs.len();
        let n_rbrc = rbrc_list.len();

        let (spec_sr_flat, w9_table, t3_by_h_flat, t3_by_p_flat) = if self.shared.has_t3() {
            let cache = self.build_ket_ph_blocks();
            let mut spec_sr_flat = vec![Vec::new(); n_p_pairs * n_h_pairs];
            for (pp_id, &(p, q, jp)) in p_pairs.iter().enumerate() {
                for (hh_id, &(i, j, jh)) in h_pairs.iter().enumerate() {
                    if let Some(list) = cache.spec_sr.get(&(p, q, jp, i, j, jh)) {
                        spec_sr_flat[pp_id * n_h_pairs + hh_id] =
                            list.iter().map(|&(rc, sr)| (rc as u16, sr)).collect();
                    }
                }
            }
            let mut w9_table = vec![0.0_f64; n_p_ang * n_h_ang * n_rbrc];
            for (pa_id, &(p_j2, jp_i, ja2)) in p_angs.iter().enumerate() {
                let jp_tot = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let ja = 0.5 * f64::from(ja2);
                for (ha_id, &(h_j2, jh_i, jk2)) in h_angs.iter().enumerate() {
                    let jh_tot = 0.5 * f64::from(h_j2);
                    let jh = jh_i as f64;
                    let jk = 0.5 * f64::from(jk2);
                    let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
                    let ph_ak = phase(jp + ja - jp_tot + jh + jk - jh_tot) * h_tot;
                    let base = (pa_id * n_h_ang + ha_id) * n_rbrc;
                    for (rbrc_id, &(rb, rc)) in rbrc_list.iter().enumerate() {
                        w9_table[base + rbrc_id] = ph_ak
                            * hat(rb as f64)
                            * wigner9j(ja, jp, jp_tot, jk, jh, jh_tot, rb as f64, rc as f64, kf);
                    }
                }
            }
            let tables = self.shared.t3_peel_tables();
            let mut t3_by_h_flat = Vec::with_capacity(tables.by_h.len());
            for p_map in &tables.by_h {
                let mut v = Vec::new();
                for (&key, entries) in p_map {
                    if let Some(&pp_id) = p_pair_map.get(&key) {
                        v.push((pp_id, entries.clone()));
                    }
                }
                t3_by_h_flat.push(v);
            }
            let mut t3_by_p_flat = vec![Vec::new(); tables.by_p.len()];
            for (p_idx, h_map) in tables.by_p.iter().enumerate() {
                if h_map.is_empty() {
                    continue;
                }
                let mut row = vec![Vec::new(); n_h_pairs];
                for (&key, entries) in h_map {
                    if let Some(&hh_id) = h_pair_map.get(&key) {
                        row[hh_id as usize] = entries.clone();
                    }
                }
                t3_by_p_flat[p_idx] = row;
            }
            (spec_sr_flat, w9_table, t3_by_h_flat, t3_by_p_flat)
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };

        let mut oov_t2_1_flat = vec![0.0_f64; n_p_pairs * nc * nc];
        for (pp_id, &(p, q, jp)) in p_pairs.iter().enumerate() {
            for (k_pos, &k_orb) in cs.core_indices.iter().enumerate() {
                let base = (pp_id * nc + k_pos) * nc;
                for (l_pos, &l_orb) in cs.core_indices.iter().enumerate() {
                    oov_t2_1_flat[base + l_pos] =
                        h.ladders.t2(jp, p, q, k_orb, l_orb) / pair_norm(k_orb, l_orb);
                }
            }
        }

        let mut jl_list: Vec<u8> = cs.core_indices.iter().map(|&o| j2_of(o)).collect();
        jl_list.sort_unstable();
        jl_list.dedup();
        let mut jd_list: Vec<u8> = cs.virt_indices.iter().map(|&o| j2_of(o)).collect();
        jd_list.sort_unstable();
        jd_list.dedup();
        let n_orbs = cs.orbs.len();
        let mut orb_jl_id = vec![u8::MAX; n_orbs];
        for &o in &cs.core_indices {
            let j2 = j2_of(o);
            orb_jl_id[o] = jl_list.iter().position(|&x| x == j2).unwrap() as u8;
        }
        let mut orb_jd_id = vec![u8::MAX; n_orbs];
        for &o in &cs.virt_indices {
            let j2 = j2_of(o);
            orb_jd_id[o] = jd_list.iter().position(|&x| x == j2).unwrap() as u8;
        }
        let n_jl = jl_list.len();
        let n_jd = jd_list.len();

        let mut oov_c9_table = vec![0.0_f64; n_p_ang * n_h_ang * n_jl * n_jd];
        for (pa_id, &(p_j2, jp_i, jc2)) in p_angs.iter().enumerate() {
            let jp_tot = 0.5 * f64::from(p_j2);
            let jp = jp_i as f64;
            let jc = 0.5 * f64::from(jc2);
            for (ha_id, &(h_j2, jh_i, jk2)) in h_angs.iter().enumerate() {
                let jh_tot = 0.5 * f64::from(h_j2);
                let jh = jh_i as f64;
                let jk = 0.5 * f64::from(jk2);
                let h_ph = (hat(jp_tot) * hat(jh_tot) / hk) * hat(jp) * hat(jh);
                let base_ang = (pa_id * n_h_ang + ha_id) * n_jl;
                for (jl_id, &jl2) in jl_list.iter().enumerate() {
                    let jl = 0.5 * f64::from(jl2);
                    let base = (base_ang + jl_id) * n_jd;
                    for (jd_id, &jd2) in jd_list.iter().enumerate() {
                        let jd = 0.5 * f64::from(jd2);
                        if triangle(jl, jd, kf) {
                            oov_c9_table[base + jd_id] = h_ph
                                * phase(jk + jc + jd - jh_tot)
                                * wigner9j(jp, jc, jp_tot, jk, jh, jh_tot, jl, jd, kf);
                        }
                    }
                }
            }
        }

        let core_b = &self.shared.core_t3_basis;
        let mut bigj_h_list: Vec<i32> = core_b.holes.iter().map(|hb| hb.j2).collect();
        bigj_h_list.sort_unstable();
        bigj_h_list.dedup();
        let bigj_h_id_by_h: Vec<u8> = core_b
            .holes
            .iter()
            .map(|hb| bigj_h_list.iter().position(|&x| x == hb.j2).unwrap() as u8)
            .collect();
        let mut bigj_p_list: Vec<i32> = core_b.particles.iter().map(|pb| pb.j2).collect();
        bigj_p_list.sort_unstable();
        bigj_p_list.dedup();
        let bigj_p_id_by_p: Vec<u8> = core_b
            .particles
            .iter()
            .map(|pb| bigj_p_list.iter().position(|&x| x == pb.j2).unwrap() as u8)
            .collect();
        let n_bigj_h = bigj_h_list.len();
        let n_bigj_p = bigj_p_list.len();

        let mut oneb_p_lift = vec![0.0_f64; n_p_ang * n_bigj_h * n_jd];
        let mut oneb_h_lift = vec![0.0_f64; n_h_ang * n_bigj_p * n_jl];
        if self.shared.has_t3() {
            for (pa_id, &(p_j2, jp_i, jrb2)) in p_angs.iter().enumerate() {
                let jp_tot = 0.5 * f64::from(p_j2);
                let jp = jp_i as f64;
                let jrb = 0.5 * f64::from(jrb2);
                let ph_b = jp + jrb - jp_tot;
                for (bj_id, &big_j2) in bigj_h_list.iter().enumerate() {
                    let big_j = 0.5 * f64::from(big_j2);
                    let denom = hk * hat(big_j);
                    let base = (pa_id * n_bigj_h + bj_id) * n_jd;
                    for (jd_id, &jrc2) in jd_list.iter().enumerate() {
                        let jrc = 0.5 * f64::from(jrc2);
                        let sw = phase(ph_b + jp + jrc - big_j);
                        oneb_p_lift[base + jd_id] =
                            sw * lift(jrb, jrc, jp, jp_tot, big_j, kf) / denom;
                    }
                }
            }
            for (ha_id, &(h_j2, jh_i, jhb2)) in h_angs.iter().enumerate() {
                let jh_tot = 0.5 * f64::from(h_j2);
                let jh = jh_i as f64;
                let jhb = 0.5 * f64::from(jhb2);
                let ph_b = jh + jhb - jh_tot;
                for (bj_id, &big_j2) in bigj_p_list.iter().enumerate() {
                    let big_j = 0.5 * f64::from(big_j2);
                    let denom = hk * hat(big_j);
                    let base = (ha_id * n_bigj_p + bj_id) * n_jl;
                    for (jl_id, &jhc2) in jl_list.iter().enumerate() {
                        let jhc = 0.5 * f64::from(jhc2);
                        let sw = phase(ph_b + jh + jhc - big_j);
                        oneb_h_lift[base + jl_id] =
                            -phase(jhb - jhc + kf) * sw * lift(jhb, jhc, jh, jh_tot, big_j, kf)
                                / denom;
                    }
                }
            }
        }

        DwPhApplyPlan {
            n_p_pairs,
            n_h_pairs,
            n_h_ang,
            n_rbrc,
            n_jl,
            n_jd,
            n_bigj_h,
            n_bigj_p,
            p_pair_ids,
            h_pair_ids,
            rbrc_list,
            rbrc_index,
            rbrc_by_rc,
            spec_sr_flat,
            w9_table,
            oov_t2_1_flat,
            orb_jl_id,
            orb_jd_id,
            oov_c9_table,
            bigj_h_id_by_h,
            bigj_p_id_by_p,
            oneb_p_lift,
            oneb_h_lift,
            t3_by_h_flat,
            t3_by_p_flat,
        }
    }

    fn build_sdt_3sd_plan(&self) -> Sdt3SdPlan {
        if self.t3_basis.is_empty() {
            return Sdt3SdPlan {
                p_blocks: Vec::new(),
                h_blocks: Vec::new(),
                singles_entries: Vec::new(),
                doubles_f_entries: Vec::new(),
            };
        }
        let h = &self.shared.hbar;
        let cs = h.cs;
        let t3_v = &self.shared.t3_v;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let n_s = self.sd.basis.singles.len();

        let mut singles_map: HashMap<(usize, usize), usize> = HashMap::default();
        for (i, &s) in self.sd.basis.singles.iter().enumerate() {
            singles_map.insert((s.i, s.a), i);
        }
        let mut doubles_map: HashMap<(usize, usize, usize, usize, usize, usize), usize> =
            HashMap::default();
        type OpenMap = HashMap<[usize; 4], Vec<(usize, usize, f64, usize)>>;
        let mut p_open: OpenMap = HashMap::default();
        let mut h_open: OpenMap = HashMap::default();
        for (idx, &d) in self.sd.basis.doubles.iter().enumerate() {
            let sd_i = n_s + idx;
            doubles_map.insert((d.a, d.b, d.jp, d.i, d.j, d.jh), sd_i);
            p_open.entry([d.i, d.j, d.jh, d.b]).or_default().push((
                d.a,
                d.jp,
                1.0 / pair_norm(d.a, d.b),
                sd_i,
            ));
            if d.a != d.b {
                let ex = -phase(cs.orbs[d.a].j + cs.orbs[d.b].j - d.jp as f64);
                p_open.entry([d.i, d.j, d.jh, d.a]).or_default().push((d.b, d.jp, ex, sd_i));
            }
            h_open.entry([d.a, d.b, d.jp, d.j]).or_default().push((
                d.i,
                d.jh,
                1.0 / pair_norm(d.i, d.j),
                sd_i,
            ));
            if d.i != d.j {
                let ex = -phase(cs.orbs[d.i].j + cs.orbs[d.j].j - d.jh as f64);
                h_open.entry([d.a, d.b, d.jp, d.i]).or_default().push((d.j, d.jh, ex, sd_i));
            }
        }

        type SubColKey = (usize, usize, usize, usize, i32, i32);
        struct SubBuilder {
            pq_map: HashMap<(usize, usize), u32>,
            pq_list: Vec<(usize, usize)>,
            e_map: HashMap<usize, u32>,
            e_list: Vec<usize>,
            col_map: HashMap<SubColKey, u32>,
            col_list: Vec<SubColKey>,
            peel_entries: Vec<(u32, u32, u32, f64)>,
            ang_entries: Vec<(u32, u32, u32, f64)>,
        }
        let mut p_bld: HashMap<(usize, usize, usize), SubBuilder> = HashMap::default();
        let mut h_bld: HashMap<(usize, usize, usize), SubBuilder> = HashMap::default();
        let mut singles_entries = Vec::new();
        let mut doubles_f_entries = Vec::new();

        for (t3_idx, st) in self.t3_basis.states.iter().enumerate() {
            let p_tr = &self.t3_basis.particles[st.p_idx];
            let h_tr = &self.t3_basis.holes[st.h_idx];
            let s0 = 0.5 * f64::from(p_tr.j2);
            let t0 = 0.5 * f64::from(h_tr.j2);
            if kf < (s0 - t0).abs() || kf > s0 + t0 {
                continue;
            }
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let par_pq = (cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2;
                let jc_p = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    let jh = hh.j as f64;
                    let par_hi = (cs.orbs[hh.p].l + cs.orbs[hh.q].l) % 2;
                    let ji_p = cs.orbs[hh.spectator].j;
                    let w_ph = pp.weight * hh.weight;

                    // 1. Particle block (unconditional so `proj_i_t2` keeps every column).
                    {
                        let i_orb = hh.spectator;
                        let bkey = (pp.j, par_pq, i_orb);
                        let bld = p_bld.entry(bkey).or_insert_with(|| SubBuilder {
                            pq_map: HashMap::default(),
                            pq_list: Vec::new(),
                            e_map: HashMap::default(),
                            e_list: Vec::new(),
                            col_map: HashMap::default(),
                            col_list: Vec::new(),
                            peel_entries: Vec::new(),
                            ang_entries: Vec::new(),
                        });
                        let pq_r = *bld.pq_map.entry((pp.p, pp.q)).or_insert_with(|| {
                            let r = bld.pq_list.len() as u32;
                            bld.pq_list.push((pp.p, pp.q));
                            r
                        });
                        let ckey: SubColKey = (hh.p, hh.q, hh.j, pp.spectator, p_tr.j2, h_tr.j2);
                        let (col, is_new) = match bld.col_map.get(&ckey) {
                            Some(&c) => (c, false),
                            None => {
                                let c = bld.col_list.len() as u32;
                                bld.col_map.insert(ckey, c);
                                bld.col_list.push(ckey);
                                (c, true)
                            }
                        };
                        bld.peel_entries.push((t3_idx as u32, pq_r, col, w_ph));
                        if is_new {
                            if let Some(row) = p_open.get(&[hh.p, hh.q, hh.j, pp.spectator]) {
                                let li = cs.orbs[i_orb].l;
                                let mut ang_map: HashMap<(u32, u32), f64> = HashMap::default();
                                for &(e, pair_rank, value, sd_i) in row {
                                    if (li + cs.orbs[e].l) % 2 != par_pq {
                                        continue;
                                    }
                                    let a = pair_rank as f64;
                                    let je = cs.orbs[e].j;
                                    if (a - ji_p).abs() > s0
                                        || a + ji_p < s0
                                        || (ji_p - je).abs() > jp
                                        || ji_p + je < jp
                                    {
                                        continue;
                                    }
                                    let recouple = phase(2.0 * ji_p + je + jc_p + a)
                                        * hat(jp)
                                        * hat(a)
                                        * wigner6j(ji_p, je, jp, jc_p, s0, a);
                                    let coef = value * recouple * lift(a, jh, ji_p, s0, t0, kf);
                                    if coef != 0.0 {
                                        let e_col = *bld.e_map.entry(e).or_insert_with(|| {
                                            let c = bld.e_list.len() as u32;
                                            bld.e_list.push(e);
                                            c
                                        });
                                        *ang_map.entry((sd_i as u32, e_col)).or_insert(0.0) += coef;
                                    }
                                }
                                for ((sd_i, e_col), coef) in ang_map {
                                    if coef != 0.0 {
                                        bld.ang_entries.push((sd_i, e_col, col, coef));
                                    }
                                }
                            }
                        }
                    }

                    // 2. Hole block (unconditional so `proj_i_t2` keeps every column).
                    {
                        let c_orb = pp.spectator;
                        let bkey = (hh.j, par_hi, c_orb);
                        let bld = h_bld.entry(bkey).or_insert_with(|| SubBuilder {
                            pq_map: HashMap::default(),
                            pq_list: Vec::new(),
                            e_map: HashMap::default(),
                            e_list: Vec::new(),
                            col_map: HashMap::default(),
                            col_list: Vec::new(),
                            peel_entries: Vec::new(),
                            ang_entries: Vec::new(),
                        });
                        let pq_r = *bld.pq_map.entry((hh.p, hh.q)).or_insert_with(|| {
                            let r = bld.pq_list.len() as u32;
                            bld.pq_list.push((hh.p, hh.q));
                            r
                        });
                        let ckey: SubColKey = (pp.p, pp.q, pp.j, hh.spectator, p_tr.j2, h_tr.j2);
                        let (col, is_new) = match bld.col_map.get(&ckey) {
                            Some(&c) => (c, false),
                            None => {
                                let c = bld.col_list.len() as u32;
                                bld.col_map.insert(ckey, c);
                                bld.col_list.push(ckey);
                                (c, true)
                            }
                        };
                        bld.peel_entries.push((t3_idx as u32, pq_r, col, w_ph));
                        if is_new {
                            if let Some(row) = h_open.get(&[pp.p, pp.q, pp.j, hh.spectator]) {
                                let lc = cs.orbs[c_orb].l;
                                let mut ang_map: HashMap<(u32, u32), f64> = HashMap::default();
                                for &(e, pair_rank, value, sd_i) in row {
                                    if (lc + cs.orbs[e].l) % 2 != par_hi {
                                        continue;
                                    }
                                    let a = pair_rank as f64;
                                    let je = cs.orbs[e].j;
                                    if (a - jc_p).abs() > t0
                                        || a + jc_p < t0
                                        || (jc_p - je).abs() > jh
                                        || jc_p + je < jh
                                    {
                                        continue;
                                    }
                                    let recouple = phase(2.0 * jc_p + je + ji_p + a)
                                        * hat(jh)
                                        * hat(a)
                                        * wigner6j(jc_p, je, jh, ji_p, t0, a);
                                    let exchange = phase(t0 - s0 + a - jp);
                                    let coef =
                                        value * exchange * recouple * lift(a, jp, jc_p, t0, s0, kf);
                                    if coef != 0.0 {
                                        let e_col = *bld.e_map.entry(e).or_insert_with(|| {
                                            let c = bld.e_list.len() as u32;
                                            bld.e_list.push(e);
                                            c
                                        });
                                        *ang_map.entry((sd_i as u32, e_col)).or_insert(0.0) += coef;
                                    }
                                }
                                for ((sd_i, e_col), coef) in ang_map {
                                    if coef != 0.0 {
                                        bld.ang_entries.push((sd_i, e_col, col, coef));
                                    }
                                }
                            }
                        }
                    }

                    // 3. Scalar vertices (`oovv` -> singles, `F_ov` -> doubles).
                    if pp.j == hh.j {
                        if let Some(&sd_i) = singles_map.get(&(hh.spectator, pp.spectator)) {
                            let v = h.ladders.oovv(pp.j, hh.p, hh.q, pp.p, pp.q);
                            if v != 0.0 {
                                let w = w_ph
                                    * phase(jp + jc_p - s0 + jh + ji_p - t0)
                                    * lift(jc_p, ji_p, jp, s0, t0, kf)
                                    * v;
                                if w != 0.0 {
                                    singles_entries.push((sd_i as u32, t3_idx as u32, w));
                                }
                            }
                        }
                    }
                    if cs.orbs[hh.spectator].kappa == cs.orbs[pp.spectator].kappa {
                        if let Some(&sd_i) = doubles_map.get(&(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j))
                        {
                            let fv = h.f(hh.spectator, pp.spectator);
                            if fv != 0.0 {
                                let w = w_ph * lift(jp, jh, ji_p, s0, t0, kf) * fv;
                                if w != 0.0 {
                                    doubles_f_entries.push((sd_i as u32, t3_idx as u32, w));
                                }
                            }
                        }
                    }
                }
            }
        }

        let build_p_block = |((jp, par_ab, k_orb), b): ((usize, usize, usize), SubBuilder)| {
            let n_pq = b.pq_list.len();
            let n_e = b.e_list.len();
            let n_cols = b.col_list.len();
            let (g_ovvv_mat, w_vvov_mat) = if b.ang_entries.is_empty() {
                (Mat::zeros(0, 0), Mat::zeros(0, 0))
            } else {
                let mut gm = Mat::zeros(n_pq, n_e);
                let mut wm = Mat::zeros(n_pq, n_e);
                for (r, &(pa, pb)) in b.pq_list.iter().enumerate() {
                    for (c, &e) in b.e_list.iter().enumerate() {
                        gm[(r, c)] = if jp > cs.k_max {
                            h.ladders.g(jp, k_orb, e, pa, pb)
                        } else {
                            h.mixed.g_ov_vv(jp, k_orb, e, pa, pb)
                        };
                        wm[(r, c)] =
                            w_vvov(h, jp, pa, pb, k_orb, e) + t3_v.get_n(cs, jp, pa, pb, k_orb, e);
                    }
                }
                (gm, wm)
            };
            let jk = cs.orbs[k_orb].j;
            let jpf = jp as f64;
            let mut kd_list = Vec::new();
            for &d in &cs.virt_indices {
                if (par_ab + cs.orbs[k_orb].l + cs.orbs[d].l) % 2 != par {
                    continue;
                }
                let jd = cs.orbs[d].j;
                let lo = (jk - jd).abs().round() as usize;
                let hi = (jk + jd).round() as usize;
                for jkd in lo..=hi {
                    if triangle(jpf, jkd as f64, kf) {
                        kd_list.push((d, jkd));
                    }
                }
            }
            let mut any_t2 = false;
            let mut t2_mat = Mat::zeros(kd_list.len(), n_cols);
            for (c_i, &(hi, hj, hh_j, c_orb, p_j2, h_j2)) in b.col_list.iter().enumerate() {
                let jp_tot = 0.5 * f64::from(p_j2);
                let jh_tot = 0.5 * f64::from(h_j2);
                let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
                let jc = cs.orbs[c_orb].j;
                let jhf = hh_j as f64;
                let h_jh = hat(jhf);
                let ph0 = phase(jpf + jc + jh_tot + kf);
                for (r_i, &(d, jkd)) in kd_list.iter().enumerate() {
                    let t2v = h.ladders.t2(hh_j, c_orb, d, hi, hj) / pair_norm(c_orb, d);
                    if t2v == 0.0 {
                        continue;
                    }
                    let jd = cs.orbs[d].j;
                    let jkdf = jkd as f64;
                    let c6 = ph0
                        * h_jh
                        * hat(jkdf)
                        * wigner6j(jpf, jc, jp_tot, jh_tot, kf, jkdf)
                        * wigner6j(jc, jd, jhf, jk, jh_tot, jkdf);
                    let v = h_tot * t2v * c6;
                    if v != 0.0 {
                        t2_mat[(r_i, c_i)] = v;
                        any_t2 = true;
                    }
                }
            }
            if !any_t2 {
                kd_list.clear();
                t2_mat = Mat::zeros(0, 0);
            }
            (!b.ang_entries.is_empty() || !kd_list.is_empty()).then_some(Sdt3SdPBlock {
                jp,
                k_orb,
                pq_list: b.pq_list,
                n_cols,
                peel_entries: b.peel_entries,
                g_ovvv_mat,
                w_vvov_mat,
                ang_entries: b.ang_entries,
                kd_list,
                t2_mat,
            })
        };
        #[cfg(not(target_arch = "wasm32"))]
        let p_blocks: Vec<Sdt3SdPBlock> = p_bld
            .into_iter()
            .collect::<Vec<_>>()
            .into_par_iter()
            .filter_map(build_p_block)
            .collect();
        #[cfg(target_arch = "wasm32")]
        let p_blocks: Vec<Sdt3SdPBlock> = p_bld.into_iter().filter_map(build_p_block).collect();

        let build_h_block = |((jh, par_ij, c_orb), b): ((usize, usize, usize), SubBuilder)| {
            let n_pq = b.pq_list.len();
            let n_e = b.e_list.len();
            let n_cols = b.col_list.len();
            let (g_hhvo_mat, w_vooo_mat) = if b.ang_entries.is_empty() {
                (Mat::zeros(0, 0), Mat::zeros(0, 0))
            } else {
                let mut gm = Mat::zeros(n_pq, n_e);
                let mut wm = Mat::zeros(n_pq, n_e);
                for (r, &(hi, hj)) in b.pq_list.iter().enumerate() {
                    for (c, &e) in b.e_list.iter().enumerate() {
                        gm[(r, c)] = -if jh > cs.k_max {
                            h.ladders.g(jh, hi, hj, c_orb, e)
                        } else {
                            h.mixed.g_hh_vo(jh, hi, hj, c_orb, e)
                        };
                        wm[(r, c)] = -(w_vooo(h, jh, hi, hj, c_orb, e, false)
                            + t3_v.get_m(cs, jh, hi, hj, c_orb, e));
                    }
                }
                (gm, wm)
            };
            let jc = cs.orbs[c_orb].j;
            let jhf = jh as f64;
            let mut lc_list = Vec::new();
            for &l in &cs.core_indices {
                if (par_ij + cs.orbs[c_orb].l + cs.orbs[l].l) % 2 != par {
                    continue;
                }
                let jl = cs.orbs[l].j;
                let lo = (jc - jl).abs().round() as usize;
                let hi = (jc + jl).round() as usize;
                for jcl in lo..=hi {
                    if triangle(jhf, jcl as f64, kf) {
                        lc_list.push((l, jcl));
                    }
                }
            }
            let mut any_t2 = false;
            let mut t2_mat = Mat::zeros(lc_list.len(), n_cols);
            for (c_i, &(pa, pb, pp_j, k_orb, p_j2, h_j2)) in b.col_list.iter().enumerate() {
                let jp_tot = 0.5 * f64::from(p_j2);
                let jh_tot = 0.5 * f64::from(h_j2);
                let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
                let jk = cs.orbs[k_orb].j;
                let jpf = pp_j as f64;
                let h_jp = hat(jpf);
                for (r_i, &(l, jcl)) in lc_list.iter().enumerate() {
                    let t2v = h.ladders.t2(pp_j, pa, pb, k_orb, l) / pair_norm(k_orb, l);
                    if t2v == 0.0 {
                        continue;
                    }
                    let jl = cs.orbs[l].j;
                    let jclf = jcl as f64;
                    let c6 = phase(jk + jclf - jh_tot + kf)
                        * h_jp
                        * hat(jclf)
                        * wigner6j(jhf, jk, jh_tot, jp_tot, kf, jclf)
                        * wigner6j(jk, jl, jpf, jc, jp_tot, jclf);
                    let v = -h_tot * t2v * c6;
                    if v != 0.0 {
                        t2_mat[(r_i, c_i)] = v;
                        any_t2 = true;
                    }
                }
            }
            if !any_t2 {
                lc_list.clear();
                t2_mat = Mat::zeros(0, 0);
            }
            (!b.ang_entries.is_empty() || !lc_list.is_empty()).then_some(Sdt3SdHBlock {
                jh,
                c_orb,
                pq_list: b.pq_list,
                n_cols,
                peel_entries: b.peel_entries,
                g_hhvo_mat,
                w_vooo_mat,
                ang_entries: b.ang_entries,
                lc_list,
                t2_mat,
            })
        };
        #[cfg(not(target_arch = "wasm32"))]
        let h_blocks: Vec<Sdt3SdHBlock> = h_bld
            .into_iter()
            .collect::<Vec<_>>()
            .into_par_iter()
            .filter_map(build_h_block)
            .collect();
        #[cfg(target_arch = "wasm32")]
        let h_blocks: Vec<Sdt3SdHBlock> = h_bld.into_iter().filter_map(build_h_block).collect();

        Sdt3SdPlan { p_blocks, h_blocks, singles_entries, doubles_f_entries }
    }

    pub(super) fn apply_sd_from_3_opt_plan(
        &self,
        plan: Option<&SdtSectorPlan>,
        x3: &[f64],
    ) -> Vec<f64> {
        let n_sd = self.sd_dim();
        match plan {
            Some(sp) => {
                let mut y = vec![0.0; n_sd];
                self.apply_sd_from_3_with_plan(&sp.sdt_3sd, x3, &mut y);
                y
            }
            None => self.shared.h3.apply_sd_from_3_core(&self.sd.basis, &self.t3_basis, x3),
        }
    }

    fn apply_sd_from_3_with_plan(&self, plan: &Sdt3SdPlan, x3: &[f64], y_sd: &mut [f64]) {
        if x3.iter().all(|&v| v == 0.0) {
            return;
        }
        for blk in &plan.p_blocks {
            if blk.ang_entries.is_empty() {
                continue;
            }
            let n_pq = blk.pq_list.len();
            let mut x_mat = Mat::zeros(n_pq, blk.n_cols);
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                x_mat[(pq_r as usize, col as usize)] += w * x3[t3_idx as usize];
            }
            let b_mat = crate::linalg::matmul_tr_a(&blk.g_ovvv_mat, &x_mat);
            for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                y_sd[sd_i as usize] += coef * b_mat[(e_c as usize, col as usize)];
            }
        }
        for blk in &plan.h_blocks {
            if blk.ang_entries.is_empty() {
                continue;
            }
            let n_pq = blk.pq_list.len();
            let mut x_mat = Mat::zeros(n_pq, blk.n_cols);
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                x_mat[(pq_r as usize, col as usize)] += w * x3[t3_idx as usize];
            }
            let b_mat = crate::linalg::matmul_tr_a(&blk.g_hhvo_mat, &x_mat);
            for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                y_sd[sd_i as usize] += coef * b_mat[(e_c as usize, col as usize)];
            }
        }
        for &(sd_i, t3_idx, w) in &plan.singles_entries {
            y_sd[sd_i as usize] += w * x3[t3_idx as usize];
        }
        for &(sd_i, t3_idx, w) in &plan.doubles_f_entries {
            y_sd[sd_i as usize] += w * x3[t3_idx as usize];
        }
    }

    fn apply_3_from_sd_transpose_core_with_plan(
        &self,
        plan: &Sdt3SdPlan,
        y_sd: &[f64],
        x3: &mut [f64],
    ) {
        if y_sd.iter().all(|&v| v == 0.0) {
            return;
        }
        for blk in &plan.p_blocks {
            if blk.ang_entries.is_empty() {
                continue;
            }
            let n_e = blk.g_ovvv_mat.ncols();
            let mut b_bar = Mat::zeros(n_e, blk.n_cols);
            for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                b_bar[(e_c as usize, col as usize)] += coef * y_sd[sd_i as usize];
            }
            let x_bar = crate::linalg::matmul(&blk.g_ovvv_mat, &b_bar);
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                x3[t3_idx as usize] += w * x_bar[(pq_r as usize, col as usize)];
            }
        }
        for blk in &plan.h_blocks {
            if blk.ang_entries.is_empty() {
                continue;
            }
            let n_e = blk.g_hhvo_mat.ncols();
            let mut b_bar = Mat::zeros(n_e, blk.n_cols);
            for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                b_bar[(e_c as usize, col as usize)] += coef * y_sd[sd_i as usize];
            }
            let x_bar = crate::linalg::matmul(&blk.g_hhvo_mat, &b_bar);
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                x3[t3_idx as usize] += w * x_bar[(pq_r as usize, col as usize)];
            }
        }
        for &(sd_i, t3_idx, w) in &plan.singles_entries {
            x3[t3_idx as usize] += w * y_sd[sd_i as usize];
        }
        for &(sd_i, t3_idx, w) in &plan.doubles_f_entries {
            x3[t3_idx as usize] += w * y_sd[sd_i as usize];
        }
    }

    fn apply_direct32_and_proj_i_t2_forward_with_plan_flat(
        &self,
        plan: &Sdt3SdPlan,
        layout: &IFlatLayout,
        x2: &[f64],
        ivvov_flat: &[f64],
        ivooo_flat: &[f64],
        y3: &mut [f64],
    ) {
        let h = &self.shared.hbar;
        let nv = layout.nv;
        let nc = layout.nc;
        let n_kd = layout.kd_list.len();
        let n_cl = layout.cl_list.len();
        let n_s = self.sd.basis.singles.len();
        let n_y3 = y3.len();
        let eval_p = |dst: &mut [f64], blk: &Sdt3SdPBlock| {
            let n_pq = blk.pq_list.len();
            let mut y_mat: Option<Mat<f64>> = None;
            if !blk.ang_entries.is_empty() {
                let n_e = blk.w_vvov_mat.ncols();
                let mut x_mat = Mat::zeros(n_e, blk.n_cols);
                let mut any = false;
                for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                    let xv = x2[(sd_i as usize) - n_s];
                    if xv != 0.0 {
                        x_mat[(e_c as usize, col as usize)] += coef * xv;
                        any = true;
                    }
                }
                if any {
                    y_mat = Some(crate::linalg::matmul(&blk.w_vvov_mat, &x_mat));
                }
            }
            if !blk.kd_list.is_empty() && n_kd > 0 {
                let k_pos = h.pos[blk.k_orb];
                let jp_base = blk.jp * nv;
                let mut i_mat = Mat::zeros(n_pq, blk.kd_list.len());
                let mut any = false;
                for (r_i, &(pa, pb)) in blk.pq_list.iter().enumerate() {
                    let ab_id = layout.ab_flat[(jp_base + h.pos[pa]) * nv + h.pos[pb]];
                    if ab_id == u32::MAX {
                        continue;
                    }
                    let row = &ivvov_flat[ab_id as usize * n_kd..];
                    for (c_i, &(d, jkd)) in blk.kd_list.iter().enumerate() {
                        let kd_id = layout.kd_flat[(jkd * nc + k_pos) * nv + h.pos[d]];
                        if kd_id == u32::MAX {
                            continue;
                        }
                        let iv = row[kd_id as usize];
                        if iv != 0.0 {
                            i_mat[(r_i, c_i)] = iv;
                            any = true;
                        }
                    }
                }
                if any {
                    let p_mat = crate::linalg::matmul(&i_mat, &blk.t2_mat);
                    match y_mat.as_mut() {
                        Some(ym) => {
                            for c in 0..blk.n_cols {
                                for r in 0..n_pq {
                                    ym[(r, c)] += p_mat[(r, c)];
                                }
                            }
                        }
                        None => y_mat = Some(p_mat),
                    }
                }
            }
            if let Some(ym) = y_mat {
                for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                    dst[t3_idx as usize] += w * ym[(pq_r as usize, col as usize)];
                }
            }
        };
        let eval_h = |dst: &mut [f64], blk: &Sdt3SdHBlock| {
            let n_pq = blk.pq_list.len();
            let mut y_mat: Option<Mat<f64>> = None;
            if !blk.ang_entries.is_empty() {
                let n_e = blk.w_vooo_mat.ncols();
                let mut x_mat = Mat::zeros(n_e, blk.n_cols);
                let mut any = false;
                for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                    let xv = x2[(sd_i as usize) - n_s];
                    if xv != 0.0 {
                        x_mat[(e_c as usize, col as usize)] += coef * xv;
                        any = true;
                    }
                }
                if any {
                    y_mat = Some(crate::linalg::matmul(&blk.w_vooo_mat, &x_mat));
                }
            }
            if !blk.lc_list.is_empty() && n_cl > 0 {
                let c_pos = h.pos[blk.c_orb];
                let jh_base = blk.jh * nc;
                let mut i_mat = Mat::zeros(n_pq, blk.lc_list.len());
                let mut any = false;
                for (r_i, &(hi, hj)) in blk.pq_list.iter().enumerate() {
                    let ij_id = layout.ij_flat[(jh_base + h.pos[hi]) * nc + h.pos[hj]];
                    if ij_id == u32::MAX {
                        continue;
                    }
                    let row = &ivooo_flat[ij_id as usize * n_cl..];
                    for (c_i, &(l, jcl)) in blk.lc_list.iter().enumerate() {
                        let cl_id = layout.cl_flat[(jcl * nv + c_pos) * nc + h.pos[l]];
                        if cl_id == u32::MAX {
                            continue;
                        }
                        let iv = row[cl_id as usize];
                        if iv != 0.0 {
                            i_mat[(r_i, c_i)] = iv;
                            any = true;
                        }
                    }
                }
                if any {
                    let p_mat = crate::linalg::matmul(&i_mat, &blk.t2_mat);
                    match y_mat.as_mut() {
                        Some(ym) => {
                            for c in 0..blk.n_cols {
                                for r in 0..n_pq {
                                    ym[(r, c)] += p_mat[(r, c)];
                                }
                            }
                        }
                        None => y_mat = Some(p_mat),
                    }
                }
            }
            if let Some(ym) = y_mat {
                for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                    dst[t3_idx as usize] += w * ym[(pq_r as usize, col as usize)];
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let dp = plan
                .p_blocks
                .par_iter()
                .fold(
                    || vec![0.0_f64; n_y3],
                    |mut d, blk| {
                        eval_p(&mut d, blk);
                        d
                    },
                )
                .reduce(
                    || vec![0.0_f64; n_y3],
                    |mut a, b| {
                        for (d, s) in a.iter_mut().zip(b) {
                            *d += s;
                        }
                        a
                    },
                );
            let dh = plan
                .h_blocks
                .par_iter()
                .fold(
                    || vec![0.0_f64; n_y3],
                    |mut d, blk| {
                        eval_h(&mut d, blk);
                        d
                    },
                )
                .reduce(
                    || vec![0.0_f64; n_y3],
                    |mut a, b| {
                        for (d, s) in a.iter_mut().zip(b) {
                            *d += s;
                        }
                        a
                    },
                );
            for i in 0..n_y3 {
                y3[i] += dp[i] + dh[i];
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            for blk in &plan.p_blocks {
                eval_p(y3, blk);
            }
            for blk in &plan.h_blocks {
                eval_h(y3, blk);
            }
        }
    }

    fn apply_direct32_and_proj_i_t2_transpose_with_plan_flat(
        &self,
        plan: &Sdt3SdPlan,
        layout: &IFlatLayout,
        y3: &[f64],
        x2_adj: &mut [f64],
        adj_ivvov_flat: &mut [f64],
        adj_ivooo_flat: &mut [f64],
    ) {
        let h = &self.shared.hbar;
        let nv = layout.nv;
        let nc = layout.nc;
        let n_kd = layout.kd_list.len();
        let n_cl = layout.cl_list.len();
        let n_s = self.sd.basis.singles.len();
        let n_x2 = x2_adj.len();
        let n_iv = adj_ivvov_flat.len();
        let n_io = adj_ivooo_flat.len();
        let eval_p = |x2_a: &mut [f64], adj_iv: &mut [f64], blk: &Sdt3SdPBlock| {
            let n_pq = blk.pq_list.len();
            let mut y_bar = Mat::zeros(n_pq, blk.n_cols);
            let mut any = false;
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                let yv = y3[t3_idx as usize];
                if yv != 0.0 {
                    y_bar[(pq_r as usize, col as usize)] += w * yv;
                    any = true;
                }
            }
            if !any {
                return;
            }
            if !blk.ang_entries.is_empty() {
                let x_bar = crate::linalg::matmul_tr_a(&blk.w_vvov_mat, &y_bar);
                for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                    x2_a[(sd_i as usize) - n_s] += coef * x_bar[(e_c as usize, col as usize)];
                }
            }
            if !blk.kd_list.is_empty() && n_kd > 0 {
                let k_pos = h.pos[blk.k_orb];
                let jp_base = blk.jp * nv;
                let mut i_bar = Mat::zeros(n_pq, blk.kd_list.len());
                crate::linalg::matmul_tr_b_add(&mut i_bar, 1.0, &y_bar, &blk.t2_mat);
                for (r_i, &(pa, pb)) in blk.pq_list.iter().enumerate() {
                    let ab_id = layout.ab_flat[(jp_base + h.pos[pa]) * nv + h.pos[pb]];
                    if ab_id == u32::MAX {
                        continue;
                    }
                    let row = &mut adj_iv[ab_id as usize * n_kd..];
                    for (c_i, &(d, jkd)) in blk.kd_list.iter().enumerate() {
                        let v = i_bar[(r_i, c_i)];
                        if v != 0.0 {
                            let kd_id = layout.kd_flat[(jkd * nc + k_pos) * nv + h.pos[d]];
                            if kd_id != u32::MAX {
                                row[kd_id as usize] += v;
                            }
                        }
                    }
                }
            }
        };
        let eval_h = |x2_a: &mut [f64], adj_io: &mut [f64], blk: &Sdt3SdHBlock| {
            let n_pq = blk.pq_list.len();
            let mut y_bar = Mat::zeros(n_pq, blk.n_cols);
            let mut any = false;
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                let yv = y3[t3_idx as usize];
                if yv != 0.0 {
                    y_bar[(pq_r as usize, col as usize)] += w * yv;
                    any = true;
                }
            }
            if !any {
                return;
            }
            if !blk.ang_entries.is_empty() {
                let x_bar = crate::linalg::matmul_tr_a(&blk.w_vooo_mat, &y_bar);
                for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                    x2_a[(sd_i as usize) - n_s] += coef * x_bar[(e_c as usize, col as usize)];
                }
            }
            if !blk.lc_list.is_empty() && n_cl > 0 {
                let c_pos = h.pos[blk.c_orb];
                let jh_base = blk.jh * nc;
                let mut i_bar = Mat::zeros(n_pq, blk.lc_list.len());
                crate::linalg::matmul_tr_b_add(&mut i_bar, 1.0, &y_bar, &blk.t2_mat);
                for (r_i, &(hi, hj)) in blk.pq_list.iter().enumerate() {
                    let ij_id = layout.ij_flat[(jh_base + h.pos[hi]) * nc + h.pos[hj]];
                    if ij_id == u32::MAX {
                        continue;
                    }
                    let row = &mut adj_io[ij_id as usize * n_cl..];
                    for (c_i, &(l, jcl)) in blk.lc_list.iter().enumerate() {
                        let v = i_bar[(r_i, c_i)];
                        if v != 0.0 {
                            let cl_id = layout.cl_flat[(jcl * nv + c_pos) * nc + h.pos[l]];
                            if cl_id != u32::MAX {
                                row[cl_id as usize] += v;
                            }
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (dx_p, add_iv) = plan
                .p_blocks
                .par_iter()
                .fold(
                    || (vec![0.0_f64; n_x2], vec![0.0_f64; n_iv]),
                    |(mut x2_a, mut iv), blk| {
                        eval_p(&mut x2_a, &mut iv, blk);
                        (x2_a, iv)
                    },
                )
                .reduce(
                    || (vec![0.0_f64; n_x2], vec![0.0_f64; n_iv]),
                    |(mut xa, mut ia), (xb, ib)| {
                        for (d, s) in xa.iter_mut().zip(xb) {
                            *d += s;
                        }
                        for (d, s) in ia.iter_mut().zip(ib) {
                            *d += s;
                        }
                        (xa, ia)
                    },
                );
            let (dx_h, add_io) = plan
                .h_blocks
                .par_iter()
                .fold(
                    || (vec![0.0_f64; n_x2], vec![0.0_f64; n_io]),
                    |(mut x2_a, mut io), blk| {
                        eval_h(&mut x2_a, &mut io, blk);
                        (x2_a, io)
                    },
                )
                .reduce(
                    || (vec![0.0_f64; n_x2], vec![0.0_f64; n_io]),
                    |(mut xa, mut ia), (xb, ib)| {
                        for (d, s) in xa.iter_mut().zip(xb) {
                            *d += s;
                        }
                        for (d, s) in ia.iter_mut().zip(ib) {
                            *d += s;
                        }
                        (xa, ia)
                    },
                );
            for i in 0..n_x2 {
                x2_adj[i] += dx_p[i] + dx_h[i];
            }
            for (d, s) in adj_ivvov_flat.iter_mut().zip(add_iv) {
                *d += s;
            }
            for (d, s) in adj_ivooo_flat.iter_mut().zip(add_io) {
                *d += s;
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            for blk in &plan.p_blocks {
                eval_p(x2_adj, adj_ivvov_flat, blk);
            }
            for blk in &plan.h_blocks {
                eval_h(x2_adj, adj_ivooo_flat, blk);
            }
        }
    }

    fn apply_direct32_and_proj_i_t2_transpose_with_plan(
        &self,
        plan: &Sdt3SdPlan,
        y3: &[f64],
        x2_adj: &mut [f64],
    ) -> (HashMap<IKey, f64>, HashMap<IKey, f64>) {
        let n_s = self.sd.basis.singles.len();
        let n_x2 = x2_adj.len();
        let eval_p = |x2_a: &mut [f64], adj_iv: &mut HashMap<IKey, f64>, blk: &Sdt3SdPBlock| {
            let n_pq = blk.pq_list.len();
            let mut y_bar = Mat::zeros(n_pq, blk.n_cols);
            let mut any = false;
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                let yv = y3[t3_idx as usize];
                if yv != 0.0 {
                    y_bar[(pq_r as usize, col as usize)] += w * yv;
                    any = true;
                }
            }
            if !any {
                return;
            }
            if !blk.ang_entries.is_empty() {
                let x_bar = crate::linalg::matmul_tr_a(&blk.w_vvov_mat, &y_bar);
                for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                    x2_a[(sd_i as usize) - n_s] += coef * x_bar[(e_c as usize, col as usize)];
                }
            }
            if !blk.kd_list.is_empty() {
                let n_kd = blk.kd_list.len();
                let mut i_bar = Mat::zeros(n_pq, n_kd);
                crate::linalg::matmul_tr_b_add(&mut i_bar, 1.0, &y_bar, &blk.t2_mat);
                for (r_i, &(pa, pb)) in blk.pq_list.iter().enumerate() {
                    for (c_i, &(d, jkd)) in blk.kd_list.iter().enumerate() {
                        let v = i_bar[(r_i, c_i)];
                        if v != 0.0 {
                            *adj_iv.entry((blk.jp, pa, pb, jkd, blk.k_orb, d)).or_insert(0.0) += v;
                        }
                    }
                }
            }
        };
        let eval_h = |x2_a: &mut [f64], adj_io: &mut HashMap<IKey, f64>, blk: &Sdt3SdHBlock| {
            let n_pq = blk.pq_list.len();
            let mut y_bar = Mat::zeros(n_pq, blk.n_cols);
            let mut any = false;
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                let yv = y3[t3_idx as usize];
                if yv != 0.0 {
                    y_bar[(pq_r as usize, col as usize)] += w * yv;
                    any = true;
                }
            }
            if !any {
                return;
            }
            if !blk.ang_entries.is_empty() {
                let x_bar = crate::linalg::matmul_tr_a(&blk.w_vooo_mat, &y_bar);
                for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                    x2_a[(sd_i as usize) - n_s] += coef * x_bar[(e_c as usize, col as usize)];
                }
            }
            if !blk.lc_list.is_empty() {
                let n_lc = blk.lc_list.len();
                let mut i_bar = Mat::zeros(n_pq, n_lc);
                crate::linalg::matmul_tr_b_add(&mut i_bar, 1.0, &y_bar, &blk.t2_mat);
                for (r_i, &(hi, hj)) in blk.pq_list.iter().enumerate() {
                    for (c_i, &(l, jcl)) in blk.lc_list.iter().enumerate() {
                        let v = i_bar[(r_i, c_i)];
                        if v != 0.0 {
                            *adj_io.entry((blk.jh, hi, hj, jcl, blk.c_orb, l)).or_insert(0.0) += v;
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (dx_p, adj_ivvov) = plan
                .p_blocks
                .par_iter()
                .fold(
                    || (vec![0.0_f64; n_x2], HashMap::default()),
                    |(mut x2_a, mut iv), blk| {
                        eval_p(&mut x2_a, &mut iv, blk);
                        (x2_a, iv)
                    },
                )
                .reduce(
                    || (vec![0.0_f64; n_x2], HashMap::default()),
                    |(mut xa, mut ia), (xb, ib)| {
                        for (d, s) in xa.iter_mut().zip(xb) {
                            *d += s;
                        }
                        for (k, v) in ib {
                            *ia.entry(k).or_insert(0.0) += v;
                        }
                        (xa, ia)
                    },
                );
            let (dx_h, adj_ivooo) = plan
                .h_blocks
                .par_iter()
                .fold(
                    || (vec![0.0_f64; n_x2], HashMap::default()),
                    |(mut x2_a, mut io), blk| {
                        eval_h(&mut x2_a, &mut io, blk);
                        (x2_a, io)
                    },
                )
                .reduce(
                    || (vec![0.0_f64; n_x2], HashMap::default()),
                    |(mut xa, mut ia), (xb, ib)| {
                        for (d, s) in xa.iter_mut().zip(xb) {
                            *d += s;
                        }
                        for (k, v) in ib {
                            *ia.entry(k).or_insert(0.0) += v;
                        }
                        (xa, ia)
                    },
                );
            for i in 0..n_x2 {
                x2_adj[i] += dx_p[i] + dx_h[i];
            }
            (adj_ivvov, adj_ivooo)
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut adj_ivvov = HashMap::default();
            let mut adj_ivooo = HashMap::default();
            for blk in &plan.p_blocks {
                eval_p(x2_adj, &mut adj_ivvov, blk);
            }
            for blk in &plan.h_blocks {
                eval_h(x2_adj, &mut adj_ivooo, blk);
            }
            (adj_ivvov, adj_ivooo)
        }
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.apply_with_sector_plan(x, None)
    }

    pub(in crate::dcb::cc) fn apply_with_sector_plan(
        &self,
        x: &[f64],
        plan: Option<&SdtSectorPlan>,
    ) -> Vec<f64> {
        self.apply_with_plan_prof(x, plan, None)
    }

    fn apply_with_plan_prof(
        &self,
        x: &[f64],
        plan: Option<&SdtSectorPlan>,
        mut prof: Option<&mut SdtSolveProf>,
    ) -> Vec<f64> {
        assert_eq!(x.len(), self.dimension());
        let n_s = self.sd.basis.singles.len();
        let n_sd = self.sd_dim();
        let (x_sd, x3) = x.split_at(n_sd);
        let (x1, x2) = x_sd.split_at(n_s);

        let mut y = vec![0.0; self.dimension()];
        // 1. Base CCSD Jacobian `SD <- SD`.
        let t0 = prof.is_some().then(std::time::Instant::now);
        let y_sd_base = self.sd.apply(x_sd);
        y[..n_sd].copy_from_slice(&y_sd_base);

        // 1b. `A_{2,1}^{(T_3)} X_1`.
        if self.shared.has_t3() {
            self.apply_2_1_t3_forward(x1, &mut y[n_s..n_sd]);
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t0) {
            p.sd_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        if !self.t3_basis.is_empty() {
            // 2. `SD <- 3p3h` (`A_{SD,3} X_3`).
            let t1 = prof.is_some().then(std::time::Instant::now);
            match plan {
                Some(sp) => self.apply_sd_from_3_with_plan(&sp.sdt_3sd, x3, &mut y[..n_sd]),
                None => {
                    let dy_sd =
                        self.shared.h3.apply_sd_from_3_core(&self.sd.basis, &self.t3_basis, x3);
                    for (dst, &v) in y[..n_sd].iter_mut().zip(&dy_sd) {
                        *dst += v;
                    }
                }
            }
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t1) {
                p.sd3_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 3. `3p3h <- 3p3h` (`A_{3,3} X_3`).
            let t2 = prof.is_some().then(std::time::Instant::now);
            let y3_33 = match plan {
                Some(sp) => self.shared.h3.apply_33_core_with_plan(
                    &sp.core_33,
                    self.t3_basis.len(),
                    x3,
                    false,
                ),
                None => self.shared.h3.apply_33_core(&self.t3_basis, x3, false),
            };
            for (dst, &v) in y[n_sd..].iter_mut().zip(&y3_33) {
                *dst += v;
            }
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t2) {
                p.c33_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 4. `3p3h <- SD` (`A_{3,SD} (X_1, X_2)`).
            self.apply_3_from_sd_forward_with_plan(x1, x2, plan, prof, &mut y[n_sd..]);
        }
        y
    }

    #[cfg(test)]
    pub(in crate::dcb::cc) fn apply_transpose(&self, y: &[f64]) -> Vec<f64> {
        self.apply_transpose_with_sector_plan(y, None)
    }

    pub(in crate::dcb::cc) fn apply_transpose_with_sector_plan(
        &self,
        y: &[f64],
        plan: Option<&SdtSectorPlan>,
    ) -> Vec<f64> {
        self.apply_transpose_with_plan_prof(y, plan, None)
    }

    fn apply_transpose_with_plan_prof(
        &self,
        y: &[f64],
        plan: Option<&SdtSectorPlan>,
        mut prof: Option<&mut SdtSolveProf>,
    ) -> Vec<f64> {
        assert_eq!(y.len(), self.dimension());
        let n_s = self.sd.basis.singles.len();
        let n_sd = self.sd_dim();
        let (y_sd, y3) = y.split_at(n_sd);
        let y2 = &y_sd[n_s..];

        let mut x = vec![0.0; self.dimension()];
        // 1. Base CCSD Jacobian transpose `SD <- SD`.
        let t0 = prof.is_some().then(std::time::Instant::now);
        let x_sd_base = self.sd.apply_transpose(y_sd);
        x[..n_sd].copy_from_slice(&x_sd_base);

        // 1b. `(A_{2,1}^{(T_3)})^T Y_2 -> X_1`.
        if self.shared.has_t3() {
            self.apply_2_1_t3_transpose(y2, &mut x[..n_s]);
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t0) {
            p.sd_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        if !self.t3_basis.is_empty() {
            // 2. `(A_{SD,3})^T Y_SD -> X_3`.
            let t1 = prof.is_some().then(std::time::Instant::now);
            match plan {
                Some(sp) => {
                    self.apply_3_from_sd_transpose_core_with_plan(&sp.sdt_3sd, y_sd, &mut x[n_sd..])
                }
                None => {
                    let dx3_sd = self.shared.h3.apply_3_from_sd_transpose_core(
                        &self.sd.basis,
                        &self.t3_basis,
                        y_sd,
                    );
                    for (dst, &v) in x[n_sd..].iter_mut().zip(&dx3_sd) {
                        *dst += v;
                    }
                }
            }
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t1) {
                p.sd3_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 3. `(A_{3,3})^T Y_3 -> X_3`.
            let t2 = prof.is_some().then(std::time::Instant::now);
            let x3_33 = match plan {
                Some(sp) => self.shared.h3.apply_33_core_with_plan(
                    &sp.core_33,
                    self.t3_basis.len(),
                    y3,
                    true,
                ),
                None => self.shared.h3.apply_33_core(&self.t3_basis, y3, true),
            };
            for (dst, &v) in x[n_sd..].iter_mut().zip(&x3_33) {
                *dst += v;
            }
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t2) {
                p.c33_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 4. `(A_{3,SD})^T Y_3 -> (X_1, X_2)`.
            let (x1, x2) = x[..n_sd].split_at_mut(n_s);
            self.apply_3_from_sd_transpose_with_plan(y3, plan, prof, x1, x2);
        }
        x
    }

    /// Solve `(A - shift I) x = drive` (or transpose) with Krylov depth capped to bound peak RSS.
    #[cfg(test)]
    pub(in crate::dcb::cc) fn shifted_solve(
        &self,
        drive: &[f64],
        shift: f64,
        transpose: bool,
    ) -> Result<Vec<f64>> {
        self.shifted_solve_with_plan(drive, shift, transpose, None)
    }

    pub(in crate::dcb::cc) fn shifted_solve_with_plan(
        &self,
        drive: &[f64],
        shift: f64,
        transpose: bool,
        plan: Option<&SdtSectorPlan>,
    ) -> Result<Vec<f64>> {
        self.shifted_solve_with_plan_and_subspace(drive, shift, transpose, plan, None)
    }

    pub(in crate::dcb::cc) fn shifted_solve_with_plan_and_subspace(
        &self,
        drive: &[f64],
        shift: f64,
        transpose: bool,
        plan: Option<&SdtSectorPlan>,
        subspace: Option<&mut solver::ShiftedSubspace>,
    ) -> Result<Vec<f64>> {
        self.shifted_solve_with_plan_subspace_tol(drive, shift, transpose, plan, subspace, 1e-12)
    }

    pub(in crate::dcb::cc) fn shifted_solve_with_plan_subspace_tol(
        &self,
        drive: &[f64],
        shift: f64,
        transpose: bool,
        plan: Option<&SdtSectorPlan>,
        subspace: Option<&mut solver::ShiftedSubspace>,
        tol: f64,
    ) -> Result<Vec<f64>> {
        ensure!(shift.is_finite(), "nonfinite response frequency");
        ensure!(drive.len() == self.dimension(), "drive length mismatch");
        let vec_bytes = self.dimension().saturating_mul(std::mem::size_of::<f64>());
        // Soft 128 MB Krylov target (minimum clamp 8 and auxiliary vectors may exceed it).
        let max_krylov = (128_000_000 / vec_bytes.max(1)).clamp(8, 32);
        let is_prof = super::sdt_prof();
        let t_total = is_prof.then(std::time::Instant::now);
        let t_plan = is_prof.then(std::time::Instant::now);
        let owned_plan;
        let plan_ref = match plan {
            Some(p) => Some(p),
            None if !self.t3_basis.is_empty() => {
                owned_plan = self.build_plan();
                Some(&owned_plan)
            }
            None => None,
        };
        let plan_ms = t_plan.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        let mut ss_in = 0usize;
        let mut ss_opt = subspace;
        if let Some(ss) = ss_opt.as_deref() {
            ss_in = ss.len();
        }
        let prof_cell = is_prof.then(|| std::cell::RefCell::new(SdtSolveProf::default()));
        let res = solver::linear_bounded_shifted_subspace(
            &self.diagonal,
            drive,
            shift,
            tol,
            max_krylov,
            |x| match &prof_cell {
                Some(cell) => {
                    let mut guard = cell.borrow_mut();
                    guard.iters += 1;
                    if transpose {
                        self.apply_transpose_with_plan_prof(x, plan_ref, Some(&mut guard))
                    } else {
                        self.apply_with_plan_prof(x, plan_ref, Some(&mut guard))
                    }
                }
                None => {
                    if transpose {
                        self.apply_transpose_with_sector_plan(x, plan_ref)
                    } else {
                        self.apply_with_sector_plan(x, plan_ref)
                    }
                }
            },
            ss_opt.as_deref_mut(),
        );
        let ss_out = ss_opt.as_deref().map_or(0, |s| s.len());
        if let (Some(cell), Some(tt)) = (prof_cell, t_total) {
            let p = cell.into_inner();
            eprintln!(
                "[sdt-prof] sdt_solve k={} par={} tr={} nsd={} n3={} iters={} ss={ss_in}->{ss_out} plan_ms={plan_ms:.1} sd_ms={:.1} sd3_ms={:.1} c33_ms={:.1} d32_it2_ms={:.1} (x2ph={:.1} lad={:.1} ring={:.1} sgl={:.1}[{:.1}/{:.1}/{:.1}/{:.1}] proj={:.1}) oov_t2_ms={:.1} oneb_ms={:.1} vvvv_ms={:.1} oooo_ms={:.1} dwph_ms={:.1} total_ms={:.1}",
                self.k,
                self.parity,
                usize::from(transpose),
                self.sd_dim(),
                self.t3_basis.len(),
                p.iters,
                p.sd_ms,
                p.sd3_ms,
                p.c33_ms,
                p.d32_it2_ms,
                p.x2ph_ms,
                p.lad_ms,
                p.ring_ms,
                p.singles_ms,
                p.s1_ms,
                p.s2_ms,
                p.s5_ms,
                p.s6_ms,
                p.proj_ms,
                p.oov_t2_ms,
                p.oneb_ms,
                p.vvvv_ms,
                p.oooo_ms,
                p.dwph_ms,
                tt.elapsed().as_secs_f64() * 1e3
            );
        }
        res
    }

    // -----------------------------------------------------------------------
    // Helpers for `df_ov(X_1)` and `O_{ov} * T_3 -> 2p2h`
    // -----------------------------------------------------------------------

    pub(super) fn build_df_ov(&self, x1: &[f64]) -> HashMap<(usize, usize), f64> {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let mut df_ov = HashMap::default();
        for &l in &cs.core_indices {
            let jl = cs.orbs[l].j;
            for &c in &cs.virt_indices {
                let jc = cs.orbs[c].j;
                if (cs.orbs[l].l + cs.orbs[c].l) % 2 != par || !triangle(jl, jc, kf) {
                    continue;
                }
                let mut acc = 0.0;
                for (si, s) in self.sd.basis.singles.iter().enumerate() {
                    let xv = x1[si];
                    if xv == 0.0 {
                        continue;
                    }
                    let (a, i) = (s.a, s.i);
                    let (ja, ji) = (cs.orbs[a].j, cs.orbs[i].j);
                    let jv_lo = (ji - jl).abs().max((jc - ja).abs()).round() as usize;
                    let jv_hi = (ji + jl).min(jc + ja).round() as usize;
                    let mut vp = 0.0;
                    for jv in jv_lo..=jv_hi {
                        if (i == l || c == a) && !jv.is_multiple_of(2) {
                            continue;
                        }
                        let ov =
                            h.ladders.oovv(jv, i, l, c, a) / (pair_norm(i, l) * pair_norm(c, a));
                        if ov != 0.0 {
                            vp += ((2 * jv + 1) as f64)
                                * phase(ji + ja + jl - jc)
                                * wigner6j(ji, jl, jv as f64, jc, ja, kf)
                                * ov;
                        }
                    }
                    acc += hk * vp * xv;
                }
                if acc != 0.0 {
                    df_ov.insert((l, c), acc);
                }
            }
        }
        df_ov
    }

    pub(super) fn build_df_ov_adjoint(
        &self,
        adj_df_ov: &HashMap<(usize, usize), f64>,
        x1_adj: &mut [f64],
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        for (&(l, c), &adj_v) in adj_df_ov {
            if adj_v == 0.0 {
                continue;
            }
            let (jl, jc) = (cs.orbs[l].j, cs.orbs[c].j);
            for (si, s) in self.sd.basis.singles.iter().enumerate() {
                let (a, i) = (s.a, s.i);
                let (ja, ji) = (cs.orbs[a].j, cs.orbs[i].j);
                let jv_lo = (ji - jl).abs().max((jc - ja).abs()).round() as usize;
                let jv_hi = (ji + jl).min(jc + ja).round() as usize;
                let mut vp = 0.0;
                for jv in jv_lo..=jv_hi {
                    if (i == l || c == a) && !jv.is_multiple_of(2) {
                        continue;
                    }
                    let ov = h.ladders.oovv(jv, i, l, c, a) / (pair_norm(i, l) * pair_norm(c, a));
                    if ov != 0.0 {
                        vp += ((2 * jv + 1) as f64)
                            * phase(ji + ja + jl - jc)
                            * wigner6j(ji, jl, jv as f64, jc, ja, kf)
                            * ov;
                    }
                }
                x1_adj[si] += hk * vp * adj_v;
            }
        }
    }

    fn add_oov_on_t3_to_2p2h(&self, o_ov: impl Fn(usize, usize) -> f64, out_d: &mut [f64]) {
        if !self.shared.has_t3() {
            return;
        }
        let cs = self.shared.hbar.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let core_b = &self.shared.core_t3_basis;
        for (idx, st) in core_b.states.iter().enumerate() {
            let tv = self.shared.t3[idx];
            if tv == 0.0 {
                continue;
            }
            let p_tr = &core_b.particles[st.p_idx];
            let h_tr = &core_b.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_tr.j2);
            let hbj = hat(big_j);
            for pp in &p_tr.peel {
                let jc = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    let Some(di) = self.d_idx.get(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j) else {
                        continue;
                    };
                    let ov = o_ov(hh.spectator, pp.spectator);
                    if ov == 0.0 {
                        continue;
                    }
                    let jha = cs.orbs[hh.spectator].j;
                    let w =
                        -tv * pp.weight * hh.weight * ov * phase(hh.j as f64 + big_j - jha) * hbj
                            / hk
                            * wigner6j(pp.j as f64, jc, big_j, jha, hh.j as f64, kf);
                    out_d[di] += w;
                }
            }
        }
    }

    fn add_oov_on_t3_to_2p2h_adj(&self, y2: &[f64]) -> HashMap<(usize, usize), f64> {
        let mut adj = HashMap::default();
        if !self.shared.has_t3() {
            return adj;
        }
        let cs = self.shared.hbar.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let core_b = &self.shared.core_t3_basis;
        for (idx, st) in core_b.states.iter().enumerate() {
            let tv = self.shared.t3[idx];
            if tv == 0.0 {
                continue;
            }
            let p_tr = &core_b.particles[st.p_idx];
            let h_tr = &core_b.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_tr.j2);
            let hbj = hat(big_j);
            for pp in &p_tr.peel {
                let jc = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    let Some(di) = self.d_idx.get(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j) else {
                        continue;
                    };
                    let yv = y2[di];
                    if yv == 0.0 {
                        continue;
                    }
                    let jha = cs.orbs[hh.spectator].j;
                    let w = -tv * pp.weight * hh.weight * phase(hh.j as f64 + big_j - jha) * hbj
                        / hk
                        * wigner6j(pp.j as f64, jc, big_j, jha, hh.j as f64, kf);
                    if w != 0.0 {
                        *adj.entry((hh.spectator, pp.spectator)).or_insert(0.0) += w * yv;
                    }
                }
            }
        }
        adj
    }

    // -----------------------------------------------------------------------
    // `A_{2,1}^{(T_3)}` forward & transpose
    // -----------------------------------------------------------------------

    fn apply_2_1_t3_forward(&self, x1: &[f64], y2: &mut [f64]) {
        let cs = self.shared.hbar.cs;
        let t3_v = &self.shared.t3_v;
        let kf = self.k as f64;
        for (di, d) in self.sd.basis.doubles.iter().enumerate() {
            let (jp, jh) = (d.jp as f64, d.jh as f64);
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(h_i, h_u, wh) in &h_legs[..nh] {
                let (ji, ju) = (cs.orbs[h_i].j, cs.orbs[h_u].j);
                for &c in &cs.virt_indices {
                    let Some(si) = self.s_idx.get(c, h_i) else {
                        continue;
                    };
                    let xv = x1[si];
                    if xv == 0.0 {
                        continue;
                    }
                    let nv = t3_v.get_n(cs, d.jp, d.a, d.b, h_u, c);
                    if nv != 0.0 {
                        let jc = cs.orbs[c].j;
                        y2[di] +=
                            (-phase(ju + jc - jp)) * wh * lift(jc, ji, ju, jp, jh, kf) * nv * xv;
                    }
                }
            }
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            for &(p_a, p_u, wp) in &p_legs[..np] {
                let (ja, ju) = (cs.orbs[p_a].j, cs.orbs[p_u].j);
                for &l in &cs.core_indices {
                    let Some(si) = self.s_idx.get(p_a, l) else {
                        continue;
                    };
                    let xv = x1[si];
                    if xv == 0.0 {
                        continue;
                    }
                    let mv = t3_v.get_m(cs, d.jh, d.i, d.j, p_u, l);
                    if mv != 0.0 {
                        let jl = cs.orbs[l].j;
                        let ov_hh = -phase(ju + jl - jh) * mv;
                        y2[di] -= wp * lift(ja, jl, ju, jp, jh, kf) * ov_hh * xv;
                    }
                }
            }
        }
        let df_ov = self.build_df_ov(x1);
        self.add_oov_on_t3_to_2p2h(|l, c| df_ov.get(&(l, c)).copied().unwrap_or(0.0), y2);
    }

    fn apply_2_1_t3_transpose(&self, y2: &[f64], x1_adj: &mut [f64]) {
        let cs = self.shared.hbar.cs;
        let t3_v = &self.shared.t3_v;
        let kf = self.k as f64;
        for (di, d) in self.sd.basis.doubles.iter().enumerate() {
            let yv = y2[di];
            if yv == 0.0 {
                continue;
            }
            let (jp, jh) = (d.jp as f64, d.jh as f64);
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(h_i, h_u, wh) in &h_legs[..nh] {
                let (ji, ju) = (cs.orbs[h_i].j, cs.orbs[h_u].j);
                for &c in &cs.virt_indices {
                    let Some(si) = self.s_idx.get(c, h_i) else {
                        continue;
                    };
                    let nv = t3_v.get_n(cs, d.jp, d.a, d.b, h_u, c);
                    if nv != 0.0 {
                        let jc = cs.orbs[c].j;
                        x1_adj[si] +=
                            (-phase(ju + jc - jp)) * wh * lift(jc, ji, ju, jp, jh, kf) * nv * yv;
                    }
                }
            }
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            for &(p_a, p_u, wp) in &p_legs[..np] {
                let (ja, ju) = (cs.orbs[p_a].j, cs.orbs[p_u].j);
                for &l in &cs.core_indices {
                    let Some(si) = self.s_idx.get(p_a, l) else {
                        continue;
                    };
                    let mv = t3_v.get_m(cs, d.jh, d.i, d.j, p_u, l);
                    if mv != 0.0 {
                        let jl = cs.orbs[l].j;
                        let ov_hh = -phase(ju + jl - jh) * mv;
                        x1_adj[si] -= wp * lift(ja, jl, ju, jp, jh, kf) * ov_hh * yv;
                    }
                }
            }
        }
        let adj_df_ov = self.add_oov_on_t3_to_2p2h_adj(y2);
        self.build_df_ov_adjoint(&adj_df_ov, x1_adj);
    }

    // -----------------------------------------------------------------------
    // Helpers for `1-body * T_3` and `1/2 [[O_{ov}, T_2], T_2]`
    // -----------------------------------------------------------------------

    pub(super) fn add_1b_on_t3_core(
        &self,
        o_vv: impl Fn(usize, usize) -> f64,
        o_hh: impl Fn(usize, usize) -> f64,
        out3: &mut [f64],
    ) {
        if self.t3_basis.is_empty() || !self.shared.has_t3() {
            return;
        }
        self.add_1b_with_peel_tables(self.shared.t3_peel_tables(), o_vv, o_hh, out3);
    }

    /// Apply a rank-`(K, parity)` 1-body operator `(o_vv, -o_hh)` to any scalar `(0+)` `CoreT3Basis`
    /// vector `z3` into `self.t3_basis`.
    pub(super) fn add_1b_on_scalar_t3(
        &self,
        z3: &[f64],
        o_vv: impl Fn(usize, usize) -> f64,
        o_hh: impl Fn(usize, usize) -> f64,
        out3: &mut [f64],
    ) {
        if self.t3_basis.is_empty() || z3.is_empty() {
            return;
        }
        let tables = build_scalar_t3_peel_tables(&self.shared.core_t3_basis, z3);
        self.add_1b_with_peel_tables(&tables, o_vv, o_hh, out3);
    }

    fn add_1b_on_t3_core_with_plan(
        &self,
        plan: &DwPhApplyPlan,
        o_vv: impl Fn(usize, usize) -> f64,
        o_hh: impl Fn(usize, usize) -> f64,
        out3: &mut [f64],
    ) {
        if self.t3_basis.is_empty() || !self.shared.has_t3() {
            return;
        }
        let h = &self.shared.hbar;
        let cs = h.cs;
        let n_orbs = cs.orbs.len();
        let nv = cs.virt_indices.len();
        let mut o_vv_mat = Mat::zeros(n_orbs, n_orbs);
        for &a in &cs.virt_indices {
            for &b in &cs.virt_indices {
                o_vv_mat[(a, b)] = o_vv(a, b);
            }
        }
        let mut o_hh_mat = Mat::zeros(n_orbs, n_orbs);
        for &i in &cs.core_indices {
            for &j in &cs.core_indices {
                o_hh_mat[(i, j)] = o_hh(i, j);
            }
        }
        let n_p_pairs = plan.n_p_pairs;
        let build_ov_h = |p_entries: &Vec<(u32, Vec<(usize, f64)>)>| {
            let mut row: Vec<Vec<Vec<(u8, f64)>>> = vec![Vec::new(); n_p_pairs];
            for &(pp_id, ref entries) in p_entries {
                let mut by_rb: Vec<Vec<(u8, f64)>> = vec![Vec::new(); nv];
                for (rb_pos, &rb) in cs.virt_indices.iter().enumerate() {
                    let slot = &mut by_rb[rb_pos];
                    for &(r_c, kv) in entries {
                        let ov = o_vv_mat[(rb, r_c)];
                        if ov == 0.0 {
                            continue;
                        }
                        let jd_id = plan.orb_jd_id[r_c];
                        let prod = kv * ov;
                        if let Some((_, v)) = slot.iter_mut().find(|(j, _)| *j == jd_id) {
                            *v += prod;
                        } else {
                            slot.push((jd_id, prod));
                        }
                    }
                    slot.retain(|&(_, v)| v != 0.0);
                }
                row[pp_id as usize] = by_rb;
            }
            row
        };
        #[cfg(not(target_arch = "wasm32"))]
        let ov_by_h: Vec<Vec<Vec<Vec<(u8, f64)>>>> =
            plan.t3_by_h_flat.par_iter().map(build_ov_h).collect();
        #[cfg(target_arch = "wasm32")]
        let ov_by_h: Vec<Vec<Vec<Vec<(u8, f64)>>>> =
            plan.t3_by_h_flat.iter().map(build_ov_h).collect();

        let kf = self.k as f64;
        let n_bigj_h = plan.n_bigj_h;
        let n_bigj_p = plan.n_bigj_p;
        let n_jd = plan.n_jd;
        let n_jl = plan.n_jl;
        let eval_row = |st: &super::basis::CoreT3State| -> f64 {
            let p_ids = &plan.p_pair_ids[st.p_idx];
            let h_ids = &plan.h_pair_ids[st.h_idx];
            let mut acc = 0.0;
            let p_row = &ov_by_h[st.h_idx];
            if !p_row.is_empty() {
                let bj_h = plan.bigj_h_id_by_h[st.h_idx] as usize;
                for &(pp_id, rb_pos, p_ang_id, wp) in p_ids {
                    let by_rb = &p_row[pp_id as usize];
                    if by_rb.is_empty() {
                        continue;
                    }
                    let list = &by_rb[rb_pos as usize];
                    if list.is_empty() {
                        continue;
                    }
                    let base = (p_ang_id as usize * n_bigj_h + bj_h) * n_jd;
                    for &(jd_id, mv) in list {
                        acc += mv * wp * plan.oneb_p_lift[base + jd_id as usize];
                    }
                }
            }
            let h_row = &plan.t3_by_p_flat[st.p_idx];
            if !h_row.is_empty() {
                let p_b = &self.t3_basis.particles[st.p_idx];
                let h_b = &self.t3_basis.holes[st.h_idx];
                let h_sign = -phase(0.5 * f64::from(p_b.j2) + 0.5 * f64::from(h_b.j2) - kf);
                let bj_p = plan.bigj_p_id_by_p[st.p_idx] as usize;
                for &(hh_id, hb_pos, h_ang_id, wh) in h_ids {
                    let entries = &h_row[hh_id as usize];
                    if entries.is_empty() {
                        continue;
                    }
                    let hb_orb = cs.core_indices[hb_pos as usize];
                    let wh_b = wh * h_sign;
                    let base = (h_ang_id as usize * n_bigj_p + bj_p) * n_jl;
                    for &(h_c, kv) in entries {
                        let oh = o_hh_mat[(h_c, hb_orb)];
                        if oh == 0.0 {
                            continue;
                        }
                        let jl_id = plan.orb_jl_id[h_c] as usize;
                        acc += kv * wh_b * plan.oneb_h_lift[base + jl_id] * oh;
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(out3.par_iter_mut()).for_each(|(st, dst)| {
            *dst += eval_row(st);
        });
        #[cfg(target_arch = "wasm32")]
        for (st, dst) in self.t3_basis.states.iter().zip(out3.iter_mut()) {
            *dst += eval_row(st);
        }
    }

    fn add_1b_with_peel_tables(
        &self,
        tables: &ScalarT3PeelTables,
        o_vv: impl Fn(usize, usize) -> f64,
        o_hh: impl Fn(usize, usize) -> f64,
        out3: &mut [f64],
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let core_b = &self.shared.core_t3_basis;
        debug_assert_eq!(self.t3_basis.particles.len(), core_b.particles.len());
        debug_assert_eq!(self.t3_basis.holes.len(), core_b.holes.len());
        let n_orbs = cs.orbs.len();
        let nv = cs.virt_indices.len();
        let mut o_vv_mat = Mat::zeros(n_orbs, n_orbs);
        for &a in &cs.virt_indices {
            for &b in &cs.virt_indices {
                o_vv_mat[(a, b)] = o_vv(a, b);
            }
        }
        let mut o_hh_mat = Mat::zeros(n_orbs, n_orbs);
        for &i in &cs.core_indices {
            for &j in &cs.core_indices {
                o_hh_mat[(i, j)] = o_hh(i, j);
            }
        }
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        // Pre-contract `o_vv_mat` with `tables.by_h` grouped by `jrc2` so each `eval_row` loops
        // only over distinct `j_rc` values (<= 4) instead of all virtual orbitals.
        let build_ov_h = |p_map: &HashMap<(usize, usize, usize), Vec<(usize, f64)>>| {
            let mut out: HashMap<(usize, usize, usize), Vec<Vec<(u8, f64)>>> =
                HashMap::with_capacity_and_hasher(p_map.len(), Default::default());
            for (&key, entries) in p_map {
                let mut by_rb: Vec<Vec<(u8, f64)>> = vec![Vec::new(); nv];
                for (rb_pos, &rb) in cs.virt_indices.iter().enumerate() {
                    let slot = &mut by_rb[rb_pos];
                    for &(r_c, kv) in entries {
                        let ov = o_vv_mat[(rb, r_c)];
                        if ov == 0.0 {
                            continue;
                        }
                        let jrc2 = j2_of(r_c);
                        let prod = kv * ov;
                        if let Some((_, v)) = slot.iter_mut().find(|(j, _)| *j == jrc2) {
                            *v += prod;
                        } else {
                            slot.push((jrc2, prod));
                        }
                    }
                    slot.retain(|&(_, v)| v != 0.0);
                }
                out.insert(key, by_rb);
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let ov_by_h: Vec<HashMap<(usize, usize, usize), Vec<Vec<(u8, f64)>>>> =
            tables.by_h.par_iter().map(build_ov_h).collect();
        #[cfg(target_arch = "wasm32")]
        let ov_by_h: Vec<HashMap<(usize, usize, usize), Vec<Vec<(u8, f64)>>>> =
            tables.by_h.iter().map(build_ov_h).collect();

        let kf = self.k as f64;
        let hk = hat(kf);
        let eval_row = |st: &super::basis::CoreT3State,
                        p_lift: &mut HashMap<u64, f64>,
                        h_lift: &mut HashMap<u64, f64>|
         -> f64 {
            let p_b = &self.t3_basis.particles[st.p_idx];
            let h_b = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_b.j2);
            let jh_tot = 0.5 * f64::from(h_b.j2);
            let mut acc = 0.0;
            // Particle `O_{vv}` (`hi_c == hi_b`, so `big_j == jh_tot`).
            let p_map = &ov_by_h[st.h_idx];
            if !p_map.is_empty() {
                let big_j2 = core_b.holes[st.h_idx].j2;
                let big_j = 0.5 * f64::from(big_j2);
                let denom = hk * hat(big_j);
                for pp_b in &p_b.peel {
                    let Some(by_rb) = p_map.get(&(pp_b.p, pp_b.q, pp_b.j)) else {
                        continue;
                    };
                    let list = &by_rb[h.pos[pp_b.spectator]];
                    if list.is_empty() {
                        continue;
                    }
                    let jp = pp_b.j as f64;
                    let jrb = cs.orbs[pp_b.spectator].j;
                    let jrb2 = j2_of(pp_b.spectator);
                    let ph_b = jp + jrb - jp_tot;
                    let wp_b = pp_b.weight / denom;
                    for &(jrc2, mv) in list {
                        let key = u64::from_ne_bytes([
                            jrb2,
                            jrc2,
                            pp_b.j as u8,
                            p_b.j2 as u8,
                            big_j2 as u8,
                            0,
                            0,
                            0,
                        ]);
                        let me = *p_lift.entry(key).or_insert_with(|| {
                            let jrc = 0.5 * f64::from(jrc2);
                            let sw = phase(ph_b + jp + jrc - big_j);
                            sw * lift(jrb, jrc, jp, jp_tot, big_j, kf)
                        });
                        acc += mv * wp_b * me;
                    }
                }
            }
            // Hole `-O_{hh}` (`pi_c == pi_b`, so `big_j == jp_tot`).
            let h_map = &tables.by_p[st.p_idx];
            if !h_map.is_empty() {
                let big_j2 = core_b.particles[st.p_idx].j2;
                let big_j = 0.5 * f64::from(big_j2);
                let denom = hk * hat(big_j);
                let h_sign = -phase(jp_tot + jh_tot - kf);
                for hh_b in &h_b.peel {
                    let Some(entries) = h_map.get(&(hh_b.p, hh_b.q, hh_b.j)) else {
                        continue;
                    };
                    let jh = hh_b.j as f64;
                    let jhb = cs.orbs[hh_b.spectator].j;
                    let jhb2 = j2_of(hh_b.spectator);
                    let ph_b = jh + jhb - jh_tot;
                    let wh_b = hh_b.weight * h_sign / denom;
                    for &(h_c, kv) in entries {
                        let oh = o_hh_mat[(h_c, hh_b.spectator)];
                        if oh == 0.0 {
                            continue;
                        }
                        let jhc2 = j2_of(h_c);
                        let key = u64::from_ne_bytes([
                            jhb2,
                            jhc2,
                            hh_b.j as u8,
                            h_b.j2 as u8,
                            big_j2 as u8,
                            0,
                            0,
                            0,
                        ]);
                        let me = *h_lift.entry(key).or_insert_with(|| {
                            let jhc = 0.5 * f64::from(jhc2);
                            let sw = phase(ph_b + jh + jhc - big_j);
                            -phase(jhb - jhc + kf) * sw * lift(jhb, jhc, jh, jh_tot, big_j, kf)
                        });
                        acc += kv * wh_b * me * oh;
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(out3.par_iter_mut()).for_each_init(
            || (HashMap::<u64, f64>::default(), HashMap::<u64, f64>::default()),
            |(pl, hl), (st, dst)| {
                *dst += eval_row(st, pl, hl);
            },
        );
        #[cfg(target_arch = "wasm32")]
        {
            let mut pl = HashMap::<u64, f64>::default();
            let mut hl = HashMap::<u64, f64>::default();
            for (st, dst) in self.t3_basis.states.iter().zip(out3.iter_mut()) {
                *dst += eval_row(st, &mut pl, &mut hl);
            }
        }
    }

    fn add_1b_on_t3_core_adj(
        &self,
        y3: &[f64],
    ) -> (HashMap<(usize, usize), f64>, HashMap<(usize, usize), f64>) {
        let mut adj_vv = HashMap::default();
        let mut adj_hh = HashMap::default();
        if self.t3_basis.is_empty() || !self.shared.has_t3() {
            return (adj_vv, adj_hh);
        }
        let cs = self.shared.hbar.cs;
        let core_b = &self.shared.core_t3_basis;
        let tables = self.shared.t3_peel_tables();
        let n_orbs = cs.orbs.len();
        let kf = self.k as f64;
        let hk = hat(kf);
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let accum_one = |vv_buf: &mut [f64],
                         hh_buf: &mut [f64],
                         p_lift: &mut HashMap<u64, f64>,
                         h_lift: &mut HashMap<u64, f64>,
                         row: usize,
                         st: &super::basis::CoreT3State| {
            let yv = y3[row];
            if yv == 0.0 {
                return;
            }
            let p_b = &self.t3_basis.particles[st.p_idx];
            let h_b = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_b.j2);
            let jh_tot = 0.5 * f64::from(h_b.j2);
            let p_map = &tables.by_h[st.h_idx];
            if !p_map.is_empty() {
                let big_j2 = core_b.holes[st.h_idx].j2;
                let big_j = 0.5 * f64::from(big_j2);
                let denom = hk * hat(big_j);
                for pp_b in &p_b.peel {
                    let Some(entries) = p_map.get(&(pp_b.p, pp_b.q, pp_b.j)) else {
                        continue;
                    };
                    let jp = pp_b.j as f64;
                    let jrb = cs.orbs[pp_b.spectator].j;
                    let jrb2 = j2_of(pp_b.spectator);
                    let ph_b = jp + jrb - jp_tot;
                    let wp_b = pp_b.weight * yv / denom;
                    let row_off = pp_b.spectator * n_orbs;
                    for &(r_c, kv) in entries {
                        let jrc = cs.orbs[r_c].j;
                        if !triangle(jrb, jrc, kf) {
                            continue;
                        }
                        let jrc2 = j2_of(r_c);
                        let key = u64::from_ne_bytes([
                            jrb2,
                            jrc2,
                            pp_b.j as u8,
                            p_b.j2 as u8,
                            big_j2 as u8,
                            0,
                            0,
                            0,
                        ]);
                        let me = *p_lift.entry(key).or_insert_with(|| {
                            let sw = phase(ph_b + jp + jrc - big_j);
                            sw * lift(jrb, jrc, jp, jp_tot, big_j, kf)
                        });
                        let c = kv * wp_b * me;
                        if c != 0.0 {
                            vv_buf[row_off + r_c] += c;
                        }
                    }
                }
            }
            let h_map = &tables.by_p[st.p_idx];
            if !h_map.is_empty() {
                let big_j2 = core_b.particles[st.p_idx].j2;
                let big_j = 0.5 * f64::from(big_j2);
                let denom = hk * hat(big_j);
                let h_sign = -phase(jp_tot + jh_tot - kf);
                for hh_b in &h_b.peel {
                    let Some(entries) = h_map.get(&(hh_b.p, hh_b.q, hh_b.j)) else {
                        continue;
                    };
                    let jh = hh_b.j as f64;
                    let jhb = cs.orbs[hh_b.spectator].j;
                    let jhb2 = j2_of(hh_b.spectator);
                    let ph_b = jh + jhb - jh_tot;
                    let wh_b = hh_b.weight * h_sign * yv / denom;
                    for &(h_c, kv) in entries {
                        let jhc = cs.orbs[h_c].j;
                        if !triangle(jhb, jhc, kf) {
                            continue;
                        }
                        let jhc2 = j2_of(h_c);
                        let key = u64::from_ne_bytes([
                            jhb2,
                            jhc2,
                            hh_b.j as u8,
                            h_b.j2 as u8,
                            big_j2 as u8,
                            0,
                            0,
                            0,
                        ]);
                        let me = *h_lift.entry(key).or_insert_with(|| {
                            let sw = phase(ph_b + jh + jhc - big_j);
                            -phase(jhb - jhc + kf) * sw * lift(jhb, jhc, jh, jh_tot, big_j, kf)
                        });
                        let c = kv * wh_b * me;
                        if c != 0.0 {
                            hh_buf[h_c * n_orbs + hh_b.spectator] += c;
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (vv_buf, hh_buf, _, _) = self
            .t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || {
                    (
                        vec![0.0_f64; n_orbs * n_orbs],
                        vec![0.0_f64; n_orbs * n_orbs],
                        HashMap::<u64, f64>::default(),
                        HashMap::<u64, f64>::default(),
                    )
                },
                |(mut vb, mut hb, mut pl, mut hl), (row, st)| {
                    accum_one(&mut vb, &mut hb, &mut pl, &mut hl, row, st);
                    (vb, hb, pl, hl)
                },
            )
            .reduce(
                || {
                    (
                        vec![0.0_f64; n_orbs * n_orbs],
                        vec![0.0_f64; n_orbs * n_orbs],
                        HashMap::default(),
                        HashMap::default(),
                    )
                },
                |(mut a1, mut a2, pl, hl), (b1, b2, _, _)| {
                    for (d, s) in a1.iter_mut().zip(b1) {
                        *d += s;
                    }
                    for (d, s) in a2.iter_mut().zip(b2) {
                        *d += s;
                    }
                    (a1, a2, pl, hl)
                },
            );
        #[cfg(target_arch = "wasm32")]
        let (vv_buf, hh_buf) = {
            let mut vb = vec![0.0_f64; n_orbs * n_orbs];
            let mut hb = vec![0.0_f64; n_orbs * n_orbs];
            let mut pl = HashMap::<u64, f64>::default();
            let mut hl = HashMap::<u64, f64>::default();
            for (row, st) in self.t3_basis.states.iter().enumerate() {
                accum_one(&mut vb, &mut hb, &mut pl, &mut hl, row, st);
            }
            (vb, hb)
        };
        for &a in &cs.virt_indices {
            for &b in &cs.virt_indices {
                let v = vv_buf[a * n_orbs + b];
                if v != 0.0 {
                    adj_vv.insert((a, b), v);
                }
            }
        }
        for &i in &cs.core_indices {
            for &j in &cs.core_indices {
                let v = hh_buf[i * n_orbs + j];
                if v != 0.0 {
                    adj_hh.insert((i, j), v);
                }
            }
        }
        (adj_vv, adj_hh)
    }

    fn add_oov_t2_t2_to_3p3h_with_plan(
        &self,
        plan: &DwPhApplyPlan,
        o_ov: impl Fn(usize, usize) -> f64,
        out3: &mut [f64],
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let mut nz_ov: Vec<(usize, usize, f64)> = Vec::new();
        for &l in &cs.core_indices {
            for &d in &cs.virt_indices {
                let ov = o_ov(l, d);
                if ov != 0.0 {
                    nz_ov.push((l, d, ov));
                }
            }
        }
        if nz_ov.is_empty() {
            return;
        }
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let mut active_hp: Vec<Option<(usize, usize, usize)>> = vec![None; plan.n_h_pairs];
        for (h_idx, ids) in plan.h_pair_ids.iter().enumerate() {
            let h_tr = &self.t3_basis.holes[h_idx];
            for (hh, &(hh_id, _, _, _)) in h_tr.peel.iter().zip(ids.iter()) {
                active_hp[hh_id as usize] = Some((hh.p, hh.q, hh.j));
            }
        }
        let mut m_flat: Vec<Vec<(u8, f64)>> = vec![Vec::new(); plan.n_h_pairs * nv * nc];
        let mut any_m = false;
        for (hp_id, entry) in active_hp.into_iter().enumerate() {
            let Some((hi, hj, jh)) = entry else { continue };
            for &c in &cs.virt_indices {
                let slot_base = (hp_id * nv + h.pos[c]) * nc;
                for &(l, d, ov) in &nz_ov {
                    let t2_2 = h.ladders.t2(jh, c, d, hi, hj) / pair_norm(c, d);
                    if t2_2 == 0.0 {
                        continue;
                    }
                    let jd_id = plan.orb_jd_id[d];
                    let list = &mut m_flat[slot_base + h.pos[l]];
                    if let Some((_, v)) = list.iter_mut().find(|(k, _)| *k == jd_id) {
                        *v += t2_2 * ov;
                    } else {
                        list.push((jd_id, t2_2 * ov));
                    }
                    any_m = true;
                }
            }
        }
        if !any_m {
            return;
        }
        let n_h_ang = plan.n_h_ang;
        let n_jl = plan.n_jl;
        let n_jd = plan.n_jd;
        let eval_row = |st: &super::basis::CoreT3State| -> f64 {
            let p_ids = &plan.p_pair_ids[st.p_idx];
            let h_ids = &plan.h_pair_ids[st.h_idx];
            let mut acc = 0.0;
            for &(pp_id, c_pos, p_ang_id, wp) in p_ids {
                let t2_base = pp_id as usize * nc;
                for &(hh_id, k_pos, h_ang_id, wh) in h_ids {
                    let slot_base = (hh_id as usize * nv + c_pos as usize) * nc;
                    let ang_base = (p_ang_id as usize * n_h_ang + h_ang_id as usize) * n_jl;
                    let t2_k_base = (t2_base + k_pos as usize) * nc;
                    let wph = wp * wh;
                    for (l_pos, &l) in cs.core_indices.iter().enumerate() {
                        let jd_list = &m_flat[slot_base + l_pos];
                        if jd_list.is_empty() {
                            continue;
                        }
                        let t2_1 = plan.oov_t2_1_flat[t2_k_base + l_pos];
                        if t2_1 == 0.0 {
                            continue;
                        }
                        let c9_base = (ang_base + plan.orb_jl_id[l] as usize) * n_jd;
                        let wt = wph * t2_1;
                        for &(jd_id, mv) in jd_list {
                            acc += wt * mv * plan.oov_c9_table[c9_base + jd_id as usize];
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(out3.par_iter_mut()).for_each(|(st, dst)| {
            *dst += eval_row(st);
        });
        #[cfg(target_arch = "wasm32")]
        for (st, dst) in self.t3_basis.states.iter().zip(out3.iter_mut()) {
            *dst += eval_row(st);
        }
    }

    fn add_oov_t2_t2_to_3p3h(&self, o_ov: impl Fn(usize, usize) -> f64, out3: &mut [f64]) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let mut nz_ov: Vec<(usize, usize, f64)> = Vec::new();
        for &l in &cs.core_indices {
            for &d in &cs.virt_indices {
                let ov = o_ov(l, d);
                if ov != 0.0 {
                    nz_ov.push((l, d, ov));
                }
            }
        }
        if nz_ov.is_empty() {
            return;
        }
        // Collect unique active hole pairs `(i, j, jh)` appearing in `t3_basis.holes` peels.
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let mut active_hp_map: HashMap<(usize, usize, usize), usize> = HashMap::default();
        let mut active_hp: Vec<(usize, usize, usize)> = Vec::new();
        let mut hole_peel_hp_id: Vec<Vec<usize>> = Vec::with_capacity(self.t3_basis.holes.len());
        for h_tr in &self.t3_basis.holes {
            let mut ids = Vec::with_capacity(h_tr.peel.len());
            for hh in &h_tr.peel {
                let key = (hh.p, hh.q, hh.j);
                let id = *active_hp_map.entry(key).or_insert_with(|| {
                    let i = active_hp.len();
                    active_hp.push(key);
                    i
                });
                ids.push(id);
            }
            hole_peel_hp_id.push(ids);
        }
        let mut m_flat: Vec<Vec<(usize, f64)>> = vec![Vec::new(); active_hp.len() * nv * nc];
        let mut any_m = false;
        for (hp_id, &(hi, hj, jh)) in active_hp.iter().enumerate() {
            for &c in &cs.virt_indices {
                let slot_base = (hp_id * nv + h.pos[c]) * nc;
                for &(l, d, ov) in &nz_ov {
                    let t2_2 = h.ladders.t2(jh, c, d, hi, hj) / pair_norm(c, d);
                    if t2_2 == 0.0 {
                        continue;
                    }
                    let jd2 = (2.0 * cs.orbs[d].j).round() as usize;
                    let list = &mut m_flat[slot_base + h.pos[l]];
                    if let Some((_, v)) = list.iter_mut().find(|(k, _)| *k == jd2) {
                        *v += t2_2 * ov;
                    } else {
                        list.push((jd2, t2_2 * ov));
                    }
                    any_m = true;
                }
            }
        }
        if !any_m {
            return;
        }
        let eval_row = |st: &super::basis::CoreT3State, c9_cache: &mut FastU64F64Cache| -> f64 {
            let p_tr = &self.t3_basis.particles[st.p_idx];
            let h_tr = &self.t3_basis.holes[st.h_idx];
            let hp_ids = &hole_peel_hp_id[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_tr.j2);
            let jh_tot = 0.5 * f64::from(h_tr.j2);
            let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jc = cs.orbs[pp.spectator].j;
                let jc2 = (2.0 * jc).round() as u8;
                let c_pos = h.pos[pp.spectator];
                for (hi_peel, hh) in h_tr.peel.iter().enumerate() {
                    let slot_base = (hp_ids[hi_peel] * nv + c_pos) * nc;
                    let jh = hh.j as f64;
                    let jk = cs.orbs[hh.spectator].j;
                    let jk2 = (2.0 * jk).round() as u8;
                    let h_ph = pp.weight * hh.weight * h_tot * hat(jp) * hat(jh);
                    for &l in &cs.core_indices {
                        let jd_list = &m_flat[slot_base + h.pos[l]];
                        if jd_list.is_empty() {
                            continue;
                        }
                        let t2_1 = h.ladders.t2(pp.j, pp.p, pp.q, hh.spectator, l)
                            / pair_norm(hh.spectator, l);
                        if t2_1 == 0.0 {
                            continue;
                        }
                        let jl = cs.orbs[l].j;
                        let jl2 = (2.0 * jl).round() as u8;
                        for &(jd2, mv) in jd_list {
                            let jd = 0.5 * jd2 as f64;
                            if !triangle(jl, jd, kf) {
                                continue;
                            }
                            let key = u64::from_ne_bytes([
                                pp.j as u8,
                                jc2,
                                p_tr.j2 as u8,
                                jk2,
                                hh.j as u8,
                                h_tr.j2 as u8,
                                jl2,
                                jd2 as u8,
                            ]);
                            let c9 = c9_cache.get_or_insert_with(key, || {
                                phase(jk + jc + jd - jh_tot)
                                    * wigner9j(jp, jc, jp_tot, jk, jh, jh_tot, jl, jd, kf)
                            });
                            acc += h_ph * t2_1 * mv * c9;
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(out3.par_iter_mut()).for_each_init(
            FastU64F64Cache::new,
            |cache, (st, dst)| {
                *dst += eval_row(st, cache);
            },
        );
        #[cfg(target_arch = "wasm32")]
        {
            let mut cache = FastU64F64Cache::new();
            for (st, dst) in self.t3_basis.states.iter().zip(out3.iter_mut()) {
                *dst += eval_row(st, &mut cache);
            }
        }
    }

    fn add_oov_t2_t2_to_3p3h_adj(&self, y3: &[f64]) -> HashMap<(usize, usize), f64> {
        let mut adj = HashMap::default();
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let mut virt_jd2: Vec<usize> =
            cs.virt_indices.iter().map(|&d| (2.0 * cs.orbs[d].j).round() as usize).collect();
        virt_jd2.sort_unstable();
        virt_jd2.dedup();
        let accum_one = |adj_m: &mut HashMap<(usize, usize, usize, usize, usize, usize), f64>,
                         c9_cache: &mut FastU64F64Cache,
                         row: usize,
                         st: &super::basis::CoreT3State| {
            let yv = y3[row];
            if yv == 0.0 {
                return;
            }
            let p_tr = &self.t3_basis.particles[st.p_idx];
            let h_tr = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_tr.j2);
            let jh_tot = 0.5 * f64::from(h_tr.j2);
            let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jc = cs.orbs[pp.spectator].j;
                let jc2 = (2.0 * jc).round() as u8;
                for hh in &h_tr.peel {
                    let jh = hh.j as f64;
                    let jk = cs.orbs[hh.spectator].j;
                    let jk2 = (2.0 * jk).round() as u8;
                    let h_ph = pp.weight * hh.weight * h_tot * hat(jp) * hat(jh) * yv;
                    for &l in &cs.core_indices {
                        let t2_1 = h.ladders.t2(pp.j, pp.p, pp.q, hh.spectator, l)
                            / pair_norm(hh.spectator, l);
                        if t2_1 == 0.0 {
                            continue;
                        }
                        let jl = cs.orbs[l].j;
                        let jl2 = (2.0 * jl).round() as u8;
                        for &jd2 in &virt_jd2 {
                            let jd = 0.5 * jd2 as f64;
                            if !triangle(jl, jd, kf) {
                                continue;
                            }
                            let key = u64::from_ne_bytes([
                                pp.j as u8,
                                jc2,
                                p_tr.j2 as u8,
                                jk2,
                                hh.j as u8,
                                h_tr.j2 as u8,
                                jl2,
                                jd2 as u8,
                            ]);
                            let c9 = c9_cache.get_or_insert_with(key, || {
                                phase(jk + jc + jd - jh_tot)
                                    * wigner9j(jp, jc, jp_tot, jk, jh, jh_tot, jl, jd, kf)
                            });
                            let w = h_ph * t2_1 * c9;
                            if w != 0.0 {
                                *adj_m
                                    .entry((hh.j, hh.p, hh.q, pp.spectator, l, jd2))
                                    .or_insert(0.0) += w;
                            }
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let adj_m: HashMap<(usize, usize, usize, usize, usize, usize), f64> = self
            .t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (HashMap::default(), FastU64F64Cache::new()),
                |(mut m, mut cache), (row, st)| {
                    accum_one(&mut m, &mut cache, row, st);
                    (m, cache)
                },
            )
            .map(|(m, _)| m)
            .reduce(HashMap::default, |mut a, b| {
                for (k, v) in b {
                    *a.entry(k).or_insert(0.0) += v;
                }
                a
            });
        #[cfg(target_arch = "wasm32")]
        let adj_m = {
            let mut m = HashMap::default();
            let mut cache = FastU64F64Cache::new();
            for (row, st) in self.t3_basis.states.iter().enumerate() {
                accum_one(&mut m, &mut cache, row, st);
            }
            m
        };
        for ((jh, hi, hj, c, l, jd2), am) in adj_m {
            if am == 0.0 {
                continue;
            }
            for &d in &cs.virt_indices {
                if (2.0 * cs.orbs[d].j).round() as usize != jd2 {
                    continue;
                }
                let t2_2 = h.ladders.t2(jh, c, d, hi, hj) / pair_norm(c, d);
                if t2_2 != 0.0 {
                    *adj.entry((l, d)).or_insert(0.0) += am * t2_2;
                }
            }
        }
        adj
    }

    // -----------------------------------------------------------------------
    // `3p3h <-> SD` (`A_{3,SD}` and `A_{3,SD}^T`)
    // -----------------------------------------------------------------------

    fn apply_3_from_sd_forward_with_plan(
        &self,
        x1: &[f64],
        x2: &[f64],
        plan: Option<&SdtSectorPlan>,
        mut prof: Option<&mut SdtSolveProf>,
        y3: &mut [f64],
    ) {
        let t_d = prof.is_some().then(std::time::Instant::now);
        let asp_opt = plan.and_then(|sp| sp.active_sd.as_ref());
        let x2ph_mats_opt: Option<Vec<Mat<f64>>> = asp_opt.map(|asp| {
            let t_x = prof.is_some().then(std::time::Instant::now);
            let mats = self.build_x2_ph_active_mats(asp, x2);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_x) {
                p.x2ph_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            mats
        });
        match (plan, asp_opt, x2ph_mats_opt.as_deref()) {
            (Some(sp), Some(asp), Some(x2ph_mats)) => {
                let (ivvov_flat, ivooo_flat) = self.build_i_intermediates_active_flat(
                    asp,
                    x1,
                    x2,
                    x2ph_mats,
                    prof.as_deref_mut(),
                );
                let t_pr = prof.is_some().then(std::time::Instant::now);
                self.apply_direct32_and_proj_i_t2_forward_with_plan_flat(
                    &sp.sdt_3sd,
                    &asp.proj_i,
                    x2,
                    &ivvov_flat,
                    &ivooo_flat,
                    y3,
                );
                if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_pr) {
                    p.proj_ms += t.elapsed().as_secs_f64() * 1e3;
                }
            }
            _ => {
                let x2_ph = self.build_x2_ph(x2);
                match plan {
                    Some(sp) => {
                        let (ivvov_flat, ivooo_flat) =
                            self.build_i_intermediates_flat(x1, x2, &x2_ph);
                        self.apply_direct32_and_proj_i_t2_forward_with_plan_flat(
                            &sp.sdt_3sd,
                            self.shared.i_flat_layout(),
                            x2,
                            &ivvov_flat,
                            &ivooo_flat,
                            y3,
                        );
                    }
                    None => {
                        let (ivvov, ivooo) = self.build_i_intermediates(x1, x2, &x2_ph);
                        self.apply_3_2_direct_forward(x2, y3);
                        self.proj_i_t2_forward(&ivvov, &ivooo, y3);
                    }
                }
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_d) {
            p.d32_it2_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // 4.3 `1/2 [[df_ov(X_1), T_2], T_2]`.
        let t_oov = prof.is_some().then(std::time::Instant::now);
        let df_ov = self.build_df_ov(x1);
        match plan {
            Some(sp) => self.add_oov_t2_t2_to_3p3h_with_plan(
                &sp.dwph,
                |l, d| df_ov.get(&(l, d)).copied().unwrap_or(0.0),
                y3,
            ),
            None => {
                self.add_oov_t2_t2_to_3p3h(|l, d| df_ov.get(&(l, d)).copied().unwrap_or(0.0), y3)
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_oov) {
            p.oov_t2_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        if self.shared.has_t3() {
            // 4.4 `(dF_{vv} - dF_{hh}) * T_3`.
            let t_1b = prof.is_some().then(std::time::Instant::now);
            match (plan, asp_opt.and_then(|a| a.df1b.as_ref())) {
                (Some(sp), Some(dfp)) => {
                    let hpos = &self.shared.hbar.pos;
                    let mut o_vv = vec![0.0_f64; dfp.vv_pairs.len()];
                    let mut o_hh = vec![0.0_f64; dfp.hh_pairs.len()];
                    for &(id, si, c) in &dfp.vv_x1_terms {
                        o_vv[id as usize] += c * x1[si as usize];
                    }
                    for &(id, di, c) in &dfp.vv_x2_terms {
                        o_vv[id as usize] += c * x2[di as usize];
                    }
                    for &(id, si, c) in &dfp.hh_x1_terms {
                        o_hh[id as usize] += c * x1[si as usize];
                    }
                    for &(id, di, c) in &dfp.hh_x2_terms {
                        o_hh[id as usize] += c * x2[di as usize];
                    }
                    self.add_1b_on_t3_core_with_plan(
                        &sp.dwph,
                        |a, b| {
                            let id = dfp.vv_flat[hpos[a] * dfp.nv + hpos[b]];
                            if id == u32::MAX {
                                0.0
                            } else {
                                o_vv[id as usize]
                            }
                        },
                        |i, j| {
                            let id = dfp.hh_flat[hpos[i] * dfp.nc + hpos[j]];
                            if id == u32::MAX {
                                0.0
                            } else {
                                o_hh[id as usize]
                            }
                        },
                        y3,
                    );
                }
                (Some(sp), None) => {
                    let (o_vv, o_hh) = self.build_df_1b(x1, x2);
                    self.add_1b_on_t3_core_with_plan(
                        &sp.dwph,
                        |a, b| o_vv.get(&(a, b)).copied().unwrap_or(0.0),
                        |i, j| o_hh.get(&(i, j)).copied().unwrap_or(0.0),
                        y3,
                    );
                }
                (None, _) => {
                    let (o_vv, o_hh) = self.build_df_1b(x1, x2);
                    self.add_1b_on_t3_core(
                        |a, b| o_vv.get(&(a, b)).copied().unwrap_or(0.0),
                        |i, j| o_hh.get(&(i, j)).copied().unwrap_or(0.0),
                        y3,
                    );
                }
            }
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_1b) {
                p.oneb_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 4.5 Factorized `(dW_{vvvv}(X_1) + dW_{vvvv}(X_2)) * T_3` (zero `v^4` memory).
            let t_vv = prof.is_some().then(std::time::Instant::now);
            self.apply_dw_vvvv_t3_forward(x1, x2, y3);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_vv) {
                p.vvvv_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 4.6 `(dW_{oooo}(X_1) + dW_{oooo}(X_2)) * T_3`.
            let t_oo = prof.is_some().then(std::time::Instant::now);
            let dw_oo = self.build_dw_oooo(x1, x2);
            self.apply_dw_oooo_t3_forward(&dw_oo, y3);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_oo) {
                p.oooo_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 4.7 `(dW_{ph}(X_1) + dW_{ph}(X_2)) * T_3`.
            let t_ph = prof.is_some().then(std::time::Instant::now);
            match (plan, asp_opt, x2ph_mats_opt.as_deref()) {
                (Some(sp), Some(asp), Some(x2ph_mats)) => {
                    let dw_mats = self.build_dw_ph_active_by_rbrc(
                        asp,
                        x1,
                        x2ph_mats,
                        &sp.dwph.rbrc_list,
                        &sp.dwph.rbrc_index,
                    );
                    self.apply_dw_ph_t3_forward_with_plan(&dw_mats, &sp.dwph, y3);
                }
                (Some(sp), _, _) => {
                    let x2_ph = self.build_x2_ph(x2);
                    let dw_mats = self.build_dw_ph_by_rbrc(
                        x1,
                        &x2_ph,
                        &sp.dwph.rbrc_list,
                        &sp.dwph.rbrc_index,
                    );
                    self.apply_dw_ph_t3_forward_with_plan(&dw_mats, &sp.dwph, y3);
                }
                (None, _, _) => {
                    let x2_ph = self.build_x2_ph(x2);
                    let dw_ph = self.build_dw_ph(x1, &x2_ph);
                    self.apply_dw_ph_t3_forward(&dw_ph, y3);
                }
            }
            if let (Some(p), Some(t)) = (prof, t_ph) {
                p.dwph_ms += t.elapsed().as_secs_f64() * 1e3;
            }
        }
    }

    fn apply_3_from_sd_transpose_with_plan(
        &self,
        y3: &[f64],
        plan: Option<&SdtSectorPlan>,
        mut prof: Option<&mut SdtSolveProf>,
        x1_adj: &mut [f64],
        x2_adj: &mut [f64],
    ) {
        if let (Some(sp), Some(asp)) = (plan, plan.and_then(|sp| sp.active_sd.as_ref())) {
            let t_d = prof.is_some().then(std::time::Instant::now);
            let n_iv = asp.proj_i.ab_list.len() * asp.proj_i.kd_list.len();
            let n_io = asp.proj_i.ij_list.len() * asp.proj_i.cl_list.len();
            let mut adj_ivvov_flat = vec![0.0_f64; n_iv];
            let mut adj_ivooo_flat = vec![0.0_f64; n_io];
            let t_pr = prof.is_some().then(std::time::Instant::now);
            self.apply_direct32_and_proj_i_t2_transpose_with_plan_flat(
                &sp.sdt_3sd,
                &asp.proj_i,
                y3,
                x2_adj,
                &mut adj_ivvov_flat,
                &mut adj_ivooo_flat,
            );
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_pr) {
                p.proj_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            let mut adj_x2ph_mats: Vec<Mat<f64>> =
                asp.x2ph_buckets.iter().map(|b| Mat::zeros(b.n_sak, b.n_em)).collect();
            self.build_i_intermediates_active_adjoint_flat(
                asp,
                &adj_ivvov_flat,
                &adj_ivooo_flat,
                x1_adj,
                x2_adj,
                &mut adj_x2ph_mats,
                prof.as_deref_mut(),
            );
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_d) {
                p.d32_it2_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // 4.3 `1/2 [[df_ov(X_1), T_2], T_2]` adjoint.
            let t_oov = prof.is_some().then(std::time::Instant::now);
            let adj_df_ov = self.add_oov_t2_t2_to_3p3h_adj(y3);
            self.build_df_ov_adjoint(&adj_df_ov, x1_adj);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_oov) {
                p.oov_t2_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            if self.shared.has_t3() {
                let t_1b = prof.is_some().then(std::time::Instant::now);
                let (adj_vv, adj_hh) = self.add_1b_on_t3_core_adj(y3);
                if let Some(dfp) = asp.df1b.as_ref() {
                    let hpos = &self.shared.hbar.pos;
                    let mut av = vec![0.0_f64; dfp.vv_pairs.len()];
                    let mut ah = vec![0.0_f64; dfp.hh_pairs.len()];
                    for (&(a, b), &val) in &adj_vv {
                        let id = dfp.vv_flat[hpos[a] * dfp.nv + hpos[b]];
                        if id != u32::MAX {
                            av[id as usize] += val;
                        }
                    }
                    for (&(i, j), &val) in &adj_hh {
                        let id = dfp.hh_flat[hpos[i] * dfp.nc + hpos[j]];
                        if id != u32::MAX {
                            ah[id as usize] += val;
                        }
                    }
                    for &(id, si, c) in &dfp.vv_x1_terms {
                        x1_adj[si as usize] += c * av[id as usize];
                    }
                    for &(id, di, c) in &dfp.vv_x2_terms {
                        x2_adj[di as usize] += c * av[id as usize];
                    }
                    for &(id, si, c) in &dfp.hh_x1_terms {
                        x1_adj[si as usize] += c * ah[id as usize];
                    }
                    for &(id, di, c) in &dfp.hh_x2_terms {
                        x2_adj[di as usize] += c * ah[id as usize];
                    }
                } else {
                    self.build_df_1b_adjoint(&adj_vv, &adj_hh, x1_adj, x2_adj);
                }
                if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_1b) {
                    p.oneb_ms += t.elapsed().as_secs_f64() * 1e3;
                }
                let t_vv = prof.is_some().then(std::time::Instant::now);
                self.apply_dw_vvvv_t3_transpose(y3, x1_adj, x2_adj);
                if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_vv) {
                    p.vvvv_ms += t.elapsed().as_secs_f64() * 1e3;
                }
                let t_oo = prof.is_some().then(std::time::Instant::now);
                let adj_dw_oo = self.apply_dw_oooo_t3_transpose(y3);
                self.build_dw_oooo_adjoint(&adj_dw_oo, x1_adj, x2_adj);
                if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_oo) {
                    p.oooo_ms += t.elapsed().as_secs_f64() * 1e3;
                }
                let t_ph = prof.is_some().then(std::time::Instant::now);
                let adj_dw_mats = self.apply_dw_ph_t3_transpose_with_plan(y3, &sp.dwph);
                self.build_dw_ph_active_adjoint_from_mats(
                    asp,
                    &adj_dw_mats,
                    &sp.dwph.rbrc_list,
                    &sp.dwph.rbrc_index,
                    x1_adj,
                    &mut adj_x2ph_mats,
                );
                if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_ph) {
                    p.dwph_ms += t.elapsed().as_secs_f64() * 1e3;
                }
            }
            let t_x = prof.is_some().then(std::time::Instant::now);
            self.build_x2_ph_active_adjoint(asp, &adj_x2ph_mats, x2_adj);
            if let (Some(p), Some(t)) = (prof, t_x) {
                p.x2ph_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            return;
        }
        let t_d = prof.is_some().then(std::time::Instant::now);
        // 4.1 Direct `A_{3,2}^T` + 4.2 `(I_{vvov}^{(K)}, I_{vooo}^{(K)})` adjoint.
        let (adj_ivvov, adj_ivooo) = match plan.map(|sp| &sp.sdt_3sd) {
            Some(sp) => self.apply_direct32_and_proj_i_t2_transpose_with_plan(sp, y3, x2_adj),
            None => {
                self.apply_3_2_direct_transpose(y3, x2_adj);
                self.proj_i_t2_transpose(y3)
            }
        };
        let mut adj_x2_ph: HashMap<PhKey, f64> = HashMap::default();
        self.build_i_intermediates_adjoint(&adj_ivvov, &adj_ivooo, x1_adj, x2_adj, &mut adj_x2_ph);
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_d) {
            p.d32_it2_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // 4.3 `1/2 [[df_ov(X_1), T_2], T_2]` adjoint.
        let t_oov = prof.is_some().then(std::time::Instant::now);
        let adj_df_ov = self.add_oov_t2_t2_to_3p3h_adj(y3);
        self.build_df_ov_adjoint(&adj_df_ov, x1_adj);
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_oov) {
            p.oov_t2_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        if self.shared.has_t3() {
            // 4.4 `(dF_{vv} - dF_{hh}) * T_3` adjoint.
            let t_1b = prof.is_some().then(std::time::Instant::now);
            let (adj_vv, adj_hh) = self.add_1b_on_t3_core_adj(y3);
            self.build_df_1b_adjoint(&adj_vv, &adj_hh, x1_adj, x2_adj);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_1b) {
                p.oneb_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 4.5 Factorized `dW_{vvvv} * T_3` adjoint.
            let t_vv = prof.is_some().then(std::time::Instant::now);
            self.apply_dw_vvvv_t3_transpose(y3, x1_adj, x2_adj);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_vv) {
                p.vvvv_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 4.6 `dW_{oooo} * T_3` adjoint.
            let t_oo = prof.is_some().then(std::time::Instant::now);
            let adj_dw_oo = self.apply_dw_oooo_t3_transpose(y3);
            self.build_dw_oooo_adjoint(&adj_dw_oo, x1_adj, x2_adj);
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_oo) {
                p.oooo_ms += t.elapsed().as_secs_f64() * 1e3;
            }
            // 4.7 `dW_{ph} * T_3` adjoint.
            let t_ph = prof.is_some().then(std::time::Instant::now);
            match plan {
                Some(sp) => {
                    let adj_dw_mats = self.apply_dw_ph_t3_transpose_with_plan(y3, &sp.dwph);
                    self.build_dw_ph_adjoint_from_mats(
                        &adj_dw_mats,
                        &sp.dwph.rbrc_list,
                        &sp.dwph.rbrc_index,
                        x1_adj,
                        &mut adj_x2_ph,
                    );
                }
                None => {
                    let adj_dw_ph = self.apply_dw_ph_t3_transpose(y3);
                    self.build_dw_ph_adjoint(&adj_dw_ph, x1_adj, &mut adj_x2_ph);
                }
            }
            if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_ph) {
                p.dwph_ms += t.elapsed().as_secs_f64() * 1e3;
            }
        }

        // Pull `adj_x2_ph` back to `x2_adj` once.
        let t_ph = prof.is_some().then(std::time::Instant::now);
        self.build_x2_ph_adjoint(&adj_x2_ph, x2_adj);
        if let (Some(p), Some(t)) = (prof, t_ph) {
            p.dwph_ms += t.elapsed().as_secs_f64() * 1e3;
        }
    }

    // -----------------------------------------------------------------------
    // Exact active-projected `X2Ph`, `I_{vvov}/I_{vooo}`, and rectangular `dW_{ph}`
    // -----------------------------------------------------------------------

    fn build_x2_ph_active_mats(&self, asp: &ActiveSdPlan, x2: &[f64]) -> Vec<Mat<f64>> {
        let eval = |b: &X2PhBucket| -> Mat<f64> {
            let mut data = vec![0.0_f64; b.n_sak * b.n_em];
            for &(di, slot, coef) in &b.entries {
                let xv = x2[di as usize];
                if xv != 0.0 {
                    data[slot] += coef * xv;
                }
            }
            Mat::from_fn(b.n_sak, b.n_em, |r, c| data[c * b.n_sak + r])
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            asp.x2ph_buckets.par_iter().map(eval).collect()
        }
        #[cfg(target_arch = "wasm32")]
        {
            asp.x2ph_buckets.iter().map(eval).collect()
        }
    }

    fn build_x2_ph_active_adjoint(
        &self,
        asp: &ActiveSdPlan,
        adj_mats: &[Mat<f64>],
        x2_adj: &mut [f64],
    ) {
        let n_x2 = x2_adj.len();
        let eval = |(b, mat): (&X2PhBucket, &Mat<f64>)| -> Vec<(u32, f64)> {
            let mut out = Vec::new();
            let mut cur_di = u32::MAX;
            let mut acc = 0.0_f64;
            let n_sak = b.n_sak;
            for &(di, slot, coef) in &b.entries {
                let av = mat[(slot % n_sak, slot / n_sak)];
                if di != cur_di {
                    if cur_di != u32::MAX && acc != 0.0 {
                        out.push((cur_di, acc));
                    }
                    cur_di = di;
                    acc = coef * av;
                } else {
                    acc += coef * av;
                }
            }
            if cur_di != u32::MAX && acc != 0.0 {
                out.push((cur_di, acc));
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let batches: Vec<Vec<(u32, f64)>> =
            asp.x2ph_buckets.par_iter().zip(adj_mats.par_iter()).map(eval).collect();
        #[cfg(target_arch = "wasm32")]
        let batches: Vec<Vec<(u32, f64)>> =
            asp.x2ph_buckets.iter().zip(adj_mats.iter()).map(eval).collect();
        for batch in batches {
            for (di, v) in batch {
                if (di as usize) < n_x2 {
                    x2_adj[di as usize] += v;
                }
            }
        }
    }

    fn build_i_intermediates_active_flat(
        &self,
        asp: &ActiveSdPlan,
        x1: &[f64],
        x2: &[f64],
        x2ph_mats: &[Mat<f64>],
        mut prof: Option<&mut SdtSolveProf>,
    ) -> (Vec<f64>, Vec<f64>) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let layout = &asp.proj_i;
        let ring_w9 = self.i_ring_w9();
        let nv = layout.nv;
        let nc = layout.nc;
        let n_ab = layout.ab_list.len();
        let n_kd = layout.kd_list.len();
        let n_ij = layout.ij_list.len();
        let n_cl = layout.cl_list.len();
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let mut ivvov_flat = vec![0.0_f64; n_ab * n_kd];
        let mut ivooo_flat = vec![0.0_f64; n_ij * n_cl];

        // Ladders #3 and #7 (GEMM blocks when within budget; fallback to direct loop).
        let t_lad = prof.is_some().then(std::time::Instant::now);
        if let (Some(hhvo_blocks), Some(ovvv_blocks)) =
            (asp.lad_hhvo_blocks.as_deref(), asp.lad_ovvv_blocks.as_deref())
        {
            for blk in hhvo_blocks {
                let mut any = false;
                let mut x_mat = Mat::zeros(blk.out_ids.len(), blk.n_cols);
                for &(di, r, c) in &blk.entries {
                    let xv = x2[di as usize];
                    if xv != 0.0 {
                        x_mat[(r as usize, c as usize)] += xv;
                        any = true;
                    }
                }
                if !any {
                    continue;
                }
                let prod = crate::linalg::matmul(&x_mat, &blk.g_mat);
                for (r, &ab_id) in blk.out_ids.iter().enumerate() {
                    let row = &mut ivvov_flat[ab_id as usize * n_kd..];
                    for (q, &kd_id) in blk.in_ids.iter().enumerate() {
                        row[kd_id as usize] += prod[(r, q)];
                    }
                }
            }
            for blk in ovvv_blocks {
                let mut any = false;
                let mut x_mat = Mat::zeros(blk.out_ids.len(), blk.n_cols);
                for &(di, r, c) in &blk.entries {
                    let xv = x2[di as usize];
                    if xv != 0.0 {
                        x_mat[(r as usize, c as usize)] += xv;
                        any = true;
                    }
                }
                if !any {
                    continue;
                }
                let prod = crate::linalg::matmul(&x_mat, &blk.g_mat);
                for (r, &ij_id) in blk.out_ids.iter().enumerate() {
                    let row = &mut ivooo_flat[ij_id as usize * n_cl..];
                    for (q, &cl_id) in blk.in_ids.iter().enumerate() {
                        row[cl_id as usize] += prod[(r, q)];
                    }
                }
            }
        } else {
            for (di, d_st) in self.sd.basis.doubles.iter().enumerate() {
                let xv = x2[di];
                if xv == 0.0 {
                    continue;
                }
                let (a, b, jp, m, n, jkd) = (d_st.a, d_st.b, d_st.jp, d_st.i, d_st.j, d_st.jh);
                let par_ab = (cs.orbs[a].l + cs.orbs[b].l) % 2;
                let par_mn = (cs.orbs[m].l + cs.orbs[n].l) % 2;
                if n_kd > 0 {
                    let ab_id = layout.ab_flat[(jp * nv + h.pos[a]) * nv + h.pos[b]];
                    if ab_id != u32::MAX {
                        let row = &mut ivvov_flat[ab_id as usize * n_kd..];
                        let kd_base = jkd * nc;
                        for &k in &cs.core_indices {
                            let jk = cs.orbs[k].j;
                            let k_pos = h.pos[k];
                            let pk = par_ab + cs.orbs[k].l;
                            for &d in &cs.virt_indices {
                                if (pk + cs.orbs[d].l) % 2 != par
                                    || !triangle(jk, cs.orbs[d].j, jkd as f64)
                                {
                                    continue;
                                }
                                let kd_id = layout.kd_flat[(kd_base + k_pos) * nv + h.pos[d]];
                                if kd_id == u32::MAX {
                                    continue;
                                }
                                let g = -phase(jk + cs.orbs[d].j - jkd as f64)
                                    * g_hhvo(h, jkd, m, n, d, k);
                                if g != 0.0 {
                                    row[kd_id as usize] += hk * xv * g;
                                }
                            }
                        }
                    }
                }
                if n_cl > 0 {
                    let ij_id = layout.ij_flat[(jkd * nc + h.pos[m]) * nc + h.pos[n]];
                    if ij_id != u32::MAX {
                        let row = &mut ivooo_flat[ij_id as usize * n_cl..];
                        let cl_base = jp * nv;
                        for &c in &cs.virt_indices {
                            let jc = cs.orbs[c].j;
                            let c_pos = h.pos[c];
                            let pc = par_mn + cs.orbs[c].l;
                            for &l in &cs.core_indices {
                                if (pc + cs.orbs[l].l) % 2 != par
                                    || !triangle(jc, cs.orbs[l].j, jp as f64)
                                {
                                    continue;
                                }
                                let cl_id = layout.cl_flat[(cl_base + c_pos) * nc + h.pos[l]];
                                if cl_id == u32::MAX {
                                    continue;
                                }
                                let g = -phase(jc + cs.orbs[l].j - jp as f64)
                                    * g_ovvv(h, jp, l, c, a, b);
                                if g != 0.0 {
                                    row[cl_id as usize] -= hk * xv * g;
                                }
                            }
                        }
                    }
                }
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_lad) {
            p.lad_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // Rings #4 and #8 (rectangular GEMMs, zero HashMap, zero 1e-18 screening).
        let t_rng = prof.is_some().then(std::time::Instant::now);
        let n_jv = ring_w9.n_jv;
        let n_jc = ring_w9.n_jc;
        let n_r = ring_w9.n_r;
        let run_bucket = |iv_dst: &mut [f64],
                          io_dst: &mut [f64],
                          (b, x2_mat): (&X2PhBucket, &Mat<f64>)| {
            let r = b.r;
            if r >= n_r {
                return;
            }
            if !b.ad_list.is_empty() && n_ab > 0 && n_kd > 0 {
                let m_p = crate::linalg::matmul(x2_mat, &b.vp_p);
                for (sr, &(s, ax, k)) in b.sak_list.iter().enumerate() {
                    if s >= n_r || s.abs_diff(r) > self.k || s + r < self.k {
                        continue;
                    }
                    let jax_id = layout.orb_jv_id[ax] as usize;
                    let jk_id = layout.orb_jc_id[k] as usize;
                    let k_pos = h.pos[k];
                    let rs_off = r * n_r + s;
                    for (ac, &(a_out, d)) in b.ad_list.iter().enumerate() {
                        let mv = m_p[(sr, ac)];
                        if mv == 0.0 {
                            continue;
                        }
                        let ja_id = layout.orb_jv_id[a_out] as usize;
                        let jd_id = layout.orb_jv_id[d] as usize;
                        let p_idx =
                            ((((jax_id * n_jv + ja_id) * n_jc + jk_id) * n_jv + jd_id) * n_r) * n_r
                                + rs_off;
                        let w9_list = &ring_w9.p_table[p_idx];
                        if w9_list.is_empty() {
                            continue;
                        }
                        let d_pos = h.pos[d];
                        let mv_pn = mv / pair_norm(a_out, ax);
                        for &(jp_u, jkd_u, w9) in w9_list {
                            let jp = jp_u as usize;
                            if a_out == ax && !jp.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, a_out, ax, jp);
                            let ab_id = layout.ab_flat[(jp * nv + h.pos[lo]) * nv + h.pos[hi]];
                            let kd_id = layout.kd_flat[(jkd_u as usize * nc + k_pos) * nv + d_pos];
                            if ab_id != u32::MAX && kd_id != u32::MAX {
                                iv_dst[ab_id as usize * n_kd + kd_id as usize] += sgn * mv_pn * w9;
                            }
                        }
                    }
                }
            }
            if !b.lj_list.is_empty() && n_ij > 0 && n_cl > 0 {
                let m_h = crate::linalg::matmul(x2_mat, &b.vp_h);
                for (sr, &(s, c, i_x)) in b.sak_list.iter().enumerate() {
                    if s >= n_r || s.abs_diff(r) > self.k || s + r < self.k {
                        continue;
                    }
                    let jc_id = layout.orb_jv_id[c] as usize;
                    let ji_id = layout.orb_jc_id[i_x] as usize;
                    let c_pos = h.pos[c];
                    let rs_off = r * n_r + s;
                    for (lc, &(l, j_out)) in b.lj_list.iter().enumerate() {
                        let mv = m_h[(sr, lc)];
                        if mv == 0.0 {
                            continue;
                        }
                        let jl_id = layout.orb_jc_id[l] as usize;
                        let jj_id = layout.orb_jc_id[j_out] as usize;
                        let h_idx =
                            ((((jc_id * n_jc + jl_id) * n_jc + ji_id) * n_jc + jj_id) * n_r) * n_r
                                + rs_off;
                        let w9_list = &ring_w9.h_table[h_idx];
                        if w9_list.is_empty() {
                            continue;
                        }
                        let l_pos = h.pos[l];
                        let mv_pn = mv / pair_norm(i_x, j_out);
                        for &(jh_u, jcl_u, w9) in w9_list {
                            let jh = jh_u as usize;
                            if i_x == j_out && !jh.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, i_x, j_out, jh);
                            let ij_id = layout.ij_flat[(jh * nc + h.pos[lo]) * nc + h.pos[hi]];
                            let cl_id = layout.cl_flat[(jcl_u as usize * nv + c_pos) * nc + l_pos];
                            if ij_id != u32::MAX && cl_id != u32::MAX {
                                io_dst[ij_id as usize * n_cl + cl_id as usize] += sgn * mv_pn * w9;
                            }
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (p_add, h_add) = asp
                .x2ph_buckets
                .par_iter()
                .zip(x2ph_mats.par_iter())
                .fold(
                    || (vec![0.0_f64; n_ab * n_kd], vec![0.0_f64; n_ij * n_cl]),
                    |(mut pa, mut ha), item| {
                        run_bucket(&mut pa, &mut ha, item);
                        (pa, ha)
                    },
                )
                .reduce(
                    || (vec![0.0_f64; n_ab * n_kd], vec![0.0_f64; n_ij * n_cl]),
                    |(mut pa, mut ha), (pb, hb)| {
                        for (d, s) in pa.iter_mut().zip(pb) {
                            *d += s;
                        }
                        for (d, s) in ha.iter_mut().zip(hb) {
                            *d += s;
                        }
                        (pa, ha)
                    },
                );
            for (d, s) in ivvov_flat.iter_mut().zip(p_add) {
                *d += s;
            }
            for (d, s) in ivooo_flat.iter_mut().zip(h_add) {
                *d += s;
            }
        }
        #[cfg(target_arch = "wasm32")]
        for item in asp.x2ph_buckets.iter().zip(x2ph_mats.iter()) {
            run_bucket(&mut ivvov_flat, &mut ivooo_flat, item);
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_rng) {
            p.ring_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // Singles #1, #2, #5, #6 (precomputed exact active-row / BLAS-3 maps, zero HashMap/wigner6j).
        let t_sg = prof.is_some().then(std::time::Instant::now);
        let t_s1 = prof.is_some().then(std::time::Instant::now);
        for job in &asp.w_vvvv_jobs {
            let n_act = job.active_ab_ids.len();
            let n_col = job.col_kd_ids.len();
            let mut x_mat: Mat<f64> = Mat::zeros(job.n_used, n_col);
            let mut any_nz = false;
            for &(u_loc, col_idx, si, coeff) in &job.x1_terms {
                let xv = x1[si as usize];
                if xv != 0.0 {
                    x_mat[(u_loc as usize, col_idx as usize)] += coeff * xv;
                    any_nz = true;
                }
            }
            if !any_nz {
                continue;
            }
            let mut y_mat: Mat<f64> = Mat::zeros(n_act, n_col);
            match &job.op {
                WVvvvOp::Cached(w_act) => {
                    gemm(
                        y_mat.as_mut(),
                        Accum::Replace,
                        w_act.as_ref(),
                        x_mat.as_ref(),
                        1.0,
                        Par::Seq,
                    );
                }
                WVvvvOp::Streamed { ch, jp, par_vv, nrows, active_full_rows, used_full_rows } => {
                    let pairs = vv_pairs_for(cs, *jp, *par_vv);
                    let mut x_full: Mat<f64> = Mat::zeros(*nrows, n_col);
                    for (u, &r_full) in used_full_rows.iter().enumerate() {
                        for c in 0..n_col {
                            x_full[(r_full, c)] = x_mat[(u, c)];
                        }
                    }
                    let mut y_full: Mat<f64> = Mat::zeros(*nrows, n_col);
                    h.ladders.particle_action(*ch, &x_full, &mut y_full, false);
                    subtract_fvv_pair(h, *jp, &pairs, &x_full, &mut y_full, false);
                    for (a, &r_full) in active_full_rows.iter().enumerate() {
                        for c in 0..n_col {
                            y_mat[(a, c)] = y_full[(r_full, c)];
                        }
                    }
                }
            }
            for (c, &kd_id) in job.col_kd_ids.iter().enumerate() {
                for (a, &ab_id) in job.active_ab_ids.iter().enumerate() {
                    ivvov_flat[ab_id * n_kd + kd_id] += y_mat[(a, c)];
                }
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_s1) {
            p.s1_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let t_s2 = prof.is_some().then(std::time::Instant::now);
        if n_kd > 0 {
            for bkt in &asp.sgl2_buckets {
                let m_ab = bkt.ab_ids.len();
                let mut x_mat: Mat<f64> = Mat::zeros(m_ab, bkt.n_m);
                let mut any_nz = false;
                for &(ab_loc, m_loc, si, coeff) in &bkt.x1_terms {
                    let xv = x1[si as usize];
                    if xv != 0.0 {
                        x_mat[(ab_loc as usize, m_loc as usize)] += coeff * xv;
                        any_nz = true;
                    }
                }
                if !any_nz {
                    continue;
                }
                let n_col = bkt.kd_ids.len();
                let mut y_mat: Mat<f64> = Mat::zeros(m_ab, n_col);
                gemm(
                    y_mat.as_mut(),
                    Accum::Replace,
                    x_mat.as_ref(),
                    bkt.w_mat.as_ref(),
                    1.0,
                    Par::Seq,
                );
                for (c, &kd_id) in bkt.kd_ids.iter().enumerate() {
                    for (r, &ab_id) in bkt.ab_ids.iter().enumerate() {
                        ivvov_flat[ab_id * n_kd + kd_id] += y_mat[(r, c)];
                    }
                }
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_s2) {
            p.s2_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let t_s5 = prof.is_some().then(std::time::Instant::now);
        for &(flat_idx, si, coeff) in &asp.sgl5_terms {
            let xv = x1[si as usize];
            if xv != 0.0 {
                ivooo_flat[flat_idx] += coeff * xv;
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_s5) {
            p.s5_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let t_s6 = prof.is_some().then(std::time::Instant::now);
        if n_cl > 0 {
            for bkt in &asp.sgl6_buckets {
                let m_ij = bkt.ij_ids.len();
                let mut x_mat: Mat<f64> = Mat::zeros(m_ij, bkt.n_e);
                let mut any_nz = false;
                for &(ij_loc, e_loc, si, coeff) in &bkt.x1_terms {
                    let xv = x1[si as usize];
                    if xv != 0.0 {
                        x_mat[(ij_loc as usize, e_loc as usize)] += coeff * xv;
                        any_nz = true;
                    }
                }
                if !any_nz {
                    continue;
                }
                let n_col = bkt.cl_ids.len();
                let mut y_mat: Mat<f64> = Mat::zeros(m_ij, n_col);
                gemm(
                    y_mat.as_mut(),
                    Accum::Replace,
                    x_mat.as_ref(),
                    bkt.w_mat.as_ref(),
                    1.0,
                    Par::Seq,
                );
                for (c, &cl_id) in bkt.cl_ids.iter().enumerate() {
                    for (r, &ij_id) in bkt.ij_ids.iter().enumerate() {
                        ivooo_flat[ij_id * n_cl + cl_id] += y_mat[(r, c)];
                    }
                }
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_s6) {
            p.s6_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        if let (Some(p), Some(t)) = (prof, t_sg) {
            p.singles_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        (ivvov_flat, ivooo_flat)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_i_intermediates_active_adjoint_flat(
        &self,
        asp: &ActiveSdPlan,
        adj_ivvov_flat: &[f64],
        adj_ivooo_flat: &[f64],
        x1_adj: &mut [f64],
        x2_adj: &mut [f64],
        adj_x2ph_mats: &mut [Mat<f64>],
        mut prof: Option<&mut SdtSolveProf>,
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let layout = &asp.proj_i;
        let ring_w9 = self.i_ring_w9();
        let nv = layout.nv;
        let nc = layout.nc;
        let n_kd = layout.kd_list.len();
        let n_cl = layout.cl_list.len();
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);

        // Ladders #3^T and #7^T (GEMM blocks when within budget; fallback to direct loop).
        let t_lad = prof.is_some().then(std::time::Instant::now);
        if let (Some(hhvo_blocks), Some(ovvv_blocks)) =
            (asp.lad_hhvo_blocks.as_deref(), asp.lad_ovvv_blocks.as_deref())
        {
            for blk in hhvo_blocks {
                let mut any = false;
                let mut adj_mat = Mat::zeros(blk.out_ids.len(), blk.in_ids.len());
                for (r, &ab_id) in blk.out_ids.iter().enumerate() {
                    let row = &adj_ivvov_flat[ab_id as usize * n_kd..];
                    for (q, &kd_id) in blk.in_ids.iter().enumerate() {
                        let av = row[kd_id as usize];
                        if av != 0.0 {
                            adj_mat[(r, q)] = av;
                            any = true;
                        }
                    }
                }
                if !any {
                    continue;
                }
                let dx_mat = crate::linalg::matmul_tr_b(&adj_mat, &blk.g_mat);
                for &(di, r, c) in &blk.entries {
                    x2_adj[di as usize] += dx_mat[(r as usize, c as usize)];
                }
            }
            for blk in ovvv_blocks {
                let mut any = false;
                let mut adj_mat = Mat::zeros(blk.out_ids.len(), blk.in_ids.len());
                for (r, &ij_id) in blk.out_ids.iter().enumerate() {
                    let row = &adj_ivooo_flat[ij_id as usize * n_cl..];
                    for (q, &cl_id) in blk.in_ids.iter().enumerate() {
                        let av = row[cl_id as usize];
                        if av != 0.0 {
                            adj_mat[(r, q)] = av;
                            any = true;
                        }
                    }
                }
                if !any {
                    continue;
                }
                let dx_mat = crate::linalg::matmul_tr_b(&adj_mat, &blk.g_mat);
                for &(di, r, c) in &blk.entries {
                    x2_adj[di as usize] += dx_mat[(r as usize, c as usize)];
                }
            }
        } else {
            for (di, d_st) in self.sd.basis.doubles.iter().enumerate() {
                let (a, b, jp, m, n, jkd) = (d_st.a, d_st.b, d_st.jp, d_st.i, d_st.j, d_st.jh);
                let par_ab = (cs.orbs[a].l + cs.orbs[b].l) % 2;
                let par_mn = (cs.orbs[m].l + cs.orbs[n].l) % 2;
                let mut acc = 0.0;
                if n_kd > 0 {
                    let ab_id = layout.ab_flat[(jp * nv + h.pos[a]) * nv + h.pos[b]];
                    if ab_id != u32::MAX {
                        let row = &adj_ivvov_flat[ab_id as usize * n_kd..];
                        let kd_base = jkd * nc;
                        for &k in &cs.core_indices {
                            let jk = cs.orbs[k].j;
                            let k_pos = h.pos[k];
                            let pk = par_ab + cs.orbs[k].l;
                            for &d in &cs.virt_indices {
                                if (pk + cs.orbs[d].l) % 2 != par
                                    || !triangle(jk, cs.orbs[d].j, jkd as f64)
                                {
                                    continue;
                                }
                                let kd_id = layout.kd_flat[(kd_base + k_pos) * nv + h.pos[d]];
                                if kd_id == u32::MAX {
                                    continue;
                                }
                                let av = row[kd_id as usize];
                                if av != 0.0 {
                                    let g = -phase(jk + cs.orbs[d].j - jkd as f64)
                                        * g_hhvo(h, jkd, m, n, d, k);
                                    acc += hk * g * av;
                                }
                            }
                        }
                    }
                }
                if n_cl > 0 {
                    let ij_id = layout.ij_flat[(jkd * nc + h.pos[m]) * nc + h.pos[n]];
                    if ij_id != u32::MAX {
                        let row = &adj_ivooo_flat[ij_id as usize * n_cl..];
                        let cl_base = jp * nv;
                        for &c in &cs.virt_indices {
                            let jc = cs.orbs[c].j;
                            let c_pos = h.pos[c];
                            let pc = par_mn + cs.orbs[c].l;
                            for &l in &cs.core_indices {
                                if (pc + cs.orbs[l].l) % 2 != par
                                    || !triangle(jc, cs.orbs[l].j, jp as f64)
                                {
                                    continue;
                                }
                                let cl_id = layout.cl_flat[(cl_base + c_pos) * nc + h.pos[l]];
                                if cl_id == u32::MAX {
                                    continue;
                                }
                                let av = row[cl_id as usize];
                                if av != 0.0 {
                                    let g = -phase(jc + cs.orbs[l].j - jp as f64)
                                        * g_ovvv(h, jp, l, c, a, b);
                                    acc -= hk * g * av;
                                }
                            }
                        }
                    }
                }
                x2_adj[di] += acc;
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_lad) {
            p.lad_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // Rings #4^T and #8^T.
        let t_rng = prof.is_some().then(std::time::Instant::now);
        let n_jv = ring_w9.n_jv;
        let n_jc = ring_w9.n_jc;
        let n_r = ring_w9.n_r;
        let run_bucket_adj = |(b, adj_x2): (&X2PhBucket, &mut Mat<f64>)| {
            let r = b.r;
            if r >= n_r {
                return;
            }
            if !b.ad_list.is_empty() && !adj_ivvov_flat.is_empty() && n_kd > 0 {
                let mut adj_mp = Mat::zeros(b.n_sak, b.ad_list.len());
                let mut any = false;
                for (sr, &(s, ax, k)) in b.sak_list.iter().enumerate() {
                    if s >= n_r || s.abs_diff(r) > self.k || s + r < self.k {
                        continue;
                    }
                    let jax_id = layout.orb_jv_id[ax] as usize;
                    let jk_id = layout.orb_jc_id[k] as usize;
                    let k_pos = h.pos[k];
                    let rs_off = r * n_r + s;
                    for (ac, &(a_out, d)) in b.ad_list.iter().enumerate() {
                        let ja_id = layout.orb_jv_id[a_out] as usize;
                        let jd_id = layout.orb_jv_id[d] as usize;
                        let p_idx =
                            ((((jax_id * n_jv + ja_id) * n_jc + jk_id) * n_jv + jd_id) * n_r) * n_r
                                + rs_off;
                        let w9_list = &ring_w9.p_table[p_idx];
                        if w9_list.is_empty() {
                            continue;
                        }
                        let d_pos = h.pos[d];
                        let inv_pn = 1.0 / pair_norm(a_out, ax);
                        let mut acc = 0.0;
                        for &(jp_u, jkd_u, w9) in w9_list {
                            let jp = jp_u as usize;
                            if a_out == ax && !jp.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, a_out, ax, jp);
                            let ab_id = layout.ab_flat[(jp * nv + h.pos[lo]) * nv + h.pos[hi]];
                            let kd_id = layout.kd_flat[(jkd_u as usize * nc + k_pos) * nv + d_pos];
                            if ab_id != u32::MAX && kd_id != u32::MAX {
                                acc += sgn
                                    * inv_pn
                                    * w9
                                    * adj_ivvov_flat[ab_id as usize * n_kd + kd_id as usize];
                            }
                        }
                        if acc != 0.0 {
                            adj_mp[(sr, ac)] = acc;
                            any = true;
                        }
                    }
                }
                if any {
                    crate::linalg::matmul_tr_b_add(adj_x2, 1.0, &adj_mp, &b.vp_p);
                }
            }
            if !b.lj_list.is_empty() && !adj_ivooo_flat.is_empty() && n_cl > 0 {
                let mut adj_mh = Mat::zeros(b.n_sak, b.lj_list.len());
                let mut any = false;
                for (sr, &(s, c, i_x)) in b.sak_list.iter().enumerate() {
                    if s >= n_r || s.abs_diff(r) > self.k || s + r < self.k {
                        continue;
                    }
                    let jc_id = layout.orb_jv_id[c] as usize;
                    let ji_id = layout.orb_jc_id[i_x] as usize;
                    let c_pos = h.pos[c];
                    let rs_off = r * n_r + s;
                    for (lc, &(l, j_out)) in b.lj_list.iter().enumerate() {
                        let jl_id = layout.orb_jc_id[l] as usize;
                        let jj_id = layout.orb_jc_id[j_out] as usize;
                        let h_idx =
                            ((((jc_id * n_jc + jl_id) * n_jc + ji_id) * n_jc + jj_id) * n_r) * n_r
                                + rs_off;
                        let w9_list = &ring_w9.h_table[h_idx];
                        if w9_list.is_empty() {
                            continue;
                        }
                        let l_pos = h.pos[l];
                        let inv_pn = 1.0 / pair_norm(i_x, j_out);
                        let mut acc = 0.0;
                        for &(jh_u, jcl_u, w9) in w9_list {
                            let jh = jh_u as usize;
                            if i_x == j_out && !jh.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, i_x, j_out, jh);
                            let ij_id = layout.ij_flat[(jh * nc + h.pos[lo]) * nc + h.pos[hi]];
                            let cl_id = layout.cl_flat[(jcl_u as usize * nv + c_pos) * nc + l_pos];
                            if ij_id != u32::MAX && cl_id != u32::MAX {
                                acc += sgn
                                    * inv_pn
                                    * w9
                                    * adj_ivooo_flat[ij_id as usize * n_cl + cl_id as usize];
                            }
                        }
                        if acc != 0.0 {
                            adj_mh[(sr, lc)] = acc;
                            any = true;
                        }
                    }
                }
                if any {
                    crate::linalg::matmul_tr_b_add(adj_x2, 1.0, &adj_mh, &b.vp_h);
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        asp.x2ph_buckets.par_iter().zip(adj_x2ph_mats.par_iter_mut()).for_each(run_bucket_adj);
        #[cfg(target_arch = "wasm32")]
        for item in asp.x2ph_buckets.iter().zip(adj_x2ph_mats.iter_mut()) {
            run_bucket_adj(item);
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_rng) {
            p.ring_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        // Singles #1^T, #2^T, #5^T, #6^T -> `x1_adj` (precomputed exact active-row / BLAS-3 maps).
        let t_sg = prof.is_some().then(std::time::Instant::now);
        let t_s1 = prof.is_some().then(std::time::Instant::now);
        for job in &asp.w_vvvv_jobs {
            let n_act = job.active_ab_ids.len();
            let n_col = job.col_kd_ids.len();
            let mut dy: Mat<f64> = Mat::zeros(n_act, n_col);
            let mut any_nz = false;
            for (c, &kd_id) in job.col_kd_ids.iter().enumerate() {
                for (a, &ab_id) in job.active_ab_ids.iter().enumerate() {
                    let v = adj_ivvov_flat[ab_id * n_kd + kd_id];
                    if v != 0.0 {
                        dy[(a, c)] = v;
                        any_nz = true;
                    }
                }
            }
            if !any_nz {
                continue;
            }
            let mut dx: Mat<f64> = Mat::zeros(job.n_used, n_col);
            match &job.op {
                WVvvvOp::Cached(w_act) => {
                    gemm(
                        dx.as_mut(),
                        Accum::Replace,
                        w_act.transpose(),
                        dy.as_ref(),
                        1.0,
                        Par::Seq,
                    );
                }
                WVvvvOp::Streamed { ch, jp, par_vv, nrows, active_full_rows, used_full_rows } => {
                    let pairs = vv_pairs_for(cs, *jp, *par_vv);
                    let mut dy_full: Mat<f64> = Mat::zeros(*nrows, n_col);
                    for (a, &r_full) in active_full_rows.iter().enumerate() {
                        for c in 0..n_col {
                            dy_full[(r_full, c)] = dy[(a, c)];
                        }
                    }
                    let mut dx_full: Mat<f64> = Mat::zeros(*nrows, n_col);
                    h.ladders.particle_action(*ch, &dy_full, &mut dx_full, true);
                    subtract_fvv_pair(h, *jp, &pairs, &dy_full, &mut dx_full, true);
                    for (u, &r_full) in used_full_rows.iter().enumerate() {
                        for c in 0..n_col {
                            dx[(u, c)] = dx_full[(r_full, c)];
                        }
                    }
                }
            }
            for &(u_loc, col_idx, si, coeff) in &job.x1_terms {
                x1_adj[si as usize] += coeff * dx[(u_loc as usize, col_idx as usize)];
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_s1) {
            p.s1_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let t_s2 = prof.is_some().then(std::time::Instant::now);
        if n_kd > 0 {
            for bkt in &asp.sgl2_buckets {
                let m_ab = bkt.ab_ids.len();
                let n_col = bkt.kd_ids.len();
                let mut dy: Mat<f64> = Mat::zeros(m_ab, n_col);
                let mut any_nz = false;
                for (c, &kd_id) in bkt.kd_ids.iter().enumerate() {
                    for (r, &ab_id) in bkt.ab_ids.iter().enumerate() {
                        let v = adj_ivvov_flat[ab_id * n_kd + kd_id];
                        if v != 0.0 {
                            dy[(r, c)] = v;
                            any_nz = true;
                        }
                    }
                }
                if !any_nz {
                    continue;
                }
                let mut dx: Mat<f64> = Mat::zeros(m_ab, bkt.n_m);
                gemm(
                    dx.as_mut(),
                    Accum::Replace,
                    dy.as_ref(),
                    bkt.w_mat.transpose(),
                    1.0,
                    Par::Seq,
                );
                for &(ab_loc, m_loc, si, coeff) in &bkt.x1_terms {
                    x1_adj[si as usize] += coeff * dx[(ab_loc as usize, m_loc as usize)];
                }
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_s2) {
            p.s2_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let t_s5 = prof.is_some().then(std::time::Instant::now);
        for &(flat_idx, si, coeff) in &asp.sgl5_terms {
            let av = adj_ivooo_flat[flat_idx];
            if av != 0.0 {
                x1_adj[si as usize] += coeff * av;
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_s5) {
            p.s5_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        let t_s6 = prof.is_some().then(std::time::Instant::now);
        if n_cl > 0 {
            for bkt in &asp.sgl6_buckets {
                let m_ij = bkt.ij_ids.len();
                let n_col = bkt.cl_ids.len();
                let mut dy: Mat<f64> = Mat::zeros(m_ij, n_col);
                let mut any_nz = false;
                for (c, &cl_id) in bkt.cl_ids.iter().enumerate() {
                    for (r, &ij_id) in bkt.ij_ids.iter().enumerate() {
                        let v = adj_ivooo_flat[ij_id * n_cl + cl_id];
                        if v != 0.0 {
                            dy[(r, c)] = v;
                            any_nz = true;
                        }
                    }
                }
                if !any_nz {
                    continue;
                }
                let mut dx: Mat<f64> = Mat::zeros(m_ij, bkt.n_e);
                gemm(
                    dx.as_mut(),
                    Accum::Replace,
                    dy.as_ref(),
                    bkt.w_mat.transpose(),
                    1.0,
                    Par::Seq,
                );
                for &(ij_loc, e_loc, si, coeff) in &bkt.x1_terms {
                    x1_adj[si as usize] += coeff * dx[(ij_loc as usize, e_loc as usize)];
                }
            }
        }
        if let (Some(p), Some(t)) = (prof.as_deref_mut(), t_s6) {
            p.s6_ms += t.elapsed().as_secs_f64() * 1e3;
        }
        if let (Some(p), Some(t)) = (prof, t_sg) {
            p.singles_ms += t.elapsed().as_secs_f64() * 1e3;
        }
    }

    fn build_dw_ph_active_by_rbrc(
        &self,
        asp: &ActiveSdPlan,
        x1: &[f64],
        x2ph_mats: &[Mat<f64>],
        rbrc_list: &[(usize, usize)],
        rbrc_index: &[Vec<u16>],
    ) -> Vec<Mat<f64>> {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let dim = nv * nc;
        let n_rbrc = rbrc_list.len();
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

        let mut x1_by_k: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nc];
        let mut x1_by_a: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nv];
        for (si, s) in self.sd.basis.singles.iter().enumerate() {
            let xv = x1[si];
            if xv != 0.0 {
                x1_by_k[h.pos[s.i]].push((s.a, xv));
                x1_by_a[h.pos[s.a]].push((s.i, xv));
            }
        }
        let ak_jobs: Vec<(usize, usize)> = asp
            .dw_ak_jobs
            .iter()
            .copied()
            .filter(|&(kp, ap)| !x1_by_k[kp].is_empty() || !x1_by_a[ap].is_empty())
            .collect();
        let run_ak = |c9_cache: &mut FastU64F64Cache,
                      &(k_pos, a_pos): &(usize, usize)|
         -> Option<(usize, Vec<(usize, usize, f64)>)> {
            let k_orb = cs.core_indices[k_pos];
            let a = cs.virt_indices[a_pos];
            let (ja, jk) = (cs.orbs[a].j, cs.orbs[k_orb].j);
            let (ja2, jk2) = (j2_of(a), j2_of(k_orb));
            let (la, lk) = (cs.orbs[a].l, cs.orbs[k_orb].l);
            let rb_lo = (ja - jk).abs().round() as usize;
            let rb_hi = (ja + jk).round() as usize;
            let x1k = &x1_by_k[k_pos];
            let x1a = &x1_by_a[a_pos];
            let mut entries = Vec::new();
            for &(m_pos, d_pos) in &asp.dw_dm_rows {
                let m = cs.core_indices[m_pos];
                let d = cs.virt_indices[d_pos];
                if (la + lk + cs.orbs[m].l + cs.orbs[d].l) % 2 != par {
                    continue;
                }
                let jm = cs.orbs[m].j;
                let jd = cs.orbs[d].j;
                let (jm2, jd2) = (j2_of(m), j2_of(d));
                let dm_flat = m_pos * nv + d_pos;
                let j_a_lo = (ja - jm).abs().round() as usize;
                let j_a_hi = (ja + jm).round() as usize;
                let rc_lo0 = (jd - jm).abs().round() as usize;
                let rc_hi0 = (jd + jm).round() as usize;
                if !x1k.is_empty() {
                    let jkd_lo0 = (jk - jd).abs().round() as usize;
                    let jkd_hi0 = (jk + jd).round() as usize;
                    for j in j_a_lo..=j_a_hi {
                        let jkd_lo = jkd_lo0.max(j.abs_diff(self.k));
                        let jkd_hi = jkd_hi0.min(j + self.k);
                        if jkd_lo > jkd_hi {
                            continue;
                        }
                        let ph_j = -phase(ja + jm - j as f64);
                        for jkd in jkd_lo..=jkd_hi {
                            let mut mv = 0.0;
                            for &(e, xv) in x1k {
                                if e == d && !j.is_multiple_of(2) {
                                    continue;
                                }
                                let je = cs.orbs[e].j;
                                if !triangle(je, jd, j as f64) {
                                    continue;
                                }
                                let g = ph_j * g_ovvv(h, j, m, a, e, d) / pair_norm(e, d);
                                if g != 0.0 {
                                    mv -= g * hk * xv * lift(je, jk, jd, j as f64, jkd as f64, kf);
                                }
                            }
                            if mv == 0.0 {
                                continue;
                            }
                            let base = mv * hat(j as f64) * hat(jkd as f64);
                            for rb in rb_lo..=rb_hi {
                                if rb >= rbrc_index.len() {
                                    break;
                                }
                                let h_rb = base * hat(rb as f64);
                                let rc_lo = rc_lo0.max(rb.abs_diff(self.k));
                                let rc_hi = rc_hi0
                                    .min(rb + self.k)
                                    .min(rbrc_index[rb].len().saturating_sub(1));
                                for rc in rc_lo..=rc_hi {
                                    let rbrc_id = rbrc_index[rb][rc];
                                    if rbrc_id == u16::MAX {
                                        continue;
                                    }
                                    let key = u64::from_ne_bytes([
                                        ja2, jm2, j as u8, jk2, jd2, jkd as u8, rb as u8, rc as u8,
                                    ]);
                                    let w9 = c9_cache.get_or_insert_with(key, || {
                                        wigner9j(
                                            ja, jm, j as f64, jk, jd, jkd as f64, rb as f64,
                                            rc as f64, kf,
                                        )
                                    });
                                    if w9 != 0.0 {
                                        entries.push((
                                            rbrc_id as usize,
                                            dm_flat,
                                            h_rb * phase(jm + jd + rc as f64) * hat(rc as f64) * w9,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                if !x1a.is_empty() {
                    let j_b_lo = (jk - jd).abs().round() as usize;
                    let j_b_hi = (jk + jd).round() as usize;
                    for j in j_b_lo..=j_b_hi {
                        let jam_lo = j_a_lo.max(j.abs_diff(self.k));
                        let jam_hi = j_a_hi.min(j + self.k);
                        if jam_lo > jam_hi {
                            continue;
                        }
                        let ph_j = -phase(jk + jd - j as f64);
                        for jam in jam_lo..=jam_hi {
                            let mut mv = 0.0;
                            for &(l, xv) in x1a {
                                if m == l && !j.is_multiple_of(2) {
                                    continue;
                                }
                                let jl = cs.orbs[l].j;
                                if !triangle(jm, jl, j as f64) {
                                    continue;
                                }
                                let g = ph_j * g_hhvo(h, j, l, m, d, k_orb) / pair_norm(l, m);
                                if g != 0.0 {
                                    mv += g * hk * xv * lift(ja, jl, jm, jam as f64, j as f64, kf);
                                }
                            }
                            if mv == 0.0 {
                                continue;
                            }
                            let base = mv * hat(jam as f64) * hat(j as f64);
                            for rb in rb_lo..=rb_hi {
                                if rb >= rbrc_index.len() {
                                    break;
                                }
                                let h_rb = base * hat(rb as f64);
                                let rc_lo = rc_lo0.max(rb.abs_diff(self.k));
                                let rc_hi = rc_hi0
                                    .min(rb + self.k)
                                    .min(rbrc_index[rb].len().saturating_sub(1));
                                for rc in rc_lo..=rc_hi {
                                    let rbrc_id = rbrc_index[rb][rc];
                                    if rbrc_id == u16::MAX {
                                        continue;
                                    }
                                    let key = u64::from_ne_bytes([
                                        ja2, jm2, jam as u8, jk2, jd2, j as u8, rb as u8, rc as u8,
                                    ]);
                                    let w9 = c9_cache.get_or_insert_with(key, || {
                                        wigner9j(
                                            ja, jm, jam as f64, jk, jd, j as f64, rb as f64,
                                            rc as f64, kf,
                                        )
                                    });
                                    if w9 != 0.0 {
                                        entries.push((
                                            rbrc_id as usize,
                                            dm_flat,
                                            h_rb * phase(jm + jd + rc as f64) * hat(rc as f64) * w9,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (!entries.is_empty()).then_some((k_pos * nv + a_pos, entries))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let cols: Vec<_> =
            ak_jobs.par_iter().map_init(FastU64F64Cache::new, run_ak).flatten().collect();
        #[cfg(target_arch = "wasm32")]
        let cols: Vec<_> = {
            let mut c9 = FastU64F64Cache::new();
            ak_jobs.iter().filter_map(|job| run_ak(&mut c9, job)).collect()
        };
        let mut mats: Vec<Mat<f64>> = (0..n_rbrc).map(|_| Mat::zeros(dim, dim)).collect();
        for (ak_flat, entries) in cols {
            for (rbrc_id, dm_flat, v) in entries {
                mats[rbrc_id][(dm_flat, ak_flat)] += v;
            }
        }
        // Stage C: reuse `x2ph_mats` directly with rectangular `vp_oovv` (`n_em_full x n_dm_act`).
        let run_c = |(b, x2_mat): (&X2PhBucket, &Mat<f64>)| -> Vec<(usize, usize, usize, f64)> {
            let mut out = Vec::new();
            if b.dm_list.is_empty() || b.r >= rbrc_index[0].len() {
                return out;
            }
            let rc = b.r;
            let prod = crate::linalg::matmul(x2_mat, &b.vp_oovv);
            for (sr, &(rb, a, k)) in b.sak_list.iter().enumerate() {
                if rb >= rbrc_index.len() || rc >= rbrc_index[rb].len() {
                    continue;
                }
                let rbrc_id = rbrc_index[rb][rc];
                if rbrc_id == u16::MAX {
                    continue;
                }
                let ak_flat = h.pos[k] * nv + h.pos[a];
                for (dm_i, &(d, m)) in b.dm_list.iter().enumerate() {
                    let pv = prod[(sr, dm_i)];
                    if pv != 0.0 {
                        out.push((rbrc_id as usize, h.pos[m] * nv + h.pos[d], ak_flat, hk * pv));
                    }
                }
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let c_scatters: Vec<_> =
            asp.x2ph_buckets.par_iter().zip(x2ph_mats.par_iter()).flat_map(run_c).collect();
        #[cfg(target_arch = "wasm32")]
        let c_scatters: Vec<_> =
            asp.x2ph_buckets.iter().zip(x2ph_mats.iter()).flat_map(run_c).collect();
        for (rbrc_id, dm_flat, ak_flat, val) in c_scatters {
            mats[rbrc_id][(dm_flat, ak_flat)] += val;
        }
        mats
    }

    fn build_dw_ph_active_adjoint_from_mats(
        &self,
        asp: &ActiveSdPlan,
        adj_dw_mats: &[Option<Mat<f64>>],
        rbrc_list: &[(usize, usize)],
        rbrc_index: &[Vec<u16>],
        x1_adj: &mut [f64],
        adj_x2ph_mats: &mut [Mat<f64>],
    ) {
        if adj_dw_mats.iter().all(Option::is_none) {
            return;
        }
        let _ = rbrc_list;
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

        let mut singles_by_k: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nc];
        let mut singles_by_a: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nv];
        for (si, s) in self.sd.basis.singles.iter().enumerate() {
            singles_by_k[h.pos[s.i]].push((si, s.a));
            singles_by_a[h.pos[s.a]].push((si, s.i));
        }
        let ak_jobs: Vec<(usize, usize)> = asp
            .dw_ak_jobs
            .iter()
            .copied()
            .filter(|&(kp, ap)| !singles_by_k[kp].is_empty() || !singles_by_a[ap].is_empty())
            .collect();
        let n_x1 = x1_adj.len();
        let run_ak = |(x1_loc, c9_cache): &mut (Vec<f64>, FastU64F64Cache),
                      &(k_pos, a_pos): &(usize, usize)| {
            let k_orb = cs.core_indices[k_pos];
            let a = cs.virt_indices[a_pos];
            let (ja, jk) = (cs.orbs[a].j, cs.orbs[k_orb].j);
            let (ja2, jk2) = (j2_of(a), j2_of(k_orb));
            let (la, lk) = (cs.orbs[a].l, cs.orbs[k_orb].l);
            let rb_lo = (ja - jk).abs().round() as usize;
            let rb_hi = (ja + jk).round() as usize;
            let ak_flat = k_pos * nv + a_pos;
            let s1k = &singles_by_k[k_pos];
            let s1a = &singles_by_a[a_pos];
            let mut active_rbrc: Vec<(usize, usize, f64)> = Vec::new();
            for &(m_pos, d_pos) in &asp.dw_dm_rows {
                let m = cs.core_indices[m_pos];
                let d = cs.virt_indices[d_pos];
                if (la + lk + cs.orbs[m].l + cs.orbs[d].l) % 2 != par {
                    continue;
                }
                let jm = cs.orbs[m].j;
                let jd = cs.orbs[d].j;
                let (jm2, jd2) = (j2_of(m), j2_of(d));
                let dm_flat = m_pos * nv + d_pos;
                let j_a_lo = (ja - jm).abs().round() as usize;
                let j_a_hi = (ja + jm).round() as usize;
                let rc_lo0 = (jd - jm).abs().round() as usize;
                let rc_hi0 = (jd + jm).round() as usize;
                active_rbrc.clear();
                for rb in rb_lo..=rb_hi {
                    if rb >= rbrc_index.len() {
                        break;
                    }
                    let rc_lo = rc_lo0.max(rb.abs_diff(self.k));
                    let rc_hi = rc_hi0.min(rb + self.k).min(rbrc_index[rb].len().saturating_sub(1));
                    for rc in rc_lo..=rc_hi {
                        let rbrc_id = rbrc_index[rb][rc];
                        if rbrc_id == u16::MAX {
                            continue;
                        }
                        if let Some(mat) = &adj_dw_mats[rbrc_id as usize] {
                            let av = mat[(dm_flat, ak_flat)];
                            if av != 0.0 {
                                active_rbrc.push((
                                    rb,
                                    rc,
                                    av * phase(jm + jd + rc as f64)
                                        * hat(rb as f64)
                                        * hat(rc as f64),
                                ));
                            }
                        }
                    }
                }
                if active_rbrc.is_empty() {
                    continue;
                }
                if !s1k.is_empty() {
                    let jkd_lo0 = (jk - jd).abs().round() as usize;
                    let jkd_hi0 = (jk + jd).round() as usize;
                    for j in j_a_lo..=j_a_hi {
                        let jkd_lo = jkd_lo0.max(j.abs_diff(self.k));
                        let jkd_hi = jkd_hi0.min(j + self.k);
                        if jkd_lo > jkd_hi {
                            continue;
                        }
                        let jf = j as f64;
                        let hj = hat(jf);
                        let ph_am = -phase(ja + jm - jf);
                        for jkd in jkd_lo..=jkd_hi {
                            let jkdf = jkd as f64;
                            let hj_jkd = hj * hat(jkdf);
                            let mut amv = 0.0;
                            for &(rb, rc, base) in &active_rbrc {
                                let key = u64::from_ne_bytes([
                                    ja2, jm2, j as u8, jk2, jd2, jkd as u8, rb as u8, rc as u8,
                                ]);
                                let w9 = c9_cache.get_or_insert_with(key, || {
                                    wigner9j(ja, jm, jf, jk, jd, jkdf, rb as f64, rc as f64, kf)
                                });
                                if w9 != 0.0 {
                                    amv += base * hj_jkd * w9;
                                }
                            }
                            if amv == 0.0 {
                                continue;
                            }
                            for &(si, e) in s1k {
                                if e == d && !j.is_multiple_of(2) {
                                    continue;
                                }
                                let je = cs.orbs[e].j;
                                if !triangle(je, jd, jf) {
                                    continue;
                                }
                                let g = ph_am * g_ovvv(h, j, m, a, e, d) / pair_norm(e, d);
                                if g != 0.0 {
                                    x1_loc[si] -= g * lift(je, jk, jd, jf, jkdf, kf) * hk * amv;
                                }
                            }
                        }
                    }
                }
                if !s1a.is_empty() {
                    let j_b_lo = (jk - jd).abs().round() as usize;
                    let j_b_hi = (jk + jd).round() as usize;
                    for j in j_b_lo..=j_b_hi {
                        let jam_lo = j_a_lo.max(j.abs_diff(self.k));
                        let jam_hi = j_a_hi.min(j + self.k);
                        if jam_lo > jam_hi {
                            continue;
                        }
                        let jf = j as f64;
                        let hj = hat(jf);
                        let ph_kd = -phase(jk + jd - jf);
                        for jam in jam_lo..=jam_hi {
                            let jamf = jam as f64;
                            let hjam_j = hat(jamf) * hj;
                            let mut amv = 0.0;
                            for &(rb, rc, base) in &active_rbrc {
                                let key = u64::from_ne_bytes([
                                    ja2, jm2, jam as u8, jk2, jd2, j as u8, rb as u8, rc as u8,
                                ]);
                                let w9 = c9_cache.get_or_insert_with(key, || {
                                    wigner9j(ja, jm, jamf, jk, jd, jf, rb as f64, rc as f64, kf)
                                });
                                if w9 != 0.0 {
                                    amv += base * hjam_j * w9;
                                }
                            }
                            if amv == 0.0 {
                                continue;
                            }
                            for &(si, l) in s1a {
                                if m == l && !j.is_multiple_of(2) {
                                    continue;
                                }
                                let jl = cs.orbs[l].j;
                                if !triangle(jm, jl, jf) {
                                    continue;
                                }
                                let g = ph_kd * g_hhvo(h, j, l, m, d, k_orb) / pair_norm(l, m);
                                if g != 0.0 {
                                    x1_loc[si] += g * lift(ja, jl, jm, jamf, jf, kf) * hk * amv;
                                }
                            }
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let x1_add = ak_jobs
            .par_iter()
            .fold(
                || (vec![0.0_f64; n_x1], FastU64F64Cache::new()),
                |mut st, job| {
                    run_ak(&mut st, job);
                    st
                },
            )
            .map(|(v, _)| v)
            .reduce(
                || vec![0.0_f64; n_x1],
                |mut a, b| {
                    for (d, s) in a.iter_mut().zip(b) {
                        *d += s;
                    }
                    a
                },
            );
        #[cfg(target_arch = "wasm32")]
        let x1_add = {
            let mut st = (vec![0.0_f64; n_x1], FastU64F64Cache::new());
            for job in &ak_jobs {
                run_ak(&mut st, job);
            }
            st.0
        };
        for (d, s) in x1_adj.iter_mut().zip(x1_add) {
            *d += s;
        }
        // Stage C^T: rectangular `adj_m_c * vp_oovv^T -> adj_x2ph_mats` (expands cleanly to full `n_em`).
        let run_ct = |(b, adj_x2): (&X2PhBucket, &mut Mat<f64>)| {
            if b.dm_list.is_empty() {
                return;
            }
            let rc = b.r;
            let mut adj_mc = Mat::zeros(b.n_sak, b.dm_list.len());
            let mut any = false;
            for (sr, &(rb, a, k)) in b.sak_list.iter().enumerate() {
                if rb >= rbrc_index.len() || rc >= rbrc_index[rb].len() {
                    continue;
                }
                let rbrc_id = rbrc_index[rb][rc];
                if rbrc_id == u16::MAX {
                    continue;
                }
                let Some(mat) = &adj_dw_mats[rbrc_id as usize] else {
                    continue;
                };
                let ak_flat = h.pos[k] * nv + h.pos[a];
                for (dm_i, &(d, m)) in b.dm_list.iter().enumerate() {
                    let av = mat[(h.pos[m] * nv + h.pos[d], ak_flat)];
                    if av != 0.0 {
                        adj_mc[(sr, dm_i)] = av;
                        any = true;
                    }
                }
            }
            if any {
                crate::linalg::matmul_tr_b_add(adj_x2, hk, &adj_mc, &b.vp_oovv);
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        asp.x2ph_buckets.par_iter().zip(adj_x2ph_mats.par_iter_mut()).for_each(run_ct);
        #[cfg(target_arch = "wasm32")]
        for item in asp.x2ph_buckets.iter().zip(adj_x2ph_mats.iter_mut()) {
            run_ct(item);
        }
    }

    // -----------------------------------------------------------------------
    // 4.1 Direct `A_{3,2}`
    // -----------------------------------------------------------------------

    fn apply_3_2_direct_forward(&self, x2: &[f64], y3: &mut [f64]) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let t3_v = &self.shared.t3_v;
        let kf = self.k as f64;
        #[cfg(not(target_arch = "wasm32"))]
        let iter = self.t3_basis.states.par_iter().zip(y3.par_iter_mut());
        #[cfg(target_arch = "wasm32")]
        let iter = self.t3_basis.states.iter().zip(y3.iter_mut());
        iter.for_each(|(st, dst)| {
            let p_tr = &self.t3_basis.particles[st.p_idx];
            let h_tr = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_tr.j2);
            let jh_tot = 0.5 * f64::from(h_tr.j2);
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let (jp, a, b, c, wp) = (pp.j as f64, pp.p, pp.q, pp.spectator, pp.weight);
                let jc = cs.orbs[c].j;
                for hh in &h_tr.peel {
                    let (jh, i, j, k, wh) = (hh.j as f64, hh.p, hh.q, hh.spectator, hh.weight);
                    let jk = cs.orbs[k].j;
                    let wph = wp * wh;
                    // Particle: `(W_vvov + N) X_2`
                    for &d in &cs.virt_indices {
                        let jd = cs.orbs[d].j;
                        if !triangle(jp, jk, jd) {
                            continue;
                        }
                        let w = w_vvov(h, pp.j, a, b, k, d) + t3_v.get_n(cs, pp.j, a, b, k, d);
                        if w == 0.0 {
                            continue;
                        }
                        let jpx_lo = (jd - jc).abs().round() as usize;
                        let jpx_hi = (jd + jc).round() as usize;
                        let pn = pair_norm(d, c);
                        for jpx in jpx_lo..=jpx_hi {
                            if d == c && !jpx.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, d, c, jpx);
                            let Some(di) = self.d_idx.get(lo, hi, jpx, i, j, hh.j) else {
                                continue;
                            };
                            let xv = sgn * x2[di] / pn;
                            if xv == 0.0 {
                                continue;
                            }
                            let jpxf = jpx as f64;
                            let rec = phase(2.0 * jk + jd + jc + jpxf)
                                * hat(jp)
                                * hat(jpxf)
                                * wigner6j(jk, jd, jp, jc, jp_tot, jpxf);
                            acc += wph * w * rec * lift(jpxf, jh, jk, jp_tot, jh_tot, kf) * xv;
                        }
                    }
                    // Hole: `-(W_vooo^(full) + M) X_2`
                    for &l in &cs.core_indices {
                        let jl = cs.orbs[l].j;
                        if !triangle(jh, jc, jl) {
                            continue;
                        }
                        let w =
                            w_vooo(h, hh.j, i, j, c, l, false) + t3_v.get_m(cs, hh.j, i, j, c, l);
                        if w == 0.0 {
                            continue;
                        }
                        let jhx_lo = (jl - jk).abs().round() as usize;
                        let jhx_hi = (jl + jk).round() as usize;
                        let pn = pair_norm(l, k);
                        for jhx in jhx_lo..=jhx_hi {
                            if l == k && !jhx.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, l, k, jhx);
                            let Some(di) = self.d_idx.get(a, b, pp.j, lo, hi, jhx) else {
                                continue;
                            };
                            let xv = sgn * x2[di] / pn;
                            if xv == 0.0 {
                                continue;
                            }
                            let jhxf = jhx as f64;
                            let rec = phase(2.0 * jc + jl + jk + jhxf)
                                * hat(jh)
                                * hat(jhxf)
                                * wigner6j(jc, jl, jh, jk, jh_tot, jhxf);
                            let exch = phase(jh_tot - jp_tot + jhxf - jp);
                            acc -=
                                wph * w * exch * rec * lift(jhxf, jp, jc, jh_tot, jp_tot, kf) * xv;
                        }
                    }
                }
            }
            *dst += acc;
        });
    }

    fn apply_3_2_direct_transpose(&self, y3: &[f64], x2_adj: &mut [f64]) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let t3_v = &self.shared.t3_v;
        let kf = self.k as f64;
        for (row, st) in self.t3_basis.states.iter().enumerate() {
            let yv = y3[row];
            if yv == 0.0 {
                continue;
            }
            let p_tr = &self.t3_basis.particles[st.p_idx];
            let h_tr = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_tr.j2);
            let jh_tot = 0.5 * f64::from(h_tr.j2);
            for pp in &p_tr.peel {
                let (jp, a, b, c, wp) = (pp.j as f64, pp.p, pp.q, pp.spectator, pp.weight);
                let jc = cs.orbs[c].j;
                for hh in &h_tr.peel {
                    let (jh, i, j, k, wh) = (hh.j as f64, hh.p, hh.q, hh.spectator, hh.weight);
                    let jk = cs.orbs[k].j;
                    let wph = wp * wh * yv;
                    for &d in &cs.virt_indices {
                        let jd = cs.orbs[d].j;
                        if !triangle(jp, jk, jd) {
                            continue;
                        }
                        let w = w_vvov(h, pp.j, a, b, k, d) + t3_v.get_n(cs, pp.j, a, b, k, d);
                        if w == 0.0 {
                            continue;
                        }
                        let jpx_lo = (jd - jc).abs().round() as usize;
                        let jpx_hi = (jd + jc).round() as usize;
                        let pn = pair_norm(d, c);
                        for jpx in jpx_lo..=jpx_hi {
                            if d == c && !jpx.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, d, c, jpx);
                            let Some(di) = self.d_idx.get(lo, hi, jpx, i, j, hh.j) else {
                                continue;
                            };
                            let jpxf = jpx as f64;
                            let rec = phase(2.0 * jk + jd + jc + jpxf)
                                * hat(jp)
                                * hat(jpxf)
                                * wigner6j(jk, jd, jp, jc, jp_tot, jpxf);
                            x2_adj[di] +=
                                wph * w * rec * lift(jpxf, jh, jk, jp_tot, jh_tot, kf) * sgn / pn;
                        }
                    }
                    for &l in &cs.core_indices {
                        let jl = cs.orbs[l].j;
                        if !triangle(jh, jc, jl) {
                            continue;
                        }
                        let w =
                            w_vooo(h, hh.j, i, j, c, l, false) + t3_v.get_m(cs, hh.j, i, j, c, l);
                        if w == 0.0 {
                            continue;
                        }
                        let jhx_lo = (jl - jk).abs().round() as usize;
                        let jhx_hi = (jl + jk).round() as usize;
                        let pn = pair_norm(l, k);
                        for jhx in jhx_lo..=jhx_hi {
                            if l == k && !jhx.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, l, k, jhx);
                            let Some(di) = self.d_idx.get(a, b, pp.j, lo, hi, jhx) else {
                                continue;
                            };
                            let jhxf = jhx as f64;
                            let rec = phase(2.0 * jc + jl + jk + jhxf)
                                * hat(jh)
                                * hat(jhxf)
                                * wigner6j(jc, jl, jh, jk, jh_tot, jhxf);
                            let exch = phase(jh_tot - jp_tot + jhxf - jp);
                            x2_adj[di] -=
                                wph * w * exch * rec * lift(jhxf, jp, jc, jh_tot, jp_tot, kf) * sgn
                                    / pn;
                        }
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4.2 `x2_ph` + `(I_{vvov}^{(K)}, I_{vooo}^{(K)})` + projection with `T_2`
    // -----------------------------------------------------------------------

    pub(super) fn build_x2_ph(&self, x2: &[f64]) -> HashMap<PhKey, f64> {
        let cs = self.shared.hbar.cs;
        let kf = self.k as f64;
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let accum = |x2_ph: &mut HashMap<PhKey, f64>,
                     c9: &mut HashMap<u64, f64>,
                     di: usize,
                     d: &crate::dcb::cc::basis::Double| {
            let xv = x2[di];
            if xv == 0.0 {
                return;
            }
            let (jpx, jhx) = (d.jp as f64, d.jh as f64);
            let h_px = hat(jpx) * hat(jhx);
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(ax, e, wp) in &p_legs[..np] {
                let (jax, je) = (cs.orbs[ax].j, cs.orbs[e].j);
                let (jax2, je2) = (j2_of(ax), j2_of(e));
                for &(k, m, wh) in &h_legs[..nh] {
                    let (jk, jm) = (cs.orbs[k].j, cs.orbs[m].j);
                    let (jk2, jm2) = (j2_of(k), j2_of(m));
                    let r_lo = (je - jm).abs().round() as usize;
                    let r_hi = (je + jm).round() as usize;
                    let s_lo0 = (jax - jk).abs().round() as usize;
                    let s_hi0 = (jax + jk).round() as usize;
                    let w_base = xv * wp * wh * h_px;
                    for r in r_lo..=r_hi {
                        let s_lo = s_lo0.max(r.abs_diff(self.k));
                        let s_hi = s_hi0.min(r + self.k);
                        for s in s_lo..=s_hi {
                            let key = u64::from_ne_bytes([
                                jax2, je2, d.jp as u8, jk2, jm2, d.jh as u8, s as u8, r as u8,
                            ]);
                            let w9 = *c9.entry(key).or_insert_with(|| {
                                hat(s as f64)
                                    * hat(r as f64)
                                    * wigner9j(jax, je, jpx, jk, jm, jhx, s as f64, r as f64, kf)
                            });
                            if w9 != 0.0 {
                                *x2_ph.entry((r, s, ax, k, e, m)).or_insert(0.0) += w_base * w9;
                            }
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.sd
                .basis
                .doubles
                .par_iter()
                .enumerate()
                .fold(
                    || (HashMap::default(), HashMap::<u64, f64>::default()),
                    |(mut m, mut c9), (di, d)| {
                        accum(&mut m, &mut c9, di, d);
                        (m, c9)
                    },
                )
                .map(|(m, _)| m)
                .reduce(HashMap::default, |mut a, b| {
                    for (k, v) in b {
                        *a.entry(k).or_insert(0.0) += v;
                    }
                    a
                })
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut m = HashMap::default();
            let mut c9 = HashMap::default();
            for (di, d) in self.sd.basis.doubles.iter().enumerate() {
                accum(&mut m, &mut c9, di, d);
            }
            m
        }
    }

    pub(super) fn build_x2_ph_adjoint(&self, adj_x2_ph: &HashMap<PhKey, f64>, x2_adj: &mut [f64]) {
        if adj_x2_ph.is_empty() {
            return;
        }
        let cs = self.shared.hbar.cs;
        let kf = self.k as f64;
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let eval = |d: &crate::dcb::cc::basis::Double, c9: &mut HashMap<u64, f64>| -> f64 {
            let (jpx, jhx) = (d.jp as f64, d.jh as f64);
            let h_px = hat(jpx) * hat(jhx);
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            let mut acc = 0.0;
            for &(ax, e, wp) in &p_legs[..np] {
                let (jax, je) = (cs.orbs[ax].j, cs.orbs[e].j);
                let (jax2, je2) = (j2_of(ax), j2_of(e));
                for &(k, m, wh) in &h_legs[..nh] {
                    let (jk, jm) = (cs.orbs[k].j, cs.orbs[m].j);
                    let (jk2, jm2) = (j2_of(k), j2_of(m));
                    let r_lo = (je - jm).abs().round() as usize;
                    let r_hi = (je + jm).round() as usize;
                    let s_lo0 = (jax - jk).abs().round() as usize;
                    let s_hi0 = (jax + jk).round() as usize;
                    for r in r_lo..=r_hi {
                        let s_lo = s_lo0.max(r.abs_diff(self.k));
                        let s_hi = s_hi0.min(r + self.k);
                        for s in s_lo..=s_hi {
                            let Some(&av) = adj_x2_ph.get(&(r, s, ax, k, e, m)) else {
                                continue;
                            };
                            if av == 0.0 {
                                continue;
                            }
                            let key = u64::from_ne_bytes([
                                jax2, je2, d.jp as u8, jk2, jm2, d.jh as u8, s as u8, r as u8,
                            ]);
                            let w9 = *c9.entry(key).or_insert_with(|| {
                                hat(s as f64)
                                    * hat(r as f64)
                                    * wigner9j(jax, je, jpx, jk, jm, jhx, s as f64, r as f64, kf)
                            });
                            acc += wp * wh * h_px * w9 * av;
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.sd.basis.doubles.par_iter().zip(x2_adj.par_iter_mut()).for_each_init(
            HashMap::<u64, f64>::default,
            |c9, (d, dst)| {
                *dst += eval(d, c9);
            },
        );
        #[cfg(target_arch = "wasm32")]
        {
            let mut c9 = HashMap::<u64, f64>::default();
            for (d, dst) in self.sd.basis.doubles.iter().zip(x2_adj.iter_mut()) {
                *dst += eval(d, &mut c9);
            }
        }
    }

    /// Flat `X_2`-only blocks (`#3, #4, #7, #8`) of `(I_{vvov}^{(K)}, I_{vooo}^{(K)})`.
    pub(super) fn i_flat_layout(&self) -> &IFlatLayout {
        self.shared.i_flat_layout()
    }

    pub(super) fn build_i_intermediates_x2_flat(
        &self,
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
    ) -> (Vec<f64>, Vec<f64>) {
        self.build_i_intermediates_x2_flat_filtered(x2, x2_ph, None, None, None, None)
    }

    pub(super) fn build_i_intermediates_x2_flat_filtered(
        &self,
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
        keep_ab: Option<&[bool]>,
        keep_k: Option<&[bool]>,
        keep_ij: Option<&[bool]>,
        keep_c: Option<&[bool]>,
    ) -> (Vec<f64>, Vec<f64>) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let layout = self.shared.i_flat_layout();
        let ring_w9 = self.i_ring_w9();
        let nv = layout.nv;
        let nc = layout.nc;
        let n_ab = layout.ab_list.len();
        let n_kd = layout.kd_list.len();
        let n_ij = layout.ij_list.len();
        let n_cl = layout.cl_list.len();
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let mut ivvov_flat = vec![0.0_f64; n_ab * n_kd];
        let mut ivooo_flat = vec![0.0_f64; n_ij * n_cl];

        // Ladder terms `#3` and `#7`: iterate over nonzero `x2`.
        for (di, d_st) in self.sd.basis.doubles.iter().enumerate() {
            let xv = x2[di];
            if xv == 0.0 {
                continue;
            }
            let (a, b, jp, m, n, jkd) = (d_st.a, d_st.b, d_st.jp, d_st.i, d_st.j, d_st.jh);
            let par_ab = (cs.orbs[a].l + cs.orbs[b].l) % 2;
            let par_mn = (cs.orbs[m].l + cs.orbs[n].l) % 2;
            let ab_id = layout.ab_flat[(jp * nv + h.pos[a]) * nv + h.pos[b]];
            if ab_id != u32::MAX && keep_ab.is_none_or(|ka| ka[ab_id as usize]) {
                let row = &mut ivvov_flat[ab_id as usize * n_kd..];
                let kd_base = jkd * nc;
                for &k in &cs.core_indices {
                    let k_pos = h.pos[k];
                    if keep_k.is_some_and(|kk| !kk[k_pos]) {
                        continue;
                    }
                    let jk = cs.orbs[k].j;
                    let pk = par_ab + cs.orbs[k].l;
                    for &d in &cs.virt_indices {
                        if (pk + cs.orbs[d].l) % 2 != par {
                            continue;
                        }
                        let jd = cs.orbs[d].j;
                        if !triangle(jk, jd, jkd as f64) {
                            continue;
                        }
                        let g = -phase(jk + jd - jkd as f64) * g_hhvo(h, jkd, m, n, d, k);
                        if g != 0.0 {
                            let kd_id = layout.kd_flat[(kd_base + k_pos) * nv + h.pos[d]];
                            if kd_id != u32::MAX {
                                row[kd_id as usize] += hk * xv * g;
                            }
                        }
                    }
                }
            }
            let ij_id = layout.ij_flat[(jkd * nc + h.pos[m]) * nc + h.pos[n]];
            if ij_id != u32::MAX && keep_ij.is_none_or(|ki| ki[ij_id as usize]) {
                let row = &mut ivooo_flat[ij_id as usize * n_cl..];
                let cl_base = jp * nv;
                for &c in &cs.virt_indices {
                    let c_pos = h.pos[c];
                    if keep_c.is_some_and(|kc| !kc[c_pos]) {
                        continue;
                    }
                    let jc = cs.orbs[c].j;
                    let pc = par_mn + cs.orbs[c].l;
                    for &l in &cs.core_indices {
                        if (pc + cs.orbs[l].l) % 2 != par {
                            continue;
                        }
                        let jl = cs.orbs[l].j;
                        if !triangle(jc, jl, jp as f64) {
                            continue;
                        }
                        let g = -phase(jc + jl - jp as f64) * g_ovvv(h, jp, l, c, a, b);
                        if g != 0.0 {
                            let cl_id = layout.cl_flat[(cl_base + c_pos) * nc + h.pos[l]];
                            if cl_id != u32::MAX {
                                row[cl_id as usize] -= hk * xv * g;
                            }
                        }
                    }
                }
            }
        }

        // Ring terms `#4` and `#8` via cached per-`(r, par_em)` GEMMs + flat 9j scatter.
        let ring_vp = self.shared.ring_vp_blocks();
        struct RingGroup {
            sak_map: HashMap<(usize, usize, usize), usize>,
            sak_list: Vec<(usize, usize, usize)>,
            entries: Vec<(usize, usize, f64)>,
        }
        let mut groups: HashMap<(usize, usize), RingGroup> = HashMap::default();
        for (&(r, s, ax, k, e, m), &xph) in x2_ph {
            if xph == 0.0 {
                continue;
            }
            let par_em = (cs.orbs[e].l + cs.orbs[m].l) % 2;
            let Some(vblk) = ring_vp.get(&(r, par_em)) else { continue };
            let Some(&ec) = vblk.em_map.get(&(e, m)) else { continue };
            let grp = groups.entry((r, par_em)).or_insert_with(|| RingGroup {
                sak_map: HashMap::default(),
                sak_list: Vec::new(),
                entries: Vec::new(),
            });
            let sr = *grp.sak_map.entry((s, ax, k)).or_insert_with(|| {
                let i = grp.sak_list.len();
                grp.sak_list.push((s, ax, k));
                i
            });
            grp.entries.push((sr, ec, xph));
        }

        let n_jv = ring_w9.n_jv;
        let n_jc = ring_w9.n_jc;
        let n_r = ring_w9.n_r;
        let run_group = |iv_dst: &mut [f64],
                         io_dst: &mut [f64],
                         ((r, par_em), grp): ((usize, usize), RingGroup)| {
            if r >= n_r {
                return;
            }
            let vblk = &ring_vp[&(r, par_em)];
            let mut x2_mat = Mat::zeros(grp.sak_list.len(), vblk.em_map.len());
            for (sr, ec, v) in grp.entries {
                x2_mat[(sr, ec)] += v;
            }
            if !vblk.ad_list.is_empty()
                && keep_k.is_none_or(|kk| grp.sak_list.iter().any(|&(_, _, k)| kk[h.pos[k]]))
            {
                let m_p = crate::linalg::matmul(&x2_mat, &vblk.vp_p);
                for (sr, &(s, ax, k)) in grp.sak_list.iter().enumerate() {
                    if s >= n_r || s.abs_diff(r) > self.k || s + r < self.k {
                        continue;
                    }
                    let k_pos = h.pos[k];
                    if keep_k.is_some_and(|kk| !kk[k_pos]) {
                        continue;
                    }
                    let jax_id = layout.orb_jv_id[ax] as usize;
                    let jk_id = layout.orb_jc_id[k] as usize;
                    let rs_off = r * n_r + s;
                    for (ac, &(a_out, d)) in vblk.ad_list.iter().enumerate() {
                        let mv = m_p[(sr, ac)];
                        if mv == 0.0 {
                            continue;
                        }
                        let ja_id = layout.orb_jv_id[a_out] as usize;
                        let jd_id = layout.orb_jv_id[d] as usize;
                        let d_pos = h.pos[d];
                        let inv_pn = 1.0 / pair_norm(a_out, ax);
                        let p_idx =
                            ((((jax_id * n_jv + ja_id) * n_jc + jk_id) * n_jv + jd_id) * n_r) * n_r
                                + rs_off;
                        let w9_list = &ring_w9.p_table[p_idx];
                        if w9_list.is_empty() {
                            continue;
                        }
                        let mv_pn = mv * inv_pn;
                        for &(jp_u, jkd_u, w9) in w9_list {
                            let jp = jp_u as usize;
                            if a_out == ax && !jp.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, a_out, ax, jp);
                            let ab_id = layout.ab_flat[(jp * nv + h.pos[lo]) * nv + h.pos[hi]];
                            if ab_id == u32::MAX || keep_ab.is_some_and(|ka| !ka[ab_id as usize]) {
                                continue;
                            }
                            let kd_id = layout.kd_flat[(jkd_u as usize * nc + k_pos) * nv + d_pos];
                            if kd_id != u32::MAX {
                                iv_dst[ab_id as usize * n_kd + kd_id as usize] += sgn * mv_pn * w9;
                            }
                        }
                    }
                }
            }
            if !vblk.lj_list.is_empty()
                && keep_c.is_none_or(|kc| grp.sak_list.iter().any(|&(_, c, _)| kc[h.pos[c]]))
            {
                let m_h = crate::linalg::matmul(&x2_mat, &vblk.vp_h);
                for (sr, &(s, c, i_x)) in grp.sak_list.iter().enumerate() {
                    if s >= n_r || s.abs_diff(r) > self.k || s + r < self.k {
                        continue;
                    }
                    let c_pos = h.pos[c];
                    if keep_c.is_some_and(|kc| !kc[c_pos]) {
                        continue;
                    }
                    let jc_id = layout.orb_jv_id[c] as usize;
                    let ji_id = layout.orb_jc_id[i_x] as usize;
                    let rs_off = r * n_r + s;
                    for (lc, &(l, j_out)) in vblk.lj_list.iter().enumerate() {
                        let mv = m_h[(sr, lc)];
                        if mv == 0.0 {
                            continue;
                        }
                        let jl_id = layout.orb_jc_id[l] as usize;
                        let jj_id = layout.orb_jc_id[j_out] as usize;
                        let l_pos = h.pos[l];
                        let inv_pn = 1.0 / pair_norm(i_x, j_out);
                        let h_idx =
                            ((((jc_id * n_jc + jl_id) * n_jc + ji_id) * n_jc + jj_id) * n_r) * n_r
                                + rs_off;
                        let w9_list = &ring_w9.h_table[h_idx];
                        if w9_list.is_empty() {
                            continue;
                        }
                        let mv_pn = mv * inv_pn;
                        for &(jh_u, jcl_u, w9) in w9_list {
                            let jh = jh_u as usize;
                            if i_x == j_out && !jh.is_multiple_of(2) {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, i_x, j_out, jh);
                            let ij_id = layout.ij_flat[(jh * nc + h.pos[lo]) * nc + h.pos[hi]];
                            if ij_id == u32::MAX || keep_ij.is_some_and(|ki| !ki[ij_id as usize]) {
                                continue;
                            }
                            let cl_id = layout.cl_flat[(jcl_u as usize * nv + c_pos) * nc + l_pos];
                            if cl_id != u32::MAX {
                                io_dst[ij_id as usize * n_cl + cl_id as usize] += sgn * mv_pn * w9;
                            }
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            let (p_add, h_add) = groups
                .into_par_iter()
                .fold(
                    || (vec![0.0_f64; n_ab * n_kd], vec![0.0_f64; n_ij * n_cl]),
                    |(mut pa, mut ha), g| {
                        run_group(&mut pa, &mut ha, g);
                        (pa, ha)
                    },
                )
                .reduce(
                    || (vec![0.0_f64; n_ab * n_kd], vec![0.0_f64; n_ij * n_cl]),
                    |(mut pa, mut ha), (pb, hb)| {
                        for (d, s) in pa.iter_mut().zip(pb) {
                            *d += s;
                        }
                        for (d, s) in ha.iter_mut().zip(hb) {
                            *d += s;
                        }
                        (pa, ha)
                    },
                );
            for (d, s) in ivvov_flat.iter_mut().zip(p_add) {
                *d += s;
            }
            for (d, s) in ivooo_flat.iter_mut().zip(h_add) {
                *d += s;
            }
        }
        #[cfg(target_arch = "wasm32")]
        for g in groups {
            run_group(&mut ivvov_flat, &mut ivooo_flat, g);
        }
        (ivvov_flat, ivooo_flat)
    }

    /// `X_2`-only blocks (`#3, #4, #7, #8`) of `(I_{vvov}^{(K)}, I_{vooo}^{(K)})`.
    /// Note the sign convention: `ivooo` stores `-io_x2` (matching `proj_i_t2`).
    pub(super) fn build_i_intermediates_x2(
        &self,
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
    ) -> (HashMap<IKey, f64>, HashMap<IKey, f64>) {
        let layout = self.shared.i_flat_layout();
        let (ivvov_flat, ivooo_flat) = self.build_i_intermediates_x2_flat(x2, x2_ph);
        let n_kd = layout.kd_list.len();
        let n_cl = layout.cl_list.len();
        let mut ivvov = HashMap::default();
        for (ab_i, &(jp, a, b)) in layout.ab_list.iter().enumerate() {
            let row = &ivvov_flat[ab_i * n_kd..(ab_i + 1) * n_kd];
            for (kd_i, &v) in row.iter().enumerate() {
                if v.abs() >= 1e-18 {
                    let (jkd, k, d) = layout.kd_list[kd_i];
                    ivvov.insert((jp, a, b, jkd, k, d), v);
                }
            }
        }
        let mut ivooo = HashMap::default();
        for (ij_i, &(jh, i, j)) in layout.ij_list.iter().enumerate() {
            let row = &ivooo_flat[ij_i * n_cl..(ij_i + 1) * n_cl];
            for (cl_i, &v) in row.iter().enumerate() {
                if v.abs() >= 1e-18 {
                    let (jcl, c, l) = layout.cl_list[cl_i];
                    ivooo.insert((jh, i, j, jcl, c, l), v);
                }
            }
        }
        (ivvov, ivooo)
    }

    /// Adjoint of `build_i_intermediates_x2` (blocks `#3, #4, #7, #8` only).
    /// Note the sign convention: `adj_ivooo` corresponds to `ivooo = -io_x2`.
    pub(super) fn build_i_intermediates_x2_adjoint(
        &self,
        adj_ivvov: &HashMap<IKey, f64>,
        adj_ivooo: &HashMap<IKey, f64>,
        x2_adj: &mut [f64],
        adj_x2_ph: &mut HashMap<PhKey, f64>,
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let mut adj_m_ph_p: HashMap<PhKey, f64> = HashMap::default();
        let mut adj_m_ph_h: HashMap<PhKey, f64> = HashMap::default();

        for (&(jp, a, b, jkd, k, d), &av) in adj_ivvov {
            if av == 0.0 {
                continue;
            }
            let jkdf = jkd as f64;
            let (jk, jd) = (cs.orbs[k].j, cs.orbs[d].j);
            let p_legs = pair_legs(cs, a, b, jp);
            let np = pair_leg_count(a, b);
            // #3 `[V_{hhvo}, X_2]_lad^T`
            let sgn_kd = -phase(jk + jd - jkdf);
            for (im, &m) in cs.core_indices.iter().enumerate() {
                for &n in &cs.core_indices[im..] {
                    if m == n && !jkd.is_multiple_of(2) {
                        continue;
                    }
                    let Some(di) = self.d_idx.get(a, b, jp, m, n, jkd) else {
                        continue;
                    };
                    let g = sgn_kd * g_hhvo(h, jkd, m, n, d, k);
                    if g != 0.0 {
                        x2_adj[di] += hk * g * av;
                    }
                }
            }
            // #4 `[V_{ovvv}, X_2]_ring^T` Step C^T
            for &(a_out, ax, wp) in &p_legs[..np] {
                let (ja, jax) = (cs.orbs[a_out].j, cs.orbs[ax].j);
                let r_lo = (ja - jd).abs().round() as usize;
                let r_hi = (ja + jd).round() as usize;
                let s_lo0 = (jax - jk).abs().round() as usize;
                let s_hi0 = (jax + jk).round() as usize;
                let ph_a = phase(ja + jax - jp as f64) * hat(jp as f64) * hat(jkdf);
                for r in r_lo..=r_hi {
                    let s_lo = s_lo0.max(r.abs_diff(self.k));
                    let s_hi = s_hi0.min(r + self.k);
                    for s in s_lo..=s_hi {
                        let w9 = ph_a
                            * hat(s as f64)
                            * hat(r as f64)
                            * wigner9j(jax, ja, jp as f64, jk, jd, jkdf, s as f64, r as f64, kf);
                        if w9 != 0.0 {
                            *adj_m_ph_p.entry((r, s, ax, k, a_out, d)).or_insert(0.0) +=
                                hk * wp * w9 * av;
                        }
                    }
                }
            }
        }

        for (&(jh, i, j, jcl, c, l), &av) in adj_ivooo {
            if av == 0.0 {
                continue;
            }
            let jclf = jcl as f64;
            let (jc, jl) = (cs.orbs[c].j, cs.orbs[l].j);
            let h_legs = pair_legs(cs, i, j, jh);
            let nh = pair_leg_count(i, j);
            // #7 `[V_{ovvv}, X_2]_lad^T`
            let sgn_cl = -phase(jc + jl - jclf);
            for (ie, &e) in cs.virt_indices.iter().enumerate() {
                for &f in &cs.virt_indices[ie..] {
                    if e == f && !jcl.is_multiple_of(2) {
                        continue;
                    }
                    let Some(di) = self.d_idx.get(e, f, jcl, i, j, jh) else {
                        continue;
                    };
                    let g = sgn_cl * g_ovvv(h, jcl, l, c, e, f);
                    if g != 0.0 {
                        x2_adj[di] -= hk * g * av;
                    }
                }
            }
            // #8 `[V_{hhvo}, X_2]_ring^T` Step C^T
            for &(i_x, j_out, wh) in &h_legs[..nh] {
                let (ji, jj) = (cs.orbs[i_x].j, cs.orbs[j_out].j);
                let r_lo = (jl - jj).abs().round() as usize;
                let r_hi = (jl + jj).round() as usize;
                let s_lo0 = (jc - ji).abs().round() as usize;
                let s_hi0 = (jc + ji).round() as usize;
                let h_jh = hat(jclf) * hat(jh as f64);
                for r in r_lo..=r_hi {
                    let s_lo = s_lo0.max(r.abs_diff(self.k));
                    let s_hi = s_hi0.min(r + self.k);
                    for s in s_lo..=s_hi {
                        let w9 = h_jh
                            * hat(s as f64)
                            * hat(r as f64)
                            * wigner9j(jc, jl, jclf, ji, jj, jh as f64, s as f64, r as f64, kf);
                        if w9 != 0.0 {
                            *adj_m_ph_h.entry((r, s, c, i_x, l, j_out)).or_insert(0.0) +=
                                hk * wh * w9 * av;
                        }
                    }
                }
            }
        }

        // Step B^T: `adj_m_ph_p` and `adj_m_ph_h` -> `adj_x2_ph` via per-`(r, par)` GEMMs.
        struct StepBtGrp {
            sak_map: HashMap<(usize, usize, usize), usize>,
            sak_list: Vec<(usize, usize, usize)>,
            col_map: HashMap<(usize, usize), usize>,
            col_list: Vec<(usize, usize)>,
            entries: Vec<(usize, usize, f64)>,
        }
        let mut p_groups: HashMap<(usize, usize), StepBtGrp> = HashMap::default();
        for (&(r, s, ax, k, a_out, d), &am) in &adj_m_ph_p {
            if am == 0.0 {
                continue;
            }
            let par_ad = (cs.orbs[a_out].l + cs.orbs[d].l) % 2;
            let grp = p_groups.entry((r, par_ad)).or_insert_with(|| StepBtGrp {
                sak_map: HashMap::default(),
                sak_list: Vec::new(),
                col_map: HashMap::default(),
                col_list: Vec::new(),
                entries: Vec::new(),
            });
            let sr = *grp.sak_map.entry((s, ax, k)).or_insert_with(|| {
                let i = grp.sak_list.len();
                grp.sak_list.push((s, ax, k));
                i
            });
            let ac = *grp.col_map.entry((a_out, d)).or_insert_with(|| {
                let i = grp.col_list.len();
                grp.col_list.push((a_out, d));
                i
            });
            grp.entries.push((sr, ac, am));
        }
        for ((r, par_ad), grp) in p_groups {
            let rf = r as f64;
            let mut em_list = Vec::new();
            for &e in &cs.virt_indices {
                let le = cs.orbs[e].l;
                for &m in &cs.core_indices {
                    if (le + cs.orbs[m].l) % 2 == par_ad && triangle(cs.orbs[e].j, cs.orbs[m].j, rf)
                    {
                        em_list.push((e, m));
                    }
                }
            }
            if em_list.is_empty() {
                continue;
            }
            let mut am_mat = Mat::zeros(grp.sak_list.len(), grp.col_list.len());
            for (sr, ac, v) in grp.entries {
                am_mat[(sr, ac)] += v;
            }
            let mut vp_t = Mat::zeros(grp.col_list.len(), em_list.len());
            for (ac, &(a_out, d)) in grp.col_list.iter().enumerate() {
                let (ja, jd) = (cs.orbs[a_out].j, cs.orbs[d].j);
                for (ec, &(e, m)) in em_list.iter().enumerate() {
                    let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                    let jv_lo = (jm - ja).abs().max((je - jd).abs()).round() as usize;
                    let jv_hi = (jm + ja).min(je + jd).round() as usize;
                    let pned = pair_norm(e, d);
                    let mut vp = 0.0;
                    for jv in jv_lo..=jv_hi {
                        if e == d && !jv.is_multiple_of(2) {
                            continue;
                        }
                        let g = -phase(ja + jm - jv as f64) * g_ovvv(h, jv, m, a_out, e, d) / pned;
                        if g != 0.0 {
                            vp +=
                                ((2 * jv + 1) as f64) * wigner6j(ja, jm, jv as f64, je, jd, rf) * g;
                        }
                    }
                    vp_t[(ac, ec)] = vp;
                }
            }
            let prod = crate::linalg::matmul(&am_mat, &vp_t);
            for (sr, &(s, ax, k)) in grp.sak_list.iter().enumerate() {
                for (ec, &(e, m)) in em_list.iter().enumerate() {
                    let v = prod[(sr, ec)];
                    if v.abs() >= 1e-18 {
                        *adj_x2_ph.entry((r, s, ax, k, e, m)).or_insert(0.0) += v;
                    }
                }
            }
        }

        let mut h_groups: HashMap<(usize, usize), StepBtGrp> = HashMap::default();
        for (&(r, s, ax, k, l, j_out), &am) in &adj_m_ph_h {
            if am == 0.0 {
                continue;
            }
            let par_lj = (cs.orbs[l].l + cs.orbs[j_out].l) % 2;
            let grp = h_groups.entry((r, par_lj)).or_insert_with(|| StepBtGrp {
                sak_map: HashMap::default(),
                sak_list: Vec::new(),
                col_map: HashMap::default(),
                col_list: Vec::new(),
                entries: Vec::new(),
            });
            let sr = *grp.sak_map.entry((s, ax, k)).or_insert_with(|| {
                let i = grp.sak_list.len();
                grp.sak_list.push((s, ax, k));
                i
            });
            let lc = *grp.col_map.entry((l, j_out)).or_insert_with(|| {
                let i = grp.col_list.len();
                grp.col_list.push((l, j_out));
                i
            });
            grp.entries.push((sr, lc, am));
        }
        for ((r, par_lj), grp) in h_groups {
            let rf = r as f64;
            let mut em_list = Vec::new();
            for &e in &cs.virt_indices {
                let le = cs.orbs[e].l;
                for &m in &cs.core_indices {
                    if (le + cs.orbs[m].l) % 2 == par_lj && triangle(cs.orbs[e].j, cs.orbs[m].j, rf)
                    {
                        em_list.push((e, m));
                    }
                }
            }
            if em_list.is_empty() {
                continue;
            }
            let mut am_mat = Mat::zeros(grp.sak_list.len(), grp.col_list.len());
            for (sr, lc, v) in grp.entries {
                am_mat[(sr, lc)] += v;
            }
            let mut vp_t = Mat::zeros(grp.col_list.len(), em_list.len());
            for (lc, &(l, j_out)) in grp.col_list.iter().enumerate() {
                let (jl, jj) = (cs.orbs[l].j, cs.orbs[j_out].j);
                for (ec, &(e, m)) in em_list.iter().enumerate() {
                    let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                    let pnlm = pair_norm(l, m);
                    let jv_lo = (jl - jm).abs().max((je - jj).abs()).round() as usize;
                    let jv_hi = (jl + jm).min(je + jj).round() as usize;
                    let mut vp = 0.0;
                    for jv in jv_lo..=jv_hi {
                        if l == m && !jv.is_multiple_of(2) {
                            continue;
                        }
                        let g = g_hhvo(h, jv, l, m, e, j_out) / pnlm;
                        if g != 0.0 {
                            vp +=
                                ((2 * jv + 1) as f64) * wigner6j(jl, jm, jv as f64, je, jj, rf) * g;
                        }
                    }
                    vp_t[(lc, ec)] = vp;
                }
            }
            let prod = crate::linalg::matmul(&am_mat, &vp_t);
            for (sr, &(s, ax, k)) in grp.sak_list.iter().enumerate() {
                for (ec, &(e, m)) in em_list.iter().enumerate() {
                    let v = prod[(sr, ec)];
                    if v.abs() >= 1e-18 {
                        *adj_x2_ph.entry((r, s, ax, k, e, m)).or_insert(0.0) += v;
                    }
                }
            }
        }
    }

    fn build_i_intermediates_flat(
        &self,
        x1: &[f64],
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
    ) -> (Vec<f64>, Vec<f64>) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let layout = self.shared.i_flat_layout();
        let nv = layout.nv;
        let nc = layout.nc;
        let n_kd = layout.kd_list.len();
        let n_cl = layout.cl_list.len();
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let (mut ivvov_flat, mut ivooo_flat) = self.build_i_intermediates_x2_flat(x2, x2_ph);

        // #1 `[W_{vvvv}, X_1] -> ivvov_flat` (chunked by `d` — zero `v^4` memory).
        for jp in 0..=layout.max_jp {
            for par_vv in 0usize..=1 {
                let pairs = vv_pairs_for(cs, jp, par_vv);
                if pairs.is_empty() {
                    continue;
                }
                let (ch, _, nrows) = h.ladders.particle_row(jp, pairs[0].0, pairs[0].1);
                let pair_row: HashMap<(usize, usize), usize> =
                    pairs.iter().enumerate().map(|(r, &p)| (p, r)).collect();
                let par_kd = (par + par_vv) % 2;
                for &d in &cs.virt_indices {
                    let jd = cs.orbs[d].j;
                    let mut cols: Vec<(usize, usize)> = Vec::new();
                    for &k in &cs.core_indices {
                        let jk = cs.orbs[k].j;
                        if (cs.orbs[k].l + cs.orbs[d].l) % 2 != par_kd {
                            continue;
                        }
                        let lo = (jk - jd).abs().round() as usize;
                        let hi = (jk + jd).round() as usize;
                        for jkd in lo..=hi {
                            if triangle(jp as f64, jkd as f64, kf) {
                                cols.push((k, jkd));
                            }
                        }
                    }
                    if cols.is_empty() {
                        continue;
                    }
                    let mut x_mat = Mat::zeros(nrows, cols.len());
                    let mut any_nz = false;
                    for (c_idx, &(k, jkd)) in cols.iter().enumerate() {
                        let jk = cs.orbs[k].j;
                        for &e in &cs.virt_indices {
                            let Some(si) = self.s_idx.get(e, k) else { continue };
                            let xv = x1[si];
                            if xv == 0.0 || (e == d && !jp.is_multiple_of(2)) {
                                continue;
                            }
                            let je = cs.orbs[e].j;
                            if (cs.orbs[e].l + cs.orbs[d].l) % 2 != par_vv
                                || !triangle(je, jd, jp as f64)
                            {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, e, d, jp);
                            let row = pair_row[&(lo, hi)];
                            let w = sgn * lift(je, jk, jd, jp as f64, jkd as f64, kf) * hk
                                / pair_norm(e, d);
                            x_mat[(row, c_idx)] += w * xv;
                            any_nz = true;
                        }
                    }
                    if !any_nz {
                        continue;
                    }
                    let mut y_mat = Mat::zeros(nrows, cols.len());
                    h.ladders.particle_action(ch, &x_mat, &mut y_mat, false);
                    subtract_fvv_pair(h, jp, &pairs, &x_mat, &mut y_mat, false);
                    let d_pos = h.pos[d];
                    for (c_idx, &(k, jkd)) in cols.iter().enumerate() {
                        let kd_id = layout.kd_flat[(jkd * nc + h.pos[k]) * nv + d_pos];
                        if kd_id == u32::MAX {
                            continue;
                        }
                        for (r_idx, &(a, b)) in pairs.iter().enumerate() {
                            let v = y_mat[(r_idx, c_idx)];
                            if v != 0.0 {
                                let ab_id = layout.ab_flat[(jp * nv + h.pos[a]) * nv + h.pos[b]];
                                if ab_id != u32::MAX {
                                    ivvov_flat[ab_id as usize * n_kd + kd_id as usize] += v;
                                }
                            }
                        }
                    }
                }
            }
        }

        // #2 `[W_{vovo}, X_1]_p` -> parallel directly into disjoint `ivvov_flat` rows.
        if n_kd > 0 {
            let eval_row = |(ab_id, dst_row): (usize, &mut [f64])| {
                let (jp, a, b) = layout.ab_list[ab_id];
                let par_ab = (cs.orbs[a].l + cs.orbs[b].l) % 2;
                let p_legs = pair_legs(cs, a, b, jp);
                let np = pair_leg_count(a, b);
                for (kd_id, &(jkd, k, d)) in layout.kd_list.iter().enumerate() {
                    if (par_ab + cs.orbs[k].l + cs.orbs[d].l) % 2 != par
                        || !triangle(jp as f64, jkd as f64, kf)
                    {
                        continue;
                    }
                    let jkdf = jkd as f64;
                    let mut acc = 0.0;
                    for &(pa, pb, wp) in &p_legs[..np] {
                        let (ja, jb) = (cs.orbs[pa].j, cs.orbs[pb].j);
                        for &m in &cs.core_indices {
                            let Some(si) = self.s_idx.get(pb, m) else { continue };
                            let xv = x1[si];
                            if xv == 0.0 {
                                continue;
                            }
                            let wvo = self.shared.get_w_vovo(jkd, pa, m, k, d);
                            if wvo != 0.0 {
                                let jm = cs.orbs[m].j;
                                let sw = phase(ja + jm - jkdf + ja + jb - jp as f64);
                                acc -=
                                    wp * sw * lift(jb, jm, ja, jp as f64, jkdf, kf) * wvo * hk * xv;
                            }
                        }
                    }
                    if acc != 0.0 {
                        dst_row[kd_id] += acc;
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            ivvov_flat.par_chunks_mut(n_kd).enumerate().for_each(eval_row);
            #[cfg(target_arch = "wasm32")]
            ivvov_flat.chunks_mut(n_kd).enumerate().for_each(eval_row);
        }

        // #5 `[W_{oooo}, X_1]`, #6 `[W_{vovo}, X_1]_h` -> `ivooo_flat`.
        for (ij_id, &(jh, i, j)) in layout.ij_list.iter().enumerate() {
            let par_ij = (cs.orbs[i].l + cs.orbs[j].l) % 2;
            let h_legs = pair_legs(cs, i, j, jh);
            let nh = pair_leg_count(i, j);
            let row = &mut ivooo_flat[ij_id * n_cl..(ij_id + 1) * n_cl];
            for (cl_id, &(jcl, c, l)) in layout.cl_list.iter().enumerate() {
                if (par_ij + cs.orbs[c].l + cs.orbs[l].l) % 2 != par
                    || !triangle(jh as f64, jcl as f64, kf)
                {
                    continue;
                }
                let jc = cs.orbs[c].j;
                let jclf = jcl as f64;
                let mut acc = 0.0;
                for &m in &cs.core_indices {
                    let Some(si) = self.s_idx.get(c, m) else { continue };
                    let xv = x1[si];
                    if xv == 0.0 {
                        continue;
                    }
                    let woo = self.shared.get_w_oooo(jh, m, l, i, j);
                    if woo != 0.0 {
                        let jm = cs.orbs[m].j;
                        acc += (woo / pair_norm(m, l))
                            * lift(jc, jm, cs.orbs[l].j, jclf, jh as f64, kf)
                            * hk
                            * xv;
                    }
                }
                for &(hi, hj, wh) in &h_legs[..nh] {
                    let (ji, jj) = (cs.orbs[hi].j, cs.orbs[hj].j);
                    for &e in &cs.virt_indices {
                        let Some(si) = self.s_idx.get(e, hj) else { continue };
                        let xv = x1[si];
                        if xv == 0.0 {
                            continue;
                        }
                        let wvo = self.shared.get_w_vovo(jcl, c, l, hi, e);
                        if wvo != 0.0 {
                            let je = cs.orbs[e].j;
                            let gv = -phase(je + ji - jclf) * wvo;
                            acc += wh
                                * phase(ji + jj - jh as f64)
                                * lift(je, jj, ji, jclf, jh as f64, kf)
                                * gv
                                * hk
                                * xv;
                        }
                    }
                }
                if acc != 0.0 {
                    row[cl_id] += acc;
                }
            }
        }
        (ivvov_flat, ivooo_flat)
    }

    fn build_i_intermediates(
        &self,
        x1: &[f64],
        x2: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
    ) -> (HashMap<IKey, f64>, HashMap<IKey, f64>) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let (mut ivvov, mut ivooo) = self.build_i_intermediates_x2(x2, x2_ph);

        // #1 `[W_{vvvv}, X_1] -> ivvov` (chunked by `d` — zero `v^4` memory).
        let max_jp = (2.0 * cs.virt_indices.iter().map(|&v| cs.orbs[v].j).fold(0.0_f64, f64::max))
            .round() as usize;
        for jp in 0..=max_jp {
            for par_vv in 0usize..=1 {
                let pairs = vv_pairs_for(cs, jp, par_vv);
                if pairs.is_empty() {
                    continue;
                }
                let (ch, _, nrows) = h.ladders.particle_row(jp, pairs[0].0, pairs[0].1);
                debug_assert_eq!(nrows, pairs.len());
                let pair_row: HashMap<(usize, usize), usize> =
                    pairs.iter().enumerate().map(|(r, &p)| (p, r)).collect();
                let par_kd = (par + par_vv) % 2;
                for &d in &cs.virt_indices {
                    let jd = cs.orbs[d].j;
                    let mut cols: Vec<(usize, usize)> = Vec::new();
                    for &k in &cs.core_indices {
                        let jk = cs.orbs[k].j;
                        if (cs.orbs[k].l + cs.orbs[d].l) % 2 != par_kd {
                            continue;
                        }
                        let lo = (jk - jd).abs().round() as usize;
                        let hi = (jk + jd).round() as usize;
                        for jkd in lo..=hi {
                            if triangle(jp as f64, jkd as f64, kf) {
                                cols.push((k, jkd));
                            }
                        }
                    }
                    if cols.is_empty() {
                        continue;
                    }
                    let mut x_mat = Mat::zeros(nrows, cols.len());
                    let mut any_nz = false;
                    for (c_idx, &(k, jkd)) in cols.iter().enumerate() {
                        let jk = cs.orbs[k].j;
                        for &e in &cs.virt_indices {
                            let Some(si) = self.s_idx.get(e, k) else {
                                continue;
                            };
                            let xv = x1[si];
                            if xv == 0.0 || (e == d && !jp.is_multiple_of(2)) {
                                continue;
                            }
                            let je = cs.orbs[e].j;
                            if (cs.orbs[e].l + cs.orbs[d].l) % 2 != par_vv
                                || !triangle(je, jd, jp as f64)
                            {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, e, d, jp);
                            let row = pair_row[&(lo, hi)];
                            let w = sgn * lift(je, jk, jd, jp as f64, jkd as f64, kf) * hk
                                / pair_norm(e, d);
                            x_mat[(row, c_idx)] += w * xv;
                            any_nz = true;
                        }
                    }
                    if !any_nz {
                        continue;
                    }
                    let mut y_mat = Mat::zeros(nrows, cols.len());
                    h.ladders.particle_action(ch, &x_mat, &mut y_mat, false);
                    subtract_fvv_pair(h, jp, &pairs, &x_mat, &mut y_mat, false);
                    for (c_idx, &(k, jkd)) in cols.iter().enumerate() {
                        for (r_idx, &(a, b)) in pairs.iter().enumerate() {
                            let v = y_mat[(r_idx, c_idx)];
                            if v != 0.0 {
                                *ivvov.entry((jp, a, b, jkd, k, d)).or_insert(0.0) += v;
                            }
                        }
                    }
                }
            }
        }

        // #2 `[W_{vovo}, X_1]_p` -> `ivvov` (`#3, #4` already computed in `build_i_intermediates_x2`).
        let mut ab_jobs: Vec<(usize, usize, usize)> = Vec::new();
        for jp in 0..=max_jp {
            for (ia, &a) in cs.virt_indices.iter().enumerate() {
                for &b in &cs.virt_indices[ia..] {
                    if (a == b && !jp.is_multiple_of(2))
                        || !triangle(cs.orbs[a].j, cs.orbs[b].j, jp as f64)
                    {
                        continue;
                    }
                    ab_jobs.push((jp, a, b));
                }
            }
        }
        let eval_w_vovo_p = |&(jp, a, b): &(usize, usize, usize)| -> Vec<(IKey, f64)> {
            let mut out = Vec::new();
            let par_ab = (cs.orbs[a].l + cs.orbs[b].l) % 2;
            let p_legs = pair_legs(cs, a, b, jp);
            let np = pair_leg_count(a, b);
            for &k in &cs.core_indices {
                let jk = cs.orbs[k].j;
                for &d in &cs.virt_indices {
                    if (par_ab + cs.orbs[k].l + cs.orbs[d].l) % 2 != par {
                        continue;
                    }
                    let jd = cs.orbs[d].j;
                    let jkd_lo = (jk - jd).abs().round() as usize;
                    let jkd_hi = (jk + jd).round() as usize;
                    for jkd in jkd_lo..=jkd_hi {
                        if !triangle(jp as f64, jkd as f64, kf) {
                            continue;
                        }
                        let jkdf = jkd as f64;
                        let mut acc = 0.0;
                        for &(pa, pb, wp) in &p_legs[..np] {
                            let (ja, jb) = (cs.orbs[pa].j, cs.orbs[pb].j);
                            for &m in &cs.core_indices {
                                let Some(si) = self.s_idx.get(pb, m) else {
                                    continue;
                                };
                                let xv = x1[si];
                                if xv == 0.0 {
                                    continue;
                                }
                                let wvo = self.shared.get_w_vovo(jkd, pa, m, k, d);
                                if wvo != 0.0 {
                                    let jm = cs.orbs[m].j;
                                    let sw = phase(ja + jm - jkdf + ja + jb - jp as f64);
                                    acc -= wp
                                        * sw
                                        * lift(jb, jm, ja, jp as f64, jkdf, kf)
                                        * wvo
                                        * hk
                                        * xv;
                                }
                            }
                        }
                        if acc != 0.0 {
                            out.push(((jp, a, b, jkd, k, d), acc));
                        }
                    }
                }
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let vovo_batches: Vec<Vec<(IKey, f64)>> = ab_jobs.par_iter().map(eval_w_vovo_p).collect();
        #[cfg(target_arch = "wasm32")]
        let vovo_batches: Vec<Vec<(IKey, f64)>> = ab_jobs.iter().map(eval_w_vovo_p).collect();
        for batch in vovo_batches {
            for (k, v) in batch {
                *ivvov.entry(k).or_insert(0.0) += v;
            }
        }

        // #5 `[W_{oooo}, X_1]`, #6 `[W_{vovo}, X_1]_h` -> `ivooo` (`#7, #8` already computed in `build_i_intermediates_x2`).
        let max_jh = (2.0 * cs.core_indices.iter().map(|&i| cs.orbs[i].j).fold(0.0_f64, f64::max))
            .round() as usize;
        for jh in 0..=max_jh {
            for (ii, &i) in cs.core_indices.iter().enumerate() {
                for &j in &cs.core_indices[ii..] {
                    if (i == j && !jh.is_multiple_of(2))
                        || !triangle(cs.orbs[i].j, cs.orbs[j].j, jh as f64)
                    {
                        continue;
                    }
                    let par_ij = (cs.orbs[i].l + cs.orbs[j].l) % 2;
                    let h_legs = pair_legs(cs, i, j, jh);
                    let nh = pair_leg_count(i, j);
                    for &c in &cs.virt_indices {
                        let jc = cs.orbs[c].j;
                        for &l in &cs.core_indices {
                            if (par_ij + cs.orbs[c].l + cs.orbs[l].l) % 2 != par {
                                continue;
                            }
                            let jl = cs.orbs[l].j;
                            let jcl_lo = (jc - jl).abs().round() as usize;
                            let jcl_hi = (jc + jl).round() as usize;
                            for jcl in jcl_lo..=jcl_hi {
                                if !triangle(jh as f64, jcl as f64, kf) {
                                    continue;
                                }
                                let jclf = jcl as f64;
                                let mut acc = 0.0;
                                // #5 `[W_{oooo}, X_1]` (sign `+` because `proj_i_t2` subtracts `ivooo`)
                                for &m in &cs.core_indices {
                                    let Some(si) = self.s_idx.get(c, m) else {
                                        continue;
                                    };
                                    let xv = x1[si];
                                    if xv == 0.0 {
                                        continue;
                                    }
                                    let woo = self.shared.get_w_oooo(jh, m, l, i, j);
                                    if woo != 0.0 {
                                        let jm = cs.orbs[m].j;
                                        acc += (woo / pair_norm(m, l))
                                            * lift(jc, jm, jl, jclf, jh as f64, kf)
                                            * hk
                                            * xv;
                                    }
                                }
                                // #6 `[W_{vovo}, X_1]_h`
                                for &(hi, hj, wh) in &h_legs[..nh] {
                                    let (ji, jj) = (cs.orbs[hi].j, cs.orbs[hj].j);
                                    for &e in &cs.virt_indices {
                                        let Some(si) = self.s_idx.get(e, hj) else {
                                            continue;
                                        };
                                        let xv = x1[si];
                                        if xv == 0.0 {
                                            continue;
                                        }
                                        let wvo = self.shared.get_w_vovo(jcl, c, l, hi, e);
                                        if wvo != 0.0 {
                                            let je = cs.orbs[e].j;
                                            let gv = -phase(je + ji - jclf) * wvo;
                                            acc += wh
                                                * phase(ji + jj - jh as f64)
                                                * lift(je, jj, ji, jclf, jh as f64, kf)
                                                * gv
                                                * hk
                                                * xv;
                                        }
                                    }
                                }
                                if acc != 0.0 {
                                    *ivooo.entry((jh, i, j, jcl, c, l)).or_insert(0.0) += acc;
                                }
                            }
                        }
                    }
                }
            }
        }
        (ivvov, ivooo)
    }

    fn build_i_intermediates_adjoint(
        &self,
        adj_ivvov: &HashMap<IKey, f64>,
        adj_ivooo: &HashMap<IKey, f64>,
        x1_adj: &mut [f64],
        x2_adj: &mut [f64],
        adj_x2_ph: &mut HashMap<PhKey, f64>,
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);

        self.build_i_intermediates_x2_adjoint(adj_ivvov, adj_ivooo, x2_adj, adj_x2_ph);

        // #1 Transpose: `[W_{vvvv}, X_1]^T` (chunked by `d` — zero `v^4` memory).
        let max_jp = (2.0 * cs.virt_indices.iter().map(|&v| cs.orbs[v].j).fold(0.0_f64, f64::max))
            .round() as usize;
        for jp in 0..=max_jp {
            for par_vv in 0usize..=1 {
                let pairs = vv_pairs_for(cs, jp, par_vv);
                if pairs.is_empty() {
                    continue;
                }
                let (ch, _, nrows) = h.ladders.particle_row(jp, pairs[0].0, pairs[0].1);
                let pair_row: HashMap<(usize, usize), usize> =
                    pairs.iter().enumerate().map(|(r, &p)| (p, r)).collect();
                let par_kd = (par + par_vv) % 2;
                for &d in &cs.virt_indices {
                    let jd = cs.orbs[d].j;
                    let mut cols: Vec<(usize, usize)> = Vec::new();
                    for &k in &cs.core_indices {
                        let jk = cs.orbs[k].j;
                        if (cs.orbs[k].l + cs.orbs[d].l) % 2 != par_kd {
                            continue;
                        }
                        let lo = (jk - jd).abs().round() as usize;
                        let hi = (jk + jd).round() as usize;
                        for jkd in lo..=hi {
                            if triangle(jp as f64, jkd as f64, kf) {
                                cols.push((k, jkd));
                            }
                        }
                    }
                    if cols.is_empty() {
                        continue;
                    }
                    let mut y_mat = Mat::zeros(nrows, cols.len());
                    let mut any_nz = false;
                    for (c_idx, &(k, jkd)) in cols.iter().enumerate() {
                        for (r_idx, &(a, b)) in pairs.iter().enumerate() {
                            if let Some(&v) = adj_ivvov.get(&(jp, a, b, jkd, k, d)) {
                                if v != 0.0 {
                                    y_mat[(r_idx, c_idx)] = v;
                                    any_nz = true;
                                }
                            }
                        }
                    }
                    if !any_nz {
                        continue;
                    }
                    let mut x_mat = Mat::zeros(nrows, cols.len());
                    h.ladders.particle_action(ch, &y_mat, &mut x_mat, true);
                    subtract_fvv_pair(h, jp, &pairs, &y_mat, &mut x_mat, true);
                    for (c_idx, &(k, jkd)) in cols.iter().enumerate() {
                        let jk = cs.orbs[k].j;
                        for &e in &cs.virt_indices {
                            let Some(si) = self.s_idx.get(e, k) else {
                                continue;
                            };
                            if e == d && !jp.is_multiple_of(2) {
                                continue;
                            }
                            let je = cs.orbs[e].j;
                            if (cs.orbs[e].l + cs.orbs[d].l) % 2 != par_vv
                                || !triangle(je, jd, jp as f64)
                            {
                                continue;
                            }
                            let (lo, hi, sgn) = canon_pair(cs, e, d, jp);
                            let row = pair_row[&(lo, hi)];
                            let w = sgn * lift(je, jk, jd, jp as f64, jkd as f64, kf) * hk
                                / pair_norm(e, d);
                            x1_adj[si] += w * x_mat[(row, c_idx)];
                        }
                    }
                }
            }
        }

        // #2, #5, #6 Transpose (`#3, #4, #7, #8` already handled in `build_i_intermediates_x2_adjoint`).
        for (&(jp, a, b, jkd, k, d), &av) in adj_ivvov {
            if av == 0.0 {
                continue;
            }
            let jkdf = jkd as f64;
            let p_legs = pair_legs(cs, a, b, jp);
            let np = pair_leg_count(a, b);
            // #2 `[W_{vovo}, X_1]_p^T`
            for &(pa, pb, wp) in &p_legs[..np] {
                let (ja, jb) = (cs.orbs[pa].j, cs.orbs[pb].j);
                for &m in &cs.core_indices {
                    let Some(si) = self.s_idx.get(pb, m) else {
                        continue;
                    };
                    let wvo = self.shared.get_w_vovo(jkd, pa, m, k, d);
                    if wvo != 0.0 {
                        let jm = cs.orbs[m].j;
                        let sw = phase(ja + jm - jkdf + ja + jb - jp as f64);
                        x1_adj[si] -=
                            wp * sw * lift(jb, jm, ja, jp as f64, jkdf, kf) * wvo * hk * av;
                    }
                }
            }
        }

        // #5, #6 Transpose from `adj_ivooo`.
        for (&(jh, i, j, jcl, c, l), &av) in adj_ivooo {
            if av == 0.0 {
                continue;
            }
            let jclf = jcl as f64;
            let (jc, jl) = (cs.orbs[c].j, cs.orbs[l].j);
            let h_legs = pair_legs(cs, i, j, jh);
            let nh = pair_leg_count(i, j);
            // #5 `[W_{oooo}, X_1]^T`
            for &m in &cs.core_indices {
                let Some(si) = self.s_idx.get(c, m) else {
                    continue;
                };
                let woo = self.shared.get_w_oooo(jh, m, l, i, j);
                if woo != 0.0 {
                    let jm = cs.orbs[m].j;
                    x1_adj[si] +=
                        (woo / pair_norm(m, l)) * lift(jc, jm, jl, jclf, jh as f64, kf) * hk * av;
                }
            }
            // #6 `[W_{vovo}, X_1]_h^T`
            for &(hi, hj, wh) in &h_legs[..nh] {
                let (ji, jj) = (cs.orbs[hi].j, cs.orbs[hj].j);
                for &e in &cs.virt_indices {
                    let Some(si) = self.s_idx.get(e, hj) else {
                        continue;
                    };
                    let wvo = self.shared.get_w_vovo(jcl, c, l, hi, e);
                    if wvo != 0.0 {
                        let je = cs.orbs[e].j;
                        let gv = -phase(je + ji - jclf) * wvo;
                        x1_adj[si] += wh
                            * phase(ji + jj - jh as f64)
                            * lift(je, jj, ji, jclf, jh as f64, kf)
                            * gv
                            * hk
                            * av;
                    }
                }
            }
        }
    }

    fn proj_i_t2_forward(
        &self,
        ivvov: &HashMap<IKey, f64>,
        ivooo: &HashMap<IKey, f64>,
        y3: &mut [f64],
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        #[cfg(not(target_arch = "wasm32"))]
        let iter = self.t3_basis.states.par_iter().zip(y3.par_iter_mut());
        #[cfg(target_arch = "wasm32")]
        let iter = self.t3_basis.states.iter().zip(y3.iter_mut());
        iter.for_each(|(st, dst)| {
            let p_tr = &self.t3_basis.particles[st.p_idx];
            let h_tr = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_tr.j2);
            let jh_tot = 0.5 * f64::from(h_tr.j2);
            let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let (jp, a, b, c, wp) = (pp.j as f64, pp.p, pp.q, pp.spectator, pp.weight);
                let jc = cs.orbs[c].j;
                for hh in &h_tr.peel {
                    let (jh, i, j, k, wh) = (hh.j as f64, hh.p, hh.q, hh.spectator, hh.weight);
                    let jk = cs.orbs[k].j;
                    let wph = wp * wh * h_tot;
                    // `ivvov * T_2`
                    for &d in &cs.virt_indices {
                        let t2v = h.ladders.t2(hh.j, c, d, i, j) / pair_norm(c, d);
                        if t2v == 0.0 {
                            continue;
                        }
                        let jd = cs.orbs[d].j;
                        let lo = (jk - jd).abs().round() as usize;
                        let hi = (jk + jd).round() as usize;
                        for jkd in lo..=hi {
                            let Some(&iv) = ivvov.get(&(pp.j, a, b, jkd, k, d)) else {
                                continue;
                            };
                            let jkdf = jkd as f64;
                            let c6 = phase(jp + jc + jh_tot + kf)
                                * hat(jh)
                                * hat(jkdf)
                                * wigner6j(jp, jc, jp_tot, jh_tot, kf, jkdf)
                                * wigner6j(jc, jd, jh, jk, jh_tot, jkdf);
                            acc += wph * iv * t2v * c6;
                        }
                    }
                    // `-ivooo * T_2`
                    for &l in &cs.core_indices {
                        let t2v = h.ladders.t2(pp.j, a, b, k, l) / pair_norm(k, l);
                        if t2v == 0.0 {
                            continue;
                        }
                        let jl = cs.orbs[l].j;
                        let lo = (jc - jl).abs().round() as usize;
                        let hi = (jc + jl).round() as usize;
                        for jcl in lo..=hi {
                            let Some(&iv) = ivooo.get(&(hh.j, i, j, jcl, c, l)) else {
                                continue;
                            };
                            let jclf = jcl as f64;
                            let c6 = phase(jk + jclf - jh_tot + kf)
                                * hat(jp)
                                * hat(jclf)
                                * wigner6j(jh, jk, jh_tot, jp_tot, kf, jclf)
                                * wigner6j(jk, jl, jp, jc, jp_tot, jclf);
                            acc -= wph * iv * t2v * c6;
                        }
                    }
                }
            }
            *dst += acc;
        });
    }

    fn proj_i_t2_transpose(&self, y3: &[f64]) -> (HashMap<IKey, f64>, HashMap<IKey, f64>) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let mut adj_ivvov = HashMap::default();
        let mut adj_ivooo = HashMap::default();
        for (row, st) in self.t3_basis.states.iter().enumerate() {
            let yv = y3[row];
            if yv == 0.0 {
                continue;
            }
            let p_tr = &self.t3_basis.particles[st.p_idx];
            let h_tr = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_tr.j2);
            let jh_tot = 0.5 * f64::from(h_tr.j2);
            let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
            for pp in &p_tr.peel {
                let (jp, a, b, c, wp) = (pp.j as f64, pp.p, pp.q, pp.spectator, pp.weight);
                let jc = cs.orbs[c].j;
                for hh in &h_tr.peel {
                    let (jh, i, j, k, wh) = (hh.j as f64, hh.p, hh.q, hh.spectator, hh.weight);
                    let jk = cs.orbs[k].j;
                    let wph = wp * wh * h_tot * yv;
                    for &d in &cs.virt_indices {
                        let t2v = h.ladders.t2(hh.j, c, d, i, j) / pair_norm(c, d);
                        if t2v == 0.0 {
                            continue;
                        }
                        let jd = cs.orbs[d].j;
                        let lo = (jk - jd).abs().round() as usize;
                        let hi = (jk + jd).round() as usize;
                        for jkd in lo..=hi {
                            let jkdf = jkd as f64;
                            if !triangle(jp, jkdf, kf) {
                                continue;
                            }
                            let c6 = phase(jp + jc + jh_tot + kf)
                                * hat(jh)
                                * hat(jkdf)
                                * wigner6j(jp, jc, jp_tot, jh_tot, kf, jkdf)
                                * wigner6j(jc, jd, jh, jk, jh_tot, jkdf);
                            if c6 != 0.0 {
                                *adj_ivvov.entry((pp.j, a, b, jkd, k, d)).or_insert(0.0) +=
                                    wph * t2v * c6;
                            }
                        }
                    }
                    for &l in &cs.core_indices {
                        let t2v = h.ladders.t2(pp.j, a, b, k, l) / pair_norm(k, l);
                        if t2v == 0.0 {
                            continue;
                        }
                        let jl = cs.orbs[l].j;
                        let lo = (jc - jl).abs().round() as usize;
                        let hi = (jc + jl).round() as usize;
                        for jcl in lo..=hi {
                            let jclf = jcl as f64;
                            if !triangle(jh, jclf, kf) {
                                continue;
                            }
                            let c6 = phase(jk + jclf - jh_tot + kf)
                                * hat(jp)
                                * hat(jclf)
                                * wigner6j(jh, jk, jh_tot, jp_tot, kf, jclf)
                                * wigner6j(jk, jl, jp, jc, jp_tot, jclf);
                            if c6 != 0.0 {
                                *adj_ivooo.entry((hh.j, i, j, jcl, c, l)).or_insert(0.0) -=
                                    wph * t2v * c6;
                            }
                        }
                    }
                }
            }
        }
        (adj_ivvov, adj_ivooo)
    }

    // -----------------------------------------------------------------------
    // 4.4 `(dF_{vv} - dF_{hh}) * T_3`
    // -----------------------------------------------------------------------

    pub(super) fn build_df_1b(
        &self,
        x1: &[f64],
        x2: &[f64],
    ) -> (HashMap<(usize, usize), f64>, HashMap<(usize, usize), f64>) {
        self.build_df_1b_filtered(x1, x2, None, None)
    }

    pub(super) fn build_df_1b_filtered(
        &self,
        x1: &[f64],
        x2: &[f64],
        keep_v: Option<&[bool]>,
        keep_c: Option<&[bool]>,
    ) -> (HashMap<(usize, usize), f64>, HashMap<(usize, usize), f64>) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let mut o_vv = HashMap::default();
        let mut o_hh = HashMap::default();

        for &a in &cs.virt_indices {
            if keep_v.is_some_and(|kv| !kv[a]) {
                continue;
            }
            let ja = cs.orbs[a].j;
            for &b in &cs.virt_indices {
                if keep_v.is_some_and(|kv| !kv[b]) {
                    continue;
                }
                let jb = cs.orbs[b].j;
                if (cs.orbs[a].l + cs.orbs[b].l) % 2 != par || !triangle(ja, jb, kf) {
                    continue;
                }
                let mut val = 0.0;
                // `-hat(K) * sum_m x1[(a, m)] * F_ov(m, b)`
                for &m in &cs.core_indices {
                    if cs.orbs[m].kappa == cs.orbs[b].kappa {
                        if let Some(si) = self.s_idx.get(a, m) {
                            val -= hk * x1[si] * h.f(m, b);
                        }
                    }
                }
                // `+hat(K) * sum_{(e, m)} x1[(e, m)] * sum_j (2j+1) (-1)^(ja+jm+j) w6j g_ovvv(j,m,a,e,b)/pn`
                for (si, s) in self.sd.basis.singles.iter().enumerate() {
                    let xv = x1[si];
                    if xv == 0.0 {
                        continue;
                    }
                    let (e, m) = (s.a, s.i);
                    let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                    let lo = (jm - ja).abs().max((je - jb).abs()).round() as usize;
                    let hi = (jm + ja).min(je + jb).round() as usize;
                    let pneb = pair_norm(e, b);
                    let mut vp = 0.0;
                    for j in lo..=hi {
                        if e == b && !j.is_multiple_of(2) {
                            continue;
                        }
                        let g = g_ovvv(h, j, m, a, e, b) / pneb;
                        if g != 0.0 {
                            vp += ((2 * j + 1) as f64)
                                * phase(ja + jm + j as f64)
                                * wigner6j(jm, ja, j as f64, jb, je, kf)
                                * g;
                        }
                    }
                    val += hk * xv * vp;
                }
                if val != 0.0 {
                    o_vv.insert((a, b), val);
                }
            }
        }
        // Inverted `X_2` loop for `o_vv`: scan `doubles` once.
        for (di, d) in self.sd.basis.doubles.iter().enumerate() {
            let xv = x2[di];
            if xv == 0.0 {
                continue;
            }
            if keep_v.is_some_and(|kv| !kv[d.a] && !kv[d.b]) {
                continue;
            }
            let p_legs = pair_legs(cs, d.a, d.b, d.jp);
            let np = pair_leg_count(d.a, d.b);
            for &(a, c, wp) in &p_legs[..np] {
                if keep_v.is_some_and(|kv| !kv[a]) {
                    continue;
                }
                let ja = cs.orbs[a].j;
                let la = cs.orbs[a].l;
                let jc = cs.orbs[c].j;
                for &b in &cs.virt_indices {
                    if keep_v.is_some_and(|kv| !kv[b]) {
                        continue;
                    }
                    let jb = cs.orbs[b].j;
                    if (la + cs.orbs[b].l) % 2 != par || !triangle(ja, jb, kf) {
                        continue;
                    }
                    let g = h.ladders.oovv(d.jh, d.i, d.j, b, c) / pair_norm(b, c);
                    if g != 0.0 {
                        *o_vv.entry((a, b)).or_insert(0.0) -=
                            hk * (wp * xv) * g * lift(ja, jb, jc, d.jp as f64, d.jh as f64, kf);
                    }
                }
            }
        }

        for &i in &cs.core_indices {
            if keep_c.is_some_and(|kc| !kc[i]) {
                continue;
            }
            let ji = cs.orbs[i].j;
            for &j in &cs.core_indices {
                if keep_c.is_some_and(|kc| !kc[j]) {
                    continue;
                }
                let jj = cs.orbs[j].j;
                if (cs.orbs[i].l + cs.orbs[j].l) % 2 != par || !triangle(ji, jj, kf) {
                    continue;
                }
                let mut val = 0.0;
                // `+hat(K) * sum_e F_ov(i, e) * x1[(e, j)]`
                for &e in &cs.virt_indices {
                    if cs.orbs[e].kappa == cs.orbs[i].kappa {
                        if let Some(si) = self.s_idx.get(e, j) {
                            val += hk * h.f(i, e) * x1[si];
                        }
                    }
                }
                // `-hat(K) * sum_{(e, m)} x1[(e, m)] * sum_jv (2jv+1) w6j g_hhvo(jv,i,m,e,j)/pn`
                for (si, s) in self.sd.basis.singles.iter().enumerate() {
                    let xv = x1[si];
                    if xv == 0.0 {
                        continue;
                    }
                    let (e, m) = (s.a, s.i);
                    let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                    let lo = (ji - jm).abs().max((je - jj).abs()).round() as usize;
                    let hi = (ji + jm).min(je + jj).round() as usize;
                    let pnim = pair_norm(i, m);
                    let mut vp = 0.0;
                    for jv in lo..=hi {
                        if i == m && !jv.is_multiple_of(2) {
                            continue;
                        }
                        let g = g_hhvo(h, jv, i, m, e, j) / pnim;
                        if g != 0.0 {
                            vp +=
                                ((2 * jv + 1) as f64) * wigner6j(jm, ji, jv as f64, jj, je, kf) * g;
                        }
                    }
                    val -= hk * xv * vp;
                }
                if val != 0.0 {
                    o_hh.insert((i, j), val);
                }
            }
        }
        // Inverted `X_2` loop for `o_hh`: scan `doubles` once.
        for (di, d) in self.sd.basis.doubles.iter().enumerate() {
            let xv = x2[di];
            if xv == 0.0 {
                continue;
            }
            if keep_c.is_some_and(|kc| !kc[d.i] && !kc[d.j]) {
                continue;
            }
            let h_legs = pair_legs(cs, d.i, d.j, d.jh);
            let nh = pair_leg_count(d.i, d.j);
            for &(j, m, wh) in &h_legs[..nh] {
                if keep_c.is_some_and(|kc| !kc[j]) {
                    continue;
                }
                let jj = cs.orbs[j].j;
                let lj = cs.orbs[j].l;
                let jm = cs.orbs[m].j;
                for &i in &cs.core_indices {
                    if keep_c.is_some_and(|kc| !kc[i]) {
                        continue;
                    }
                    let ji = cs.orbs[i].j;
                    if (cs.orbs[i].l + lj) % 2 != par || !triangle(ji, jj, kf) {
                        continue;
                    }
                    let g = h.ladders.oovv(d.jp, i, m, d.a, d.b) / pair_norm(i, m);
                    if g != 0.0 {
                        let ph = phase(ji - jj + d.jp as f64 + d.jh as f64);
                        *o_hh.entry((i, j)).or_insert(0.0) += hk
                            * (wh * xv)
                            * g
                            * ph
                            * lift(jj, ji, jm, d.jh as f64, d.jp as f64, kf);
                    }
                }
            }
        }
        (o_vv, o_hh)
    }

    pub(super) fn build_df_1b_adjoint(
        &self,
        adj_vv: &HashMap<(usize, usize), f64>,
        adj_hh: &HashMap<(usize, usize), f64>,
        x1_adj: &mut [f64],
        x2_adj: &mut [f64],
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        for (&(a, b), &av) in adj_vv {
            if av == 0.0 {
                continue;
            }
            let (ja, jb) = (cs.orbs[a].j, cs.orbs[b].j);
            for &m in &cs.core_indices {
                if cs.orbs[m].kappa == cs.orbs[b].kappa {
                    if let Some(si) = self.s_idx.get(a, m) {
                        x1_adj[si] -= hk * h.f(m, b) * av;
                    }
                }
            }
            for (si, s) in self.sd.basis.singles.iter().enumerate() {
                let (e, m) = (s.a, s.i);
                let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                let lo = (jm - ja).abs().max((je - jb).abs()).round() as usize;
                let hi = (jm + ja).min(je + jb).round() as usize;
                let pneb = pair_norm(e, b);
                let mut vp = 0.0;
                for j in lo..=hi {
                    if e == b && !j.is_multiple_of(2) {
                        continue;
                    }
                    let g = g_ovvv(h, j, m, a, e, b) / pneb;
                    if g != 0.0 {
                        vp += ((2 * j + 1) as f64)
                            * phase(ja + jm + j as f64)
                            * wigner6j(jm, ja, j as f64, jb, je, kf)
                            * g;
                    }
                }
                x1_adj[si] += hk * vp * av;
            }
            for (di, d) in self.sd.basis.doubles.iter().enumerate() {
                if d.a != a && d.b != a {
                    continue;
                }
                let p_legs = pair_legs(cs, d.a, d.b, d.jp);
                let np = pair_leg_count(d.a, d.b);
                for &(pa, c, wp) in &p_legs[..np] {
                    if pa != a {
                        continue;
                    }
                    let jc = cs.orbs[c].j;
                    let g = h.ladders.oovv(d.jh, d.i, d.j, b, c) / pair_norm(b, c);
                    if g != 0.0 {
                        x2_adj[di] -=
                            hk * wp * g * lift(ja, jb, jc, d.jp as f64, d.jh as f64, kf) * av;
                    }
                }
            }
        }
        for (&(i, j), &av) in adj_hh {
            if av == 0.0 {
                continue;
            }
            let (ji, jj) = (cs.orbs[i].j, cs.orbs[j].j);
            for &e in &cs.virt_indices {
                if cs.orbs[e].kappa == cs.orbs[i].kappa {
                    if let Some(si) = self.s_idx.get(e, j) {
                        x1_adj[si] += hk * h.f(i, e) * av;
                    }
                }
            }
            for (si, s) in self.sd.basis.singles.iter().enumerate() {
                let (e, m) = (s.a, s.i);
                let (je, jm) = (cs.orbs[e].j, cs.orbs[m].j);
                let lo = (ji - jm).abs().max((je - jj).abs()).round() as usize;
                let hi = (ji + jm).min(je + jj).round() as usize;
                let pnim = pair_norm(i, m);
                let mut vp = 0.0;
                for jv in lo..=hi {
                    if i == m && !jv.is_multiple_of(2) {
                        continue;
                    }
                    let g = g_hhvo(h, jv, i, m, e, j) / pnim;
                    if g != 0.0 {
                        vp += ((2 * jv + 1) as f64) * wigner6j(jm, ji, jv as f64, jj, je, kf) * g;
                    }
                }
                x1_adj[si] -= hk * vp * av;
            }
            for (di, d) in self.sd.basis.doubles.iter().enumerate() {
                if d.i != j && d.j != j {
                    continue;
                }
                let h_legs = pair_legs(cs, d.i, d.j, d.jh);
                let nh = pair_leg_count(d.i, d.j);
                for &(hj, m, wh) in &h_legs[..nh] {
                    if hj != j {
                        continue;
                    }
                    let jm = cs.orbs[m].j;
                    let g = h.ladders.oovv(d.jp, i, m, d.a, d.b) / pair_norm(i, m);
                    if g != 0.0 {
                        let ph = phase(ji - jj + d.jp as f64 + d.jh as f64);
                        x2_adj[di] +=
                            hk * wh * g * ph * lift(jj, ji, jm, d.jh as f64, d.jp as f64, kf) * av;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4.5 Factorized `(dW_{vvvv}(X_1) + dW_{vvvv}(X_2)) * T_3` (zero `v^4` memory)
    // -----------------------------------------------------------------------

    fn apply_dw_vvvv_t3_forward(&self, x1: &[f64], x2: &[f64], y3: &mut [f64]) {
        if self.t3_basis.is_empty() || !self.shared.has_t3() {
            return;
        }
        let cs = self.shared.hbar.cs;
        let core_b = &self.shared.core_t3_basis;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let cache = self.shared.dw_vvvv_cache();

        // Collect all `(jp_b, par_ab)` coupled to at least one cached `(jp_c, par_cd)` block.
        let mut active_jp_par: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
        for (blk_idx, blk) in cache.blocks.iter().enumerate() {
            let par_ab = (par + blk.par_cd) % 2;
            let jpb_lo = blk.jp_c.abs_diff(self.k);
            let jpb_hi = blk.jp_c + self.k;
            for jp_b in jpb_lo..=jpb_hi {
                active_jp_par.entry((jp_b, par_ab)).or_default().push(blk_idx);
            }
        }
        struct VBlock {
            jp_c: usize,
            blk_idx: usize,
            v_mat: Mat<f64>,
        }
        let max_jp_b = active_jp_par.keys().map(|&(jp_b, _)| jp_b).max().unwrap_or(0);
        let mut v_by_jp_par: Vec<Option<(HashMap<(usize, usize), usize>, Vec<VBlock>)>> =
            (0..(max_jp_b + 1) * 2).map(|_| None).collect();
        let mut any_jp_par = false;
        for ((jp_b, par_ab), blk_idxs) in active_jp_par {
            let ab_pairs = vv_pairs_for(cs, jp_b, par_ab);
            if ab_pairs.is_empty() {
                continue;
            }
            let n_ab = ab_pairs.len();
            let ab_map: HashMap<(usize, usize), usize> =
                ab_pairs.iter().enumerate().map(|(i, &p)| (p, i)).collect();
            let jp_bf = jp_b as f64;
            let mut v_blks = Vec::new();
            for blk_idx in blk_idxs {
                let blk = &cache.blocks[blk_idx];
                let jp_cf = blk.jp_c as f64;
                let n_sl = blk.u_mat.ncols();
                let mut v_mat = Mat::zeros(n_ab, n_sl);
                let mut any_v = false;
                if !blk.mp_list.is_empty() {
                    let mut c_u = Mat::zeros(n_ab, blk.mp_list.len());
                    let mut any_u = false;
                    for (ab_i, &(a, b)) in ab_pairs.iter().enumerate() {
                        let p_legs = pair_legs(cs, a, b, jp_b);
                        let np = pair_leg_count(a, b);
                        for &(pa, pb, wleg) in &p_legs[..np] {
                            let (jpa, jpb_o) = (cs.orbs[pa].j, cs.orbs[pb].j);
                            for &m in &cs.core_indices {
                                let Some(si) = self.s_idx.get(pa, m) else { continue };
                                let xv = x1[si];
                                if xv == 0.0 {
                                    continue;
                                }
                                let Some(&ur) = blk.mp_map.get(&(m, pb)) else { continue };
                                let coef = -wleg
                                    * lift(jpa, cs.orbs[m].j, jpb_o, jp_bf, jp_cf, kf)
                                    * (hk * xv);
                                if coef != 0.0 {
                                    c_u[(ab_i, ur)] += coef;
                                    any_u = true;
                                }
                            }
                        }
                    }
                    if any_u {
                        crate::linalg::matmul_add(&mut v_mat, 1.0, &c_u, &blk.u_mat);
                        any_v = true;
                    }
                }
                if !blk.mn_list.is_empty() {
                    let mut c_z = Mat::zeros(n_ab, blk.mn_list.len());
                    let mut any_z = false;
                    for (ab_i, &(a, b)) in ab_pairs.iter().enumerate() {
                        for (zr, &(m, n)) in blk.mn_list.iter().enumerate() {
                            if let Some(di) = self.d_idx.get(a, b, jp_b, m, n, blk.jp_c) {
                                let xv = x2[di];
                                if xv != 0.0 {
                                    c_z[(ab_i, zr)] = hk * xv;
                                    any_z = true;
                                }
                            }
                        }
                    }
                    if any_z {
                        crate::linalg::matmul_add(&mut v_mat, 1.0, &c_z, &blk.z_mat);
                        any_v = true;
                    }
                }
                if any_v {
                    v_blks.push(VBlock { jp_c: blk.jp_c, blk_idx, v_mat });
                }
            }
            if !v_blks.is_empty() {
                v_by_jp_par[jp_b * 2 + par_ab] = Some((ab_map, v_blks));
                any_jp_par = true;
            }
        }
        if !any_jp_par {
            return;
        }
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let eval_row = |st: &super::basis::CoreT3State, l_cache: &mut HashMap<u64, f64>| -> f64 {
            let p_b = &self.t3_basis.particles[st.p_idx];
            let jp_tot = 0.5 * f64::from(p_b.j2);
            let big_j2 = core_b.holes[st.h_idx].j2;
            let big_j = 0.5 * f64::from(big_j2);
            let denom = hk * hat(big_j);
            let mut acc = 0.0;
            for pp in &p_b.peel {
                let par_ab = (cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2;
                let slot = pp.j * 2 + par_ab;
                let Some(Some((ab_map, v_blks))) = v_by_jp_par.get(slot) else { continue };
                let Some(&ab_i) = ab_map.get(&(pp.p, pp.q)) else { continue };
                let jr = cs.orbs[pp.spectator].j;
                let jr2 = j2_of(pp.spectator);
                let jp_bf = pp.j as f64;
                let wp = pp.weight / denom;
                for vb in v_blks {
                    let blk = &cache.blocks[vb.blk_idx];
                    let sl_i = blk.sl_flat[st.h_idx * blk.n_orbs + pp.spectator];
                    if sl_i == u32::MAX {
                        continue;
                    }
                    let val = vb.v_mat[(ab_i, sl_i as usize)];
                    if val != 0.0 {
                        let key = u64::from_ne_bytes([
                            pp.j as u8,
                            vb.jp_c as u8,
                            jr2,
                            p_b.j2 as u8,
                            big_j2 as u8,
                            0,
                            0,
                            0,
                        ]);
                        let fac = *l_cache
                            .entry(key)
                            .or_insert_with(|| lift(jp_bf, vb.jp_c as f64, jr, jp_tot, big_j, kf));
                        acc += wp * fac * val;
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(y3.par_iter_mut()).for_each_init(
            HashMap::<u64, f64>::default,
            |l_cache, (st, dst)| {
                *dst += eval_row(st, l_cache);
            },
        );
        #[cfg(target_arch = "wasm32")]
        {
            let mut l_cache = HashMap::<u64, f64>::default();
            for (st, dst) in self.t3_basis.states.iter().zip(y3.iter_mut()) {
                *dst += eval_row(st, &mut l_cache);
            }
        }
    }

    /// Apply the Adjoint-Swap transpose of `(dW_{vvvv}(X_1) + dW_{vvvv}(X_2))` onto a scalar `(0+)`
    /// `CoreT3Basis` vector `z3` into `self.t3_basis`. Zero `v^4` storage.
    pub(super) fn apply_dw_vvvv_on_scalar_t3_transposed(
        &self,
        z3: &[f64],
        x1: &[f64],
        x2: &[f64],
        y3: &mut [f64],
    ) {
        self.apply_dw_vvvv_on_scalar_t3_impl(z3, x1, x2, true, y3);
    }

    fn apply_dw_vvvv_on_scalar_t3_impl(
        &self,
        z3: &[f64],
        x1: &[f64],
        x2: &[f64],
        swap_transpose: bool,
        y3: &mut [f64],
    ) {
        if self.t3_basis.is_empty() || z3.is_empty() {
            return;
        }
        let h = &self.shared.hbar;
        let cs = h.cs;
        let core_b = &self.shared.core_t3_basis;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);

        let mut z3_by_h: Vec<Vec<(usize, f64)>> = vec![Vec::new(); core_b.holes.len()];
        for (idx, st) in core_b.states.iter().enumerate() {
            if z3[idx] != 0.0 {
                z3_by_h[st.h_idx].push((st.p_idx, z3[idx]));
            }
        }
        let mut bra_by_h: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.t3_basis.holes.len()];
        for (row, st) in self.t3_basis.states.iter().enumerate() {
            bra_by_h[st.h_idx].push((row, st.p_idx));
        }

        if !swap_transpose {
            // Group all active `(hi_c, r_c)` slices by `(jp_c, par_cd)` for shared GEMMs.
            struct SliceGrp {
                cd_map: HashMap<(usize, usize), usize>,
                cd_list: Vec<(usize, usize)>,
                sl_list: Vec<(usize, usize, f64)>, // (hi_c, r_c, denom)
                entries: Vec<(usize, usize, f64)>, // (cd_i, sl_i, val)
            }
            let mut groups: HashMap<(usize, usize), SliceGrp> = HashMap::default();
            let mut bra_peels_by_h: Vec<
                HashMap<(usize, usize), Vec<(usize, usize, usize, f64, f64)>>,
            > = vec![HashMap::default(); core_b.holes.len()];

            for (hi_c, ket_list) in z3_by_h.iter().enumerate() {
                if ket_list.is_empty() || bra_by_h[hi_c].is_empty() {
                    continue;
                }
                let big_j = 0.5 * f64::from(core_b.holes[hi_c].j2);
                let denom = hk * hat(big_j);
                let mut local_sl: HashMap<(usize, usize), HashMap<(usize, usize), f64>> =
                    HashMap::default();
                for &(pi_c, tv) in ket_list {
                    for pp in &core_b.particles[pi_c].peel {
                        *local_sl
                            .entry((pp.spectator, pp.j))
                            .or_default()
                            .entry((pp.p, pp.q))
                            .or_insert(0.0) += tv * pp.weight;
                    }
                }
                for ((r_c, jp_c), sl) in local_sl {
                    let Some(first) = sl.keys().next().copied() else { continue };
                    let par_cd = (cs.orbs[first.0].l + cs.orbs[first.1].l) % 2;
                    let grp = groups.entry((jp_c, par_cd)).or_insert_with(|| SliceGrp {
                        cd_map: HashMap::default(),
                        cd_list: Vec::new(),
                        sl_list: Vec::new(),
                        entries: Vec::new(),
                    });
                    let sl_i = grp.sl_list.len();
                    grp.sl_list.push((hi_c, r_c, denom));
                    for ((c, d), v) in sl {
                        if v == 0.0 {
                            continue;
                        }
                        let cd_i = *grp.cd_map.entry((c, d)).or_insert_with(|| {
                            let i = grp.cd_list.len();
                            grp.cd_list.push((c, d));
                            i
                        });
                        grp.entries.push((cd_i, sl_i, v));
                    }
                }
                let bp = &mut bra_peels_by_h[hi_c];
                for &(row, pi_b) in &bra_by_h[hi_c] {
                    let p_b = &self.t3_basis.particles[pi_b];
                    let jp_tot = 0.5 * f64::from(p_b.j2);
                    for pp in &p_b.peel {
                        bp.entry((pp.spectator, pp.j))
                            .or_default()
                            .push((row, pp.p, pp.q, pp.weight, jp_tot));
                    }
                }
            }

            let mut ab_list_cache: HashMap<(usize, usize), Vec<(usize, usize)>> =
                HashMap::default();
            for ((jp_c, par_cd), grp) in groups {
                let jp_cf = jp_c as f64;
                let n_cd = grp.cd_list.len();
                let n_sl = grp.sl_list.len();
                if n_cd == 0 || n_sl == 0 {
                    continue;
                }
                let mut s_mat = Mat::zeros(n_cd, n_sl);
                for (cd_i, sl_i, v) in grp.entries {
                    s_mat[(cd_i, sl_i)] += v;
                }
                // Build `(m, pb)` rows once per `(jp_c, par_cd)`.
                let mut mp_list = Vec::new();
                for &m in &cs.core_indices {
                    let jm = cs.orbs[m].j;
                    let lm = cs.orbs[m].l;
                    for &pb in &cs.virt_indices {
                        if (lm + cs.orbs[pb].l) % 2 == par_cd && triangle(jm, cs.orbs[pb].j, jp_cf)
                        {
                            mp_list.push((m, pb));
                        }
                    }
                }
                let mut mp_map: HashMap<(usize, usize), usize> =
                    HashMap::with_capacity_and_hasher(mp_list.len(), Default::default());
                for (r, &k) in mp_list.iter().enumerate() {
                    mp_map.insert(k, r);
                }
                let mut g_mat = Mat::zeros(mp_list.len(), n_cd);
                for (r, &(m, pb)) in mp_list.iter().enumerate() {
                    for (c_i, &(c, d)) in grp.cd_list.iter().enumerate() {
                        g_mat[(r, c_i)] = g_ovvv(h, jp_c, m, pb, c, d);
                    }
                }
                let u_mat = crate::linalg::matmul(&g_mat, &s_mat);

                // Build `(m <= n)` rows once per `(jp_c, par_cd)`.
                let mut mn_list = Vec::new();
                for (im, &m) in cs.core_indices.iter().enumerate() {
                    for &n in &cs.core_indices[im..] {
                        if (m == n && !jp_c.is_multiple_of(2))
                            || (cs.orbs[m].l + cs.orbs[n].l) % 2 != par_cd
                            || !triangle(cs.orbs[m].j, cs.orbs[n].j, jp_cf)
                        {
                            continue;
                        }
                        mn_list.push((m, n));
                    }
                }
                let mut o_mat = Mat::zeros(mn_list.len(), n_cd);
                for (r, &(m, n)) in mn_list.iter().enumerate() {
                    for (c_i, &(c, d)) in grp.cd_list.iter().enumerate() {
                        o_mat[(r, c_i)] = h.ladders.oovv(jp_c, m, n, c, d);
                    }
                }
                let z_mat = crate::linalg::matmul(&o_mat, &s_mat);

                let jpb_lo = jp_c.abs_diff(self.k);
                let jpb_hi = jp_c + self.k;
                let par_ab_req = (par + par_cd) % 2;
                for jp_b in jpb_lo..=jpb_hi {
                    let jp_bf = jp_b as f64;
                    let ab_pairs = ab_list_cache
                        .entry((jp_b, par_ab_req))
                        .or_insert_with(|| vv_pairs_for(cs, jp_b, par_ab_req));
                    if ab_pairs.is_empty() {
                        continue;
                    }
                    // Precompute active `ab` -> `x1`/`x2` contributions across slices only for needed `(a, b)`.
                    let mut v_ab_sl: HashMap<(usize, usize), Vec<f64>> = HashMap::default();
                    for (sl_i, &(hi_c, r_c, denom)) in grp.sl_list.iter().enumerate() {
                        let Some(b_list) = bra_peels_by_h[hi_c].get(&(r_c, jp_b)) else {
                            continue;
                        };
                        let jr = cs.orbs[r_c].j;
                        for &(row, a, b, wp, jp_tot) in b_list {
                            if (cs.orbs[a].l + cs.orbs[b].l) % 2 != par_ab_req {
                                continue;
                            }
                            let fac = lift(
                                jp_bf,
                                jp_cf,
                                jr,
                                jp_tot,
                                0.5 * f64::from(core_b.holes[hi_c].j2),
                                kf,
                            ) / denom;
                            if fac == 0.0 {
                                continue;
                            }
                            let vals = v_ab_sl.entry((a, b)).or_insert_with(|| {
                                let mut s_vec = vec![0.0_f64; n_sl];
                                let p_legs = pair_legs(cs, a, b, jp_b);
                                let np = pair_leg_count(a, b);
                                for &(pa, pb, wleg) in &p_legs[..np] {
                                    let (jpa, jpb_o) = (cs.orbs[pa].j, cs.orbs[pb].j);
                                    for &m in &cs.core_indices {
                                        let Some(si) = self.s_idx.get(pa, m) else {
                                            continue;
                                        };
                                        let xv = x1[si];
                                        if xv == 0.0 {
                                            continue;
                                        }
                                        let Some(&ur) = mp_map.get(&(m, pb)) else { continue };
                                        let coef = -wleg
                                            * lift(jpa, cs.orbs[m].j, jpb_o, jp_bf, jp_cf, kf)
                                            * (hk * xv);
                                        if coef != 0.0 {
                                            for (si2, dst) in s_vec.iter_mut().enumerate() {
                                                *dst += coef * u_mat[(ur, si2)];
                                            }
                                        }
                                    }
                                }
                                for (zr, &(m, n)) in mn_list.iter().enumerate() {
                                    if let Some(di) = self.d_idx.get(a, b, jp_b, m, n, jp_c) {
                                        let xv = x2[di];
                                        if xv != 0.0 {
                                            let coef = hk * xv;
                                            for (si2, dst) in s_vec.iter_mut().enumerate() {
                                                *dst += coef * z_mat[(zr, si2)];
                                            }
                                        }
                                    }
                                }
                                s_vec
                            });
                            let val = vals[sl_i];
                            if val != 0.0 {
                                y3[row] += wp * fac * val;
                            }
                        }
                    }
                }
            }
            return;
        }

        // Adjoint-swap transpose: `O^T(jp_y, p, q; jp_z, a, b) = phase(jp_z - jp_y) * O(jp_z, a, b; jp_y, p, q)`
        // where `z3` carries `(a, b; jp_z)` and `y3` carries `(p, q; jp_y)`. Zero `v^4` storage.
        let run_hi_c = |(hi_c, z_list): (usize, &Vec<(usize, f64)>)| -> Vec<(usize, f64)> {
            let mut out = Vec::new();
            if z_list.is_empty() || bra_by_h[hi_c].is_empty() {
                return out;
            }
            let big_j = 0.5 * f64::from(core_b.holes[hi_c].j2);
            let denom = hk * hat(big_j);
            let mut z_slices: HashMap<(usize, usize), HashMap<(usize, usize), f64>> =
                HashMap::default();
            for &(pi_z, zv) in z_list {
                for pp in &core_b.particles[pi_z].peel {
                    *z_slices
                        .entry((pp.spectator, pp.j))
                        .or_default()
                        .entry((pp.p, pp.q))
                        .or_insert(0.0) += zv * pp.weight;
                }
            }
            let mut y_peels: HashMap<(usize, usize), Vec<(usize, usize, usize, f64, f64)>> =
                HashMap::default();
            for &(row, pi_y) in &bra_by_h[hi_c] {
                let p_y = &self.t3_basis.particles[pi_y];
                let jp_tot = 0.5 * f64::from(p_y.j2);
                for pp in &p_y.peel {
                    y_peels
                        .entry((pp.spectator, pp.j))
                        .or_default()
                        .push((row, pp.p, pp.q, pp.weight, jp_tot));
                }
            }
            for ((r_c, jp_z), zsl) in &z_slices {
                let jr = cs.orbs[*r_c].j;
                let jp_zf = *jp_z as f64;
                // Contract `zsl(a<=b; jp_z)` with `x1(pa, m)` -> `u_mp(m, pb)` and `x2(a, b, jp_z; m<=n, jp_y)` -> `z_mn(jp_y, m<=n)`.
                let jpy_lo = jp_z.abs_diff(self.k);
                let jpy_hi = jp_z + self.k;
                for jp_y in jpy_lo..=jpy_hi {
                    let Some(y_list) = y_peels.get(&(*r_c, jp_y)) else {
                        continue;
                    };
                    let jp_yf = jp_y as f64;
                    let sw_ph = phase(jp_zf - jp_yf);
                    let mut u_mp: HashMap<(usize, usize), f64> = HashMap::default();
                    let mut z_mn: HashMap<(usize, usize), f64> = HashMap::default();
                    for (&(a, b), &zv) in zsl {
                        let p_legs = pair_legs(cs, a, b, *jp_z);
                        let np = pair_leg_count(a, b);
                        for &(pa, pb, wleg) in &p_legs[..np] {
                            let (jpa, jpb_o) = (cs.orbs[pa].j, cs.orbs[pb].j);
                            for &m in &cs.core_indices {
                                let Some(si) = self.s_idx.get(pa, m) else {
                                    continue;
                                };
                                let xv = x1[si];
                                if xv == 0.0 {
                                    continue;
                                }
                                let w = -zv
                                    * wleg
                                    * lift(jpa, cs.orbs[m].j, jpb_o, jp_zf, jp_yf, kf)
                                    * (hk * xv);
                                if w != 0.0 {
                                    *u_mp.entry((m, pb)).or_insert(0.0) += w;
                                }
                            }
                        }
                        for (im, &m) in cs.core_indices.iter().enumerate() {
                            for &n in &cs.core_indices[im..] {
                                if m == n && !jp_y.is_multiple_of(2) {
                                    continue;
                                }
                                if let Some(di) = self.d_idx.get(a, b, *jp_z, m, n, jp_y) {
                                    let xv = x2[di];
                                    if xv != 0.0 {
                                        *z_mn.entry((m, n)).or_insert(0.0) += zv * hk * xv;
                                    }
                                }
                            }
                        }
                    }
                    if u_mp.is_empty() && z_mn.is_empty() {
                        continue;
                    }
                    let mut v_pq: HashMap<(usize, usize), f64> = HashMap::default();
                    for &(row, p, q, wp, jp_tot) in y_list {
                        let fac = sw_ph * lift(jp_yf, jp_zf, jr, jp_tot, big_j, kf) / denom;
                        if fac == 0.0 {
                            continue;
                        }
                        let val = *v_pq.entry((p, q)).or_insert_with(|| {
                            let mut s = 0.0;
                            for (&(m, pb), &uv) in &u_mp {
                                s += uv * g_ovvv(h, jp_y, m, pb, p, q);
                            }
                            for (&(m, n), &zv) in &z_mn {
                                s += zv * h.ladders.oovv(jp_y, m, n, p, q);
                            }
                            s
                        });
                        if val != 0.0 {
                            out.push((row, wp * fac * val));
                        }
                    }
                }
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let batches: Vec<Vec<(usize, f64)>> =
            z3_by_h.par_iter().enumerate().map(run_hi_c).collect();
        #[cfg(target_arch = "wasm32")]
        let batches: Vec<Vec<(usize, f64)>> = z3_by_h.iter().enumerate().map(run_hi_c).collect();
        for batch in batches {
            for (row, delta) in batch {
                y3[row] += delta;
            }
        }
    }

    fn apply_dw_vvvv_t3_transpose(&self, y3: &[f64], x1_adj: &mut [f64], x2_adj: &mut [f64]) {
        if self.t3_basis.is_empty() || !self.shared.has_t3() {
            return;
        }
        let cs = self.shared.hbar.cs;
        let core_b = &self.shared.core_t3_basis;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let cache = self.shared.dw_vvvv_cache();

        let mut active_jp_par: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
        for (blk_idx, blk) in cache.blocks.iter().enumerate() {
            let par_ab = (par + blk.par_cd) % 2;
            let jpb_lo = blk.jp_c.abs_diff(self.k);
            let jpb_hi = blk.jp_c + self.k;
            for jp_b in jpb_lo..=jpb_hi {
                active_jp_par.entry((jp_b, par_ab)).or_default().push(blk_idx);
            }
        }
        struct VBarGroup {
            jp_b: usize,
            ab_pairs: Vec<(usize, usize)>,
            ab_map: HashMap<(usize, usize), usize>,
            blks: Vec<(usize, usize, Mat<f64>, bool)>, // (jp_c, blk_idx, v_bar, touched)
        }
        let mut groups: Vec<VBarGroup> = Vec::new();
        let mut grp_idx: HashMap<(usize, usize), usize> = HashMap::default();
        for ((jp_b, par_ab), blk_idxs) in active_jp_par {
            let ab_pairs = vv_pairs_for(cs, jp_b, par_ab);
            if ab_pairs.is_empty() {
                continue;
            }
            let n_ab = ab_pairs.len();
            let ab_map: HashMap<(usize, usize), usize> =
                ab_pairs.iter().enumerate().map(|(i, &p)| (p, i)).collect();
            let blks: Vec<_> = blk_idxs
                .into_iter()
                .map(|blk_idx| {
                    let blk = &cache.blocks[blk_idx];
                    (blk.jp_c, blk_idx, Mat::zeros(n_ab, blk.u_mat.ncols()), false)
                })
                .collect();
            grp_idx.insert((jp_b, par_ab), groups.len());
            groups.push(VBarGroup { jp_b, ab_pairs, ab_map, blks });
        }
        if groups.is_empty() {
            return;
        }
        for (row, st) in self.t3_basis.states.iter().enumerate() {
            let yv = y3[row];
            if yv == 0.0 {
                continue;
            }
            let p_b = &self.t3_basis.particles[st.p_idx];
            let jp_tot = 0.5 * f64::from(p_b.j2);
            let big_j = 0.5 * f64::from(core_b.holes[st.h_idx].j2);
            let denom = hk * hat(big_j);
            for pp in &p_b.peel {
                let par_ab = (cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2;
                let Some(&gi) = grp_idx.get(&(pp.j, par_ab)) else { continue };
                let grp = &mut groups[gi];
                let Some(&ab_i) = grp.ab_map.get(&(pp.p, pp.q)) else { continue };
                let jr = cs.orbs[pp.spectator].j;
                let jp_bf = pp.j as f64;
                let wy = yv * pp.weight / denom;
                for (jp_c, blk_idx, v_bar, touched) in &mut grp.blks {
                    let blk = &cache.blocks[*blk_idx];
                    let sl_i = blk.sl_flat[st.h_idx * blk.n_orbs + pp.spectator];
                    if sl_i == u32::MAX {
                        continue;
                    }
                    let fac = lift(jp_bf, *jp_c as f64, jr, jp_tot, big_j, kf);
                    if fac != 0.0 {
                        v_bar[(ab_i, sl_i as usize)] += wy * fac;
                        *touched = true;
                    }
                }
            }
        }
        for grp in groups {
            let jp_b = grp.jp_b;
            let jp_bf = jp_b as f64;
            let n_ab = grp.ab_pairs.len();
            for (jp_c, blk_idx, v_bar, touched) in grp.blks {
                if !touched {
                    continue;
                }
                let blk = &cache.blocks[blk_idx];
                let jp_cf = jp_c as f64;
                if !blk.mp_list.is_empty() {
                    let mut adj_c_u = Mat::zeros(n_ab, blk.mp_list.len());
                    crate::linalg::matmul_tr_b_add(&mut adj_c_u, 1.0, &v_bar, &blk.u_mat);
                    for (ab_i, &(a, b)) in grp.ab_pairs.iter().enumerate() {
                        let p_legs = pair_legs(cs, a, b, jp_b);
                        let np = pair_leg_count(a, b);
                        for &(pa, pb, wleg) in &p_legs[..np] {
                            let (jpa, jpb_o) = (cs.orbs[pa].j, cs.orbs[pb].j);
                            for &m in &cs.core_indices {
                                let Some(si) = self.s_idx.get(pa, m) else { continue };
                                let Some(&ur) = blk.mp_map.get(&(m, pb)) else { continue };
                                let av = adj_c_u[(ab_i, ur)];
                                if av != 0.0 {
                                    x1_adj[si] -= wleg
                                        * lift(jpa, cs.orbs[m].j, jpb_o, jp_bf, jp_cf, kf)
                                        * hk
                                        * av;
                                }
                            }
                        }
                    }
                }
                if !blk.mn_list.is_empty() {
                    let mut adj_c_z = Mat::zeros(n_ab, blk.mn_list.len());
                    crate::linalg::matmul_tr_b_add(&mut adj_c_z, 1.0, &v_bar, &blk.z_mat);
                    for (ab_i, &(a, b)) in grp.ab_pairs.iter().enumerate() {
                        for (zr, &(m, n)) in blk.mn_list.iter().enumerate() {
                            let av = adj_c_z[(ab_i, zr)];
                            if av != 0.0 {
                                if let Some(di) = self.d_idx.get(a, b, jp_b, m, n, jp_c) {
                                    x2_adj[di] += hk * av;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4.6 `(dW_{oooo}(X_1) + dW_{oooo}(X_2)) * T_3`
    // -----------------------------------------------------------------------

    pub(super) fn build_dw_oooo(&self, x1: &[f64], x2: &[f64]) -> HashMap<DwOoKey, f64> {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let active_h = &self.shared.active.active_core_ids;
        let max_jh =
            active_h.iter().map(|&i| (2.0 * cs.orbs[i].j).round() as usize).max().unwrap_or(0);
        let mut dw_oo = HashMap::default();
        for jh_b in 0..=max_jh {
            for (ii, &i) in active_h.iter().enumerate() {
                for &j in &active_h[ii..] {
                    if (i == j && !jh_b.is_multiple_of(2))
                        || !triangle(cs.orbs[i].j, cs.orbs[j].j, jh_b as f64)
                    {
                        continue;
                    }
                    let par_ij = (cs.orbs[i].l + cs.orbs[j].l) % 2;
                    let h_legs = pair_legs(cs, i, j, jh_b);
                    let nh = pair_leg_count(i, j);
                    let jhc_lo = jh_b.abs_diff(self.k);
                    let jhc_hi = (jh_b + self.k).min(max_jh);
                    for jh_c in jhc_lo..=jhc_hi {
                        for (ik, &k) in active_h.iter().enumerate() {
                            for &l in &active_h[ik..] {
                                if (k == l && !jh_c.is_multiple_of(2))
                                    || !triangle(cs.orbs[k].j, cs.orbs[l].j, jh_c as f64)
                                    || (par_ij + cs.orbs[k].l + cs.orbs[l].l) % 2 != par
                                {
                                    continue;
                                }
                                let mut s = 0.0;
                                // `X_1` term
                                for &(hi, hj, wh) in &h_legs[..nh] {
                                    let (jhi, jhj) = (cs.orbs[hi].j, cs.orbs[hj].j);
                                    for &e in &cs.virt_indices {
                                        let Some(si) = self.s_idx.get(e, hi) else {
                                            continue;
                                        };
                                        let xv = x1[si];
                                        if xv == 0.0 {
                                            continue;
                                        }
                                        let g = g_hhvo(h, jh_c, k, l, e, hj);
                                        if g != 0.0 {
                                            let je = cs.orbs[e].j;
                                            s -= wh
                                                * phase(jhi + je + kf)
                                                * lift(jhi, je, jhj, jh_b as f64, jh_c as f64, kf)
                                                * (hk * xv)
                                                * g;
                                        }
                                    }
                                }
                                // `X_2` term
                                let ph2 = phase(jh_b as f64 + jh_c as f64 - kf) * hk;
                                for (ie, &e) in cs.virt_indices.iter().enumerate() {
                                    for &f in &cs.virt_indices[ie..] {
                                        if e == f && !jh_c.is_multiple_of(2) {
                                            continue;
                                        }
                                        let Some(di) = self.d_idx.get(e, f, jh_c, i, j, jh_b)
                                        else {
                                            continue;
                                        };
                                        let xv = x2[di];
                                        if xv == 0.0 {
                                            continue;
                                        }
                                        let g = h.ladders.oovv(jh_c, k, l, e, f);
                                        if g != 0.0 {
                                            s += ph2 * g * xv;
                                        }
                                    }
                                }
                                if s != 0.0 {
                                    dw_oo.insert((jh_b, i, j, jh_c, k, l), s);
                                }
                            }
                        }
                    }
                }
            }
        }
        dw_oo
    }

    pub(super) fn build_dw_oooo_adjoint(
        &self,
        adj_dw_oo: &HashMap<DwOoKey, f64>,
        x1_adj: &mut [f64],
        x2_adj: &mut [f64],
    ) {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        for (&(jh_b, i, j, jh_c, k, l), &av) in adj_dw_oo {
            if av == 0.0 {
                continue;
            }
            let h_legs = pair_legs(cs, i, j, jh_b);
            let nh = pair_leg_count(i, j);
            for &(hi, hj, wh) in &h_legs[..nh] {
                let (jhi, jhj) = (cs.orbs[hi].j, cs.orbs[hj].j);
                for &e in &cs.virt_indices {
                    let Some(si) = self.s_idx.get(e, hi) else {
                        continue;
                    };
                    let g = g_hhvo(h, jh_c, k, l, e, hj);
                    if g != 0.0 {
                        let je = cs.orbs[e].j;
                        x1_adj[si] -= wh
                            * phase(jhi + je + kf)
                            * lift(jhi, je, jhj, jh_b as f64, jh_c as f64, kf)
                            * hk
                            * g
                            * av;
                    }
                }
            }
            let ph2 = phase(jh_b as f64 + jh_c as f64 - kf) * hk;
            for (ie, &e) in cs.virt_indices.iter().enumerate() {
                for &f in &cs.virt_indices[ie..] {
                    if e == f && !jh_c.is_multiple_of(2) {
                        continue;
                    }
                    let Some(di) = self.d_idx.get(e, f, jh_c, i, j, jh_b) else {
                        continue;
                    };
                    let g = h.ladders.oovv(jh_c, k, l, e, f);
                    if g != 0.0 {
                        x2_adj[di] += ph2 * g * av;
                    }
                }
            }
        }
    }

    fn apply_dw_oooo_t3_forward(&self, dw_oo: &HashMap<DwOoKey, f64>, y3: &mut [f64]) {
        if dw_oo.is_empty() || self.t3_basis.is_empty() || !self.shared.has_t3() {
            return;
        }
        self.apply_dw_oooo_with_z3_by_p(&self.shared.t3_by_p, dw_oo, y3);
    }

    pub(super) fn apply_dw_oooo_on_scalar_t3(
        &self,
        z3: &[f64],
        dw_oo: &HashMap<DwOoKey, f64>,
        y3: &mut [f64],
    ) {
        if dw_oo.is_empty() || self.t3_basis.is_empty() || z3.is_empty() {
            return;
        }
        let core_b = &self.shared.core_t3_basis;
        let mut z3_by_p: Vec<Vec<(usize, f64)>> = vec![Vec::new(); core_b.particles.len()];
        for (idx, st) in core_b.states.iter().enumerate() {
            if z3[idx] != 0.0 {
                z3_by_p[st.p_idx].push((st.h_idx, z3[idx]));
            }
        }
        self.apply_dw_oooo_with_z3_by_p(&z3_by_p, dw_oo, y3);
    }

    fn apply_dw_oooo_with_z3_by_p(
        &self,
        z3_by_p: &[Vec<(usize, f64)>],
        dw_oo: &HashMap<DwOoKey, f64>,
        y3: &mut [f64],
    ) {
        let cs = self.shared.hbar.cs;
        let core_b = &self.shared.core_t3_basis;
        let kf = self.k as f64;
        let hk = hat(kf);
        // Precompute the compact `(h_b_idx, h_c_idx, p_j2)` hole-sector matrix once.
        let mut active_hc: Vec<usize> = Vec::new();
        let mut seen_hc = vec![false; core_b.holes.len()];
        let mut active_pj2: Vec<i32> = Vec::new();
        for (p_idx, list) in z3_by_p.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let pj2 = self.t3_basis.particles[p_idx].j2;
            if !active_pj2.contains(&pj2) {
                active_pj2.push(pj2);
            }
            for &(hi_c, _) in list {
                if !seen_hc[hi_c] {
                    seen_hc[hi_c] = true;
                    active_hc.push(hi_c);
                }
            }
        }
        let mut m_oo: HashMap<(usize, usize, i32), f64> = HashMap::default();
        for (hb_idx, h_b) in self.t3_basis.holes.iter().enumerate() {
            let jh_tot = 0.5 * f64::from(h_b.j2);
            for &hc_idx in &active_hc {
                let h_c = &core_b.holes[hc_idx];
                let big_j = 0.5 * f64::from(h_c.j2);
                let denom = hk * hat(big_j);
                let mut pairs = Vec::new();
                for hh_b in &h_b.peel {
                    let jhb = cs.orbs[hh_b.spectator].j;
                    for hh_c in &h_c.peel {
                        if hh_b.spectator != hh_c.spectator {
                            continue;
                        }
                        if let Some(&w) =
                            dw_oo.get(&(hh_b.j, hh_b.p, hh_b.q, hh_c.j, hh_c.p, hh_c.q))
                        {
                            pairs.push((
                                hh_b.j as f64,
                                hh_c.j as f64,
                                jhb,
                                hh_b.weight * hh_c.weight * w / denom,
                            ));
                        }
                    }
                }
                if pairs.is_empty() {
                    continue;
                }
                for &pj2 in &active_pj2 {
                    if pj2 != h_c.j2 {
                        continue;
                    }
                    let jp_tot = 0.5 * f64::from(pj2);
                    if !triangle(jp_tot, jh_tot, kf) {
                        continue;
                    }
                    let h_sign = -phase(jp_tot + jh_tot - kf);
                    let mut s = 0.0;
                    for &(jhb, jhc, j_spec, wt) in &pairs {
                        s += wt * h_sign * lift(jhb, jhc, j_spec, jh_tot, big_j, kf);
                    }
                    if s != 0.0 {
                        m_oo.insert((hb_idx, hc_idx, pj2), s);
                    }
                }
            }
        }
        if m_oo.is_empty() {
            return;
        }
        let eval_row = |st: &super::basis::CoreT3State| -> f64 {
            let pj2 = self.t3_basis.particles[st.p_idx].j2;
            let mut acc = 0.0;
            for &(hi_c, tv) in &z3_by_p[st.p_idx] {
                if let Some(&mv) = m_oo.get(&(st.h_idx, hi_c, pj2)) {
                    acc += tv * mv;
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(y3.par_iter_mut()).for_each(|(st, dst)| {
            *dst += eval_row(st);
        });
        #[cfg(target_arch = "wasm32")]
        for (st, dst) in self.t3_basis.states.iter().zip(y3.iter_mut()) {
            *dst += eval_row(st);
        }
    }

    fn apply_dw_oooo_t3_transpose(&self, y3: &[f64]) -> HashMap<DwOoKey, f64> {
        let cs = self.shared.hbar.cs;
        let core_b = &self.shared.core_t3_basis;
        let kf = self.k as f64;
        let hk = hat(kf);
        let accum_one =
            |adj: &mut HashMap<DwOoKey, f64>, row: usize, st: &super::basis::CoreT3State| {
                let yv = y3[row];
                if yv == 0.0 {
                    return;
                }
                let p_b = &self.t3_basis.particles[st.p_idx];
                let h_b = &self.t3_basis.holes[st.h_idx];
                let jp_tot = 0.5 * f64::from(p_b.j2);
                let jh_tot = 0.5 * f64::from(h_b.j2);
                let h_sign = -phase(jp_tot + jh_tot - kf);
                for &(hi_c, tv) in &self.shared.t3_by_p[st.p_idx] {
                    let h_c = &core_b.holes[hi_c];
                    let big_j = 0.5 * f64::from(h_c.j2);
                    let denom = hk * hat(big_j);
                    for hh_b in &h_b.peel {
                        let jhb = cs.orbs[hh_b.spectator].j;
                        for hh_c in &h_c.peel {
                            if hh_b.spectator != hh_c.spectator {
                                continue;
                            }
                            if !triangle(hh_b.j as f64, hh_c.j as f64, kf) {
                                continue;
                            }
                            let c = tv
                                * hh_b.weight
                                * hh_c.weight
                                * h_sign
                                * lift(hh_b.j as f64, hh_c.j as f64, jhb, jh_tot, big_j, kf)
                                / denom;
                            if c != 0.0 {
                                *adj.entry((hh_b.j, hh_b.p, hh_b.q, hh_c.j, hh_c.p, hh_c.q))
                                    .or_insert(0.0) += c * yv;
                            }
                        }
                    }
                }
            };
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.t3_basis
                .states
                .par_iter()
                .enumerate()
                .fold(HashMap::default, |mut m, (row, st)| {
                    accum_one(&mut m, row, st);
                    m
                })
                .reduce(HashMap::default, |mut a, b| {
                    for (k, v) in b {
                        *a.entry(k).or_insert(0.0) += v;
                    }
                    a
                })
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut adj = HashMap::default();
            for (row, st) in self.t3_basis.states.iter().enumerate() {
                accum_one(&mut adj, row, st);
            }
            adj
        }
    }

    // -----------------------------------------------------------------------
    // 4.7 `(dW_{ph}(X_1) + dW_{ph}(X_2)) * T_3`
    // -----------------------------------------------------------------------

    pub(super) fn build_dw_ph_by_rbrc(
        &self,
        x1: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
        rbrc_list: &[(usize, usize)],
        rbrc_index: &[Vec<u16>],
    ) -> Vec<Mat<f64>> {
        self.build_dw_ph_by_rbrc_filtered(x1, x2_ph, rbrc_list, rbrc_index, None, None)
    }

    /// Tautologically filtered variant of [`Self::build_dw_ph_by_rbrc`] skipping `(d, m)` rows
    /// where `keep_dm[m_pos * nv + d_pos] == false` and `(a, k)` columns where
    /// `keep_ak[k_pos * nv + a_pos] == false`.
    pub(super) fn build_dw_ph_by_rbrc_filtered(
        &self,
        x1: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
        rbrc_list: &[(usize, usize)],
        rbrc_index: &[Vec<u16>],
        keep_dm: Option<&[bool]>,
        keep_ak: Option<&[bool]>,
    ) -> Vec<Mat<f64>> {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let dim = nv * nc;
        let n_rbrc = rbrc_list.len();
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

        // Pre-group nonzero `x1` by `k_pos` (Stage A) and `a_pos` (Stage B).
        let mut x1_by_k: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nc];
        let mut x1_by_a: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nv];
        for (si, s) in self.sd.basis.singles.iter().enumerate() {
            let xv = x1[si];
            if xv != 0.0 {
                x1_by_k[h.pos[s.i]].push((s.a, xv));
                x1_by_a[h.pos[s.a]].push((s.i, xv));
            }
        }
        let mut ak_jobs: Vec<(usize, usize)> = Vec::new();
        for k_pos in 0..nc {
            let has_a = !x1_by_k[k_pos].is_empty();
            for a_pos in 0..nv {
                if keep_ak.is_some_and(|m| !m[k_pos * nv + a_pos]) {
                    continue;
                }
                if has_a || !x1_by_a[a_pos].is_empty() {
                    ak_jobs.push((k_pos, a_pos));
                }
            }
        }
        let run_ak = |c9_cache: &mut FastU64F64Cache,
                      &(k_pos, a_pos): &(usize, usize)|
         -> Option<(usize, Vec<f64>)> {
            let k_orb = cs.core_indices[k_pos];
            let a = cs.virt_indices[a_pos];
            let (ja, jk) = (cs.orbs[a].j, cs.orbs[k_orb].j);
            let (ja2, jk2) = (j2_of(a), j2_of(k_orb));
            let (la, lk) = (cs.orbs[a].l, cs.orbs[k_orb].l);
            let rb_lo = (ja - jk).abs().round() as usize;
            let rb_hi = (ja + jk).round() as usize;
            let x1k = &x1_by_k[k_pos];
            let x1a = &x1_by_a[a_pos];
            let mut col_buf = vec![0.0_f64; n_rbrc * dim];
            let mut any = false;
            for (m_pos, &m) in cs.core_indices.iter().enumerate() {
                let jm = cs.orbs[m].j;
                let jm2 = j2_of(m);
                let l_amk = la + lk + cs.orbs[m].l;
                let j_a_lo = (ja - jm).abs().round() as usize;
                let j_a_hi = (ja + jm).round() as usize;
                let dm_m_base = m_pos * nv;
                for (d_pos, &d) in cs.virt_indices.iter().enumerate() {
                    let dm_flat = dm_m_base + d_pos;
                    if keep_dm.is_some_and(|m| !m[dm_flat]) || (l_amk + cs.orbs[d].l) % 2 != par {
                        continue;
                    }
                    let jd = cs.orbs[d].j;
                    let jd2 = j2_of(d);
                    let rc_lo0 = (jd - jm).abs().round() as usize;
                    let rc_hi0 = (jd + jm).round() as usize;

                    // Stage A: `X_1 (V_{ovvv})`
                    if !x1k.is_empty() {
                        let jkd_lo0 = (jk - jd).abs().round() as usize;
                        let jkd_hi0 = (jk + jd).round() as usize;
                        for j in j_a_lo..=j_a_hi {
                            let jkd_lo = jkd_lo0.max(j.abs_diff(self.k));
                            let jkd_hi = jkd_hi0.min(j + self.k);
                            if jkd_lo > jkd_hi {
                                continue;
                            }
                            let ph_j = -phase(ja + jm - j as f64);
                            for jkd in jkd_lo..=jkd_hi {
                                let mut mv = 0.0;
                                for &(e, xv) in x1k {
                                    if e == d && !j.is_multiple_of(2) {
                                        continue;
                                    }
                                    let je = cs.orbs[e].j;
                                    if !triangle(je, jd, j as f64) {
                                        continue;
                                    }
                                    let g = ph_j * g_ovvv(h, j, m, a, e, d) / pair_norm(e, d);
                                    if g != 0.0 {
                                        mv -= g
                                            * hk
                                            * xv
                                            * lift(je, jk, jd, j as f64, jkd as f64, kf);
                                    }
                                }
                                if mv == 0.0 {
                                    continue;
                                }
                                let base = mv * hat(j as f64) * hat(jkd as f64);
                                for rb in rb_lo..=rb_hi {
                                    let h_rb = base * hat(rb as f64);
                                    let rc_lo = rc_lo0.max(rb.abs_diff(self.k));
                                    let rc_hi = rc_hi0.min(rb + self.k);
                                    for rc in rc_lo..=rc_hi {
                                        let rbrc_id = rbrc_index[rb][rc];
                                        if rbrc_id == u16::MAX {
                                            continue;
                                        }
                                        let key = u64::from_ne_bytes([
                                            ja2, jm2, j as u8, jk2, jd2, jkd as u8, rb as u8,
                                            rc as u8,
                                        ]);
                                        let w9 = c9_cache.get_or_insert_with(key, || {
                                            wigner9j(
                                                ja, jm, j as f64, jk, jd, jkd as f64, rb as f64,
                                                rc as f64, kf,
                                            )
                                        });
                                        if w9 != 0.0 {
                                            col_buf[rbrc_id as usize * dim + dm_flat] += h_rb
                                                * phase(jm + jd + rc as f64)
                                                * hat(rc as f64)
                                                * w9;
                                            any = true;
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Stage B: `X_1 (V_{hhvo})`
                    if !x1a.is_empty() {
                        let j_b_lo = (jk - jd).abs().round() as usize;
                        let j_b_hi = (jk + jd).round() as usize;
                        for j in j_b_lo..=j_b_hi {
                            let jam_lo = j_a_lo.max(j.abs_diff(self.k));
                            let jam_hi = j_a_hi.min(j + self.k);
                            if jam_lo > jam_hi {
                                continue;
                            }
                            let ph_j = -phase(jk + jd - j as f64);
                            for jam in jam_lo..=jam_hi {
                                let mut mv = 0.0;
                                for &(l, xv) in x1a {
                                    if m == l && !j.is_multiple_of(2) {
                                        continue;
                                    }
                                    let jl = cs.orbs[l].j;
                                    if !triangle(jm, jl, j as f64) {
                                        continue;
                                    }
                                    let g = ph_j * g_hhvo(h, j, l, m, d, k_orb) / pair_norm(l, m);
                                    if g != 0.0 {
                                        mv += g
                                            * hk
                                            * xv
                                            * lift(ja, jl, jm, jam as f64, j as f64, kf);
                                    }
                                }
                                if mv == 0.0 {
                                    continue;
                                }
                                let base = mv * hat(jam as f64) * hat(j as f64);
                                for rb in rb_lo..=rb_hi {
                                    let h_rb = base * hat(rb as f64);
                                    let rc_lo = rc_lo0.max(rb.abs_diff(self.k));
                                    let rc_hi = rc_hi0.min(rb + self.k);
                                    for rc in rc_lo..=rc_hi {
                                        let rbrc_id = rbrc_index[rb][rc];
                                        if rbrc_id == u16::MAX {
                                            continue;
                                        }
                                        let key = u64::from_ne_bytes([
                                            ja2, jm2, jam as u8, jk2, jd2, j as u8, rb as u8,
                                            rc as u8,
                                        ]);
                                        let w9 = c9_cache.get_or_insert_with(key, || {
                                            wigner9j(
                                                ja, jm, jam as f64, jk, jd, j as f64, rb as f64,
                                                rc as f64, kf,
                                            )
                                        });
                                        if w9 != 0.0 {
                                            col_buf[rbrc_id as usize * dim + dm_flat] += h_rb
                                                * phase(jm + jd + rc as f64)
                                                * hat(rc as f64)
                                                * w9;
                                            any = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            any.then_some((k_pos * nv + a_pos, col_buf))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let cols: Vec<(usize, Vec<f64>)> =
            ak_jobs.par_iter().map_init(FastU64F64Cache::new, run_ak).flatten().collect();
        #[cfg(target_arch = "wasm32")]
        let cols: Vec<(usize, Vec<f64>)> = {
            let mut c9 = FastU64F64Cache::new();
            ak_jobs.iter().filter_map(|job| run_ak(&mut c9, job)).collect()
        };
        let mut mats: Vec<Mat<f64>> = (0..n_rbrc).map(|_| Mat::zeros(dim, dim)).collect();
        for (ak_flat, col_buf) in cols {
            for (rbrc_id, mat) in mats.iter_mut().enumerate() {
                let slice = &col_buf[rbrc_id * dim..(rbrc_id + 1) * dim];
                for (dm_flat, &v) in slice.iter().enumerate() {
                    if v != 0.0 {
                        mat[(dm_flat, ak_flat)] = v;
                    }
                }
            }
        }

        // Stage C: `X_2 (V_{oovv})` via parallel per-`(rc, par_en)` GEMMs with cached `vp_oovv_ph`.
        let vp_cache = self.shared.vp_oovv_ph();
        struct PhStageCGrp {
            rak_map: HashMap<(usize, usize, usize), usize>,
            rak_list: Vec<(usize, usize, usize)>,
            entries: Vec<(usize, usize, f64)>,
        }
        let mut c_groups: HashMap<(usize, usize), PhStageCGrp> = HashMap::default();
        for (&(rc, rb, a, k, e, n), &xph) in x2_ph {
            if xph == 0.0 || keep_ak.is_some_and(|m| !m[h.pos[k] * nv + h.pos[a]]) {
                continue;
            }
            let par_en = (cs.orbs[e].l + cs.orbs[n].l) % 2;
            let Some(vblk) = vp_cache.get(&(rc, par_en)) else { continue };
            let Some(&en_i) = vblk.en_map.get(&(e, n)) else { continue };
            let grp = c_groups.entry((rc, par_en)).or_insert_with(|| PhStageCGrp {
                rak_map: HashMap::default(),
                rak_list: Vec::new(),
                entries: Vec::new(),
            });
            let r_i = *grp.rak_map.entry((rb, a, k)).or_insert_with(|| {
                let i = grp.rak_list.len();
                grp.rak_list.push((rb, a, k));
                i
            });
            grp.entries.push((r_i, en_i, xph));
        }
        let run_c = |((rc, par_en), grp): ((usize, usize), PhStageCGrp)| {
            let vblk = &vp_cache[&(rc, par_en)];
            let mut x_mat = Mat::zeros(grp.rak_list.len(), vblk.en_list.len());
            for (r_i, en_i, v) in grp.entries {
                x_mat[(r_i, en_i)] += v;
            }
            let prod = crate::linalg::matmul(&x_mat, &vblk.vp_mat);
            let mut out = Vec::new();
            for (r_i, &(rb, a, k)) in grp.rak_list.iter().enumerate() {
                if rb >= rbrc_index.len() || rc >= rbrc_index[rb].len() {
                    continue;
                }
                let rbrc_id = rbrc_index[rb][rc];
                if rbrc_id == u16::MAX {
                    continue;
                }
                let ak_flat = h.pos[k] * nv + h.pos[a];
                for (dm_i, &(d, m)) in vblk.en_list.iter().enumerate() {
                    let dm_flat = h.pos[m] * nv + h.pos[d];
                    if keep_dm.is_some_and(|km| !km[dm_flat]) {
                        continue;
                    }
                    let pv = prod[(r_i, dm_i)];
                    if pv != 0.0 {
                        out.push((rbrc_id as usize, dm_flat, ak_flat, hk * pv));
                    }
                }
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let c_scatters: Vec<_> = c_groups.into_par_iter().flat_map(run_c).collect();
        #[cfg(target_arch = "wasm32")]
        let c_scatters: Vec<_> = c_groups.into_iter().flat_map(run_c).collect();
        for (rbrc_id, dm_flat, ak_flat, val) in c_scatters {
            mats[rbrc_id][(dm_flat, ak_flat)] += val;
        }
        mats
    }

    pub(super) fn build_dw_ph(
        &self,
        x1: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
    ) -> HashMap<DwPhKey, f64> {
        self.build_dw_ph_filtered(x1, x2_ph, None, None)
    }

    /// Exact active-orbital-filtered variant of [`Self::build_dw_ph`]: filters only external
    /// `(a, k_orb)` and `(d, m)` endpoints (internal contractions remain unrestricted).
    pub(super) fn build_dw_ph_filtered(
        &self,
        x1: &[f64],
        x2_ph: &HashMap<PhKey, f64>,
        keep_v: Option<&[bool]>,
        keep_c: Option<&[bool]>,
    ) -> HashMap<DwPhKey, f64> {
        let h = &self.shared.hbar;
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let max_v = cs.virt_indices.iter().map(|&v| cs.orbs[v].j).fold(0.0_f64, f64::max);
        let max_c = cs.core_indices.iter().map(|&c| cs.orbs[c].j).fold(0.0_f64, f64::max);
        let max_ph_j = (max_v + max_c).round() as usize;
        let mut rbrc_list = Vec::new();
        let mut rbrc_index = vec![vec![u16::MAX; max_ph_j + 1]; max_ph_j + 1];
        for rb in 0..=max_ph_j {
            for rc in 0..=max_ph_j {
                if rb.abs_diff(rc) <= self.k && rb + rc >= self.k {
                    rbrc_index[rb][rc] = rbrc_list.len() as u16;
                    rbrc_list.push((rb, rc));
                }
            }
        }
        let owned_mask = match (keep_v, keep_c) {
            (None, None) => None,
            _ => {
                let mut m = vec![false; nc * nv];
                for (c_pos, &c_orb) in cs.core_indices.iter().enumerate() {
                    if keep_c.is_some_and(|kc| !kc[c_orb]) {
                        continue;
                    }
                    let base = c_pos * nv;
                    for (v_pos, &v_orb) in cs.virt_indices.iter().enumerate() {
                        if keep_v.is_none_or(|kv| kv[v_orb]) {
                            m[base + v_pos] = true;
                        }
                    }
                }
                Some(m)
            }
        };
        let mask_ref = owned_mask.as_deref();
        let mats = self.build_dw_ph_by_rbrc_filtered(
            x1,
            x2_ph,
            &rbrc_list,
            &rbrc_index,
            mask_ref,
            mask_ref,
        );
        let mut dw_ph = HashMap::default();
        for (&(rb, rc), mat) in rbrc_list.iter().zip(&mats) {
            for (k_pos, &k_orb) in cs.core_indices.iter().enumerate() {
                if keep_c.is_some_and(|kc| !kc[k_orb]) {
                    continue;
                }
                for (a_pos, &a) in cs.virt_indices.iter().enumerate() {
                    if keep_v.is_some_and(|kv| !kv[a]) {
                        continue;
                    }
                    let ak_flat = k_pos * nv + a_pos;
                    for (m_pos, &m) in cs.core_indices.iter().enumerate() {
                        if keep_c.is_some_and(|kc| !kc[m]) {
                            continue;
                        }
                        for (d_pos, &d) in cs.virt_indices.iter().enumerate() {
                            if keep_v.is_some_and(|kv| !kv[d]) {
                                continue;
                            }
                            let v = mat[(m_pos * nv + d_pos, ak_flat)];
                            if v != 0.0 {
                                dw_ph.insert((rb, a, k_orb, rc, d, m), v);
                            }
                        }
                    }
                }
            }
        }
        dw_ph
    }

    pub(super) fn build_dw_ph_adjoint_from_mats(
        &self,
        adj_dw_mats: &[Option<Mat<f64>>],
        rbrc_list: &[(usize, usize)],
        rbrc_index: &[Vec<u16>],
        x1_adj: &mut [f64],
        adj_x2_ph: &mut HashMap<PhKey, f64>,
    ) {
        if adj_dw_mats.iter().all(Option::is_none) {
            return;
        }
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let par = usize::from(self.parity);
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

        // Stage A^T & B^T -> `x1_adj` (parallel over nonzero `(k_pos, a_pos)`).
        let mut singles_by_k: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nc];
        let mut singles_by_a: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nv];
        for (si, s) in self.sd.basis.singles.iter().enumerate() {
            singles_by_k[h.pos[s.i]].push((si, s.a));
            singles_by_a[h.pos[s.a]].push((si, s.i));
        }
        let mut ak_jobs: Vec<(usize, usize)> = Vec::new();
        for k_pos in 0..nc {
            let has_a = !singles_by_k[k_pos].is_empty();
            for a_pos in 0..nv {
                if has_a || !singles_by_a[a_pos].is_empty() {
                    ak_jobs.push((k_pos, a_pos));
                }
            }
        }
        let n_x1 = x1_adj.len();
        let run_ak = |(x1_loc, c9_cache): &mut (Vec<f64>, FastU64F64Cache),
                      &(k_pos, a_pos): &(usize, usize)| {
            let k_orb = cs.core_indices[k_pos];
            let a = cs.virt_indices[a_pos];
            let (ja, jk) = (cs.orbs[a].j, cs.orbs[k_orb].j);
            let (ja2, jk2) = (j2_of(a), j2_of(k_orb));
            let (la, lk) = (cs.orbs[a].l, cs.orbs[k_orb].l);
            let rb_lo = (ja - jk).abs().round() as usize;
            let rb_hi = (ja + jk).round() as usize;
            let ak_flat = k_pos * nv + a_pos;
            let s1k = &singles_by_k[k_pos];
            let s1a = &singles_by_a[a_pos];
            let mut active_rbrc: Vec<(usize, usize, f64)> = Vec::new();
            for (m_pos, &m) in cs.core_indices.iter().enumerate() {
                let jm = cs.orbs[m].j;
                let jm2 = j2_of(m);
                let l_amk = la + lk + cs.orbs[m].l;
                let j_a_lo = (ja - jm).abs().round() as usize;
                let j_a_hi = (ja + jm).round() as usize;
                let dm_m_base = m_pos * nv;
                for (d_pos, &d) in cs.virt_indices.iter().enumerate() {
                    if (l_amk + cs.orbs[d].l) % 2 != par {
                        continue;
                    }
                    let jd = cs.orbs[d].j;
                    let jd2 = j2_of(d);
                    let dm_flat = dm_m_base + d_pos;
                    let rc_lo0 = (jd - jm).abs().round() as usize;
                    let rc_hi0 = (jd + jm).round() as usize;
                    active_rbrc.clear();
                    for rb in rb_lo..=rb_hi {
                        if rb >= rbrc_index.len() {
                            break;
                        }
                        let rc_lo = rc_lo0.max(rb.abs_diff(self.k));
                        let rc_hi =
                            rc_hi0.min(rb + self.k).min(rbrc_index[rb].len().saturating_sub(1));
                        for rc in rc_lo..=rc_hi {
                            let rbrc_id = rbrc_index[rb][rc];
                            if rbrc_id == u16::MAX {
                                continue;
                            }
                            if let Some(mat) = &adj_dw_mats[rbrc_id as usize] {
                                let av = mat[(dm_flat, ak_flat)];
                                if av != 0.0 {
                                    active_rbrc.push((
                                        rb,
                                        rc,
                                        av * phase(jm + jd + rc as f64)
                                            * hat(rb as f64)
                                            * hat(rc as f64),
                                    ));
                                }
                            }
                        }
                    }
                    if active_rbrc.is_empty() {
                        continue;
                    }

                    // Stage A^T: `adj_dw_ph -> adj_m_ovvv -> x1_loc`
                    if !s1k.is_empty() {
                        let jkd_lo0 = (jk - jd).abs().round() as usize;
                        let jkd_hi0 = (jk + jd).round() as usize;
                        for j in j_a_lo..=j_a_hi {
                            let jkd_lo = jkd_lo0.max(j.abs_diff(self.k));
                            let jkd_hi = jkd_hi0.min(j + self.k);
                            if jkd_lo > jkd_hi {
                                continue;
                            }
                            let jf = j as f64;
                            let hj = hat(jf);
                            let ph_am = -phase(ja + jm - jf);
                            for jkd in jkd_lo..=jkd_hi {
                                let jkdf = jkd as f64;
                                let hj_jkd = hj * hat(jkdf);
                                let mut amv = 0.0;
                                for &(rb, rc, base) in &active_rbrc {
                                    let key = u64::from_ne_bytes([
                                        ja2, jm2, j as u8, jk2, jd2, jkd as u8, rb as u8, rc as u8,
                                    ]);
                                    let w9 = c9_cache.get_or_insert_with(key, || {
                                        wigner9j(ja, jm, jf, jk, jd, jkdf, rb as f64, rc as f64, kf)
                                    });
                                    if w9 != 0.0 {
                                        amv += base * hj_jkd * w9;
                                    }
                                }
                                if amv == 0.0 {
                                    continue;
                                }
                                for &(si, e) in s1k {
                                    if e == d && !j.is_multiple_of(2) {
                                        continue;
                                    }
                                    let je = cs.orbs[e].j;
                                    if !triangle(je, jd, jf) {
                                        continue;
                                    }
                                    let g = ph_am * g_ovvv(h, j, m, a, e, d) / pair_norm(e, d);
                                    if g != 0.0 {
                                        x1_loc[si] -= g * lift(je, jk, jd, jf, jkdf, kf) * hk * amv;
                                    }
                                }
                            }
                        }
                    }

                    // Stage B^T: `adj_dw_ph -> adj_m_hhvo -> x1_loc`
                    if !s1a.is_empty() {
                        let j_b_lo = (jk - jd).abs().round() as usize;
                        let j_b_hi = (jk + jd).round() as usize;
                        for j in j_b_lo..=j_b_hi {
                            let jam_lo = j_a_lo.max(j.abs_diff(self.k));
                            let jam_hi = j_a_hi.min(j + self.k);
                            if jam_lo > jam_hi {
                                continue;
                            }
                            let jf = j as f64;
                            let hj = hat(jf);
                            let ph_kd = -phase(jk + jd - jf);
                            for jam in jam_lo..=jam_hi {
                                let jamf = jam as f64;
                                let hjam_j = hat(jamf) * hj;
                                let mut amv = 0.0;
                                for &(rb, rc, base) in &active_rbrc {
                                    let key = u64::from_ne_bytes([
                                        ja2, jm2, jam as u8, jk2, jd2, j as u8, rb as u8, rc as u8,
                                    ]);
                                    let w9 = c9_cache.get_or_insert_with(key, || {
                                        wigner9j(ja, jm, jamf, jk, jd, jf, rb as f64, rc as f64, kf)
                                    });
                                    if w9 != 0.0 {
                                        amv += base * hjam_j * w9;
                                    }
                                }
                                if amv == 0.0 {
                                    continue;
                                }
                                for &(si, l) in s1a {
                                    if m == l && !j.is_multiple_of(2) {
                                        continue;
                                    }
                                    let jl = cs.orbs[l].j;
                                    if !triangle(jm, jl, jf) {
                                        continue;
                                    }
                                    let g = ph_kd * g_hhvo(h, j, l, m, d, k_orb) / pair_norm(l, m);
                                    if g != 0.0 {
                                        x1_loc[si] += g * lift(ja, jl, jm, jamf, jf, kf) * hk * amv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let x1_add = ak_jobs
            .par_iter()
            .fold(
                || (vec![0.0_f64; n_x1], FastU64F64Cache::new()),
                |mut st, job| {
                    run_ak(&mut st, job);
                    st
                },
            )
            .map(|(v, _)| v)
            .reduce(
                || vec![0.0_f64; n_x1],
                |mut a, b| {
                    for (d, s) in a.iter_mut().zip(b) {
                        *d += s;
                    }
                    a
                },
            );
        #[cfg(target_arch = "wasm32")]
        let x1_add = {
            let mut st = (vec![0.0_f64; n_x1], FastU64F64Cache::new());
            for job in &ak_jobs {
                run_ak(&mut st, job);
            }
            st.0
        };
        for (d, s) in x1_adj.iter_mut().zip(x1_add) {
            *d += s;
        }

        // Stage C^T GEMM per `(rb, rc)` -> `adj_x2_ph` (parallel).
        let vp_cache = self.shared.vp_oovv_ph();
        let run_ct = |(rbrc_id, &(rb, rc)): (usize, &(usize, usize))| -> Vec<(PhKey, f64)> {
            let mut out = Vec::new();
            let Some(mat) = &adj_dw_mats[rbrc_id] else {
                return out;
            };
            for par_dm in 0..=1 {
                let Some(vblk) = vp_cache.get(&(rc, par_dm)) else {
                    continue;
                };
                let n_en = vblk.en_list.len();
                if n_en == 0 {
                    continue;
                }
                let dm_flats: Vec<usize> =
                    vblk.en_list.iter().map(|&(d, m)| h.pos[m] * nv + h.pos[d]).collect();
                let mut nz_ak: Vec<(usize, usize, usize)> = Vec::new();
                for (k_pos, &k_orb) in cs.core_indices.iter().enumerate() {
                    let lk = cs.orbs[k_orb].l;
                    for (a_pos, &a) in cs.virt_indices.iter().enumerate() {
                        if (cs.orbs[a].l + lk + par_dm) % 2 != par {
                            continue;
                        }
                        let ak_flat = k_pos * nv + a_pos;
                        if dm_flats.iter().any(|&dm_flat| mat[(dm_flat, ak_flat)] != 0.0) {
                            nz_ak.push((ak_flat, a, k_orb));
                        }
                    }
                }
                if nz_ak.is_empty() {
                    continue;
                }
                let mut a_mat = Mat::zeros(nz_ak.len(), n_en);
                for (r_i, &(ak_flat, _, _)) in nz_ak.iter().enumerate() {
                    for (dm_i, &dm_flat) in dm_flats.iter().enumerate() {
                        a_mat[(r_i, dm_i)] = mat[(dm_flat, ak_flat)];
                    }
                }
                let mut prod = Mat::zeros(nz_ak.len(), n_en);
                crate::linalg::matmul_tr_b_add(&mut prod, hk, &a_mat, &vblk.vp_mat);
                for (r_i, &(_, a, k_orb)) in nz_ak.iter().enumerate() {
                    for (en_i, &(e, n)) in vblk.en_list.iter().enumerate() {
                        let v = prod[(r_i, en_i)];
                        if v.abs() >= 1e-18 {
                            out.push(((rc, rb, a, k_orb, e, n), v));
                        }
                    }
                }
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let ct_batches: Vec<Vec<(PhKey, f64)>> =
            rbrc_list.par_iter().enumerate().map(run_ct).collect();
        #[cfg(target_arch = "wasm32")]
        let ct_batches: Vec<Vec<(PhKey, f64)>> = rbrc_list.iter().enumerate().map(run_ct).collect();
        for batch in ct_batches {
            for (key, v) in batch {
                *adj_x2_ph.entry(key).or_insert(0.0) += v;
            }
        }
    }

    pub(super) fn build_dw_ph_adjoint(
        &self,
        adj_dw_ph: &HashMap<DwPhKey, f64>,
        x1_adj: &mut [f64],
        adj_x2_ph: &mut HashMap<PhKey, f64>,
    ) {
        if adj_dw_ph.is_empty() {
            return;
        }
        let h = &self.shared.hbar;
        let cs = h.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;

        // Inverted Stage A^T / B^T: contract `adj_dw_ph` with `wigner9j` first (with `u64` cache).
        let mut adj_m_ovvv: HashMap<(usize, usize, usize, usize, usize, usize), f64> =
            HashMap::default();
        let mut adj_m_hhvo: HashMap<(usize, usize, usize, usize, usize, usize), f64> =
            HashMap::default();
        let mut c9_cache = FastU64F64Cache::new();

        // Stage C^T groups per `(rc, par_en)`.
        struct PhStageCtGrp {
            rak_map: HashMap<(usize, usize, usize), usize>,
            rak_list: Vec<(usize, usize, usize)>,
            entries: Vec<(usize, usize, f64)>,
        }
        let vp_cache = self.shared.vp_oovv_ph();
        let mut ct_groups: HashMap<(usize, usize), PhStageCtGrp> = HashMap::default();

        for (&(rb, a, k, rc, d, m), &av) in adj_dw_ph {
            if av == 0.0 {
                continue;
            }
            let (ja, jk, jd, jm) = (cs.orbs[a].j, cs.orbs[k].j, cs.orbs[d].j, cs.orbs[m].j);
            let (ja2, jm2, jk2, jd2) = (j2_of(a), j2_of(m), j2_of(k), j2_of(d));
            let base = av * phase(jm + jd + rc as f64) * hat(rb as f64) * hat(rc as f64);

            // Stage A^T accumulation
            let j_lo = (ja - jm).abs().round() as usize;
            let j_hi = (ja + jm).round() as usize;
            let jkd_lo0 = (jk - jd).abs().round() as usize;
            let jkd_hi0 = (jk + jd).round() as usize;
            for j in j_lo..=j_hi {
                let h_j = base * hat(j as f64);
                let jkd_lo = jkd_lo0.max(j.abs_diff(self.k));
                let jkd_hi = jkd_hi0.min(j + self.k);
                for jkd in jkd_lo..=jkd_hi {
                    let key = u64::from_ne_bytes([
                        ja2, jm2, j as u8, jk2, jd2, jkd as u8, rb as u8, rc as u8,
                    ]);
                    let w9 = c9_cache.get_or_insert_with(key, || {
                        wigner9j(ja, jm, j as f64, jk, jd, jkd as f64, rb as f64, rc as f64, kf)
                    });
                    if w9 != 0.0 {
                        *adj_m_ovvv.entry((j, jkd, a, m, k, d)).or_insert(0.0) +=
                            h_j * hat(jkd as f64) * w9;
                    }
                }
            }

            // Stage B^T accumulation
            let jam_lo = j_lo;
            let jam_hi = j_hi;
            let j_lo0 = jkd_lo0;
            let j_hi0 = jkd_hi0;
            for jam in jam_lo..=jam_hi {
                let h_jam = base * hat(jam as f64);
                let j_lo_b = j_lo0.max(jam.abs_diff(self.k));
                let j_hi_b = j_hi0.min(jam + self.k);
                for j in j_lo_b..=j_hi_b {
                    let key = u64::from_ne_bytes([
                        ja2, jm2, jam as u8, jk2, jd2, j as u8, rb as u8, rc as u8,
                    ]);
                    let w9 = c9_cache.get_or_insert_with(key, || {
                        wigner9j(ja, jm, jam as f64, jk, jd, j as f64, rb as f64, rc as f64, kf)
                    });
                    if w9 != 0.0 {
                        *adj_m_hhvo.entry((jam, j, a, m, k, d)).or_insert(0.0) +=
                            h_jam * hat(j as f64) * w9;
                    }
                }
            }

            // Stage C^T grouping
            let par_dm = (cs.orbs[d].l + cs.orbs[m].l) % 2;
            if let Some(vblk) = vp_cache.get(&(rc, par_dm)) {
                if let Some(&dm_i) = vblk.en_map.get(&(d, m)) {
                    let grp = ct_groups.entry((rc, par_dm)).or_insert_with(|| PhStageCtGrp {
                        rak_map: HashMap::default(),
                        rak_list: Vec::new(),
                        entries: Vec::new(),
                    });
                    let r_i = *grp.rak_map.entry((rb, a, k)).or_insert_with(|| {
                        let i = grp.rak_list.len();
                        grp.rak_list.push((rb, a, k));
                        i
                    });
                    grp.entries.push((r_i, dm_i, av));
                }
            }
        }

        // Contract `adj_m_ovvv` -> `x1_adj`
        for ((j, jkd, a, m, k, d), amv) in adj_m_ovvv {
            if amv == 0.0 {
                continue;
            }
            let (ja, jm, jk, jd) = (cs.orbs[a].j, cs.orbs[m].j, cs.orbs[k].j, cs.orbs[d].j);
            let jf = j as f64;
            let jkdf = jkd as f64;
            let ph_am = -phase(ja + jm - jf);
            for &e in &cs.virt_indices {
                let Some(si) = self.s_idx.get(e, k) else { continue };
                if e == d && !j.is_multiple_of(2) {
                    continue;
                }
                let je = cs.orbs[e].j;
                if !triangle(je, jd, jf) {
                    continue;
                }
                let g = ph_am * g_ovvv(h, j, m, a, e, d) / pair_norm(e, d);
                if g != 0.0 {
                    x1_adj[si] -= g * lift(je, jk, jd, jf, jkdf, kf) * hk * amv;
                }
            }
        }

        // Contract `adj_m_hhvo` -> `x1_adj`
        for ((jam, j, a, m, k, d), amv) in adj_m_hhvo {
            if amv == 0.0 {
                continue;
            }
            let (ja, jm, jk, jd) = (cs.orbs[a].j, cs.orbs[m].j, cs.orbs[k].j, cs.orbs[d].j);
            let jf = j as f64;
            let jamf = jam as f64;
            let ph_kd = -phase(jk + jd - jf);
            for &l in &cs.core_indices {
                let Some(si) = self.s_idx.get(a, l) else { continue };
                if m == l && !j.is_multiple_of(2) {
                    continue;
                }
                let jl = cs.orbs[l].j;
                if !triangle(jm, jl, jf) {
                    continue;
                }
                let g = ph_kd * g_hhvo(h, j, l, m, d, k) / pair_norm(l, m);
                if g != 0.0 {
                    x1_adj[si] += g * lift(ja, jl, jm, jamf, jf, kf) * hk * amv;
                }
            }
        }

        // Stage C^T GEMM -> `adj_x2_ph`
        for ((rc, par_dm), grp) in ct_groups {
            let vblk = &vp_cache[&(rc, par_dm)];
            let n_rak = grp.rak_list.len();
            let n_en = vblk.en_list.len();
            let mut a_mat = Mat::zeros(n_rak, n_en);
            for (r_i, dm_i, v) in grp.entries {
                a_mat[(r_i, dm_i)] += v;
            }
            let mut prod = Mat::zeros(n_rak, n_en);
            crate::linalg::matmul_tr_b_add(&mut prod, hk, &a_mat, &vblk.vp_mat);
            for (r_i, &(rb, a, k)) in grp.rak_list.iter().enumerate() {
                for (en_i, &(e, n)) in vblk.en_list.iter().enumerate() {
                    let v = prod[(r_i, en_i)];
                    if v.abs() >= 1e-18 {
                        *adj_x2_ph.entry((rc, rb, a, k, e, n)).or_insert(0.0) += v;
                    }
                }
            }
        }
    }

    fn build_ket_ph_col_for(
        &self,
        z3: &[f64],
    ) -> HashMap<SpecKey, HashMap<(usize, usize, usize), f64>> {
        let cs = self.shared.hbar.cs;
        let core_b = &self.shared.core_t3_basis;
        let j2_of = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let build_one = |(mut map, mut w9_cache): (
            HashMap<SpecKey, HashMap<(usize, usize, usize), f64>>,
            HashMap<u64, f64>,
        ),
                         (idx, st): (usize, &super::basis::CoreT3State)| {
            let tv = z3[idx];
            if tv == 0.0 {
                return (map, w9_cache);
            }
            let p_c = &core_b.particles[st.p_idx];
            let h_c = &core_b.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_c.j2);
            let hbj2 = (p_c.j2 + 1) as f64; // hat(big_j)^2 = 2*big_j + 1 = j2 + 1
            for pp in &p_c.peel {
                let (jp, jd) = (pp.j as f64, cs.orbs[pp.spectator].j);
                let jd2 = j2_of(pp.spectator);
                for hh in &h_c.peel {
                    let (jh, jm) = (hh.j as f64, cs.orbs[hh.spectator].j);
                    let jm2 = j2_of(hh.spectator);
                    let rc_lo = pp.j.abs_diff(hh.j).max((jd - jm).abs().round() as usize);
                    let rc_hi = (pp.j + hh.j).min((jd + jm).round() as usize);
                    let ph_dm = phase(jp + jd - big_j + jh + jm - big_j) * hbj2;
                    let wph = tv * pp.weight * hh.weight;
                    for rc in rc_lo..=rc_hi {
                        let rcf = rc as f64;
                        let key = u64::from_le_bytes([
                            jd2,
                            pp.j as u8,
                            p_c.j2 as u8,
                            jm2,
                            hh.j as u8,
                            rc as u8,
                            0,
                            0,
                        ]);
                        let w9_c = *w9_cache.entry(key).or_insert_with(|| {
                            ph_dm
                                * ((2 * rc + 1) as f64)
                                * wigner9j(jd, jp, big_j, jm, jh, big_j, rcf, rcf, 0.0)
                        });
                        if w9_c != 0.0 {
                            *map.entry((pp.p, pp.q, pp.j, hh.p, hh.q, hh.j))
                                .or_default()
                                .entry((rc, pp.spectator, hh.spectator))
                                .or_insert(0.0) += wph * w9_c;
                        }
                    }
                }
            }
            (map, w9_cache)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let ket_col = core_b
            .states
            .par_iter()
            .enumerate()
            .fold(|| (HashMap::default(), HashMap::default()), build_one)
            .map(|(m, _)| m)
            .reduce(
                HashMap::default,
                |mut a: HashMap<SpecKey, HashMap<(usize, usize, usize), f64>>, b| {
                    for (spec, inner_b) in b {
                        let inner_a = a.entry(spec).or_default();
                        for (k, v) in inner_b {
                            *inner_a.entry(k).or_insert(0.0) += v;
                        }
                    }
                    a
                },
            );
        #[cfg(target_arch = "wasm32")]
        let ket_col = core_b
            .states
            .iter()
            .enumerate()
            .fold((HashMap::default(), HashMap::default()), build_one)
            .0;
        ket_col
    }

    fn build_ket_ph_col(&self) -> &HashMap<SpecKey, HashMap<(usize, usize, usize), f64>> {
        self.shared.ket_ph_col.get_or_init(|| self.build_ket_ph_col_for(&self.shared.t3))
    }

    fn build_ket_ph_blocks(&self) -> &KetPhCache {
        self.shared.ket_ph_blocks.get_or_init(|| {
            let ket_col = self.build_ket_ph_col();
            let mut rc_by_spec: HashMap<SpecKey, Vec<usize>> =
                HashMap::with_capacity_and_hasher(ket_col.len(), Default::default());
            struct BlkBld {
                s_map: HashMap<SpecKey, usize>,
                s_list: Vec<SpecKey>,
                dm_map: HashMap<(usize, usize), usize>,
                dm_list: Vec<(usize, usize)>,
                entries: Vec<(usize, usize, f64)>,
            }
            let mut blds: HashMap<usize, BlkBld> = HashMap::default();
            for (&spec, kmap) in ket_col {
                let mut rcs: Vec<usize> = kmap.keys().map(|&(rc, _, _)| rc).collect();
                rcs.sort_unstable();
                rcs.dedup();
                rc_by_spec.insert(spec, rcs);
                for (&(rc, d, m), &kv) in kmap {
                    if kv == 0.0 {
                        continue;
                    }
                    let bld = blds.entry(rc).or_insert_with(|| BlkBld {
                        s_map: HashMap::default(),
                        s_list: Vec::new(),
                        dm_map: HashMap::default(),
                        dm_list: Vec::new(),
                        entries: Vec::new(),
                    });
                    let sr = *bld.s_map.entry(spec).or_insert_with(|| {
                        let i = bld.s_list.len();
                        bld.s_list.push(spec);
                        i
                    });
                    let dm_i = *bld.dm_map.entry((d, m)).or_insert_with(|| {
                        let i = bld.dm_list.len();
                        bld.dm_list.push((d, m));
                        i
                    });
                    bld.entries.push((sr, dm_i, kv));
                }
            }
            let mut by_rc = HashMap::with_capacity_and_hasher(blds.len(), Default::default());
            let mut spec_sr: HashMap<SpecKey, Vec<(usize, u32)>> =
                HashMap::with_capacity_and_hasher(ket_col.len(), Default::default());
            for (rc, bld) in blds {
                let mut ket_mat = Mat::zeros(bld.s_list.len(), bld.dm_list.len());
                for (sr, dm_i, kv) in bld.entries {
                    ket_mat[(sr, dm_i)] += kv;
                }
                for (sr, &spec) in bld.s_list.iter().enumerate() {
                    spec_sr.entry(spec).or_default().push((rc, sr as u32));
                }
                by_rc.insert(
                    rc,
                    KetPhBlock {
                        s_list: bld.s_list,
                        s_map: bld.s_map,
                        dm_list: bld.dm_list,
                        dm_map: bld.dm_map,
                        ket_mat,
                    },
                );
            }
            KetPhCache { by_rc, rc_by_spec, spec_sr }
        })
    }

    fn apply_dw_ph_t3_forward_with_plan(
        &self,
        dw_mats: &[Mat<f64>],
        plan: &DwPhApplyPlan,
        y3: &mut [f64],
    ) {
        if dw_mats.is_empty() || self.t3_basis.is_empty() || self.shared.t3.is_empty() {
            return;
        }
        let cache = self.build_ket_ph_blocks();
        let h = &self.shared.hbar;
        let nv = h.cs.virt_indices.len();
        let nc = h.cs.core_indices.len();
        let n_ak_tot = nv * nc;

        let build_prod = |(rbrc_id, &(_rb, rc)): (usize, &(usize, usize))| {
            let kblk = cache.by_rc.get(&rc)?;
            let mat = &dw_mats[rbrc_id];
            let n_dm = kblk.dm_list.len();
            let dm_flats: Vec<usize> =
                kblk.dm_list.iter().map(|&(d, m)| h.pos[m] * nv + h.pos[d]).collect();
            let mut ak_col = vec![u32::MAX; n_ak_tot];
            let mut nz_cols: Vec<usize> = Vec::new();
            for ak_flat in 0..n_ak_tot {
                let mut nz = false;
                for &dm_flat in &dm_flats {
                    if mat[(dm_flat, ak_flat)] != 0.0 {
                        nz = true;
                        break;
                    }
                }
                if nz {
                    ak_col[ak_flat] = nz_cols.len() as u32;
                    nz_cols.push(ak_flat);
                }
            }
            if nz_cols.is_empty() {
                return None;
            }
            let mut dw_sub = Mat::zeros(n_dm, nz_cols.len());
            for (ac, &ak_flat) in nz_cols.iter().enumerate() {
                for (dm_i, &dm_flat) in dm_flats.iter().enumerate() {
                    dw_sub[(dm_i, ac)] = mat[(dm_flat, ak_flat)];
                }
            }
            let prod = crate::linalg::matmul(&kblk.ket_mat, &dw_sub);
            Some((ak_col, prod))
        };
        #[cfg(not(target_arch = "wasm32"))]
        let prods: Vec<Option<(Vec<u32>, Mat<f64>)>> =
            plan.rbrc_list.par_iter().enumerate().map(build_prod).collect();
        #[cfg(target_arch = "wasm32")]
        let prods: Vec<Option<(Vec<u32>, Mat<f64>)>> =
            plan.rbrc_list.iter().enumerate().map(build_prod).collect();
        if prods.iter().all(Option::is_none) {
            return;
        }

        let n_h_pairs = plan.n_h_pairs;
        let n_h_ang = plan.n_h_ang;
        let n_rbrc = plan.n_rbrc;
        let eval_row = |st: &super::basis::CoreT3State| -> f64 {
            let p_ids = &plan.p_pair_ids[st.p_idx];
            let h_ids = &plan.h_pair_ids[st.h_idx];
            let mut acc = 0.0;
            for &(pp_id, a_pos, p_ang_id, wp) in p_ids {
                let pp_base = pp_id as usize * n_h_pairs;
                let pa_base = p_ang_id as usize * n_h_ang;
                let a_pos_u = a_pos as usize;
                for &(hh_id, k_pos, h_ang_id, wh) in h_ids {
                    let sr_list = &plan.spec_sr_flat[pp_base + hh_id as usize];
                    if sr_list.is_empty() {
                        continue;
                    }
                    let ak_flat = k_pos as usize * nv + a_pos_u;
                    let ang_base = (pa_base + h_ang_id as usize) * n_rbrc;
                    let wph = wp * wh;
                    for &(rc, sr) in sr_list {
                        let sr_u = sr as usize;
                        for &(_rb, rbrc_id) in &plan.rbrc_by_rc[rc as usize] {
                            if let Some((ak_col, prod)) = &prods[rbrc_id] {
                                let col = ak_col[ak_flat];
                                if col != u32::MAX {
                                    let pv = prod[(sr_u, col as usize)];
                                    if pv != 0.0 {
                                        acc += wph * plan.w9_table[ang_base + rbrc_id] * pv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(y3.par_iter_mut()).for_each(|(st, dst)| {
            *dst += eval_row(st);
        });
        #[cfg(target_arch = "wasm32")]
        for (st, dst) in self.t3_basis.states.iter().zip(y3.iter_mut()) {
            *dst += eval_row(st);
        }
    }

    fn apply_dw_ph_t3_forward(&self, dw_ph: &HashMap<DwPhKey, f64>, y3: &mut [f64]) {
        if dw_ph.is_empty() || self.t3_basis.is_empty() || self.shared.t3.is_empty() {
            return;
        }
        let cache = self.build_ket_ph_blocks();
        let h = &self.shared.hbar;
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let n_ak_tot = nv * nc;
        let kf = self.k as f64;
        let hk = hat(kf);
        let mut dw_by_rbrc: HashMap<(usize, usize), Vec<(usize, usize, usize, usize, f64)>> =
            HashMap::default();
        let mut max_rc = 0usize;
        for (&(rb, a, k_orb, rc, d, m), &w) in dw_ph {
            if w != 0.0 && rb.abs_diff(rc) <= self.k && rb + rc >= self.k {
                if rc > max_rc {
                    max_rc = rc;
                }
                dw_by_rbrc.entry((rb, rc)).or_default().push((d, m, a, k_orb, w));
            }
        }
        let mut prods_by_rc: Vec<Vec<(usize, Vec<u32>, Mat<f64>)>> = vec![Vec::new(); max_rc + 1];
        let mut any_prod = false;
        for ((rb, rc), dw_list) in dw_by_rbrc {
            let Some(kblk) = cache.by_rc.get(&rc) else { continue };
            let mut ak_col = vec![u32::MAX; n_ak_tot];
            let mut n_ak = 0usize;
            let mut filtered = Vec::new();
            for (d, m, a, k_orb, w) in dw_list {
                let Some(&dm_i) = kblk.dm_map.get(&(d, m)) else { continue };
                let flat = h.pos[k_orb] * nv + h.pos[a];
                let ac = if ak_col[flat] == u32::MAX {
                    let i = n_ak;
                    ak_col[flat] = i as u32;
                    n_ak += 1;
                    i
                } else {
                    ak_col[flat] as usize
                };
                filtered.push((dm_i, ac, w));
            }
            if filtered.is_empty() {
                continue;
            }
            let mut dw_mat = Mat::zeros(kblk.dm_list.len(), n_ak);
            for (dm_i, ac, w) in filtered {
                dw_mat[(dm_i, ac)] += w;
            }
            let prod = crate::linalg::matmul(&kblk.ket_mat, &dw_mat);
            prods_by_rc[rc].push((rb, ak_col, prod));
            any_prod = true;
        }
        if !any_prod {
            return;
        }
        let spec_sr = &cache.spec_sr;
        let eval_row = |st: &super::basis::CoreT3State, w9_cache: &mut HashMap<u64, f64>| -> f64 {
            let p_b = &self.t3_basis.particles[st.p_idx];
            let h_b = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_b.j2);
            let jh_tot = 0.5 * f64::from(h_b.j2);
            let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
            let mut acc = 0.0;
            for pp in &p_b.peel {
                let (jp, a, ja) = (pp.j as f64, pp.spectator, cs.orbs[pp.spectator].j);
                let ja2 = (2.0 * ja).round() as u8;
                let a_pos = h.pos[a];
                for hh in &h_b.peel {
                    let spec = (pp.p, pp.q, pp.j, hh.p, hh.q, hh.j);
                    let Some(sr_list) = spec_sr.get(&spec) else { continue };
                    let (jh, k_orb, jk) = (hh.j as f64, hh.spectator, cs.orbs[hh.spectator].j);
                    let ak_flat = h.pos[k_orb] * nv + a_pos;
                    let jk2 = (2.0 * jk).round() as u8;
                    let ph_ak = phase(jp + ja - jp_tot + jh + jk - jh_tot) * h_tot;
                    let wph = pp.weight * hh.weight;
                    for &(rc, sr) in sr_list {
                        let Some(plist) = prods_by_rc.get(rc) else { continue };
                        let sr_u = sr as usize;
                        for &(rb, ref ak_col, ref prod) in plist {
                            let col = ak_col[ak_flat];
                            if col == u32::MAX {
                                continue;
                            }
                            let pv = prod[(sr_u, col as usize)];
                            if pv.abs() < 1e-18 {
                                continue;
                            }
                            let key = u64::from_ne_bytes([
                                ja2,
                                pp.j as u8,
                                p_b.j2 as u8,
                                jk2,
                                hh.j as u8,
                                h_b.j2 as u8,
                                rb as u8,
                                rc as u8,
                            ]);
                            let w9_b = *w9_cache.entry(key).or_insert_with(|| {
                                ph_ak
                                    * hat(rb as f64)
                                    * wigner9j(
                                        ja, jp, jp_tot, jk, jh, jh_tot, rb as f64, rc as f64, kf,
                                    )
                            });
                            acc += wph * w9_b * pv;
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(y3.par_iter_mut()).for_each_init(
            HashMap::<u64, f64>::default,
            |cache, (st, dst)| {
                *dst += eval_row(st, cache);
            },
        );
        #[cfg(target_arch = "wasm32")]
        {
            let mut cache = HashMap::<u64, f64>::default();
            for (st, dst) in self.t3_basis.states.iter().zip(y3.iter_mut()) {
                *dst += eval_row(st, &mut cache);
            }
        }
    }

    pub(super) fn apply_dw_ph_on_scalar_t3(
        &self,
        z3: &[f64],
        dw_ph: &HashMap<DwPhKey, f64>,
        y3: &mut [f64],
    ) {
        if dw_ph.is_empty() || self.t3_basis.is_empty() || z3.is_empty() {
            return;
        }
        let ket_col = self.build_ket_ph_col_for(z3);
        self.apply_dw_ph_with_ket_col(&ket_col, dw_ph, y3);
    }

    fn apply_dw_ph_with_ket_col(
        &self,
        ket_col: &HashMap<SpecKey, HashMap<(usize, usize, usize), f64>>,
        dw_ph: &HashMap<DwPhKey, f64>,
        y3: &mut [f64],
    ) {
        let cs = self.shared.hbar.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        // Group `dw_ph` by `(rb, rc)` and `ket_col` by `rc` for GEMM pre-contraction.
        let mut dw_by_rbrc: HashMap<(usize, usize), Vec<(usize, usize, usize, usize, f64)>> =
            HashMap::default();
        for (&(rb, a, k_orb, rc, d, m), &w) in dw_ph {
            if w != 0.0 && rb.abs_diff(rc) <= self.k && rb + rc >= self.k {
                dw_by_rbrc.entry((rb, rc)).or_default().push((d, m, a, k_orb, w));
            }
        }
        let mut ket_by_rc: HashMap<usize, Vec<(SpecKey, usize, usize, f64)>> = HashMap::default();
        for (&spec, kmap) in ket_col {
            for (&(rc, d, m), &kv) in kmap {
                if kv != 0.0 {
                    ket_by_rc.entry(rc).or_default().push((spec, d, m, kv));
                }
            }
        }
        let mut dw_ket: HashMap<(SpecKey, usize, usize), Vec<(usize, usize, f64)>> =
            HashMap::default();
        let run_rbrc = |((rb, rc), dw_list): (
            (usize, usize),
            Vec<(usize, usize, usize, usize, f64)>,
        )|
         -> Vec<((SpecKey, usize, usize), (usize, usize, f64))> {
            let mut out = Vec::new();
            let Some(k_list) = ket_by_rc.get(&rc) else { return out };
            let mut dm_map: HashMap<(usize, usize), usize> = HashMap::default();
            let mut ak_map: HashMap<(usize, usize), usize> = HashMap::default();
            let mut ak_list: Vec<(usize, usize)> = Vec::new();
            for &(d, m, a, k_orb, _) in &dw_list {
                let next_dm = dm_map.len();
                dm_map.entry((d, m)).or_insert(next_dm);
                ak_map.entry((a, k_orb)).or_insert_with(|| {
                    let i = ak_list.len();
                    ak_list.push((a, k_orb));
                    i
                });
            }
            let n_dm = dm_map.len();
            let n_ak = ak_list.len();
            let mut dw_mat = Mat::zeros(n_dm, n_ak);
            for (d, m, a, k_orb, w) in dw_list {
                dw_mat[(dm_map[&(d, m)], ak_map[&(a, k_orb)])] += w;
            }
            let mut s_map: HashMap<SpecKey, usize> = HashMap::default();
            let mut s_list: Vec<SpecKey> = Vec::new();
            let mut k_entries = Vec::new();
            for &(spec, d, m, kv) in k_list {
                let Some(&dm_i) = dm_map.get(&(d, m)) else { continue };
                let sr = *s_map.entry(spec).or_insert_with(|| {
                    let i = s_list.len();
                    s_list.push(spec);
                    i
                });
                k_entries.push((sr, dm_i, kv));
            }
            if k_entries.is_empty() {
                return out;
            }
            let mut ket_mat = Mat::zeros(s_list.len(), n_dm);
            for (sr, dm_i, kv) in k_entries {
                ket_mat[(sr, dm_i)] += kv;
            }
            let prod = crate::linalg::matmul(&ket_mat, &dw_mat);
            for (sr, &spec) in s_list.iter().enumerate() {
                for (ac, &(a, k_orb)) in ak_list.iter().enumerate() {
                    let pv = prod[(sr, ac)];
                    if pv.abs() >= 1e-18 {
                        out.push(((spec, a, k_orb), (rb, rc, pv)));
                    }
                }
            }
            out
        };
        #[cfg(not(target_arch = "wasm32"))]
        let batches: Vec<Vec<((SpecKey, usize, usize), (usize, usize, f64))>> =
            dw_by_rbrc.into_iter().collect::<Vec<_>>().into_par_iter().map(run_rbrc).collect();
        #[cfg(target_arch = "wasm32")]
        let batches: Vec<Vec<((SpecKey, usize, usize), (usize, usize, f64))>> =
            dw_by_rbrc.into_iter().map(run_rbrc).collect();
        for batch in batches {
            for (key, val) in batch {
                dw_ket.entry(key).or_default().push(val);
            }
        }
        if dw_ket.is_empty() {
            return;
        }
        let eval_row = |st: &super::basis::CoreT3State, w9_cache: &mut HashMap<u64, f64>| -> f64 {
            let p_b = &self.t3_basis.particles[st.p_idx];
            let h_b = &self.t3_basis.holes[st.h_idx];
            let jp_tot = 0.5 * f64::from(p_b.j2);
            let jh_tot = 0.5 * f64::from(h_b.j2);
            let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
            let mut acc = 0.0;
            for pp in &p_b.peel {
                let (jp, a, ja) = (pp.j as f64, pp.spectator, cs.orbs[pp.spectator].j);
                let ja2 = (2.0 * ja).round() as u8;
                for hh in &h_b.peel {
                    let (jh, k_orb, jk) = (hh.j as f64, hh.spectator, cs.orbs[hh.spectator].j);
                    let Some(list) = dw_ket.get(&((pp.p, pp.q, pp.j, hh.p, hh.q, hh.j), a, k_orb))
                    else {
                        continue;
                    };
                    let jk2 = (2.0 * jk).round() as u8;
                    let ph_ak = phase(jp + ja - jp_tot + jh + jk - jh_tot) * h_tot;
                    let wph = pp.weight * hh.weight;
                    for &(rb, rc, pv) in list {
                        let key = u64::from_ne_bytes([
                            ja2,
                            pp.j as u8,
                            p_b.j2 as u8,
                            jk2,
                            hh.j as u8,
                            h_b.j2 as u8,
                            rb as u8,
                            rc as u8,
                        ]);
                        let w9_b = *w9_cache.entry(key).or_insert_with(|| {
                            ph_ak
                                * hat(rb as f64)
                                * wigner9j(ja, jp, jp_tot, jk, jh, jh_tot, rb as f64, rc as f64, kf)
                        });
                        acc += wph * w9_b * pv;
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        self.t3_basis.states.par_iter().zip(y3.par_iter_mut()).for_each_init(
            HashMap::<u64, f64>::default,
            |cache, (st, dst)| {
                *dst += eval_row(st, cache);
            },
        );
        #[cfg(target_arch = "wasm32")]
        {
            let mut cache = HashMap::<u64, f64>::default();
            for (st, dst) in self.t3_basis.states.iter().zip(y3.iter_mut()) {
                *dst += eval_row(st, &mut cache);
            }
        }
    }

    fn apply_dw_ph_t3_transpose_with_plan(
        &self,
        y3: &[f64],
        plan: &DwPhApplyPlan,
    ) -> Vec<Option<Mat<f64>>> {
        if self.t3_basis.is_empty() || self.shared.t3.is_empty() || plan.rbrc_list.is_empty() {
            return vec![None; plan.n_rbrc];
        }
        let cache = self.build_ket_ph_blocks();
        let h = &self.shared.hbar;
        let nv = h.cs.virt_indices.len();
        let nc = h.cs.core_indices.len();
        let dim = nv * nc;
        let n_h_pairs = plan.n_h_pairs;
        let n_h_ang = plan.n_h_ang;
        let n_rbrc = plan.n_rbrc;

        let nz_states: Vec<(usize, usize, f64)> = self
            .t3_basis
            .states
            .iter()
            .zip(y3)
            .filter_map(|(st, &yv)| (yv != 0.0).then_some((st.p_idx, st.h_idx, yv)))
            .collect();
        if nz_states.is_empty() {
            return vec![None; n_rbrc];
        }

        let build_one = |(rbrc_id, &(_rb, rc)): (usize, &(usize, usize))| -> Option<Mat<f64>> {
            let kblk = cache.by_rc.get(&rc)?;
            let n_s = kblk.s_list.len();
            if n_s == 0 {
                return None;
            }
            let mut adj_mat = Mat::zeros(n_s, dim);
            let mut any = false;
            for &(p_idx, h_idx, yv) in &nz_states {
                let p_ids = &plan.p_pair_ids[p_idx];
                let h_ids = &plan.h_pair_ids[h_idx];
                for &(pp_id, a_pos, p_ang_id, wp) in p_ids {
                    let pp_base = pp_id as usize * n_h_pairs;
                    let pa_base = p_ang_id as usize * n_h_ang;
                    let ywp = yv * wp;
                    let a_pos_u = a_pos as usize;
                    for &(hh_id, k_pos, h_ang_id, wh) in h_ids {
                        let sr_list = &plan.spec_sr_flat[pp_base + hh_id as usize];
                        if sr_list.is_empty() {
                            continue;
                        }
                        let w9 = plan.w9_table[(pa_base + h_ang_id as usize) * n_rbrc + rbrc_id];
                        if w9 == 0.0 {
                            continue;
                        }
                        let ak_flat = k_pos as usize * nv + a_pos_u;
                        for &(sr_rc, sr) in sr_list {
                            if sr_rc as usize == rc {
                                adj_mat[(sr as usize, ak_flat)] += ywp * wh * w9;
                                any = true;
                            }
                        }
                    }
                }
            }
            if !any {
                return None;
            }
            let mut nz_cols: Vec<usize> = Vec::new();
            for ak_flat in 0..dim {
                if (0..n_s).any(|sr| adj_mat[(sr, ak_flat)] != 0.0) {
                    nz_cols.push(ak_flat);
                }
            }
            if nz_cols.is_empty() {
                return None;
            }
            let mut adj_sub = Mat::zeros(n_s, nz_cols.len());
            for (ac, &ak_flat) in nz_cols.iter().enumerate() {
                for sr in 0..n_s {
                    adj_sub[(sr, ac)] = adj_mat[(sr, ak_flat)];
                }
            }
            let prod = crate::linalg::matmul_tr_a(&kblk.ket_mat, &adj_sub);
            let mut dw_mat = Mat::zeros(dim, dim);
            let mut any_out = false;
            for (dm_i, &(d, m)) in kblk.dm_list.iter().enumerate() {
                let dm_flat = h.pos[m] * nv + h.pos[d];
                for (ac, &ak_flat) in nz_cols.iter().enumerate() {
                    let v = prod[(dm_i, ac)];
                    if v != 0.0 {
                        dw_mat[(dm_flat, ak_flat)] += v;
                        any_out = true;
                    }
                }
            }
            any_out.then_some(dw_mat)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let out: Vec<Option<Mat<f64>>> =
            plan.rbrc_list.par_iter().enumerate().map(build_one).collect();
        #[cfg(target_arch = "wasm32")]
        let out: Vec<Option<Mat<f64>>> = plan.rbrc_list.iter().enumerate().map(build_one).collect();
        out
    }

    fn apply_dw_ph_t3_transpose(&self, y3: &[f64]) -> HashMap<DwPhKey, f64> {
        let mut adj = HashMap::default();
        if self.t3_basis.is_empty() || !self.shared.has_t3() {
            return adj;
        }
        let cs = self.shared.hbar.cs;
        let kf = self.k as f64;
        let hk = hat(kf);
        let cache = self.build_ket_ph_blocks();
        let rc_by_spec = &cache.rc_by_spec;
        let accum_one =
            |adj_by_rbrc: &mut HashMap<(usize, usize), HashMap<(SpecKey, usize, usize), f64>>,
             w9_cache: &mut HashMap<u64, f64>,
             row: usize,
             st: &super::basis::CoreT3State| {
                let yv = y3[row];
                if yv == 0.0 {
                    return;
                }
                let p_b = &self.t3_basis.particles[st.p_idx];
                let h_b = &self.t3_basis.holes[st.h_idx];
                let jp_tot = 0.5 * f64::from(p_b.j2);
                let jh_tot = 0.5 * f64::from(h_b.j2);
                let h_tot = hat(jp_tot) * hat(jh_tot) / hk;
                for pp in &p_b.peel {
                    let (jp, a, ja) = (pp.j as f64, pp.spectator, cs.orbs[pp.spectator].j);
                    let ja2 = (2.0 * ja).round() as u8;
                    for hh in &h_b.peel {
                        let spec = (pp.p, pp.q, pp.j, hh.p, hh.q, hh.j);
                        let Some(rcs) = rc_by_spec.get(&spec) else { continue };
                        let (jh, k_orb, jk) = (hh.j as f64, hh.spectator, cs.orbs[hh.spectator].j);
                        let jk2 = (2.0 * jk).round() as u8;
                        let ph_ak = phase(jp + ja - jp_tot + jh + jk - jh_tot) * h_tot;
                        let wph = pp.weight * hh.weight * yv;
                        let rb_lo = (ja - jk).abs().round() as usize;
                        let rb_hi = (ja + jk).round() as usize;
                        for &rc in rcs {
                            let lo = rb_lo.max(rc.abs_diff(self.k));
                            let hi = rb_hi.min(rc + self.k);
                            for rb in lo..=hi {
                                let key = u64::from_ne_bytes([
                                    ja2,
                                    pp.j as u8,
                                    p_b.j2 as u8,
                                    jk2,
                                    hh.j as u8,
                                    h_b.j2 as u8,
                                    rb as u8,
                                    rc as u8,
                                ]);
                                let w9_b = *w9_cache.entry(key).or_insert_with(|| {
                                    ph_ak
                                        * hat(rb as f64)
                                        * wigner9j(
                                            ja, jp, jp_tot, jk, jh, jh_tot, rb as f64, rc as f64,
                                            kf,
                                        )
                                });
                                let c = wph * w9_b;
                                if c != 0.0 {
                                    *adj_by_rbrc
                                        .entry((rb, rc))
                                        .or_default()
                                        .entry((spec, a, k_orb))
                                        .or_insert(0.0) += c;
                                }
                            }
                        }
                    }
                }
            };
        #[cfg(not(target_arch = "wasm32"))]
        let adj_by_rbrc: HashMap<(usize, usize), HashMap<(SpecKey, usize, usize), f64>> = self
            .t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (HashMap::default(), HashMap::<u64, f64>::default()),
                |(mut m, mut cache), (row, st)| {
                    accum_one(&mut m, &mut cache, row, st);
                    (m, cache)
                },
            )
            .map(|(m, _)| m)
            .reduce(HashMap::default, |mut a, b| {
                for (rk, inner_b) in b {
                    let inner_a: &mut HashMap<(SpecKey, usize, usize), f64> =
                        a.entry(rk).or_default();
                    for (sk, v) in inner_b {
                        *inner_a.entry(sk).or_insert(0.0) += v;
                    }
                }
                a
            });
        #[cfg(target_arch = "wasm32")]
        let adj_by_rbrc = {
            let mut m = HashMap::default();
            let mut cache = HashMap::<u64, f64>::default();
            for (row, st) in self.t3_basis.states.iter().enumerate() {
                accum_one(&mut m, &mut cache, row, st);
            }
            m
        };
        for ((rb, rc), sak_map) in adj_by_rbrc {
            let Some(kblk) = cache.by_rc.get(&rc) else { continue };
            let mut ak_map: HashMap<(usize, usize), usize> = HashMap::default();
            let mut ak_list: Vec<(usize, usize)> = Vec::new();
            let mut filtered = Vec::new();
            for ((spec, a, k_orb), v) in sak_map {
                let Some(&sr) = kblk.s_map.get(&spec) else { continue };
                let ac = *ak_map.entry((a, k_orb)).or_insert_with(|| {
                    let i = ak_list.len();
                    ak_list.push((a, k_orb));
                    i
                });
                filtered.push((sr, ac, v));
            }
            if filtered.is_empty() {
                continue;
            }
            let n_s = kblk.s_list.len();
            let n_dm = kblk.dm_list.len();
            let n_ak = ak_list.len();
            let mut adj_mat = Mat::zeros(n_s, n_ak);
            for (sr, ac, v) in filtered {
                adj_mat[(sr, ac)] += v;
            }
            let prod = crate::linalg::matmul_tr_a(&kblk.ket_mat, &adj_mat);
            for (dm_i, &(d, m)) in kblk.dm_list.iter().enumerate() {
                for (ac, &(a, k_orb)) in ak_list.iter().enumerate() {
                    let v = prod[(dm_i, ac)];
                    if v.abs() >= 1e-18 {
                        *adj.entry((rb, a, k_orb, rc, d, m)).or_insert(0.0) += v;
                    }
                }
            }
            let _ = n_dm;
        }
        adj
    }
}

pub(super) type PhKey = (usize, usize, usize, usize, usize, usize);
pub(super) type IKey = (usize, usize, usize, usize, usize, usize);
pub(super) type DwOoKey = (usize, usize, usize, usize, usize, usize);
pub(super) type DwPhKey = (usize, usize, usize, usize, usize, usize);
type SpecKey = (usize, usize, usize, usize, usize, usize);

/// Canonical sorted virtual pairs `(a <= b)` allowed for pair rank `jp` and parity `par_vv`.
pub(super) fn vv_pairs_for(cs: &CoulombSpace, jp: usize, par_vv: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for (ia, &a) in cs.virt_indices.iter().enumerate() {
        for &b in &cs.virt_indices[ia..] {
            if (a == b && !jp.is_multiple_of(2))
                || (cs.orbs[a].l + cs.orbs[b].l) % 2 != par_vv
                || !triangle(cs.orbs[a].j, cs.orbs[b].j, jp as f64)
            {
                continue;
            }
            out.push((a, b));
        }
    }
    out
}

/// Subtract the one-body virtual Fock line contribution `(F_{vv}(1) + F_{vv}(2))` (or its
/// transpose) already included inside `Ladders::particle_action`. Zero `v^4` memory.
fn subtract_fvv_pair(
    h: &RadialHBar<'_>,
    jp: usize,
    pairs: &[(usize, usize)],
    x: &Mat<f64>,
    y: &mut Mat<f64>,
    transpose: bool,
) {
    let cs = h.cs;
    let ncols = x.ncols();
    for (u, &(a, b)) in pairs.iter().enumerate() {
        let nu = pair_norm(a, b);
        for (v, &(r, s)) in pairs.iter().enumerate() {
            let exch = -phase(cs.orbs[r].j + cs.orbs[s].j - jp as f64);
            let f_ord = |p: usize, q: usize| -> f64 {
                (if a == p { h.f(b, q) } else { 0.0 }) + (if b == q { h.f(a, p) } else { 0.0 })
            };
            let fval = nu * pair_norm(r, s) * (f_ord(r, s) + exch * f_ord(s, r));
            if fval == 0.0 {
                continue;
            }
            if transpose {
                for c in 0..ncols {
                    y[(v, c)] -= fval * x[(u, c)];
                }
            } else {
                for c in 0..ncols {
                    y[(u, c)] -= fval * x[(v, c)];
                }
            }
        }
    }
}

/// Exact similarity-transformed one-body core driving vector `Obar^{(K, 0)} |0>` projected onto
/// `(1p1h, 2p2h, active 3p3h)` in `sector`.
pub(in crate::dcb::cc) fn core_drive_sdt(
    scalar_sd: &Sector<'_>,
    sector: &SdtSector<'_>,
    reduced: &[f64],
) -> Vec<f64> {
    let cs = sector.shared.hbar.cs;
    let core = sector.shared.hbar.core;
    let z = dipole::dressed(cs, core, reduced);
    let n_s = sector.sd.basis.singles.len();
    let n_sd = sector.sd_dim();
    let mut out = vec![0.0; sector.dimension()];

    // 1. `1p1h` and non-`T_3` `2p2h` from existing `dipole::vectors_with`.
    let zero_l = vec![0.0; scalar_sd.basis.diagonal.len()];
    let (sd_drive, _) = dipole::vectors_with(scalar_sd, &sector.sd, &zero_l, &z);
    out[..n_sd].copy_from_slice(&sd_drive);

    // 2. `2p2h` `[O_{ov}, T_3]`.
    if sector.shared.has_t3() {
        sector.add_oov_on_t3_to_2p2h(|h_act, c| z[(h_act, c)], &mut out[n_s..n_sd]);
    }

    if !sector.t3_basis.is_empty() {
        // 3. `3p3h` `[(O_{vv} - O_{hh}), T_3]`.
        if sector.shared.has_t3() {
            sector.add_1b_on_t3_core(|rb, rc| z[(rb, rc)], |hc, hb| z[(hc, hb)], &mut out[n_sd..]);
        }
        // 4. `3p3h` `1/2 [[O_{ov}, T_2], T_2]`.
        sector.add_oov_t2_t2_to_3p3h(|l, d| z[(l, d)], &mut out[n_sd..]);
    }
    out
}
