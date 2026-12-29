//! Shared `Peel`-parentage `Hbar` actions for active-space `CCSDT` (`3p3h`) and
//! `EA-EOM-CCSDT` (`3p2h`).
//!
//! All `1-body`, `2-body`, and `3-body` `Hbar = e^{-T_1-T_2} H e^{T_1+T_2}` contractions reuse
//! `RadialHBar` (`f`, `ladders`, `w_ph_bar`, `mixed`) directly so Coulomb, Breit, QED, and
//! relativistic Shabaev recoil enter identically with zero duplicated integral assembly.

#![allow(clippy::type_complexity, clippy::too_many_arguments)]

use crate::dcb::cc::dea::FastMap as HashMap;
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use colmat::Mat;
#[cfg(not(target_arch = "wasm32"))]
use rayon::prelude::*;

use super::basis::{ActiveTriplesSpace, CoreT3Basis, Ea3p2hBasis};
use crate::angular::{wigner6j, wigner9j};
use crate::dcb::all_order::CoulombSpace;
use crate::dcb::bspline::{j_from_kappa, l_from_kappa};
use crate::dcb::cc::basis::{Basis, Double};
use crate::dcb::cc::dea::FastMap;
use crate::dcb::cc::hbar::RadialHBar;
use crate::dcb::cc::tensor::{hat, lift, pair_norm, phase, triangle};
use crate::dcb::cc::triples::ea_spherical::{
    build_hc_from_fn, build_pair_mat_from_fn, build_v_pp_from_fn, build_v_pp_linear_comb_gemm,
    c_cyc1, prepack_b_vv, unnorm_down_hc, unnorm_down_pp, unnorm_g, unnorm_oovv, unnorm_t2,
    unpack_ea_doubles, FlatHcVec, FlatPairMat, FlatVpp, ValHcVecMap, ValPairMap, VppMap,
};
use crate::dcb::cc::triples::moments::Deexcitation;
use crate::linalg::{matmul, matmul_tr_a};

#[inline]
fn c_swap(j1: f64, j2: f64, j: f64) -> f64 {
    phase(j1 + j2 - j)
}

#[inline]
fn w9j_ph(
    jp: f64,
    jr: f64,
    big_p: f64,
    jh: f64,
    js: f64,
    big_h: f64,
    j0: f64,
    kph: f64,
    k: f64,
) -> f64 {
    // Reorder (Q_p, r) -> (r, Q_p) and (Q_h, s) -> (s, Q_h) before applying the standard
    // `rings::new` 9j recoupling `<((r Q_p) P, (s Q_h) H) K | ((r s) kph, (Q_p Q_h) J0) K>`.
    let ph = c_swap(jp, jr, big_p) * c_swap(jh, js, big_h);
    ph * hat(big_p)
        * hat(big_h)
        * hat(kph)
        * hat(j0)
        * wigner9j(jr, jp, big_p, js, jh, big_h, kph, j0, k)
}

/// Ordered normalized legs of a particle or hole pair `(a, b; j)`:
/// returns `(active, spectator, weight)` where `weight` divides by `pair_norm(a, b)` for the
/// first leg (`a, b`) and applies `-phase(j_a + j_b - j)` for the swapped leg (`b, a`).
#[inline]
pub(super) fn pair_legs(
    cs: &CoulombSpace,
    a: usize,
    b: usize,
    j: usize,
) -> [(usize, usize, f64); 2] {
    let w0 = 1.0 / pair_norm(a, b);
    let w1 = if a == b { 0.0 } else { -phase(cs.orbs[a].j + cs.orbs[b].j - j as f64) };
    [(a, b, w0), (b, a, w1)]
}

#[inline]
pub(super) fn pair_leg_count(a: usize, b: usize) -> usize {
    if a == b {
        1
    } else {
        2
    }
}

/// Canonical `(lo, hi, sign)` for an antisymmetric pair of orbitals coupled to rank `j`.
#[inline]
pub(super) fn canon_pair(cs: &CoulombSpace, a: usize, b: usize, j: usize) -> (usize, usize, f64) {
    if a <= b {
        (a, b, 1.0)
    } else {
        (b, a, -phase(cs.orbs[a].j + cs.orbs[b].j - j as f64))
    }
}

/// `T_2`-dressed `W_vvov` (`<(ab)J | W | (k d)J>`) directly from `mixed::Vertices`,
/// falling back to bare `g` when `J > k_max`.
#[inline]
pub(crate) fn w_vvov(h: &RadialHBar<'_>, jp: usize, a: usize, b: usize, k: usize, d: usize) -> f64 {
    let (lo, hi, sgn) = canon_pair(h.cs, a, b, jp);
    let val = if jp > h.cs.k_max {
        h.ladders.g(jp, lo, hi, k, d)
    } else {
        let o = &h.cs.orbs;
        if (o[lo].l + o[hi].l) % 2 != (o[k].l + o[d].l) % 2 {
            return 0.0;
        }
        if !triangle(o[lo].j, o[hi].j, jp as f64) || !triangle(o[k].j, o[d].j, jp as f64) {
            return 0.0;
        }
        if lo == hi && !jp.is_multiple_of(2) {
            return 0.0;
        }
        h.mixed.attachment(jp, lo, hi, k, d).0
    };
    sgn * val
}

/// `T_2`-dressed `W_vooo` (`<(ij)J | W | (c l)J>`).
/// When `strip_f_ov_t2` is true, subtracts the `F_ov * T_2` insertion already inside `ch.ov_hh`
/// so `(W_vvov T_2 - W_ovoo T_2)_C` counts `F_ov T_2^2` exactly once.
#[inline]
pub(crate) fn w_vooo(
    h: &RadialHBar<'_>,
    jh: usize,
    i: usize,
    j: usize,
    c: usize,
    l: usize,
    strip_f_ov_t2: bool,
) -> f64 {
    let (lo, hi, sgn) = canon_pair(h.cs, i, j, jh);
    let o = &h.cs.orbs;
    if (o[lo].l + o[hi].l) % 2 != (o[c].l + o[l].l) % 2 {
        return 0.0;
    }
    if !triangle(o[lo].j, o[hi].j, jh as f64) || !triangle(o[c].j, o[l].j, jh as f64) {
        return 0.0;
    }
    if lo == hi && !jh.is_multiple_of(2) {
        return 0.0;
    }
    let mut val = if jh > h.cs.k_max {
        h.ladders.g(jh, c, l, lo, hi)
    } else {
        // `excite_holes(jh, c, l, lo, hi)` returns `-phase(j_c + j_l - jh) * ch.ov_hh_tr[(lo,hi),(l,c)]`.
        h.mixed.excite_holes(jh, c, l, lo, hi)
    };
    if strip_f_ov_t2 && jh <= h.cs.k_max {
        // In `mixed/vertices.rs` line 155, `ov_hh` adds:
        //   `+ hh.norm() * sum_{e in virt(kap_l)} f(l, e) * t2(jh, (e, c), (lo, hi)) / (eb.norm() * hh.norm())`
        //   `= + sum_{e} f(l, e) * t2(jh, e, c, lo, hi) / pair_norm(e, c)`.
        // And `excite_holes` multiplies by `-phase(j_c + j_l - jh)`.
        let mut f_term = 0.0;
        if let Some(ev) = h.cs.virt_by_kap.get(&o[l].kappa) {
            for &e in ev {
                let fl = h.f(l, e);
                if fl != 0.0 {
                    f_term += fl * h.ladders.t2(jh, e, c, lo, hi) / pair_norm(e, c);
                }
            }
        }
        val += phase(o[c].j + o[l].j - jh as f64) * f_term;
    }
    sgn * val
}

/// Precomputed factorized `3-body` `Hbar` vertex `W_3^{pp,h} = -(T_2 · g_oovv)` and
/// `W_3^{p,hh} = -(g_oovv · T_2)` plus `W_oooo` hole-ladder matrices (with `-F_hh` included).
struct HoleChannel {
    #[allow(dead_code)]
    j: usize,
    pairs: Vec<(usize, usize)>,
    index: HashMap<(usize, usize), usize>,
    mat: Mat<f64>,
}

/// Factorized `T_2` and `g_oovv` matrices for `W_3^{pp,h}` on `(pair_p, hole_s)` coupled to
/// intermediate hole `h` of symmetry `kap_h`.
struct W3PphBlock {
    /// `(pair_p, hole_s)` rows -> `(p_pair_idx, s_orb, j_p)`.
    entries: Vec<(usize, usize, usize, usize)>, // (a, b, jp, s)
    /// `t[row, h_col]` and `g[row, h_col]`.
    t: Mat<f64>,
    g: Mat<f64>,
}

/// Factorized `T_2` and `g_oovv` matrices for `W_3^{p,hh}` on `(pair_h, part_b)` coupled to
/// intermediate particle `e` of symmetry `kap_e`.
struct W3PhhBlock {
    entries: Vec<(usize, usize, usize, usize)>, // (i, j, jh, b)
    t: Mat<f64>,
    g: Mat<f64>,
}

/// Compact CSR storage for `Core33Plan` column lists (eliminates per-column `Vec` allocations).
#[derive(Default)]
struct C33Cols {
    offsets: Vec<u32>,
    entries: Vec<(u32, u32, f64)>,
}

impl C33Cols {
    fn from_col_iter(iter: impl IntoIterator<Item = Vec<(u32, u32, f64)>>) -> Self {
        let mut offsets = vec![0u32];
        let mut entries = Vec::new();
        for list in iter {
            entries.extend(list);
            offsets.push(entries.len() as u32);
        }
        Self { offsets, entries }
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn col(&self, c: usize) -> &[(u32, u32, f64)] {
        let s = self.offsets[c] as usize;
        let e = self.offsets[c + 1] as usize;
        &self.entries[s..e]
    }
}

/// Pre-grouped valid `(p_pair, h_pair)` hit for `W_vovo` ring contractions (shared across `kph`).
#[derive(Clone, Copy)]
struct PhHit {
    idx: u32,
    p_spec: u16,
    h_spec: u16,
    pa: u16,
    ha: u16,
    w_ph: f64,
}

struct PhGroup {
    jp: u8,
    jh: u8,
    start: u32,
    end: u32,
}

/// Precomputed 9j recoupling table for one `(kph, par)` `W_vovo` block.
struct C33PhBlock {
    kph: usize,
    par: usize,
    j0_min: usize,
    j0_max: usize,
    w9: Vec<f64>,
}

/// Pre-grouped valid hit for `W_3^{pp,h}` or `W_3^{p,hh}` contractions, shared across `kap`
/// blocks of the same parity (zero topological misses during GMRES).
#[derive(Clone, Copy)]
struct W3SharedHit {
    idx: u32,
    pair_id: u32,
    spec_pos: u16,
    pa: u16,
    ha: u16,
    w_ph: f64,
}

struct W3Group {
    j0_2_lo: u8,
    j0_2_hi: u8,
    start: u32,
    end: u32,
}

/// Precomputed per-`kap` row lookup and 9j recoupling table for one `W_3^{pp,h}` or `W_3^{p,hh}`
/// block.
struct C33W3Block {
    kap: i32,
    par: usize,
    j0_2_min: usize,
    j0_2_max: usize,
    n_j0: usize,
    row_of: Vec<u32>,
    w9: Vec<f64>,
}

/// Stack-scoped scatter/gather plan for `Hbar3::apply_33_core` (built once per DIIS/GMRES solve).
#[derive(Default)]
pub(crate) struct Core33Plan {
    p_panels: Vec<(usize, usize, C33Cols)>,
    p_spec: C33Cols,
    h_panels: Vec<(usize, C33Cols)>,
    h_spec: C33Cols,
    n_h_ang: usize,
    ph_groups: [Vec<PhGroup>; 2],
    ph_hits: [Vec<PhHit>; 2],
    ph_blocks: Vec<C33PhBlock>,
    pph_groups: [Vec<W3Group>; 2],
    pph_hits: [Vec<W3SharedHit>; 2],
    w3_pph: Vec<C33W3Block>,
    phh_groups: [Vec<W3Group>; 2],
    phh_hits: [Vec<W3SharedHit>; 2],
    w3_phh: Vec<C33W3Block>,
}

/// Compact CSR storage for unweighted `(idx, row)` hole-panel entries in `Ea33Plan`.
#[derive(Default)]
struct EaHCols {
    offsets: Vec<u32>,
    entries: Vec<(u32, u32)>,
}

impl EaHCols {
    fn from_col_iter(iter: impl IntoIterator<Item = Vec<(u32, u32)>>) -> Self {
        let mut offsets = vec![0u32];
        let mut entries = Vec::new();
        for list in iter {
            entries.extend(list);
            offsets.push(entries.len() as u32);
        }
        Self { offsets, entries }
    }

    #[inline]
    fn ncols(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    #[inline]
    fn col(&self, c: usize) -> &[(u32, u32)] {
        let s = self.offsets[c] as usize;
        let e = self.offsets[c + 1] as usize;
        &self.entries[s..e]
    }
}

/// Stack-scoped scatter/gather plan for `Hbar3::apply_33_ea` (built once per Davidson/GMRES solve).
#[derive(Default)]
pub(crate) struct Ea33Plan {
    p_panels: Vec<(usize, usize, C33Cols)>,
    p_spec: C33Cols,
    h_panels: Vec<(usize, EaHCols)>,
    ph_blocks: Vec<(usize, usize, C33Cols)>,
    w3_pph: Vec<(i32, C33Cols)>,
    w3_phh: Vec<(i32, C33Cols)>,
}

/// GEMM-factorized block for `(jp, par_pq, h_act)` shared by `apply_3_2_ea` Term 1
/// and `apply_12_from_3_ea{,_transpose}` `g_ov_vv`.
struct Ea32VvovBlock {
    w_vvov_mat: Mat<f64>,
    g_ovvv_mat: Mat<f64>,
    n_cols: usize,
    peel_entries: Vec<(u32, u32, u32, f64)>,
    ang_entries: Vec<(u32, u32, u32, f64)>,
}

/// Precomputed per-`kph` GEMM block for Case 2 `(V_oovv * x2) * T_3`.
struct EaT3Case2KBlock {
    kph: usize,
    t3_mat: Mat<f64>,
    id_list: Vec<(usize, usize)>,
    v_mat: Mat<f64>,
    bra_entries: Vec<(u32, u32, u16, f64)>,
}

/// Precomputed `(V_oovv * x2) * T_3` tables (Cases 1, 2, 5) for one `EA` sector.
struct EaT3Plan {
    /// Deduped `(k, l)` active core-hole pairs per `jh`.
    active_h_pairs: HashMap<usize, Vec<(usize, usize)>>,
    /// Case 1: `(jh, k, l, i_orb) -> Vec<(bra_row, sum_w)>`.
    case1: HashMap<(usize, usize, usize, usize), Vec<(u32, f64)>>,
    /// Case 2 per-`kph` GEMM blocks.
    case2_blocks: Vec<EaT3Case2KBlock>,
    /// Case 5: indexed by core orbital `l` -> `Vec<(bra_row, sum_w)>`.
    case5: Vec<Vec<(u32, f64)>>,
}

/// Sub-block for GEMM-factorized `Hbar_{SD,3} * T_3` (`CoreSd3Plan`).
struct CoreSd3SubBlock {
    key_j: usize,
    key_orb: usize,
    pq_list: Vec<(usize, usize)>,
    e_list: Vec<usize>,
    n_cols: usize,
    peel_entries: Vec<(u32, u32, u32, f64)>,
    ang_entries: Vec<(u32, u32, u32, f64)>,
}

/// Stack-scoped GEMM plan for `Hbar_{SD,3} * T_3` (built once per `solve_ccsdt_core_from_ccsd`).
#[derive(Default)]
pub(crate) struct CoreSd3Plan {
    p_blocks: Vec<CoreSd3SubBlock>,
    h_blocks: Vec<CoreSd3SubBlock>,
    singles_entries: Vec<(u32, u32, usize, usize, usize, usize, usize, f64)>,
    doubles_f_entries: Vec<(u32, u32, usize, usize, f64)>,
}

/// Sub-block for GEMM-factorized `R_3^(SD)` (`CoreR3SdPlan`).
struct CoreR3SubBlock {
    key_j: usize,
    key_orb: usize,
    pq_list: Vec<(usize, usize)>,
    dl_list: Vec<usize>,
    col_list: Vec<(usize, usize, usize, usize)>, // (spec_orb, pair_j, p_or_i, q_or_j)
    ang_mat: Mat<f64>,                           // (n_dl, n_cols)
    peel_entries: Vec<(u32, u32, u32, f64)>,     // (st_idx, pq_row, col, wp * wh)
}

/// Stack-scoped GEMM plan for `R_3^(SD)` (built once per `solve_ccsdt_core_from_ccsd`).
#[derive(Default)]
pub(crate) struct CoreR3SdPlan {
    vvov_blocks: Vec<CoreR3SubBlock>,
    vooo_blocks: Vec<CoreR3SubBlock>,
}

/// Per-block timing accumulator used only when `FUGU_PROFILE_SDT=1`.
#[derive(Default)]
pub(crate) struct EaActionProf {
    pub(crate) ea33_ms: f64,
    pub(crate) f12_ms: f64,
    pub(crate) f32_t3_ms: f64,
}

struct EaD3Block {
    key: (usize, usize, usize, usize),  // (j_p, ikm, ikn, iks)
    t_mat: Mat<f64>,                    // (ns, n_cols)
    entries: Vec<(u32, u32, u32, f64)>, // (idx, row = im*nn + in_, col, conv * c_cyc1)
}

struct EaD4Block {
    t_mat: Mat<f64>, // (n_pq, n_ic)
    n_cols: usize,
    ang_entries: Vec<(u32, u32, u32, f64)>, // (ph_slot, ic_i, col, coef)
    peel_entries: Vec<(u32, u32, u32, f64)>, // (idx, pq_r, col, conv)
}

struct EaProjPlan {
    d3_blocks: Vec<EaD3Block>,
    d4_blocks: Vec<EaD4Block>,
    ph_keys: Vec<(usize, usize, usize, usize, usize)>, // (ih1, j2, ikr, ic, ir)
}

/// Stack-scoped plan bundling `Ea33Plan`, GEMM-factorized `vvov`/`ovvv` blocks,
/// flat sparse `f12`/`f32_vooo` lists, GEMM-factorized `D3`/`D4` projection blocks,
/// and Case 1/2/5 `T_3` tables (built once per Davidson/GMRES solve).
pub(crate) struct EaActionPlan {
    ea33: Ea33Plan,
    vvov_blocks: Vec<Ea32VvovBlock>,
    f12_1_entries: Vec<(u32, u32, f64)>,
    f12_2_entries: Vec<(u32, u32, f64)>,
    f32_vooo_entries: Vec<(u32, u32, f64)>,
    proj: EaProjPlan,
    t3_plan: Option<EaT3Plan>,
}

/// Connected `T_3`-induced vertices `M_{e, ij; k}` (`O(o^3 v)`) and `N_{ab, i; c}` (`O(o^2 v^2)`)
/// obtained by contracting scalar `T_3` with `V_oovv` (`<k l || c d>`).
///
/// Enters `R_3`, `A_{3,SD}`, `Hbar_{2p1h, 1p}`, and `Hbar_{3p2h, 2p1h}` identically.
#[derive(Clone, Default)]
pub(in crate::dcb::cc) struct T3InducedVertices {
    /// `M[(jh, i, j, e, k)]` = `<(i, j) jh | W_vooo^(T3) | (e, k) jh>`.
    pub(in crate::dcb::cc) m_map: HashMap<(usize, usize, usize, usize, usize), f64>,
    /// `N[(jp, a, b, i, c)]` = `<(a, b) jp | W_vvov^(T3) | (i, c) jp>`.
    pub(in crate::dcb::cc) n_map: HashMap<(usize, usize, usize, usize, usize), f64>,
}

impl T3InducedVertices {
    #[inline]
    pub(in crate::dcb::cc) fn is_empty(&self) -> bool {
        self.m_map.is_empty() && self.n_map.is_empty()
    }

    #[inline]
    pub(in crate::dcb::cc) fn get_m(
        &self,
        cs: &CoulombSpace,
        jh: usize,
        i: usize,
        j: usize,
        e: usize,
        k: usize,
    ) -> f64 {
        let (lo, hi, sgn) = canon_pair(cs, i, j, jh);
        self.m_map.get(&(jh, lo, hi, e, k)).map_or(0.0, |&v| sgn * v)
    }

    #[inline]
    pub(in crate::dcb::cc) fn get_n(
        &self,
        cs: &CoulombSpace,
        jp: usize,
        a: usize,
        b: usize,
        i: usize,
        c: usize,
    ) -> f64 {
        let (lo, hi, sgn) = canon_pair(cs, a, b, jp);
        self.n_map.get(&(jp, lo, hi, i, c)).map_or(0.0, |&v| sgn * v)
    }
}

/// Compact spherical `J`-coupled intermediates shared with `ea_spherical.rs` for the
/// connected `Hbar_{3p2h, 1p}` block and the 3-body `(down * R_2) * T_2` part of `Hbar_{3p2h, 2p1h}`.
struct SphEaData {
    kappas: Vec<i32>,
    j_pair_max: usize,
    kap_orbs: Vec<Vec<usize>>,
    core_pos: Vec<usize>,
    t2_j: FlatPairMat,
    down_pp_a: Vec<FlatVpp>,
    b_vv_t1: Vec<Vec<Option<Mat<f64>>>>,
    /// Map from radial orbital ID -> `(ik, local_pos)` inside `kap_orbs`.
    orb_kap_loc: Vec<(usize, usize)>,
    /// Precomputed particle-hole recoupled intermediates shared across `build_ea_3_1_matrix` and `apply_3_2_t2_ea`.
    g_ph: HashMap<(usize, usize, usize, usize, usize), Mat<f64>>,
    ghh_ph: HashMap<(usize, usize, usize, usize, usize), Vec<f64>>,
    t2_ph: HashMap<(usize, usize, usize, usize, usize), Mat<f64>>,
}

impl SphEaData {
    fn new(hbar: &RadialHBar<'_>) -> Self {
        let cs = hbar.cs;
        let nc = cs.core_indices.len();
        let kappas: Vec<i32> = cs.virt_by_kap.keys().copied().collect();
        let max_j_virt = kappas.iter().map(|&k| j_from_kappa(k)).fold(0.0_f64, f64::max);
        let max_j_core = cs.core_indices.iter().map(|&id| cs.orbs[id].j).fold(0.0_f64, f64::max);
        let j_pair_max = ((max_j_virt + max_j_virt).max(max_j_virt + max_j_core)).round() as usize;
        let kap_orbs: Vec<Vec<usize>> = kappas.iter().map(|k| cs.virt_by_kap[k].clone()).collect();
        let mut core_pos = vec![usize::MAX; cs.orbs.len()];
        for (i, &c) in cs.core_indices.iter().enumerate() {
            core_pos[c] = i;
        }
        let mut orb_kap_loc = vec![(usize::MAX, usize::MAX); cs.orbs.len()];
        for (ik, orbs) in kap_orbs.iter().enumerate() {
            for (loc, &oid) in orbs.iter().enumerate() {
                orb_kap_loc[oid] = (ik, loc);
            }
        }
        let n_kap = kappas.len();
        let t2_j = FlatPairMat::from_map(
            build_pair_mat_from_fn(cs, &kappas, |j, s, r, a, b| unnorm_t2(hbar, j, s, r, a, b)),
            nc,
            j_pair_max,
            n_kap,
        );
        let down_pp_a: Vec<FlatVpp> = (0..nc)
            .map(|ia| {
                let a = cs.core_indices[ia];
                let m = build_v_pp_from_fn(cs, &kappas, j_pair_max, a, |j, m, n, s, ao| {
                    unnorm_down_pp(hbar, j, m, n, s, ao)
                });
                FlatVpp::from_map(m, j_pair_max, n_kap)
            })
            .collect();
        let down_hc_ab = FlatHcVec::from_map(
            build_hc_from_fn(cs, &kappas, |j, m, c, a, b| unnorm_down_hc(hbar, j, m, c, a, b)),
            nc,
            j_pair_max,
            n_kap,
        );
        let b_vv_t1 = prepack_b_vv(cs, Some(&hbar.core.hbar.t1_coul), &kappas);

        let mut g_ph: HashMap<(usize, usize, usize, usize, usize), Mat<f64>> = HashMap::default();
        for ia_c in 0..nc {
            let ji = cs.orbs[cs.core_indices[ia_c]].j;
            let dpp = &down_pp_a[ia_c];
            for j2 in 0..=j_pair_max {
                let j2f = j2 as f64;
                for ikm in 0..n_kap {
                    let jm = j_from_kappa(kappas[ikm]);
                    let nm = kap_orbs[ikm].len();
                    for ika in 0..n_kap {
                        let ja = j_from_kappa(kappas[ika]);
                        let na = kap_orbs[ika].len();
                        let k_lo = (ji - ja).abs().round() as usize;
                        let k_hi = (ji + ja).round() as usize;
                        for iks in 0..n_kap {
                            let Some(g_mat) = dpp.get(j2, ikm, ika, iks) else { continue };
                            let js = j_from_kappa(kappas[iks]);
                            let ns = g_mat.ncols();
                            let k_lo2 = k_lo.max((jm - js).abs().round() as usize);
                            let k_hi2 = k_hi.min((jm + js).round() as usize);
                            for k in k_lo2..=k_hi2 {
                                let w6 = wigner6j(js, ji, j2f, ja, jm, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt =
                                    -phase(jm + ja + j2f + k as f64) * (2 * j2 + 1) as f64 * w6;
                                let dst = g_ph
                                    .entry((k, iks, ikm, ika, ia_c))
                                    .or_insert_with(|| Mat::zeros(ns * nm, na));
                                for im in 0..nm {
                                    for ia_l in 0..na {
                                        let row_g = im * na + ia_l;
                                        for is_ in 0..ns {
                                            dst[(is_ * nm + im, ia_l)] += wt * g_mat[(row_g, is_)];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut ghh_ph: HashMap<(usize, usize, usize, usize, usize), Vec<f64>> = HashMap::default();
        for ic in 0..nc {
            let jc = cs.orbs[cs.core_indices[ic]].j;
            for ih in 0..nc {
                let jh = cs.orbs[cs.core_indices[ih]].j;
                let j_lo = (jc - jh).abs().round() as usize;
                let j_hi = (jc + jh).round().min(j_pair_max as f64) as usize;
                for j_p in j_lo..=j_hi {
                    let jpf = j_p as f64;
                    for ikb in 0..n_kap {
                        let jb = j_from_kappa(kappas[ikb]);
                        let k_lo_h = (jh - jb).abs().round() as usize;
                        let k_hi_h = (jh + jb).round() as usize;
                        for ia in 0..nc {
                            let Some(vec) = down_hc_ab.get(ic, ih, j_p, ikb, ia) else {
                                continue;
                            };
                            let ja = cs.orbs[cs.core_indices[ia]].j;
                            let nb = vec.len();
                            let k_lo = k_lo_h.max((jc - ja).abs().round() as usize);
                            let k_hi = k_hi_h.min((jc + ja).round() as usize);
                            for k in k_lo..=k_hi {
                                let w6 = wigner6j(jc, jh, jpf, jb, ja, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = (2 * j_p + 1) as f64
                                    * phase(jb + ja - jpf)
                                    * phase(jh + ja + jpf + k as f64)
                                    * phase(jb - jh)
                                    * w6;
                                let dst = ghh_ph
                                    .entry((k, ic, ia, ikb, ih))
                                    .or_insert_with(|| vec![0.0; nb]);
                                for ib_l in 0..nb {
                                    dst[ib_l] += wt * vec[ib_l];
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut t2_ph: HashMap<(usize, usize, usize, usize, usize), Mat<f64>> = HashMap::default();
        for ia in 0..nc {
            let ja = cs.orbs[cs.core_indices[ia]].j;
            for ih in 0..nc {
                let jh = cs.orbs[cs.core_indices[ih]].j;
                let j_lo = (ja - jh).abs().round() as usize;
                let j_hi = (ja + jh).round().min(j_pair_max as f64) as usize;
                for j_r in j_lo..=j_hi {
                    let jrf = j_r as f64;
                    for ikm in 0..n_kap {
                        let jm = j_from_kappa(kappas[ikm]);
                        let k_lo_m = (jm - ja).abs().round() as usize;
                        let k_hi_m = (jm + ja).round() as usize;
                        for ikb in 0..n_kap {
                            let Some(t_mat) = t2_j.get(ia, ih, j_r, ikm, ikb) else {
                                continue;
                            };
                            let jb = j_from_kappa(kappas[ikb]);
                            let (nm, nb) = (t_mat.nrows(), t_mat.ncols());
                            let k_lo = k_lo_m.max((jh - jb).abs().round() as usize);
                            let k_hi = k_hi_m.min((jh + jb).round() as usize);
                            for k in k_lo..=k_hi {
                                let w6 = wigner6j(jm, jb, jrf, jh, ja, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt =
                                    (2 * j_r + 1) as f64 * phase(jb + ja + jrf + k as f64) * w6;
                                let dst = t2_ph
                                    .entry((k, ikm, ia, ikb, ih))
                                    .or_insert_with(|| Mat::zeros(nm, nb));
                                for c in 0..nb {
                                    for r in 0..nm {
                                        dst[(r, c)] += wt * t_mat[(r, c)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Self {
            kappas,
            j_pair_max,
            kap_orbs,
            core_pos,
            t2_j,
            down_pp_a,
            b_vv_t1,
            orb_kap_loc,
            g_ph,
            ghh_ph,
            t2_ph,
        }
    }
}

/// Precomputed `Hbar` intermediates for `CoreT3` (`3p3h`) and `Ea3p2h` (`3p2h`) actions.
pub(in crate::dcb::cc) struct Hbar3<'a> {
    pub(in crate::dcb::cc) hbar: Arc<RadialHBar<'a>>,
    hole_channels: Vec<HoleChannel>,
    hole_ch_map: HashMap<(usize, u8), usize>,
    /// Precomputed `W_3^{pp,h}` keyed by `kap_h` (intermediate hole symmetry).
    w3_pph: BTreeMap<i32, W3PphBlock>,
    /// Precomputed `W_3^{p,hh}` keyed by `kap_e` (intermediate particle symmetry).
    w3_phh: BTreeMap<i32, W3PhhBlock>,
    /// Lazily initialized spherical `J`-coupled intermediates for `EA` blocks only.
    sph: OnceLock<SphEaData>,
}

impl<'a> Hbar3<'a> {
    pub(in crate::dcb::cc) fn new(hbar: Arc<RadialHBar<'a>>, active: &ActiveTriplesSpace) -> Self {
        Self::build_with_options(hbar, active, true, false)
    }

    /// Lightweight `Hbar3` for closed-shell `CCSDT` core iterations: keeps `virtual_matrices`
    /// prepared for fast `r3_33` and restricts `w3_pph`/`w3_phh` virtuals to `active_virt_ids`.
    /// Must be paired with `Core33Plan` built from the same constructor.
    pub(in crate::dcb::cc) fn new_for_core_iter(
        hbar: Arc<RadialHBar<'a>>,
        active: &ActiveTriplesSpace,
    ) -> Self {
        Self::build_with_options(hbar, active, true, true)
    }

    fn build_with_options(
        hbar: Arc<RadialHBar<'a>>,
        active: &ActiveTriplesSpace,
        prepare_vv: bool,
        restrict_w3_virt: bool,
    ) -> Self {
        let cs = hbar.cs;
        // Prepare `W_vvvv + F_vv(1) + F_vv(2)` matrices when requested and within budget.
        if prepare_vv {
            hbar.ladders.prepare_virtual_matrices();
        }
        let w3_virts: &[usize] =
            if restrict_w3_virt { &active.active_virt_ids } else { &cs.virt_indices };

        // Build `W_oooo - F_hh(1) - F_hh(2) + g_oovv * T_2` on `active_core_ids` pairs.
        let mut hole_channels = Vec::new();
        let mut hole_ch_map = HashMap::default();
        let max_jh = active
            .active_core_ids
            .iter()
            .map(|&i| (2.0 * cs.orbs[i].j).round() as usize)
            .max()
            .unwrap_or(0);
        for jh in 0..=max_jh {
            for par in 0u8..=1 {
                let mut pairs = Vec::new();
                let mut index = HashMap::default();
                for (ii, &i) in active.active_core_ids.iter().enumerate() {
                    let oi = &cs.orbs[i];
                    for &j in &active.active_core_ids[ii..] {
                        let oj = &cs.orbs[j];
                        if ((oi.l + oj.l) % 2) as u8 != par {
                            continue;
                        }
                        if !triangle(oi.j, oj.j, jh as f64) {
                            continue;
                        }
                        if i == j && !jh.is_multiple_of(2) {
                            continue;
                        }
                        index.insert((i, j), pairs.len());
                        pairs.push((i, j));
                    }
                }
                if pairs.is_empty() {
                    continue;
                }
                let n = pairs.len();
                let mut mat = Mat::zeros(n, n);
                for (r, &(i, j)) in pairs.iter().enumerate() {
                    let ni = pair_norm(i, j);
                    let ex_bra = -phase(cs.orbs[i].j + cs.orbs[j].j - jh as f64);
                    for (c, &(k, l)) in pairs.iter().enumerate() {
                        let nk = pair_norm(k, l);
                        // Left-action convention: `mat[(r, c)] = <bra (i,j) | W_oooo - F_hh | ket (k,l)>`,
                        // which is the transpose of `ladders.rs::PairChannel::hh` (`<ket | ... | bra>`).
                        let mut v = hbar.ladders.g(jh, k, l, i, j);
                        // Add `sum_{a <= b} g_oovv(jh, k, l, a, b) * t2(jh, a, b, i, j)`.
                        for (ia, &a) in cs.virt_indices.iter().enumerate() {
                            let oa = &cs.orbs[a];
                            for &b in &cs.virt_indices[ia..] {
                                let ob = &cs.orbs[b];
                                if ((oa.l + ob.l) % 2) as u8 != par {
                                    continue;
                                }
                                if !triangle(oa.j, ob.j, jh as f64) {
                                    continue;
                                }
                                if a == b && !jh.is_multiple_of(2) {
                                    continue;
                                }
                                let g = hbar.ladders.oovv(jh, k, l, a, b);
                                if g != 0.0 {
                                    v += g * hbar.ladders.t2(jh, a, b, i, j);
                                }
                            }
                        }
                        // Subtract one-body `<ket | F_hh(1) + F_hh(2) | bra>`.
                        let mut f_sum = 0.0;
                        if j == l {
                            f_sum += hbar.f(k, i);
                        }
                        if i == k {
                            f_sum += hbar.f(l, j);
                        }
                        if i == l {
                            f_sum += ex_bra * hbar.f(k, j);
                        }
                        if j == k {
                            f_sum += ex_bra * hbar.f(l, i);
                        }
                        mat[(r, c)] = v - ni * nk * f_sum;
                    }
                }
                let ch_idx = hole_channels.len();
                hole_ch_map.insert((jh, par), ch_idx);
                hole_channels.push(HoleChannel { j: jh, pairs, index, mat });
            }
        }

        // Factorized `W_3^{pp,h}` blocks keyed by intermediate hole symmetry `kap_h`.
        let mut w3_pph = BTreeMap::new();
        for (&kap_h, h_ids) in &cs.core_by_kap {
            let j_tot = crate::dcb::bspline::j_from_kappa(kap_h);
            let par_tot = (crate::dcb::bspline::l_from_kappa(kap_h) % 2) as u8;
            let mut entries = Vec::new();
            for &s in &active.active_core_ids {
                let os = &cs.orbs[s];
                for (ia, &a) in w3_virts.iter().enumerate() {
                    let oa = &cs.orbs[a];
                    for &b in &w3_virts[ia..] {
                        let ob = &cs.orbs[b];
                        if ((oa.l + ob.l + os.l) % 2) as u8 != par_tot {
                            continue;
                        }
                        let lo = (oa.j - ob.j).abs().max((j_tot - os.j).abs()).round() as usize;
                        let hi = (oa.j + ob.j).min(j_tot + os.j).round() as usize;
                        for jp in (lo..=hi).filter(|k| a != b || k.is_multiple_of(2)) {
                            entries.push((a, b, jp, s));
                        }
                    }
                }
            }
            if entries.is_empty() {
                continue;
            }
            let nr = entries.len();
            let nh = h_ids.len();
            let mut t = Mat::zeros(nr, nh);
            let mut g = Mat::zeros(nr, nh);
            for (r, &(a, b, jp, s)) in entries.iter().enumerate() {
                let jpf = jp as f64;
                let js = cs.orbs[s].j;
                let w_base = phase(jpf + js - j_tot + 1.0) * hat(jpf) / hat(j_tot);
                for (c, &h_int) in h_ids.iter().enumerate() {
                    let w = w_base / pair_norm(h_int, s);
                    t[(r, c)] = w * hbar.ladders.t2(jp, a, b, h_int, s);
                    g[(r, c)] = w * hbar.ladders.oovv(jp, h_int, s, a, b);
                }
            }
            w3_pph.insert(kap_h, W3PphBlock { entries, t, g });
        }

        // Factorized `W_3^{p,hh}` blocks keyed by intermediate particle symmetry `kap_e`.
        let mut w3_phh = BTreeMap::new();
        for (&kap_e, e_ids) in &cs.virt_by_kap {
            let j_tot = crate::dcb::bspline::j_from_kappa(kap_e);
            let par_tot = (crate::dcb::bspline::l_from_kappa(kap_e) % 2) as u8;
            let mut entries = Vec::new();
            for &b in w3_virts {
                let ob = &cs.orbs[b];
                for (ii, &i) in active.active_core_ids.iter().enumerate() {
                    let oi = &cs.orbs[i];
                    for &j in &active.active_core_ids[ii..] {
                        let oj = &cs.orbs[j];
                        if ((oi.l + oj.l + ob.l) % 2) as u8 != par_tot {
                            continue;
                        }
                        let lo = (oi.j - oj.j).abs().max((j_tot - ob.j).abs()).round() as usize;
                        let hi = (oi.j + oj.j).min(j_tot + ob.j).round() as usize;
                        for jh in (lo..=hi).filter(|k| i != j || k.is_multiple_of(2)) {
                            entries.push((i, j, jh, b));
                        }
                    }
                }
            }
            if entries.is_empty() {
                continue;
            }
            let nr = entries.len();
            let ne = e_ids.len();
            let mut t = Mat::zeros(nr, ne);
            let mut g = Mat::zeros(nr, ne);
            for (r, &(i, j, jh, b)) in entries.iter().enumerate() {
                let jhf = jh as f64;
                let w_base = hat(jhf) / hat(j_tot);
                for (c, &e_int) in e_ids.iter().enumerate() {
                    let w = w_base / pair_norm(e_int, b);
                    t[(r, c)] = w * hbar.ladders.t2(jh, e_int, b, i, j);
                    g[(r, c)] = w * hbar.ladders.oovv(jh, i, j, e_int, b);
                }
            }
            w3_phh.insert(kap_e, W3PhhBlock { entries, t, g });
        }

        Self { hbar, hole_channels, hole_ch_map, w3_pph, w3_phh, sph: OnceLock::new() }
    }

    #[inline]
    fn sph(&self) -> &SphEaData {
        self.sph.get_or_init(|| SphEaData::new(&self.hbar))
    }

    /// Build a stack-scoped `Core33Plan` for repeated `apply_33_core` calls on `basis`.
    pub(crate) fn build_core_33_plan(&self, basis: &CoreT3Basis) -> Core33Plan {
        if basis.is_empty() {
            return Core33Plan::default();
        }
        let h = &self.hbar;
        let cs = h.cs;
        assert!(cs.orbs.len() < 1024, "Core33Plan bit-packed key requires < 1024 orbitals");
        let nv = cs.virt_indices.len();
        let kf = basis.k as f64;

        // 1. Particle part: `(W_vvvv + F_vv(1) + F_vv(2)) - F_vv(r)`.
        let (p_panels, p_spec) = {
            let mut p_panels_map: HashMap<
                (usize, usize),
                HashMap<(usize, usize, i32), Vec<(u32, u32, f64)>>,
            > = HashMap::default();
            let mut p_spec_map: HashMap<(usize, usize, usize, usize, i32), Vec<(u32, u32, f64)>> =
                HashMap::default();
            for (idx, st) in basis.states.iter().enumerate() {
                let p_tr = &basis.particles[st.p_idx];
                for pp in &p_tr.peel {
                    let (ch, row, rows) = h.ladders.particle_row(pp.j, pp.p, pp.q);
                    p_panels_map
                        .entry((ch, rows))
                        .or_default()
                        .entry((st.h_idx, pp.spectator, p_tr.j2))
                        .or_default()
                        .push((idx as u32, row as u32, pp.weight));
                    p_spec_map.entry((st.h_idx, pp.p, pp.q, pp.j, p_tr.j2)).or_default().push((
                        idx as u32,
                        pp.spectator as u32,
                        pp.weight,
                    ));
                }
            }
            let p_panels = p_panels_map
                .into_iter()
                .map(|((ch, rows), cols)| (ch, rows, C33Cols::from_col_iter(cols.into_values())))
                .collect();
            let p_spec = C33Cols::from_col_iter(p_spec_map.into_values());
            (p_panels, p_spec)
        };

        // 2. Hole part: `(W_oooo - F_hh(1) - F_hh(2)) + F_hh(s)`.
        let (h_panels, h_spec) = {
            let mut h_panels_map: HashMap<
                usize,
                HashMap<(usize, usize, i32), Vec<(u32, u32, f64)>>,
            > = HashMap::default();
            let mut h_spec_map: HashMap<(usize, usize, usize, usize, i32), Vec<(u32, u32, f64)>> =
                HashMap::default();
            for (idx, st) in basis.states.iter().enumerate() {
                let h_tr = &basis.holes[st.h_idx];
                for hh in &h_tr.peel {
                    let par = ((cs.orbs[hh.p].l + cs.orbs[hh.q].l) % 2) as u8;
                    let ch_idx = self.hole_ch_map[&(hh.j, par)];
                    let row = self.hole_channels[ch_idx].index[&(hh.p, hh.q)];
                    h_panels_map
                        .entry(ch_idx)
                        .or_default()
                        .entry((st.p_idx, hh.spectator, h_tr.j2))
                        .or_default()
                        .push((idx as u32, row as u32, hh.weight));
                    h_spec_map.entry((st.p_idx, hh.p, hh.q, hh.j, h_tr.j2)).or_default().push((
                        idx as u32,
                        hh.spectator as u32,
                        hh.weight,
                    ));
                }
            }
            let h_panels = h_panels_map
                .into_iter()
                .map(|(ch_idx, cols)| (ch_idx, C33Cols::from_col_iter(cols.into_values())))
                .collect();
            let h_spec = C33Cols::from_col_iter(h_spec_map.into_values());
            (h_panels, h_spec)
        };

        // Shared local topology (dropped before returning) for pre-grouping valid hits.
        #[derive(Clone, Copy)]
        struct LocalPeel {
            tri_idx: u32,
            pair_id: u32,
            spec_pos: u16,
            spec_l_par: u8,
            ang_id: u16,
            weight: f64,
        }
        let n_p = basis.particles.len();
        let n_h = basis.holes.len();
        let nc = cs.core_indices.len();
        let mut state_of = vec![u32::MAX; n_p * n_h];
        for (idx, st) in basis.states.iter().enumerate() {
            state_of[st.p_idx * n_h + st.h_idx] = idx as u32;
        }

        let mut p_pair_map: HashMap<(usize, usize, usize), u32> = HashMap::default();
        let mut p_pair_jp: Vec<u8> = Vec::new();
        let mut p_pair_par: Vec<u8> = Vec::new();
        let mut p_by_pair: Vec<Vec<LocalPeel>> = Vec::new();
        let mut p_by_spec: Vec<Vec<LocalPeel>> = vec![Vec::new(); nv];
        let mut p_ang_map: HashMap<(usize, u8, i32), u16> = HashMap::default();
        let mut p_angs: Vec<(usize, u8, i32)> = Vec::new();
        for (p_idx, p_tr) in basis.particles.iter().enumerate() {
            for pp in &p_tr.peel {
                let pair_id = *p_pair_map.entry((pp.p, pp.q, pp.j)).or_insert_with(|| {
                    let id = p_pair_jp.len() as u32;
                    p_pair_jp.push(pp.j as u8);
                    p_pair_par.push(((cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2) as u8);
                    p_by_pair.push(Vec::new());
                    id
                });
                let jr2 = (2.0 * cs.orbs[pp.spectator].j).round() as u8;
                let ang_id = *p_ang_map.entry((pp.j, jr2, p_tr.j2)).or_insert_with(|| {
                    let id = p_angs.len();
                    assert!(id < u16::MAX as usize, "Core33Plan p_angs overflow");
                    p_angs.push((pp.j, jr2, p_tr.j2));
                    id as u16
                });
                let spec_pos = h.pos[pp.spectator];
                let peel = LocalPeel {
                    tri_idx: p_idx as u32,
                    pair_id,
                    spec_pos: spec_pos as u16,
                    spec_l_par: (cs.orbs[pp.spectator].l % 2) as u8,
                    ang_id,
                    weight: pp.weight,
                };
                p_by_pair[pair_id as usize].push(peel);
                p_by_spec[spec_pos].push(peel);
            }
        }

        let mut h_pair_map: HashMap<(usize, usize, usize), u32> = HashMap::default();
        let mut h_pair_jh: Vec<u8> = Vec::new();
        let mut h_pair_par: Vec<u8> = Vec::new();
        let mut h_by_pair: Vec<Vec<LocalPeel>> = Vec::new();
        let mut h_by_spec: Vec<Vec<LocalPeel>> = vec![Vec::new(); nc];
        let mut h_ang_map: HashMap<(usize, u8, i32), u16> = HashMap::default();
        let mut h_angs: Vec<(usize, u8, i32)> = Vec::new();
        for (h_idx, h_tr) in basis.holes.iter().enumerate() {
            for hh in &h_tr.peel {
                let pair_id = *h_pair_map.entry((hh.p, hh.q, hh.j)).or_insert_with(|| {
                    let id = h_pair_jh.len() as u32;
                    h_pair_jh.push(hh.j as u8);
                    h_pair_par.push(((cs.orbs[hh.p].l + cs.orbs[hh.q].l) % 2) as u8);
                    h_by_pair.push(Vec::new());
                    id
                });
                let js2 = (2.0 * cs.orbs[hh.spectator].j).round() as u8;
                let ang_id = *h_ang_map.entry((hh.j, js2, h_tr.j2)).or_insert_with(|| {
                    let id = h_angs.len();
                    assert!(id < u16::MAX as usize, "Core33Plan h_angs overflow");
                    h_angs.push((hh.j, js2, h_tr.j2));
                    id as u16
                });
                let spec_pos = h.pos[hh.spectator];
                let peel = LocalPeel {
                    tri_idx: h_idx as u32,
                    pair_id,
                    spec_pos: spec_pos as u16,
                    spec_l_par: (cs.orbs[hh.spectator].l % 2) as u8,
                    ang_id,
                    weight: hh.weight,
                };
                h_by_pair[pair_id as usize].push(peel);
                h_by_spec[spec_pos].push(peel);
            }
        }
        let n_p_ang = p_angs.len();
        let n_h_ang = h_angs.len();
        let n_p_pairs = p_pair_jp.len();
        let n_h_pairs = h_pair_jh.len();

        // Pre-group valid `(p_pair, h_pair)` hits once per parity (shared across all `kph`).
        let mut ph_groups: [Vec<PhGroup>; 2] = [Vec::new(), Vec::new()];
        let mut ph_hits: [Vec<PhHit>; 2] = [Vec::new(), Vec::new()];
        let mut ph_buf: [Vec<PhHit>; 2] = [Vec::new(), Vec::new()];
        for p_pair_id in 0..n_p_pairs {
            let jp = p_pair_jp[p_pair_id];
            let peels_p = &p_by_pair[p_pair_id];
            for h_pair_id in 0..n_h_pairs {
                let jh = h_pair_jh[h_pair_id];
                let peels_h = &h_by_pair[h_pair_id];
                ph_buf[0].clear();
                ph_buf[1].clear();
                for pp in peels_p {
                    let s_base = pp.tri_idx as usize * n_h;
                    for hh in peels_h {
                        let idx = state_of[s_base + hh.tri_idx as usize];
                        if idx == u32::MAX {
                            continue;
                        }
                        let par = (pp.spec_l_par ^ hh.spec_l_par) as usize;
                        ph_buf[par].push(PhHit {
                            idx,
                            p_spec: pp.spec_pos,
                            h_spec: hh.spec_pos,
                            pa: pp.ang_id,
                            ha: hh.ang_id,
                            w_ph: pp.weight * hh.weight,
                        });
                    }
                }
                for par in 0..2 {
                    if !ph_buf[par].is_empty() {
                        let start = ph_hits[par].len() as u32;
                        ph_hits[par].extend_from_slice(&ph_buf[par]);
                        let end = ph_hits[par].len() as u32;
                        ph_groups[par].push(PhGroup { jp, jh, start, end });
                    }
                }
            }
        }
        for par in 0..2 {
            ph_hits[par].shrink_to_fit();
            ph_groups[par].shrink_to_fit();
        }

        // 3. Particle-hole ring `W_vovo` via precomputed 9j tables per `(kph, par)`.
        let mut ph_blocks = Vec::new();
        for kph in 0..=cs.k_max {
            let has_p0 = h.core.hbar.w_ph_bar[kph][0].mat().nrows() > 0;
            let has_p1 = h.core.hbar.w_ph_bar[kph][1].mat().nrows() > 0;
            if !has_p0 && !has_p1 {
                continue;
            }
            let j0_min = kph.abs_diff(basis.k);
            let j0_max = kph + basis.k;
            let n_j0 = j0_max - j0_min + 1;
            let mut w9 = vec![0.0_f64; n_p_ang * n_h_ang * n_j0];
            for (pa, &(jp_i, jr2, p_j2)) in p_angs.iter().enumerate() {
                let jp = jp_i as f64;
                let jr = 0.5 * f64::from(jr2);
                let big_p = 0.5 * f64::from(p_j2);
                for (ha, &(jh_i, js2, h_j2)) in h_angs.iter().enumerate() {
                    let js = 0.5 * f64::from(js2);
                    let k_lo = (jr - js).abs().round() as usize;
                    let k_hi = (jr + js).round() as usize;
                    if kph < k_lo || kph > k_hi {
                        continue;
                    }
                    let jh = jh_i as f64;
                    let big_h = 0.5 * f64::from(h_j2);
                    let base = (pa * n_h_ang + ha) * n_j0;
                    for slot in 0..n_j0 {
                        let j0 = j0_min + slot;
                        if j0 < jp_i.abs_diff(jh_i)
                            || j0 > jp_i + jh_i
                            || !triangle(j0 as f64, kph as f64, kf)
                        {
                            continue;
                        }
                        let c9 = w9j_ph(jp, jr, big_p, jh, js, big_h, j0 as f64, kph as f64, kf);
                        if c9.abs() > 1e-16 {
                            w9[base + slot] = c9;
                        }
                    }
                }
            }
            let mut w9_opt = Some(w9);
            for (par, present) in [(0usize, has_p0), (1usize, has_p1)] {
                if !present {
                    continue;
                }
                let blk_w9 = if par == 0 && has_p1 {
                    w9_opt.as_ref().expect("w9 available").clone()
                } else {
                    w9_opt.take().expect("w9 available")
                };
                ph_blocks.push(C33PhBlock { kph, par, j0_min, j0_max, w9: blk_w9 });
            }
        }

        // 4. Connected 3-body `W_3^{pp,h}` and `W_3^{p,hh}` with parity-shared zero-miss hits.
        let mut w3_pph = Vec::new();
        let mut has_pph = vec![false; n_p_pairs * nc];
        for (&kap_h, blk) in &self.w3_pph {
            let mut row_of = vec![u32::MAX; n_p_pairs * nc];
            let mut any_row = false;
            for (r, &(p, q, jp, h_orb)) in blk.entries.iter().enumerate() {
                if let Some(&pid) = p_pair_map.get(&(p, q, jp)) {
                    let slot = pid as usize * nc + h.pos[h_orb];
                    row_of[slot] = r as u32;
                    has_pph[slot] = true;
                    any_row = true;
                }
            }
            if !any_row {
                continue;
            }
            let par = crate::dcb::bspline::l_from_kappa(kap_h) % 2;
            let j_int = j_from_kappa(kap_h);
            let j0_2_min = ((j_int - kf).abs() * 2.0).round() as usize;
            let j0_2_max = ((j_int + kf) * 2.0).round() as usize;
            let n_j0 = (j0_2_max - j0_2_min) / 2 + 1;
            let mut w9 = vec![0.0_f64; n_p_ang * n_h_ang * n_j0];
            for (pa, &(jp_i, jr2, p_j2)) in p_angs.iter().enumerate() {
                let jp = jp_i as f64;
                let jr = 0.5 * f64::from(jr2);
                let big_p = 0.5 * f64::from(p_j2);
                for (ha, &(jh_i, js2, h_j2)) in h_angs.iter().enumerate() {
                    let jh = jh_i as f64;
                    let js = 0.5 * f64::from(js2);
                    let big_h = 0.5 * f64::from(h_j2);
                    let lo = ((jr - jh).abs() * 2.0).round() as usize;
                    let hi = ((jr + jh) * 2.0).round() as usize;
                    let base = (pa * n_h_ang + ha) * n_j0;
                    for slot in 0..n_j0 {
                        let j0_2 = j0_2_min + 2 * slot;
                        if j0_2 < lo || j0_2 > hi {
                            continue;
                        }
                        let j0 = 0.5 * (j0_2 as f64);
                        if !triangle(j0, j_int, kf) {
                            continue;
                        }
                        let val = c_swap(jh, js, big_h)
                            * hat(big_p)
                            * hat(big_h)
                            * hat(j_int)
                            * hat(j0)
                            * wigner9j(jp, jr, big_p, js, jh, big_h, j_int, j0, kf);
                        if val.abs() > 1e-16 {
                            w9[base + slot] = val;
                        }
                    }
                }
            }
            w3_pph.push(C33W3Block { kap: kap_h, par, j0_2_min, j0_2_max, n_j0, row_of, w9 });
        }
        let mut pph_groups: [Vec<W3Group>; 2] = [Vec::new(), Vec::new()];
        let mut pph_hits: [Vec<W3SharedHit>; 2] = [Vec::new(), Vec::new()];
        if !w3_pph.is_empty() {
            let mut buf: [Vec<W3SharedHit>; 2] = [Vec::new(), Vec::new()];
            for (p_spec_pos, peels_p) in p_by_spec.iter().enumerate() {
                if peels_p.is_empty() {
                    continue;
                }
                let jr2 = (2.0 * cs.orbs[cs.virt_indices[p_spec_pos]].j).round() as usize;
                for (h_pair_id, peels_h) in h_by_pair.iter().enumerate() {
                    let jh = h_pair_jh[h_pair_id] as usize;
                    let j0_2_lo_raw = jr2.abs_diff(2 * jh);
                    let j0_2_hi_raw = jr2 + 2 * jh;
                    assert!(j0_2_hi_raw < 256, "W3Group j0_2 overflow");
                    buf[0].clear();
                    buf[1].clear();
                    for pp in peels_p {
                        let s_base = pp.tri_idx as usize * n_h;
                        let r_base = pp.pair_id as usize * nc;
                        let p_par = p_pair_par[pp.pair_id as usize];
                        for hh in peels_h {
                            let idx = state_of[s_base + hh.tri_idx as usize];
                            if idx == u32::MAX || !has_pph[r_base + hh.spec_pos as usize] {
                                continue;
                            }
                            let par = (p_par ^ hh.spec_l_par) as usize;
                            buf[par].push(W3SharedHit {
                                idx,
                                pair_id: pp.pair_id,
                                spec_pos: hh.spec_pos,
                                pa: pp.ang_id,
                                ha: hh.ang_id,
                                w_ph: pp.weight * hh.weight,
                            });
                        }
                    }
                    for par in 0..2 {
                        if !buf[par].is_empty() {
                            let start = pph_hits[par].len() as u32;
                            pph_hits[par].extend_from_slice(&buf[par]);
                            let end = pph_hits[par].len() as u32;
                            pph_groups[par].push(W3Group {
                                j0_2_lo: j0_2_lo_raw as u8,
                                j0_2_hi: j0_2_hi_raw as u8,
                                start,
                                end,
                            });
                        }
                    }
                }
            }
            for par in 0..2 {
                pph_hits[par].shrink_to_fit();
                pph_groups[par].shrink_to_fit();
            }
        }

        let mut w3_phh = Vec::new();
        let mut has_phh = vec![false; n_h_pairs * nv];
        for (&kap_e, blk) in &self.w3_phh {
            let mut row_of = vec![u32::MAX; n_h_pairs * nv];
            let mut any_row = false;
            for (r, &(hp, hq, jh, p_orb)) in blk.entries.iter().enumerate() {
                if let Some(&hid) = h_pair_map.get(&(hp, hq, jh)) {
                    let slot = hid as usize * nv + h.pos[p_orb];
                    row_of[slot] = r as u32;
                    has_phh[slot] = true;
                    any_row = true;
                }
            }
            if !any_row {
                continue;
            }
            let par = crate::dcb::bspline::l_from_kappa(kap_e) % 2;
            let j_int = j_from_kappa(kap_e);
            let j0_2_min = ((j_int - kf).abs() * 2.0).round() as usize;
            let j0_2_max = ((j_int + kf) * 2.0).round() as usize;
            let n_j0 = (j0_2_max - j0_2_min) / 2 + 1;
            let mut w9 = vec![0.0_f64; n_p_ang * n_h_ang * n_j0];
            for (pa, &(jp_i, jr2, p_j2)) in p_angs.iter().enumerate() {
                let jp = jp_i as f64;
                let jr = 0.5 * f64::from(jr2);
                let big_p = 0.5 * f64::from(p_j2);
                for (ha, &(jh_i, js2, h_j2)) in h_angs.iter().enumerate() {
                    let jh = jh_i as f64;
                    let js = 0.5 * f64::from(js2);
                    let big_h = 0.5 * f64::from(h_j2);
                    let lo = ((jp - js).abs() * 2.0).round() as usize;
                    let hi = ((jp + js) * 2.0).round() as usize;
                    let base = (pa * n_h_ang + ha) * n_j0;
                    for slot in 0..n_j0 {
                        let j0_2 = j0_2_min + 2 * slot;
                        if j0_2 < lo || j0_2 > hi {
                            continue;
                        }
                        let j0 = 0.5 * (j0_2 as f64);
                        if !triangle(j0, j_int, kf) {
                            continue;
                        }
                        let val = c_swap(jp, jr, big_p)
                            * hat(big_p)
                            * hat(big_h)
                            * hat(j_int)
                            * hat(j0)
                            * wigner9j(jr, jp, big_p, jh, js, big_h, j_int, j0, kf);
                        if val.abs() > 1e-16 {
                            w9[base + slot] = val;
                        }
                    }
                }
            }
            w3_phh.push(C33W3Block { kap: kap_e, par, j0_2_min, j0_2_max, n_j0, row_of, w9 });
        }
        let mut phh_groups: [Vec<W3Group>; 2] = [Vec::new(), Vec::new()];
        let mut phh_hits: [Vec<W3SharedHit>; 2] = [Vec::new(), Vec::new()];
        if !w3_phh.is_empty() {
            let mut buf: [Vec<W3SharedHit>; 2] = [Vec::new(), Vec::new()];
            for (p_pair_id, peels_p) in p_by_pair.iter().enumerate() {
                let jp = p_pair_jp[p_pair_id] as usize;
                for (h_spec_pos, peels_h) in h_by_spec.iter().enumerate() {
                    if peels_h.is_empty() {
                        continue;
                    }
                    let js2 = (2.0 * cs.orbs[cs.core_indices[h_spec_pos]].j).round() as usize;
                    let j0_2_lo_raw = (2 * jp).abs_diff(js2);
                    let j0_2_hi_raw = 2 * jp + js2;
                    assert!(j0_2_hi_raw < 256, "W3Group j0_2 overflow");
                    buf[0].clear();
                    buf[1].clear();
                    for pp in peels_p {
                        let s_base = pp.tri_idx as usize * n_h;
                        let sp = pp.spec_pos as usize;
                        let p_spec_par = pp.spec_l_par;
                        for hh in peels_h {
                            let idx = state_of[s_base + hh.tri_idx as usize];
                            if idx == u32::MAX || !has_phh[hh.pair_id as usize * nv + sp] {
                                continue;
                            }
                            let par = (h_pair_par[hh.pair_id as usize] ^ p_spec_par) as usize;
                            buf[par].push(W3SharedHit {
                                idx,
                                pair_id: hh.pair_id,
                                spec_pos: pp.spec_pos,
                                pa: pp.ang_id,
                                ha: hh.ang_id,
                                w_ph: pp.weight * hh.weight,
                            });
                        }
                    }
                    for par in 0..2 {
                        if !buf[par].is_empty() {
                            let start = phh_hits[par].len() as u32;
                            phh_hits[par].extend_from_slice(&buf[par]);
                            let end = phh_hits[par].len() as u32;
                            phh_groups[par].push(W3Group {
                                j0_2_lo: j0_2_lo_raw as u8,
                                j0_2_hi: j0_2_hi_raw as u8,
                                start,
                                end,
                            });
                        }
                    }
                }
            }
            for par in 0..2 {
                phh_hits[par].shrink_to_fit();
                phh_groups[par].shrink_to_fit();
            }
        }

        Core33Plan {
            p_panels,
            p_spec,
            h_panels,
            h_spec,
            n_h_ang,
            ph_groups,
            ph_hits,
            ph_blocks,
            pph_groups,
            pph_hits,
            w3_pph,
            phh_groups,
            phh_hits,
            w3_phh,
        }
    }

    pub(crate) fn apply_33_core_with_plan(
        &self,
        plan: &Core33Plan,
        dim: usize,
        x: &[f64],
        transpose: bool,
    ) -> Vec<f64> {
        let mut y = vec![0.0; dim];
        if dim == 0 || x.iter().all(|&v| v == 0.0) {
            return y;
        }
        let h = &self.hbar;
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let n_h_ang = plan.n_h_ang;

        #[derive(Clone, Copy)]
        enum C33Job {
            Particle(usize, usize, usize),
            Hole(usize, usize, usize),
            Ph(usize, usize, usize),
            Pph(usize, usize, usize),
            Phh(usize, usize, usize),
            PSpec(usize, usize),
            HSpec(usize, usize),
        }

        const TILE: usize = 256;
        const G_CHUNK: usize = 256;
        let mut jobs = Vec::new();
        for (i, (_, _, cols)) in plan.p_panels.iter().enumerate() {
            let n = cols.ncols();
            for c0 in (0..n).step_by(TILE) {
                jobs.push(C33Job::Particle(i, c0, (c0 + TILE).min(n)));
            }
        }
        for (i, (_, cols)) in plan.h_panels.iter().enumerate() {
            let n = cols.ncols();
            for c0 in (0..n).step_by(TILE) {
                jobs.push(C33Job::Hole(i, c0, (c0 + TILE).min(n)));
            }
        }
        for (i, blk) in plan.ph_blocks.iter().enumerate() {
            let n = plan.ph_groups[blk.par].len();
            for g0 in (0..n).step_by(G_CHUNK) {
                jobs.push(C33Job::Ph(i, g0, (g0 + G_CHUNK).min(n)));
            }
        }
        for (i, blk) in plan.w3_pph.iter().enumerate() {
            let n = plan.pph_groups[blk.par].len();
            for g0 in (0..n).step_by(G_CHUNK) {
                jobs.push(C33Job::Pph(i, g0, (g0 + G_CHUNK).min(n)));
            }
        }
        for (i, blk) in plan.w3_phh.iter().enumerate() {
            let n = plan.phh_groups[blk.par].len();
            for g0 in (0..n).step_by(G_CHUNK) {
                jobs.push(C33Job::Phh(i, g0, (g0 + G_CHUNK).min(n)));
            }
        }
        let n_pspec = plan.p_spec.ncols();
        for g0 in (0..n_pspec).step_by(TILE) {
            jobs.push(C33Job::PSpec(g0, (g0 + TILE).min(n_pspec)));
        }
        let n_hspec = plan.h_spec.ncols();
        for g0 in (0..n_hspec).step_by(TILE) {
            jobs.push(C33Job::HSpec(g0, (g0 + TILE).min(n_hspec)));
        }

        let run_job = |acc: &mut [f64], job: C33Job| match job {
            C33Job::Particle(i, c0, c1) => {
                let (ch, rows, ref cols) = plan.p_panels[i];
                let ncols = c1 - c0;
                let mut x_mat = Mat::zeros(rows, ncols);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        x_mat[(row as usize, c)] += w * x[idx as usize];
                    }
                }
                let mut y_mat = Mat::zeros(rows, ncols);
                h.ladders.particle_action(ch, &x_mat, &mut y_mat, transpose);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        acc[idx as usize] += w * y_mat[(row as usize, c)];
                    }
                }
            }
            C33Job::Hole(i, c0, c1) => {
                let (ch_idx, ref cols) = plan.h_panels[i];
                let ch = &self.hole_channels[ch_idx];
                let nrows = ch.pairs.len();
                let ncols = c1 - c0;
                let mut x_mat = Mat::zeros(nrows, ncols);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        x_mat[(row as usize, c)] += w * x[idx as usize];
                    }
                }
                let y_mat =
                    if transpose { matmul_tr_a(&ch.mat, &x_mat) } else { matmul(&ch.mat, &x_mat) };
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        acc[idx as usize] += w * y_mat[(row as usize, c)];
                    }
                }
            }
            C33Job::Ph(i, g0, g1) => {
                let blk = &plan.ph_blocks[i];
                let ph_mat = h.core.hbar.w_ph_bar[blk.kph][blk.par].mat();
                let row_of = h.core.hbar.w_ph_bar[blk.kph][blk.par].row_of();
                let nrows = ph_mat.nrows();
                let n_j0 = blk.j0_max - blk.j0_min + 1;
                let all_hits = &plan.ph_hits[blk.par];
                let mut tile_col_offsets = vec![0usize];
                let mut tile_entries: Vec<(u32, u32, f64)> = Vec::new();
                let mut row_hits: Vec<(u32, u32, u16, u16, f64)> = Vec::new();
                let flush =
                    |acc: &mut [f64], offsets: &mut Vec<usize>, ents: &mut Vec<(u32, u32, f64)>| {
                        let ncols = offsets.len() - 1;
                        if ncols == 0 {
                            return;
                        }
                        let mut x_mat = Mat::zeros(nrows, ncols);
                        for c in 0..ncols {
                            for &(idx, row, w) in &ents[offsets[c]..offsets[c + 1]] {
                                x_mat[(row as usize, c)] += w * x[idx as usize];
                            }
                        }
                        let y_mat = if transpose {
                            matmul_tr_a(ph_mat, &x_mat)
                        } else {
                            matmul(ph_mat, &x_mat)
                        };
                        for c in 0..ncols {
                            for &(idx, row, w) in &ents[offsets[c]..offsets[c + 1]] {
                                acc[idx as usize] += w * y_mat[(row as usize, c)];
                            }
                        }
                        offsets.truncate(1);
                        ents.clear();
                    };
                for grp in &plan.ph_groups[blk.par][g0..g1] {
                    let jp = grp.jp as usize;
                    let jh = grp.jh as usize;
                    let j0_lo = jp.abs_diff(jh).max(blk.j0_min);
                    let j0_hi = (jp + jh).min(blk.j0_max);
                    if j0_lo > j0_hi {
                        continue;
                    }
                    row_hits.clear();
                    for hit in &all_hits[grp.start as usize..grp.end as usize] {
                        let row = row_of[hit.h_spec as usize * nv + hit.p_spec as usize];
                        if row != usize::MAX {
                            row_hits.push((hit.idx, row as u32, hit.pa, hit.ha, hit.w_ph));
                        }
                    }
                    if row_hits.is_empty() {
                        continue;
                    }
                    for j0 in j0_lo..=j0_hi {
                        let slot = j0 - blk.j0_min;
                        let col_start = tile_entries.len();
                        for &(idx, row, pa, ha, w_ph) in &row_hits {
                            let c9 = blk.w9[(pa as usize * n_h_ang + ha as usize) * n_j0 + slot];
                            if c9 != 0.0 {
                                tile_entries.push((idx, row, w_ph * c9));
                            }
                        }
                        if tile_entries.len() > col_start {
                            tile_col_offsets.push(tile_entries.len());
                            if tile_col_offsets.len() - 1 == TILE {
                                flush(acc, &mut tile_col_offsets, &mut tile_entries);
                            }
                        }
                    }
                }
                flush(acc, &mut tile_col_offsets, &mut tile_entries);
            }
            C33Job::Pph(i, g0, g1) => {
                let blk = &plan.w3_pph[i];
                let w3 = &self.w3_pph[&blk.kap];
                let nr = w3.entries.len();
                let (left, right) = if transpose { (&w3.g, &w3.t) } else { (&w3.t, &w3.g) };
                let n_j0 = blk.n_j0;
                let all_hits = &plan.pph_hits[blk.par];
                let mut tile_col_offsets = vec![0usize];
                let mut tile_entries: Vec<(u32, u32, f64)> = Vec::new();
                let mut row_hits: Vec<(u32, u32, u16, u16, f64)> = Vec::new();
                let flush =
                    |acc: &mut [f64], offsets: &mut Vec<usize>, ents: &mut Vec<(u32, u32, f64)>| {
                        let ncols = offsets.len() - 1;
                        if ncols == 0 {
                            return;
                        }
                        let mut x_mat = Mat::zeros(nr, ncols);
                        for c in 0..ncols {
                            for &(idx, row, w) in &ents[offsets[c]..offsets[c + 1]] {
                                x_mat[(row as usize, c)] += w * x[idx as usize];
                            }
                        }
                        let tmp = matmul_tr_a(right, &x_mat);
                        let y_mat = matmul(left, &tmp);
                        for c in 0..ncols {
                            for &(idx, row, w) in &ents[offsets[c]..offsets[c + 1]] {
                                acc[idx as usize] -= w * y_mat[(row as usize, c)];
                            }
                        }
                        offsets.truncate(1);
                        ents.clear();
                    };
                for grp in &plan.pph_groups[blk.par][g0..g1] {
                    let j0_2_lo = (grp.j0_2_lo as usize).max(blk.j0_2_min);
                    let j0_2_hi = (grp.j0_2_hi as usize).min(blk.j0_2_max);
                    if j0_2_lo > j0_2_hi {
                        continue;
                    }
                    row_hits.clear();
                    for hit in &all_hits[grp.start as usize..grp.end as usize] {
                        let row = blk.row_of[hit.pair_id as usize * nc + hit.spec_pos as usize];
                        if row != u32::MAX {
                            row_hits.push((hit.idx, row, hit.pa, hit.ha, hit.w_ph));
                        }
                    }
                    if row_hits.is_empty() {
                        continue;
                    }
                    for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                        let slot = (j0_2 - blk.j0_2_min) / 2;
                        let col_start = tile_entries.len();
                        for &(idx, row, pa, ha, w_ph) in &row_hits {
                            let w9 = blk.w9[(pa as usize * n_h_ang + ha as usize) * n_j0 + slot];
                            if w9 != 0.0 {
                                tile_entries.push((idx, row, w_ph * w9));
                            }
                        }
                        if tile_entries.len() > col_start {
                            tile_col_offsets.push(tile_entries.len());
                            if tile_col_offsets.len() - 1 == TILE {
                                flush(acc, &mut tile_col_offsets, &mut tile_entries);
                            }
                        }
                    }
                }
                flush(acc, &mut tile_col_offsets, &mut tile_entries);
            }
            C33Job::Phh(i, g0, g1) => {
                let blk = &plan.w3_phh[i];
                let w3 = &self.w3_phh[&blk.kap];
                let nr = w3.entries.len();
                let (left, right) = if transpose { (&w3.g, &w3.t) } else { (&w3.t, &w3.g) };
                let n_j0 = blk.n_j0;
                let all_hits = &plan.phh_hits[blk.par];
                let mut tile_col_offsets = vec![0usize];
                let mut tile_entries: Vec<(u32, u32, f64)> = Vec::new();
                let mut row_hits: Vec<(u32, u32, u16, u16, f64)> = Vec::new();
                let flush =
                    |acc: &mut [f64], offsets: &mut Vec<usize>, ents: &mut Vec<(u32, u32, f64)>| {
                        let ncols = offsets.len() - 1;
                        if ncols == 0 {
                            return;
                        }
                        let mut x_mat = Mat::zeros(nr, ncols);
                        for c in 0..ncols {
                            for &(idx, row, w) in &ents[offsets[c]..offsets[c + 1]] {
                                x_mat[(row as usize, c)] += w * x[idx as usize];
                            }
                        }
                        let tmp = matmul_tr_a(right, &x_mat);
                        let y_mat = matmul(left, &tmp);
                        for c in 0..ncols {
                            for &(idx, row, w) in &ents[offsets[c]..offsets[c + 1]] {
                                acc[idx as usize] -= w * y_mat[(row as usize, c)];
                            }
                        }
                        offsets.truncate(1);
                        ents.clear();
                    };
                for grp in &plan.phh_groups[blk.par][g0..g1] {
                    let j0_2_lo = (grp.j0_2_lo as usize).max(blk.j0_2_min);
                    let j0_2_hi = (grp.j0_2_hi as usize).min(blk.j0_2_max);
                    if j0_2_lo > j0_2_hi {
                        continue;
                    }
                    row_hits.clear();
                    for hit in &all_hits[grp.start as usize..grp.end as usize] {
                        let row = blk.row_of[hit.pair_id as usize * nv + hit.spec_pos as usize];
                        if row != u32::MAX {
                            row_hits.push((hit.idx, row, hit.pa, hit.ha, hit.w_ph));
                        }
                    }
                    if row_hits.is_empty() {
                        continue;
                    }
                    for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                        let slot = (j0_2 - blk.j0_2_min) / 2;
                        let col_start = tile_entries.len();
                        for &(idx, row, pa, ha, w_ph) in &row_hits {
                            let w9 = blk.w9[(pa as usize * n_h_ang + ha as usize) * n_j0 + slot];
                            if w9 != 0.0 {
                                tile_entries.push((idx, row, w_ph * w9));
                            }
                        }
                        if tile_entries.len() > col_start {
                            tile_col_offsets.push(tile_entries.len());
                            if tile_col_offsets.len() - 1 == TILE {
                                flush(acc, &mut tile_col_offsets, &mut tile_entries);
                            }
                        }
                    }
                }
                flush(acc, &mut tile_col_offsets, &mut tile_entries);
            }
            C33Job::PSpec(g0, g1) => {
                for g in g0..g1 {
                    let list = plan.p_spec.col(g);
                    for &(idx_o, r_o, w_o) in list {
                        let mut s = 0.0;
                        for &(idx_i, r_i, w_i) in list {
                            let f = if transpose {
                                h.f(r_i as usize, r_o as usize)
                            } else {
                                h.f(r_o as usize, r_i as usize)
                            };
                            if f != 0.0 {
                                s += w_i * f * x[idx_i as usize];
                            }
                        }
                        acc[idx_o as usize] -= w_o * s;
                    }
                }
            }
            C33Job::HSpec(g0, g1) => {
                for g in g0..g1 {
                    let list = plan.h_spec.col(g);
                    for &(idx_o, s_o, w_o) in list {
                        let mut s = 0.0;
                        for &(idx_i, s_i, w_i) in list {
                            let f = if transpose {
                                h.f(s_o as usize, s_i as usize)
                            } else {
                                h.f(s_i as usize, s_o as usize)
                            };
                            if f != 0.0 {
                                s += w_i * f * x[idx_i as usize];
                            }
                        }
                        acc[idx_o as usize] += w_o * s;
                    }
                }
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            y = jobs
                .into_par_iter()
                .fold(
                    || vec![0.0_f64; dim],
                    |mut a, job| {
                        run_job(&mut a, job);
                        a
                    },
                )
                .reduce(
                    || vec![0.0_f64; dim],
                    |mut a, b| {
                        for (d, s) in a.iter_mut().zip(b) {
                            *d += s;
                        }
                        a
                    },
                );
        }
        #[cfg(target_arch = "wasm32")]
        for job in jobs {
            run_job(&mut y, job);
        }
        y
    }

    /// Apply `Hbar_{3,3}` (or its transpose) on a packed `CoreT3Basis` vector.
    ///
    /// Exact `Peel` identities (no extra normalization factors):
    /// - `sum_peel (W_vvvv + F_vv(1) + F_vv(2)) - sum_peel F_vv(r) = W_vvvv + F_vv`
    /// - `sum_peel (W_oooo - F_hh(1) - F_hh(2)) + sum_peel F_hh(s) = W_oooo - F_hh`
    /// - `sum_{peel_p, peel_h} W_vovo(r, s)` via 9j recoupling to `w_ph_bar`
    /// - `sum_{peel_p, peel_h} W_3^{pp,h}` and `W_3^{p,hh}` via factorized `T_2` and `g_oovv`.
    pub(crate) fn apply_33_core(
        &self,
        basis: &CoreT3Basis,
        x: &[f64],
        transpose: bool,
    ) -> Vec<f64> {
        let plan = self.build_core_33_plan(basis);
        self.apply_33_core_with_plan(&plan, basis.len(), x, transpose)
    }

    /// Compute `⟨bra | Hbar_{3,3} | ket⟩ * x` for disjoint active/complement scalar `(0+)`
    /// `CoreT3Basis` manifolds (`Q_3 = I - P_particles P_holes`).
    pub(super) fn apply_33_core_cross(
        &self,
        bra: &CoreT3Basis,
        ket: &CoreT3Basis,
        x: &[f64],
    ) -> Vec<f64> {
        let mut y = vec![0.0; bra.len()];
        if bra.is_empty() || ket.is_empty() || x.iter().all(|&v| v == 0.0) {
            return y;
        }
        debug_assert_eq!(bra.k, 0);
        debug_assert_eq!(ket.k, 0);
        let h = &self.hbar;
        let cs = h.cs;
        let nv = cs.virt_indices.len();

        // Map particle and hole triples by `(shells, j2, mult)` since `bra` and `ket` may span
        // different particle and hole triple enumerations under `Q_3 = I - P_particles P_holes`.
        let p_ket_map: HashMap<([usize; 3], i32, u32), usize> =
            ket.particles.iter().enumerate().map(|(i, p)| ((p.shells, p.j2, p.mult), i)).collect();
        let bra_p_to_ket_p: Vec<Option<usize>> = bra
            .particles
            .iter()
            .map(|p| p_ket_map.get(&(p.shells, p.j2, p.mult)).copied())
            .collect();
        let h_bra_map: HashMap<([usize; 3], i32, u32), usize> =
            bra.holes.iter().enumerate().map(|(i, ht)| ((ht.shells, ht.j2, ht.mult), i)).collect();
        let ket_h_to_bra_h: Vec<Option<usize>> = ket
            .holes
            .iter()
            .map(|ht| h_bra_map.get(&(ht.shells, ht.j2, ht.mult)).copied())
            .collect();

        // Left-action convention matching `action3.rs::build_core_33_plan` (`<bra (i,j) | W_oooo - F_hh | ket (k,l)>`).
        let mat_oo = |jh: usize, i: usize, j: usize, k: usize, l: usize| -> f64 {
            let mut v = h.ladders.g(jh, k, l, i, j);
            let par_ij = (cs.orbs[i].l + cs.orbs[j].l) % 2;
            for (ia, &a) in cs.virt_indices.iter().enumerate() {
                for &b in &cs.virt_indices[ia..] {
                    if (a == b && !jh.is_multiple_of(2))
                        || (cs.orbs[a].l + cs.orbs[b].l) % 2 != par_ij
                        || !triangle(cs.orbs[a].j, cs.orbs[b].j, jh as f64)
                    {
                        continue;
                    }
                    let g = h.ladders.oovv(jh, k, l, a, b);
                    if g != 0.0 {
                        v += g * h.ladders.t2(jh, a, b, i, j);
                    }
                }
            }
            let ni = pair_norm(i, j);
            let nk = pair_norm(k, l);
            let ex_bra = -phase(cs.orbs[i].j + cs.orbs[j].j - jh as f64);
            let fs = (if j == l { h.f(k, i) } else { 0.0 })
                + (if i == k { h.f(l, j) } else { 0.0 })
                + (if i == l { ex_bra * h.f(k, j) } else { 0.0 })
                + (if j == k { ex_bra * h.f(l, i) } else { 0.0 });
            v - ni * nk * fs
        };

        // 1. Hole part: `W_oooo - F_hh` (`p_b == p_k`).
        let mut ket_by_p: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ket.particles.len()];
        let mut any_shared_hole = false;
        for (ik, st) in ket.states.iter().enumerate() {
            if x[ik] != 0.0 {
                ket_by_p[st.p_idx].push((st.h_idx, ik));
                if ket_h_to_bra_h[st.h_idx].is_some() {
                    any_shared_hole = true;
                }
            }
        }
        let hole_eval = |sb: &super::basis::CoreT3State| -> f64 {
            let Some(pk) = bra_p_to_ket_p[sb.p_idx] else {
                return 0.0;
            };
            let h_b = &bra.holes[sb.h_idx];
            let mut acc = 0.0;
            for &(hi_k, ik) in &ket_by_p[pk] {
                let h_k = &ket.holes[hi_k];
                let xv = x[ik];
                for hb in &h_b.peel {
                    for hk in &h_k.peel {
                        if (hb.p, hb.q, hb.j) == (hk.p, hk.q, hk.j)
                            && cs.orbs[hk.spectator].kappa == cs.orbs[hb.spectator].kappa
                        {
                            acc += xv * hb.weight * hk.weight * h.f(hk.spectator, hb.spectator);
                        }
                        if hb.spectator == hk.spectator
                            && hb.j == hk.j
                            && (cs.orbs[hb.p].l + cs.orbs[hb.q].l) % 2
                                == (cs.orbs[hk.p].l + cs.orbs[hk.q].l) % 2
                        {
                            acc +=
                                xv * hb.weight * hk.weight * mat_oo(hb.j, hb.p, hb.q, hk.p, hk.q);
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        y.par_iter_mut().zip(bra.states.par_iter()).for_each(|(dst, sb)| {
            *dst += hole_eval(sb);
        });
        #[cfg(target_arch = "wasm32")]
        for (dst, sb) in y.iter_mut().zip(bra.states.iter()) {
            *dst += hole_eval(sb);
        }

        // 1b. Particle part: `(W_vvvv + F_vv(1) + F_vv(2) + T_2 g_oovv) - F_vv(r)` (`h_b == h_k`).
        if any_shared_hole {
            let mut ch_cols: HashMap<usize, (usize, HashMap<(usize, usize, i32), usize>)> =
                HashMap::default();
            let mut ch_entries: HashMap<usize, Vec<(usize, usize, f64)>> = HashMap::default();
            let mut p_spec_ket: HashMap<(usize, usize, usize, usize, i32), HashMap<usize, f64>> =
                HashMap::default();
            for (ik, st) in ket.states.iter().enumerate() {
                let xv = x[ik];
                if xv == 0.0 {
                    continue;
                }
                let Some(hb_idx) = ket_h_to_bra_h[st.h_idx] else {
                    continue;
                };
                let p_k = &ket.particles[st.p_idx];
                for pp in &p_k.peel {
                    let (ch, row_k, rows) = h.ladders.particle_row(pp.j, pp.p, pp.q);
                    let entry = ch_cols.entry(ch).or_insert_with(|| (rows, HashMap::default()));
                    let next = entry.1.len();
                    let col = *entry.1.entry((hb_idx, pp.spectator, p_k.j2)).or_insert(next);
                    ch_entries.entry(ch).or_default().push((row_k, col, pp.weight * xv));
                    *p_spec_ket
                        .entry((hb_idx, pp.p, pp.q, pp.j, p_k.j2))
                        .or_default()
                        .entry(pp.spectator)
                        .or_insert(0.0) += pp.weight * xv;
                }
            }
            let mut ch_out: HashMap<usize, (HashMap<(usize, usize, i32), usize>, Mat<f64>)> =
                HashMap::with_capacity_and_hasher(ch_cols.len(), Default::default());
            for (ch, (rows, col_map)) in ch_cols {
                let ncols = col_map.len();
                let mut x_mat = Mat::<f64>::zeros(rows, ncols);
                for (row_k, col, v) in ch_entries.remove(&ch).unwrap_or_default() {
                    x_mat[(row_k, col)] += v;
                }
                let mut y_mat = Mat::<f64>::zeros(rows, ncols);
                h.ladders.particle_action(ch, &x_mat, &mut y_mat, false);
                ch_out.insert(ch, (col_map, y_mat));
            }
            let part_eval = |sb: &super::basis::CoreT3State| -> f64 {
                let p_b = &bra.particles[sb.p_idx];
                let mut acc = 0.0;
                for pp_b in &p_b.peel {
                    let (ch, row_b, _) = h.ladders.particle_row(pp_b.j, pp_b.p, pp_b.q);
                    if let Some((col_map, y_mat)) = ch_out.get(&ch) {
                        if let Some(&col) = col_map.get(&(sb.h_idx, pp_b.spectator, p_b.j2)) {
                            acc += pp_b.weight * y_mat[(row_b, col)];
                        }
                    }
                    if let Some(rmap) = p_spec_ket.get(&(sb.h_idx, pp_b.p, pp_b.q, pp_b.j, p_b.j2))
                    {
                        let kap_b = cs.orbs[pp_b.spectator].kappa;
                        for (&r_k, &kv) in rmap {
                            if cs.orbs[r_k].kappa == kap_b {
                                acc -= pp_b.weight * h.f(pp_b.spectator, r_k) * kv;
                            }
                        }
                    }
                }
                acc
            };
            #[cfg(not(target_arch = "wasm32"))]
            y.par_iter_mut().zip(bra.states.par_iter()).for_each(|(dst, sb)| {
                *dst += part_eval(sb);
            });
            #[cfg(target_arch = "wasm32")]
            for (dst, sb) in y.iter_mut().zip(bra.states.iter()) {
                *dst += part_eval(sb);
            }
        }

        // Build tautological `bra`-orbital / pair masks so `ket` contractions only emit
        // intermediates queried by `bra` (`h_int` and `e_int` remain unfiltered!).
        let n_orbs = cs.orbs.len();
        let mut bra_virt = vec![false; n_orbs];
        let mut bra_p_pairs: FastMap<(usize, usize, usize), ()> = FastMap::default();
        for p_tr in &bra.particles {
            for &o in &p_tr.shells {
                bra_virt[o] = true;
            }
            for pp in &p_tr.peel {
                bra_p_pairs.insert((pp.p, pp.q, pp.j), ());
            }
        }
        let mut bra_core = vec![false; n_orbs];
        let mut bra_h_pairs: FastMap<(usize, usize, usize), ()> = FastMap::default();
        for h_tr in &bra.holes {
            for &o in &h_tr.shells {
                bra_core[o] = true;
            }
            for hh in &h_tr.peel {
                bra_h_pairs.insert((hh.p, hh.q, hh.j), ());
            }
        }
        let p_act_cnt: Vec<u8> = ket
            .particles
            .iter()
            .map(|t| t.shells.iter().filter(|&&o| bra_virt[o]).count() as u8)
            .collect();
        let h_act_cnt: Vec<u8> = ket
            .holes
            .iter()
            .map(|t| t.shells.iter().filter(|&&o| bra_core[o]).count() as u8)
            .collect();

        // 2. Particle-hole ring `W_ph_bar` at `K = 0` (GEMM-accelerated per `(kph, par)`).
        type CrossPhKey = (usize, usize, usize, usize, usize, usize, usize);
        let j2_u8 = |orb: usize| (2.0 * cs.orbs[orb].j).round() as u8;
        let build_ph_ket_chunk =
            |(mut out, mut w9_cache): (
                FastMap<(usize, usize), FastMap<CrossPhKey, FastMap<usize, f64>>>,
                FastMap<u64, f64>,
            ),
             (ik, st): (usize, &super::basis::CoreT3State)| {
                let xv = x[ik];
                if xv == 0.0 || p_act_cnt[st.p_idx] < 2 || h_act_cnt[st.h_idx] < 2 {
                    return (out, w9_cache);
                }
                let p_tr = &ket.particles[st.p_idx];
                let h_tr = &ket.holes[st.h_idx];
                let big_j = 0.5 * f64::from(p_tr.j2);
                for pp in &p_tr.peel {
                    if !bra_p_pairs.contains_key(&(pp.p, pp.q, pp.j)) {
                        continue;
                    }
                    let (jp, jr, lr) =
                        (pp.j as f64, cs.orbs[pp.spectator].j, cs.orbs[pp.spectator].l);
                    let jr2 = j2_u8(pp.spectator);
                    for hh in &h_tr.peel {
                        if !bra_h_pairs.contains_key(&(hh.p, hh.q, hh.j)) {
                            continue;
                        }
                        let (jh, js, ls) =
                            (hh.j as f64, cs.orbs[hh.spectator].j, cs.orbs[hh.spectator].l);
                        let js2 = j2_u8(hh.spectator);
                        let par = (lr + ls) % 2;
                        let k_lo = (jr - js).abs().round().max((jp - jh).abs()) as usize;
                        let k_hi = (jr + js).round().min(jp + jh) as usize;
                        for kph in k_lo..=k_hi {
                            if kph > cs.k_max {
                                continue;
                            }
                            let col = h.core.hbar.w_ph_bar[kph][par].row_of()
                                [h.pos[hh.spectator] * nv + h.pos[pp.spectator]];
                            if col == usize::MAX {
                                continue;
                            }
                            let key = u64::from_ne_bytes([
                                pp.j as u8,
                                jr2,
                                p_tr.j2 as u8,
                                hh.j as u8,
                                js2,
                                h_tr.j2 as u8,
                                kph as u8,
                                0,
                            ]);
                            let c9 = *w9_cache.entry(key).or_insert_with(|| {
                                w9j_ph(jp, jr, big_j, jh, js, big_j, kph as f64, kph as f64, 0.0)
                            });
                            if c9.abs() > 1e-16 {
                                *out.entry((kph, par))
                                    .or_default()
                                    .entry((pp.p, pp.q, pp.j, hh.p, hh.q, hh.j, kph))
                                    .or_default()
                                    .entry(col)
                                    .or_insert(0.0) += xv * pp.weight * hh.weight * c9;
                            }
                        }
                    }
                }
                (out, w9_cache)
            };
        #[cfg(not(target_arch = "wasm32"))]
        let ph_ket: FastMap<(usize, usize), FastMap<CrossPhKey, FastMap<usize, f64>>> = ket
            .states
            .par_iter()
            .enumerate()
            .fold(|| (FastMap::default(), FastMap::default()), build_ph_ket_chunk)
            .map(|(m, _)| m)
            .reduce(FastMap::default, |mut a, b| {
                for (kp, specs) in b {
                    let dst_specs = a.entry(kp).or_default();
                    for (sk, cmap) in specs {
                        let dst_c = dst_specs.entry(sk).or_default();
                        for (c, v) in cmap {
                            *dst_c.entry(c).or_insert(0.0) += v;
                        }
                    }
                }
                a
            });
        #[cfg(target_arch = "wasm32")]
        let ph_ket: FastMap<(usize, usize), FastMap<CrossPhKey, FastMap<usize, f64>>> = ket
            .states
            .iter()
            .enumerate()
            .fold((FastMap::default(), FastMap::default()), build_ph_ket_chunk)
            .0;
        let ph_prods: FastMap<(usize, usize), (FastMap<CrossPhKey, usize>, Mat<f64>)> = ph_ket
            .into_iter()
            .map(|((kph, par), specs)| {
                let ph_mat = h.core.hbar.w_ph_bar[kph][par].mat();
                let n_ph = ph_mat.ncols();
                let n_specs = specs.len();
                let mut spec_idx = FastMap::with_capacity_and_hasher(n_specs, Default::default());
                let mut ket_mat = Mat::<f64>::zeros(n_ph, n_specs);
                for (si, (skey, cmap)) in specs.into_iter().enumerate() {
                    spec_idx.insert(skey, si);
                    for (col, kv) in cmap {
                        ket_mat[(col, si)] = kv;
                    }
                }
                let prod = matmul(ph_mat, &ket_mat);
                ((kph, par), (spec_idx, prod))
            })
            .collect();
        let ph_bra_eval = |st: &super::basis::CoreT3State,
                           w9_cache: &mut FastMap<u64, f64>|
         -> f64 {
            let p_tr = &bra.particles[st.p_idx];
            let h_tr = &bra.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_tr.j2);
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let (jp, jr, lr) = (pp.j as f64, cs.orbs[pp.spectator].j, cs.orbs[pp.spectator].l);
                let jr2 = j2_u8(pp.spectator);
                for hh in &h_tr.peel {
                    let (jh, js, ls) =
                        (hh.j as f64, cs.orbs[hh.spectator].j, cs.orbs[hh.spectator].l);
                    let js2 = j2_u8(hh.spectator);
                    let par = (lr + ls) % 2;
                    let k_lo = (jr - js).abs().round().max((jp - jh).abs()) as usize;
                    let k_hi = (jr + js).round().min(jp + jh) as usize;
                    for kph in k_lo..=k_hi {
                        if kph > cs.k_max {
                            continue;
                        }
                        let Some((spec_idx, prod)) = ph_prods.get(&(kph, par)) else {
                            continue;
                        };
                        let Some(&si) = spec_idx.get(&(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j, kph))
                        else {
                            continue;
                        };
                        let row = h.core.hbar.w_ph_bar[kph][par].row_of()
                            [h.pos[hh.spectator] * nv + h.pos[pp.spectator]];
                        if row == usize::MAX {
                            continue;
                        }
                        let key = u64::from_ne_bytes([
                            pp.j as u8,
                            jr2,
                            p_tr.j2 as u8,
                            hh.j as u8,
                            js2,
                            h_tr.j2 as u8,
                            kph as u8,
                            0,
                        ]);
                        let c9 = *w9_cache.entry(key).or_insert_with(|| {
                            w9j_ph(jp, jr, big_j, jh, js, big_j, kph as f64, kph as f64, 0.0)
                        });
                        if c9.abs() > 1e-16 {
                            acc += pp.weight * hh.weight * c9 * prod[(row, si)];
                        }
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        y.par_iter_mut().zip(bra.states.par_iter()).for_each_init(
            FastMap::default,
            |w9_cache, (dst, st)| {
                *dst += ph_bra_eval(st, w9_cache);
            },
        );
        #[cfg(target_arch = "wasm32")]
        {
            let mut w9_cache = FastMap::default();
            for (dst, st) in y.iter_mut().zip(bra.states.iter()) {
                *dst += ph_bra_eval(st, &mut w9_cache);
            }
        }

        // 3. Connected 3-body `W_3^{pp,h}` and `W_3^{p,hh}` at `K = 0`.
        // `ket` contracts with `g_oovv` (all core/virt orbitals), `bra` contracts with `t_2`.
        type W3CrossKey = (usize, usize, usize, usize, usize, usize);
        let build_w3_ket_chunk =
            |(mut pph_ket, mut phh_ket, mut w9_pph, mut w9_phh): (
                FastMap<W3CrossKey, f64>,
                FastMap<W3CrossKey, f64>,
                FastMap<u64, f64>,
                FastMap<u64, f64>,
            ),
             (ik, st): (usize, &super::basis::CoreT3State)| {
                let xv = x[ik];
                if xv == 0.0 {
                    return (pph_ket, phh_ket, w9_pph, w9_phh);
                }
                let pa = p_act_cnt[st.p_idx];
                let ha = h_act_cnt[st.h_idx];
                let do_pph = pa >= 1 && ha >= 2;
                let do_phh = pa >= 2 && ha >= 1;
                if !do_pph && !do_phh {
                    return (pph_ket, phh_ket, w9_pph, w9_phh);
                }
                let p_tr = &ket.particles[st.p_idx];
                let h_tr = &ket.holes[st.h_idx];
                let big_j = 0.5 * f64::from(p_tr.j2);
                for pp in &p_tr.peel {
                    let want_pph_p = do_pph && bra_virt[pp.spectator];
                    let want_phh_p = do_phh && bra_p_pairs.contains_key(&(pp.p, pp.q, pp.j));
                    if !want_pph_p && !want_phh_p {
                        continue;
                    }
                    let (jp, jr) = (pp.j as f64, cs.orbs[pp.spectator].j);
                    let jr2 = j2_u8(pp.spectator);
                    for hh in &h_tr.peel {
                        let (jh, js) = (hh.j as f64, cs.orbs[hh.spectator].j);
                        let js2 = j2_u8(hh.spectator);
                        if want_pph_p && bra_h_pairs.contains_key(&(hh.p, hh.q, hh.j)) {
                            for &h_int in &cs.core_indices {
                                let jhi = cs.orbs[h_int].j;
                                if !(cs.orbs[pp.p].l
                                    + cs.orbs[pp.q].l
                                    + cs.orbs[hh.spectator].l
                                    + cs.orbs[h_int].l)
                                    .is_multiple_of(2)
                                    || !triangle(jp, js, jhi)
                                    || !triangle(jr, jh, jhi)
                                {
                                    continue;
                                }
                                let g = h.ladders.oovv(pp.j, h_int, hh.spectator, pp.p, pp.q)
                                    / pair_norm(h_int, hh.spectator);
                                if g == 0.0 {
                                    continue;
                                }
                                let gw = phase(jp + js - jhi + 1.0) * (hat(jp) / hat(jhi)) * g;
                                let jhi2 = j2_u8(h_int);
                                let key = u64::from_ne_bytes([
                                    pp.j as u8,
                                    jr2,
                                    p_tr.j2 as u8,
                                    hh.j as u8,
                                    js2,
                                    h_tr.j2 as u8,
                                    jhi2,
                                    0,
                                ]);
                                let w9 = *w9_pph.entry(key).or_insert_with(|| {
                                    c_swap(jh, js, big_j)
                                        * hat(big_j)
                                        * hat(big_j)
                                        * hat(jhi)
                                        * hat(jhi)
                                        * wigner9j(jp, jr, big_j, js, jh, big_j, jhi, jhi, 0.0)
                                });
                                *pph_ket
                                    .entry((pp.spectator, hh.p, hh.q, hh.j, h_int, 0))
                                    .or_insert(0.0) += xv * pp.weight * hh.weight * w9 * gw;
                            }
                        }
                        if want_phh_p && bra_core[hh.spectator] {
                            for &e_int in &cs.virt_indices {
                                let jei = cs.orbs[e_int].j;
                                if !(cs.orbs[hh.p].l
                                    + cs.orbs[hh.q].l
                                    + cs.orbs[pp.spectator].l
                                    + cs.orbs[e_int].l)
                                    .is_multiple_of(2)
                                    || !triangle(jr, jh, jei)
                                    || !triangle(jp, js, jei)
                                {
                                    continue;
                                }
                                let g = h.ladders.oovv(hh.j, hh.p, hh.q, e_int, pp.spectator)
                                    / pair_norm(e_int, pp.spectator);
                                if g == 0.0 {
                                    continue;
                                }
                                let gw = (hat(jh) / hat(jei)) * g;
                                let jei2 = j2_u8(e_int);
                                let key = u64::from_ne_bytes([
                                    pp.j as u8,
                                    jr2,
                                    p_tr.j2 as u8,
                                    hh.j as u8,
                                    js2,
                                    h_tr.j2 as u8,
                                    jei2,
                                    1,
                                ]);
                                let w9 = *w9_phh.entry(key).or_insert_with(|| {
                                    c_swap(jp, jr, big_j)
                                        * hat(big_j)
                                        * hat(big_j)
                                        * hat(jei)
                                        * hat(jei)
                                        * wigner9j(jr, jp, big_j, jh, js, big_j, jei, jei, 0.0)
                                });
                                *phh_ket
                                    .entry((pp.p, pp.q, pp.j, hh.spectator, e_int, 0))
                                    .or_insert(0.0) += xv * pp.weight * hh.weight * w9 * gw;
                            }
                        }
                    }
                }
                (pph_ket, phh_ket, w9_pph, w9_phh)
            };
        #[cfg(not(target_arch = "wasm32"))]
        let (pph_ket, phh_ket): (FastMap<W3CrossKey, f64>, FastMap<W3CrossKey, f64>) = ket
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (FastMap::default(), FastMap::default(), FastMap::default(), FastMap::default()),
                build_w3_ket_chunk,
            )
            .map(|(a, b, _, _)| (a, b))
            .reduce(
                || (FastMap::default(), FastMap::default()),
                |(mut a1, mut b1), (a2, b2)| {
                    for (k, v) in a2 {
                        *a1.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in b2 {
                        *b1.entry(k).or_insert(0.0) += v;
                    }
                    (a1, b1)
                },
            );
        #[cfg(target_arch = "wasm32")]
        let (pph_ket, phh_ket): (FastMap<W3CrossKey, f64>, FastMap<W3CrossKey, f64>) = {
            let (a, b, _, _) = ket.states.iter().enumerate().fold(
                (FastMap::default(), FastMap::default(), FastMap::default(), FastMap::default()),
                build_w3_ket_chunk,
            );
            (a, b)
        };
        let w3_bra_eval = |st: &super::basis::CoreT3State,
                           (w9_pph, w9_phh): &mut (FastMap<u64, f64>, FastMap<u64, f64>)|
         -> f64 {
            let p_tr = &bra.particles[st.p_idx];
            let h_tr = &bra.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_tr.j2);
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let (jp, jr) = (pp.j as f64, cs.orbs[pp.spectator].j);
                let jr2 = j2_u8(pp.spectator);
                for hh in &h_tr.peel {
                    let (jh, js) = (hh.j as f64, cs.orbs[hh.spectator].j);
                    let js2 = j2_u8(hh.spectator);
                    for &h_int in &cs.core_indices {
                        let Some(&kv) = pph_ket.get(&(pp.spectator, hh.p, hh.q, hh.j, h_int, 0))
                        else {
                            continue;
                        };
                        let jhi = cs.orbs[h_int].j;
                        if !(cs.orbs[pp.p].l
                            + cs.orbs[pp.q].l
                            + cs.orbs[hh.spectator].l
                            + cs.orbs[h_int].l)
                            .is_multiple_of(2)
                            || !triangle(jp, js, jhi)
                            || !triangle(jr, jh, jhi)
                        {
                            continue;
                        }
                        let t = h.ladders.t2(pp.j, pp.p, pp.q, h_int, hh.spectator)
                            / pair_norm(h_int, hh.spectator);
                        if t == 0.0 {
                            continue;
                        }
                        let tw = phase(jp + js - jhi + 1.0) * (hat(jp) / hat(jhi)) * t;
                        let jhi2 = j2_u8(h_int);
                        let key = u64::from_ne_bytes([
                            pp.j as u8,
                            jr2,
                            p_tr.j2 as u8,
                            hh.j as u8,
                            js2,
                            h_tr.j2 as u8,
                            jhi2,
                            0,
                        ]);
                        let w9 = *w9_pph.entry(key).or_insert_with(|| {
                            c_swap(jh, js, big_j)
                                * hat(big_j)
                                * hat(big_j)
                                * hat(jhi)
                                * hat(jhi)
                                * wigner9j(jp, jr, big_j, js, jh, big_j, jhi, jhi, 0.0)
                        });
                        acc -= pp.weight * hh.weight * w9 * tw * kv;
                    }
                    for &e_int in &cs.virt_indices {
                        let Some(&kv) = phh_ket.get(&(pp.p, pp.q, pp.j, hh.spectator, e_int, 0))
                        else {
                            continue;
                        };
                        let jei = cs.orbs[e_int].j;
                        if !(cs.orbs[hh.p].l
                            + cs.orbs[hh.q].l
                            + cs.orbs[pp.spectator].l
                            + cs.orbs[e_int].l)
                            .is_multiple_of(2)
                            || !triangle(jr, jh, jei)
                            || !triangle(jp, js, jei)
                        {
                            continue;
                        }
                        let t = h.ladders.t2(hh.j, e_int, pp.spectator, hh.p, hh.q)
                            / pair_norm(e_int, pp.spectator);
                        if t == 0.0 {
                            continue;
                        }
                        let tw = (hat(jh) / hat(jei)) * t;
                        let jei2 = j2_u8(e_int);
                        let key = u64::from_ne_bytes([
                            pp.j as u8,
                            jr2,
                            p_tr.j2 as u8,
                            hh.j as u8,
                            js2,
                            h_tr.j2 as u8,
                            jei2,
                            1,
                        ]);
                        let w9 = *w9_phh.entry(key).or_insert_with(|| {
                            c_swap(jp, jr, big_j)
                                * hat(big_j)
                                * hat(big_j)
                                * hat(jei)
                                * hat(jei)
                                * wigner9j(jr, jp, big_j, jh, js, big_j, jei, jei, 0.0)
                        });
                        acc -= pp.weight * hh.weight * w9 * tw * kv;
                    }
                }
            }
            acc
        };
        #[cfg(not(target_arch = "wasm32"))]
        y.par_iter_mut().zip(bra.states.par_iter()).for_each_init(
            || (FastMap::default(), FastMap::default()),
            |caches, (dst, st)| {
                *dst += w3_bra_eval(st, caches);
            },
        );
        #[cfg(target_arch = "wasm32")]
        {
            let mut caches = (FastMap::default(), FastMap::default());
            for (dst, st) in y.iter_mut().zip(bra.states.iter()) {
                *dst += w3_bra_eval(st, &mut caches);
            }
        }
        y
    }

    /// Apply `Hbar_{3,3}` (or its transpose) on a packed `Ea3p2hBasis` vector.
    pub(crate) fn build_ea_33_plan(&self, basis: &Ea3p2hBasis) -> Ea33Plan {
        let h = &self.hbar;
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let jv = basis.jv;
        if basis.is_empty() {
            return Ea33Plan::default();
        }

        // 1. Particle part: `(W_vvvv + F_vv(1) + F_vv(2)) - F_vv(r)`.
        let mut p_panels_map: HashMap<
            (usize, usize),
            HashMap<(usize, usize, i32), Vec<(u32, u32, f64)>>,
        > = HashMap::default();
        let mut p_spec_map: HashMap<(usize, usize, usize, usize, i32), Vec<(u32, u32, f64)>> =
            HashMap::default();
        for (idx, st) in basis.states.iter().enumerate() {
            let p_tr = &basis.particles[st.p_idx];
            for pp in &p_tr.peel {
                let (ch, row, rows) = h.ladders.particle_row(pp.j, pp.p, pp.q);
                p_panels_map
                    .entry((ch, rows))
                    .or_default()
                    .entry((st.h_idx, pp.spectator, p_tr.j2))
                    .or_default()
                    .push((idx as u32, row as u32, pp.weight));
                p_spec_map.entry((st.h_idx, pp.p, pp.q, pp.j, p_tr.j2)).or_default().push((
                    idx as u32,
                    pp.spectator as u32,
                    pp.weight,
                ));
            }
        }
        let p_panels = p_panels_map
            .into_iter()
            .map(|((ch, rows), cols)| (ch, rows, C33Cols::from_col_iter(cols.into_values())))
            .collect();
        let p_spec = C33Cols::from_col_iter(p_spec_map.into_values());

        // 2. Hole pair part: `W_oooo - F_hh(1) - F_hh(2)`.
        let mut h_panels_map: HashMap<usize, HashMap<usize, Vec<(u32, u32)>>> = HashMap::default();
        for (idx, st) in basis.states.iter().enumerate() {
            let hp = basis.hole_pairs[st.h_idx];
            let par = ((cs.orbs[hp.i].l + cs.orbs[hp.j].l) % 2) as u8;
            let ch_idx = self.hole_ch_map[&(hp.jh, par)];
            let row = self.hole_channels[ch_idx].index[&(hp.i, hp.j)];
            h_panels_map
                .entry(ch_idx)
                .or_default()
                .entry(st.p_idx)
                .or_default()
                .push((idx as u32, row as u32));
        }
        let h_panels = h_panels_map
            .into_iter()
            .map(|(ch_idx, cols)| (ch_idx, EaHCols::from_col_iter(cols.into_values())))
            .collect();

        // 3. Particle-hole ring `W_vovo` via 9j recoupling (parallelized over states).
        type EaPhKey = (usize, usize, usize, usize, usize); // (p, q, jp, h_spec, j0_2)
        let ph_accum_one = |map: &mut HashMap<
            (usize, usize),
            HashMap<EaPhKey, Vec<(u32, u32, f64)>>,
        >,
                            w9_cache: &mut HashMap<u64, f64>,
                            idx: usize,
                            st: &super::basis::Ea3p2hState| {
            let p_tr = &basis.particles[st.p_idx];
            let hp = basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let n_legs = pair_leg_count(hp.i, hp.j);
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                let lr = cs.orbs[pp.spectator].l;
                let jr2 = (2.0 * jr).round() as u8;
                for &(s, h_spec, wh) in &legs[..n_legs] {
                    let js = cs.orbs[s].j;
                    let ls = cs.orbs[s].l;
                    let jhs = cs.orbs[h_spec].j;
                    let js2 = (2.0 * js).round() as u8;
                    let jhs2 = (2.0 * jhs).round() as u8;
                    let par = (lr + ls) % 2;
                    let k_lo = (jr - js).abs().round() as usize;
                    let k_hi = (jr + js).round() as usize;
                    let j0_2_lo = ((jp - jhs).abs() * 2.0).round() as usize;
                    let j0_2_hi = ((jp + jhs) * 2.0).round() as usize;
                    for kph in k_lo..=k_hi {
                        if kph > cs.k_max {
                            continue;
                        }
                        let row = h.core.hbar.w_ph_bar[kph][par].row_of()
                            [h.pos[s] * nv + h.pos[pp.spectator]];
                        if row == usize::MAX {
                            continue;
                        }
                        for j0_2 in (j0_2_lo..=j0_2_hi).step_by(2) {
                            let j0 = 0.5 * (j0_2 as f64);
                            if !triangle(j0, kph as f64, jv) {
                                continue;
                            }
                            let key = u64::from_ne_bytes([
                                jr2,
                                pp.j as u8,
                                p_tr.j2 as u8,
                                js2,
                                jhs2,
                                hp.jh as u8,
                                kph as u8,
                                j0_2 as u8,
                            ]);
                            let c9 = *w9_cache.entry(key).or_insert_with(|| {
                                c_swap(jp, jr, big_p)
                                    * hat(big_p)
                                    * hat(big_h)
                                    * hat(kph as f64)
                                    * hat(j0)
                                    * wigner9j(jr, jp, big_p, js, jhs, big_h, kph as f64, j0, jv)
                            });
                            if c9.abs() > 1e-16 {
                                map.entry((kph, par))
                                    .or_default()
                                    .entry((pp.p, pp.q, pp.j, h_spec, j0_2))
                                    .or_default()
                                    .push((idx as u32, row as u32, pp.weight * wh * c9));
                            }
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let ph_blocks_map = basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (HashMap::default(), HashMap::<u64, f64>::default()),
                |(mut acc, mut w9_cache), (idx, st)| {
                    ph_accum_one(&mut acc, &mut w9_cache, idx, st);
                    (acc, w9_cache)
                },
            )
            .map(|(acc, _)| acc)
            .reduce(HashMap::default, |mut a, b| {
                for (k, inner_b) in b {
                    let inner_a: &mut HashMap<EaPhKey, Vec<(u32, u32, f64)>> =
                        a.entry(k).or_default();
                    for (ck, mut vec_b) in inner_b {
                        inner_a.entry(ck).or_default().append(&mut vec_b);
                    }
                }
                a
            });
        #[cfg(target_arch = "wasm32")]
        let ph_blocks_map = {
            let mut acc = HashMap::default();
            let mut w9_cache = HashMap::<u64, f64>::default();
            for (idx, st) in basis.states.iter().enumerate() {
                ph_accum_one(&mut acc, &mut w9_cache, idx, st);
            }
            acc
        };
        let ph_blocks = ph_blocks_map
            .into_iter()
            .map(|((kph, par), cols)| (kph, par, C33Cols::from_col_iter(cols.into_values())))
            .collect();

        // 4. Connected 3-body `W_3^{pp,h}` and `W_3^{p,hh}` (parallelized over states).
        let mut w3_pph = Vec::new();
        for (&kap_h, blk) in &self.w3_pph {
            let j_int = crate::dcb::bspline::j_from_kappa(kap_h);
            let j_int2 = (2.0 * j_int).round() as u8;
            let mut row_map: HashMap<(usize, usize, usize, usize), usize> =
                HashMap::with_capacity_and_hasher(blk.entries.len(), Default::default());
            for (r, &key) in blk.entries.iter().enumerate() {
                row_map.insert(key, r);
            }
            let pph_one = |cols_map: &mut HashMap<(usize, usize, usize), Vec<(u32, u32, f64)>>,
                           w9_cache: &mut HashMap<u64, f64>,
                           idx: usize,
                           st: &super::basis::Ea3p2hState| {
                let p_tr = &basis.particles[st.p_idx];
                let hp = basis.hole_pairs[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let big_h = hp.jh as f64;
                let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
                let n_legs = pair_leg_count(hp.i, hp.j);
                for pp in &p_tr.peel {
                    let jp = pp.j as f64;
                    let jr = cs.orbs[pp.spectator].j;
                    let jr2 = (2.0 * jr).round() as u8;
                    for &(s, h_spec, wh) in &legs[..n_legs] {
                        let Some(&row) = row_map.get(&(pp.p, pp.q, pp.j, s)) else {
                            continue;
                        };
                        let js = cs.orbs[s].j;
                        let jhs = cs.orbs[h_spec].j;
                        let js2 = (2.0 * js).round() as u8;
                        let jhs2 = (2.0 * jhs).round() as u8;
                        let j0_lo = (jr - jhs).abs().round() as usize;
                        let j0_hi = (jr + jhs).round() as usize;
                        for j0 in j0_lo..=j0_hi {
                            if !triangle(j0 as f64, j_int, jv) {
                                continue;
                            }
                            let key = u64::from_ne_bytes([
                                pp.j as u8,
                                jr2,
                                p_tr.j2 as u8,
                                js2,
                                jhs2,
                                hp.jh as u8,
                                j_int2,
                                j0 as u8,
                            ]);
                            let w9 = *w9_cache.entry(key).or_insert_with(|| {
                                hat(big_p)
                                    * hat(big_h)
                                    * hat(j_int)
                                    * hat(j0 as f64)
                                    * wigner9j(jp, jr, big_p, js, jhs, big_h, j_int, j0 as f64, jv)
                            });
                            if w9.abs() > 1e-16 {
                                cols_map.entry((pp.spectator, h_spec, j0)).or_default().push((
                                    idx as u32,
                                    row as u32,
                                    pp.weight * wh * w9,
                                ));
                            }
                        }
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            let cols_map = basis
                .states
                .par_iter()
                .enumerate()
                .fold(
                    || (HashMap::default(), HashMap::<u64, f64>::default()),
                    |(mut acc, mut w9_cache), (idx, st)| {
                        pph_one(&mut acc, &mut w9_cache, idx, st);
                        (acc, w9_cache)
                    },
                )
                .map(|(acc, _)| acc)
                .reduce(HashMap::default, |mut a, b| {
                    for (k, mut v) in b {
                        a.entry(k).or_default().append(&mut v);
                    }
                    a
                });
            #[cfg(target_arch = "wasm32")]
            let cols_map = {
                let mut acc = HashMap::default();
                let mut w9_cache = HashMap::<u64, f64>::default();
                for (idx, st) in basis.states.iter().enumerate() {
                    pph_one(&mut acc, &mut w9_cache, idx, st);
                }
                acc
            };
            if !cols_map.is_empty() {
                w3_pph.push((kap_h, C33Cols::from_col_iter(cols_map.into_values())));
            }
        }

        let mut w3_phh = Vec::new();
        for (&kap_e, blk) in &self.w3_phh {
            let j_int = crate::dcb::bspline::j_from_kappa(kap_e);
            let mut row_map: HashMap<(usize, usize, usize, usize), usize> =
                HashMap::with_capacity_and_hasher(blk.entries.len(), Default::default());
            for (r, &key) in blk.entries.iter().enumerate() {
                row_map.insert(key, r);
            }
            let phh_one = |cols_map: &mut HashMap<(usize, usize, usize), Vec<(u32, u32, f64)>>,
                           idx: usize,
                           st: &super::basis::Ea3p2hState| {
                let p_tr = &basis.particles[st.p_idx];
                let hp = basis.hole_pairs[st.h_idx];
                let big_p = 0.5 * f64::from(p_tr.j2);
                let big_h = hp.jh as f64;
                for pp in &p_tr.peel {
                    let Some(&row) = row_map.get(&(hp.i, hp.j, hp.jh, pp.spectator)) else {
                        continue;
                    };
                    let jp = pp.j as f64;
                    let jr = cs.orbs[pp.spectator].j;
                    if !triangle(jp, j_int, jv) {
                        continue;
                    }
                    let w6 = phase(jp + jr + big_h + jv)
                        * hat(big_p)
                        * hat(j_int)
                        * wigner6j(jp, jr, big_p, big_h, jv, j_int);
                    if w6.abs() > 1e-16 {
                        cols_map.entry((pp.p, pp.q, pp.j)).or_default().push((
                            idx as u32,
                            row as u32,
                            pp.weight * w6,
                        ));
                    }
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            let cols_map = basis
                .states
                .par_iter()
                .enumerate()
                .fold(HashMap::default, |mut acc, (idx, st)| {
                    phh_one(&mut acc, idx, st);
                    acc
                })
                .reduce(HashMap::default, |mut a, b| {
                    for (k, mut v) in b {
                        a.entry(k).or_default().append(&mut v);
                    }
                    a
                });
            #[cfg(target_arch = "wasm32")]
            let cols_map = {
                let mut acc = HashMap::default();
                for (idx, st) in basis.states.iter().enumerate() {
                    phh_one(&mut acc, idx, st);
                }
                acc
            };
            if !cols_map.is_empty() {
                w3_phh.push((kap_e, C33Cols::from_col_iter(cols_map.into_values())));
            }
        }

        Ea33Plan { p_panels, p_spec, h_panels, ph_blocks, w3_pph, w3_phh }
    }

    pub(crate) fn apply_33_ea_with_plan(
        &self,
        plan: &Ea33Plan,
        dim: usize,
        x: &[f64],
        transpose: bool,
    ) -> Vec<f64> {
        let mut y = vec![0.0; dim];
        if dim == 0 || x.iter().all(|&v| v == 0.0) {
            return y;
        }
        let h = &self.hbar;

        #[derive(Clone, Copy)]
        enum Ea33Job {
            Particle(usize, usize, usize),
            Hole(usize, usize, usize),
            Ph(usize, usize, usize),
            Pph(usize, usize, usize),
            Phh(usize, usize, usize),
            PSpec(usize, usize),
        }

        const TILE: usize = 256;
        let mut jobs = Vec::new();
        for (i, (_, _, cols)) in plan.p_panels.iter().enumerate() {
            let n = cols.ncols();
            for c0 in (0..n).step_by(TILE) {
                jobs.push(Ea33Job::Particle(i, c0, (c0 + TILE).min(n)));
            }
        }
        for (i, (_, cols)) in plan.h_panels.iter().enumerate() {
            let n = cols.ncols();
            for c0 in (0..n).step_by(TILE) {
                jobs.push(Ea33Job::Hole(i, c0, (c0 + TILE).min(n)));
            }
        }
        for (i, (_, _, cols)) in plan.ph_blocks.iter().enumerate() {
            let n = cols.ncols();
            for c0 in (0..n).step_by(TILE) {
                jobs.push(Ea33Job::Ph(i, c0, (c0 + TILE).min(n)));
            }
        }
        for (i, (_, cols)) in plan.w3_pph.iter().enumerate() {
            let n = cols.ncols();
            for c0 in (0..n).step_by(TILE) {
                jobs.push(Ea33Job::Pph(i, c0, (c0 + TILE).min(n)));
            }
        }
        for (i, (_, cols)) in plan.w3_phh.iter().enumerate() {
            let n = cols.ncols();
            for c0 in (0..n).step_by(TILE) {
                jobs.push(Ea33Job::Phh(i, c0, (c0 + TILE).min(n)));
            }
        }
        let n_pspec = plan.p_spec.ncols();
        for g0 in (0..n_pspec).step_by(TILE) {
            jobs.push(Ea33Job::PSpec(g0, (g0 + TILE).min(n_pspec)));
        }

        let run_job = |acc: &mut [f64], job: Ea33Job| match job {
            Ea33Job::Particle(i, c0, c1) => {
                let (ch, rows, ref cols) = plan.p_panels[i];
                let ncols = c1 - c0;
                let mut x_mat = Mat::zeros(rows, ncols);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        x_mat[(row as usize, c)] += w * x[idx as usize];
                    }
                }
                let mut y_mat = Mat::zeros(rows, ncols);
                h.ladders.particle_action(ch, &x_mat, &mut y_mat, transpose);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        acc[idx as usize] += w * y_mat[(row as usize, c)];
                    }
                }
            }
            Ea33Job::Hole(i, c0, c1) => {
                let (ch_idx, ref cols) = plan.h_panels[i];
                let ch = &self.hole_channels[ch_idx];
                let nrows = ch.pairs.len();
                let ncols = c1 - c0;
                let mut x_mat = Mat::zeros(nrows, ncols);
                for c in 0..ncols {
                    for &(idx, row) in cols.col(c0 + c) {
                        x_mat[(row as usize, c)] = x[idx as usize];
                    }
                }
                let y_mat =
                    if transpose { matmul_tr_a(&ch.mat, &x_mat) } else { matmul(&ch.mat, &x_mat) };
                for c in 0..ncols {
                    for &(idx, row) in cols.col(c0 + c) {
                        acc[idx as usize] += y_mat[(row as usize, c)];
                    }
                }
            }
            Ea33Job::Ph(i, c0, c1) => {
                let (kph, par, ref cols) = plan.ph_blocks[i];
                let ph_mat = h.core.hbar.w_ph_bar[kph][par].mat();
                let nrows = ph_mat.nrows();
                let ncols = c1 - c0;
                let mut x_mat = Mat::zeros(nrows, ncols);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        x_mat[(row as usize, c)] += w * x[idx as usize];
                    }
                }
                let y_mat =
                    if transpose { matmul_tr_a(ph_mat, &x_mat) } else { matmul(ph_mat, &x_mat) };
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        acc[idx as usize] += w * y_mat[(row as usize, c)];
                    }
                }
            }
            Ea33Job::Pph(i, c0, c1) => {
                let (kap_h, ref cols) = plan.w3_pph[i];
                let blk = &self.w3_pph[&kap_h];
                let nr = blk.entries.len();
                let ncols = c1 - c0;
                let mut x_mat = Mat::zeros(nr, ncols);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        x_mat[(row as usize, c)] += w * x[idx as usize];
                    }
                }
                let (left, right) = if transpose { (&blk.g, &blk.t) } else { (&blk.t, &blk.g) };
                let tmp = matmul_tr_a(right, &x_mat);
                let y_mat = matmul(left, &tmp);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        acc[idx as usize] -= w * y_mat[(row as usize, c)];
                    }
                }
            }
            Ea33Job::Phh(i, c0, c1) => {
                let (kap_e, ref cols) = plan.w3_phh[i];
                let blk = &self.w3_phh[&kap_e];
                let nr = blk.entries.len();
                let ncols = c1 - c0;
                let mut x_mat = Mat::zeros(nr, ncols);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        x_mat[(row as usize, c)] += w * x[idx as usize];
                    }
                }
                let (left, right) = if transpose { (&blk.g, &blk.t) } else { (&blk.t, &blk.g) };
                let tmp = matmul_tr_a(right, &x_mat);
                let y_mat = matmul(left, &tmp);
                for c in 0..ncols {
                    for &(idx, row, w) in cols.col(c0 + c) {
                        acc[idx as usize] -= w * y_mat[(row as usize, c)];
                    }
                }
            }
            Ea33Job::PSpec(g0, g1) => {
                for g in g0..g1 {
                    let list = plan.p_spec.col(g);
                    for &(idx_o, r_o, w_o) in list {
                        let mut s = 0.0;
                        for &(idx_i, r_i, w_i) in list {
                            let f = if transpose {
                                h.f(r_i as usize, r_o as usize)
                            } else {
                                h.f(r_o as usize, r_i as usize)
                            };
                            if f != 0.0 {
                                s += w_i * f * x[idx_i as usize];
                            }
                        }
                        acc[idx_o as usize] -= w_o * s;
                    }
                }
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            y = jobs
                .into_par_iter()
                .fold(
                    || vec![0.0_f64; dim],
                    |mut a, job| {
                        run_job(&mut a, job);
                        a
                    },
                )
                .reduce(
                    || vec![0.0_f64; dim],
                    |mut a, b| {
                        for (d, s) in a.iter_mut().zip(b) {
                            *d += s;
                        }
                        a
                    },
                );
        }
        #[cfg(target_arch = "wasm32")]
        for job in jobs {
            run_job(&mut y, job);
        }
        y
    }

    pub(crate) fn apply_33_ea(&self, basis: &Ea3p2hBasis, x: &[f64], transpose: bool) -> Vec<f64> {
        let plan = self.build_ea_33_plan(basis);
        self.apply_33_ea_with_plan(&plan, basis.len(), x, transpose)
    }

    /// Build a stack-scoped GEMM plan for `Hbar_{SD,3} * T_3` (built once per DIIS solve).
    pub(crate) fn build_core_sd3_plan(
        &self,
        sd_basis: &Basis,
        t3_basis: &CoreT3Basis,
    ) -> CoreSd3Plan {
        if t3_basis.is_empty() {
            return CoreSd3Plan::default();
        }
        let h = &self.hbar;
        let cs = h.cs;
        let k = sd_basis.k as f64;
        let n_s = sd_basis.singles.len();

        let mut singles_map: HashMap<(usize, usize), usize> = HashMap::default();
        for (i, &s) in sd_basis.singles.iter().enumerate() {
            singles_map.insert((s.i, s.a), i);
        }
        let mut doubles_map: HashMap<(usize, usize, usize, usize, usize, usize), usize> =
            HashMap::default();
        type OpenMap = HashMap<[usize; 4], Vec<(usize, usize, f64, usize)>>;
        let mut p_open: OpenMap = HashMap::default();
        let mut h_open: OpenMap = HashMap::default();
        for (idx, &d) in sd_basis.doubles.iter().enumerate() {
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
            peel_entries: Vec<(u32, u32, u32, f64)>,
            ang_entries: Vec<(u32, u32, u32, f64)>,
        }
        let mut p_bld: HashMap<(usize, usize, usize), SubBuilder> = HashMap::default();
        let mut h_bld: HashMap<(usize, usize, usize), SubBuilder> = HashMap::default();
        let mut singles_entries = Vec::new();
        let mut doubles_f_entries = Vec::new();

        for (t3_idx, st) in t3_basis.states.iter().enumerate() {
            let p_tr = &t3_basis.particles[st.p_idx];
            let h_tr = &t3_basis.holes[st.h_idx];
            let s0 = 0.5 * f64::from(p_tr.j2);
            let t0 = 0.5 * f64::from(h_tr.j2);
            if k < (s0 - t0).abs() || k > s0 + t0 {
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

                    // 1. Particle substitution (`holes = false`): `g_ov_vv(pp.j, hh.spec, e, pp.p, pp.q)`.
                    if let Some(row) = p_open.get(&[hh.p, hh.q, hh.j, pp.spectator]) {
                        let i_orb = hh.spectator;
                        let bkey = (pp.j, par_pq, i_orb);
                        let bld = p_bld.entry(bkey).or_insert_with(|| SubBuilder {
                            pq_map: HashMap::default(),
                            pq_list: Vec::new(),
                            e_map: HashMap::default(),
                            e_list: Vec::new(),
                            col_map: HashMap::default(),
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
                                let c = bld.col_map.len() as u32;
                                bld.col_map.insert(ckey, c);
                                (c, true)
                            }
                        };
                        bld.peel_entries.push((t3_idx as u32, pq_r, col, w_ph));
                        if is_new {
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
                                let coef = value * recouple * lift(a, jh, ji_p, s0, t0, k);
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

                    // 2. Hole substitution (`holes = true`): `-g_hh_vo(hh.j, hh.p, hh.q, pp.spec, e)`.
                    if let Some(row) = h_open.get(&[pp.p, pp.q, pp.j, hh.spectator]) {
                        let c_orb = pp.spectator;
                        let bkey = (hh.j, par_hi, c_orb);
                        let bld = h_bld.entry(bkey).or_insert_with(|| SubBuilder {
                            pq_map: HashMap::default(),
                            pq_list: Vec::new(),
                            e_map: HashMap::default(),
                            e_list: Vec::new(),
                            col_map: HashMap::default(),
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
                                let c = bld.col_map.len() as u32;
                                bld.col_map.insert(ckey, c);
                                (c, true)
                            }
                        };
                        bld.peel_entries.push((t3_idx as u32, pq_r, col, w_ph));
                        if is_new {
                            let lc = cs.orbs[c_orb].l;
                            let mut ang_map: HashMap<(u32, u32), f64> = HashMap::default();
                            for &(e, pair_rank, value, sd_i) in row {
                                if (lc + cs.orbs[e].l) % 2 != par_hi {
                                    continue;
                                }
                                let a = pair_rank as f64;
                                let je = cs.orbs[e].j;
                                // Reversed roles from `moments.rs::Deexcitation::substitutions(holes = true)`.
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
                                    value * exchange * recouple * lift(a, jp, jc_p, t0, s0, k);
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

                    // 3. Scalar vertices (`oovv` -> singles, `F_ov` -> doubles).
                    if pp.j == hh.j {
                        if let Some(&sd_i) = singles_map.get(&(hh.spectator, pp.spectator)) {
                            let w = w_ph
                                * phase(jp + jc_p - s0 + jh + ji_p - t0)
                                * lift(jc_p, ji_p, jp, s0, t0, k);
                            if w != 0.0 {
                                singles_entries.push((
                                    sd_i as u32,
                                    t3_idx as u32,
                                    pp.j,
                                    hh.p,
                                    hh.q,
                                    pp.p,
                                    pp.q,
                                    w,
                                ));
                            }
                        }
                    }
                    if cs.orbs[hh.spectator].kappa == cs.orbs[pp.spectator].kappa {
                        if let Some(&sd_i) = doubles_map.get(&(pp.p, pp.q, pp.j, hh.p, hh.q, hh.j))
                        {
                            let w = w_ph * lift(jp, jh, ji_p, s0, t0, k);
                            if w != 0.0 {
                                doubles_f_entries.push((
                                    sd_i as u32,
                                    t3_idx as u32,
                                    hh.spectator,
                                    pp.spectator,
                                    w,
                                ));
                            }
                        }
                    }
                }
            }
        }

        let finish = |map: HashMap<(usize, usize, usize), SubBuilder>| -> Vec<CoreSd3SubBlock> {
            map.into_iter()
                .filter(|(_, b)| !b.ang_entries.is_empty() && !b.peel_entries.is_empty())
                .map(|((key_j, _, key_orb), b)| CoreSd3SubBlock {
                    key_j,
                    key_orb,
                    pq_list: b.pq_list,
                    e_list: b.e_list,
                    n_cols: b.col_map.len(),
                    peel_entries: b.peel_entries,
                    ang_entries: b.ang_entries,
                })
                .collect()
        };
        CoreSd3Plan {
            p_blocks: finish(p_bld),
            h_blocks: finish(h_bld),
            singles_entries,
            doubles_f_entries,
        }
    }

    /// Evaluate `Hbar_{SD,3} * x3` using a prebuilt [`CoreSd3Plan`].
    pub(crate) fn apply_sd_from_3_core_with_plan(
        &self,
        plan: &CoreSd3Plan,
        n_sd: usize,
        x3: &[f64],
    ) -> Vec<f64> {
        let mut y = vec![0.0; n_sd];
        if x3.iter().all(|&v| v == 0.0) {
            return y;
        }
        let h = &self.hbar;
        let cs = h.cs;
        for blk in &plan.p_blocks {
            let n_pq = blk.pq_list.len();
            let n_e = blk.e_list.len();
            let mut g_mat = Mat::zeros(n_pq, n_e);
            for (r, &(p, q)) in blk.pq_list.iter().enumerate() {
                for (c, &e) in blk.e_list.iter().enumerate() {
                    g_mat[(r, c)] = if blk.key_j > cs.k_max {
                        h.ladders.g(blk.key_j, blk.key_orb, e, p, q)
                    } else {
                        h.mixed.g_ov_vv(blk.key_j, blk.key_orb, e, p, q)
                    };
                }
            }
            let mut x_mat = Mat::zeros(n_pq, blk.n_cols);
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                x_mat[(pq_r as usize, col as usize)] += w * x3[t3_idx as usize];
            }
            let b_mat = matmul_tr_a(&g_mat, &x_mat);
            for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                y[sd_i as usize] += coef * b_mat[(e_c as usize, col as usize)];
            }
        }
        for blk in &plan.h_blocks {
            let n_pq = blk.pq_list.len();
            let n_e = blk.e_list.len();
            let mut g_mat = Mat::zeros(n_pq, n_e);
            for (r, &(p, q)) in blk.pq_list.iter().enumerate() {
                for (c, &e) in blk.e_list.iter().enumerate() {
                    g_mat[(r, c)] = -if blk.key_j > cs.k_max {
                        h.ladders.g(blk.key_j, p, q, blk.key_orb, e)
                    } else {
                        h.mixed.g_hh_vo(blk.key_j, p, q, blk.key_orb, e)
                    };
                }
            }
            let mut x_mat = Mat::zeros(n_pq, blk.n_cols);
            for &(t3_idx, pq_r, col, w) in &blk.peel_entries {
                x_mat[(pq_r as usize, col as usize)] += w * x3[t3_idx as usize];
            }
            let b_mat = matmul_tr_a(&g_mat, &x_mat);
            for &(sd_i, e_c, col, coef) in &blk.ang_entries {
                y[sd_i as usize] += coef * b_mat[(e_c as usize, col as usize)];
            }
        }
        for &(sd_i, t3_idx, jp, hp, hq, pp, pq, w) in &plan.singles_entries {
            let xv = x3[t3_idx as usize];
            if xv != 0.0 {
                y[sd_i as usize] += xv * w * h.ladders.oovv(jp, hp, hq, pp, pq);
            }
        }
        for &(sd_i, t3_idx, i_orb, a_orb, w) in &plan.doubles_f_entries {
            let xv = x3[t3_idx as usize];
            if xv != 0.0 {
                y[sd_i as usize] += xv * w * h.f(i_orb, a_orb);
            }
        }
        y
    }

    /// Forward `SD <- 3p3h` block `Hbar_{SD,3} * x3` for a core sector `(k, parity)`,
    /// retaining only outputs matching `(include_singles, keep_double)` and states matching
    /// `keep_state` with a per-thread `wigner6j` cache.
    pub(crate) fn apply_sd_from_3_core_filtered(
        &self,
        sd_basis: &Basis,
        t3_basis: &CoreT3Basis,
        x3: &[f64],
        include_singles: bool,
        keep_double: impl Fn(&Double) -> bool,
        keep_state: impl Fn(&super::basis::CoreT3State) -> bool + Sync,
    ) -> Vec<f64> {
        let n_sd = sd_basis.diagonal.len();
        if t3_basis.is_empty() {
            return vec![0.0; n_sd];
        }
        let deexc = Deexcitation::new_filtered(&self.hbar, sd_basis, include_singles, keep_double);
        #[cfg(not(target_arch = "wasm32"))]
        {
            t3_basis
                .states
                .par_iter()
                .enumerate()
                .fold(
                    || (vec![0.0; n_sd], FastMap::default()),
                    |(mut acc, mut w6_cache), (idx, st)| {
                        let v = x3[idx];
                        if v != 0.0 && keep_state(st) {
                            deexc.scatter_cached(
                                &t3_basis.particles[st.p_idx],
                                &t3_basis.holes[st.h_idx],
                                v,
                                &mut acc,
                                &mut w6_cache,
                            );
                        }
                        (acc, w6_cache)
                    },
                )
                .map(|(acc, _)| acc)
                .reduce(
                    || vec![0.0; n_sd],
                    |mut a, b| {
                        for (u, v) in a.iter_mut().zip(b) {
                            *u += v;
                        }
                        a
                    },
                )
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut y = vec![0.0; n_sd];
            let mut w6_cache = FastMap::default();
            for (idx, st) in t3_basis.states.iter().enumerate() {
                let v = x3[idx];
                if v != 0.0 && keep_state(st) {
                    deexc.scatter_cached(
                        &t3_basis.particles[st.p_idx],
                        &t3_basis.holes[st.h_idx],
                        v,
                        &mut y,
                        &mut w6_cache,
                    );
                }
            }
            y
        }
    }

    /// Forward `SD <- 3p3h` block `Hbar_{SD,3} * x3` for a core sector `(k, parity)`.
    pub(crate) fn apply_sd_from_3_core(
        &self,
        sd_basis: &Basis,
        t3_basis: &CoreT3Basis,
        x3: &[f64],
    ) -> Vec<f64> {
        self.apply_sd_from_3_core_filtered(sd_basis, t3_basis, x3, true, |_| true, |_| true)
    }

    /// Transpose `3p3h <- SD` block `Hbar_{SD,3}^T * x_sd` for a core sector `(k, parity)`.
    pub(crate) fn apply_3_from_sd_transpose_core(
        &self,
        sd_basis: &Basis,
        t3_basis: &CoreT3Basis,
        x_sd: &[f64],
    ) -> Vec<f64> {
        if t3_basis.is_empty() {
            return Vec::new();
        }
        let left = crate::dcb::cc::triples::moments::LeftMoments::new(&self.hbar, sd_basis, x_sd);
        #[cfg(not(target_arch = "wasm32"))]
        let iter = t3_basis.states.par_iter();
        #[cfg(target_arch = "wasm32")]
        let iter = t3_basis.states.iter();
        iter.map(|st| left.value(&t3_basis.particles[st.p_idx], &t3_basis.holes[st.h_idx]))
            .collect()
    }

    /// Build the connected `T_3`-induced vertices `N = (V_oovv * T_3)_{vvov}` and
    /// `M = (V_oovv * T_3)_{vooo}` from scalar `CoreT3Basis(0, 0)` amplitudes `t3`.
    pub(in crate::dcb::cc) fn build_t3_vertices(
        &self,
        t3_basis: &CoreT3Basis,
        t3: &[f64],
    ) -> T3InducedVertices {
        if t3_basis.is_empty() || t3.iter().all(|&v| v == 0.0) {
            return T3InducedVertices::default();
        }
        let h = &self.hbar;
        let cs = h.cs;
        let accum_one = |out: &mut T3InducedVertices,
                         idx: usize,
                         st: &super::basis::CoreT3State| {
            let tv = t3[idx];
            if tv == 0.0 {
                return;
            }
            let p_tr = &t3_basis.particles[st.p_idx];
            let h_tr = &t3_basis.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_tr.j2);

            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jd = cs.orbs[pp.spectator].j;
                for hh in &h_tr.peel {
                    let jh = hh.j as f64;
                    let ji = cs.orbs[hh.spectator].j;
                    let w_ph = tv * pp.weight * hh.weight;

                    // `N[(jp, a, b, i, c)]`: contract `(k, l; jh)` of `H` and `d` of `P` with `V_oovv(jh, k, l, c, d)`.
                    for &c in &cs.virt_indices {
                        let jc = cs.orbs[c].j;
                        if !triangle(jp, ji, jc) || !triangle(jh, jd, jc) {
                            continue;
                        }
                        let v = h.ladders.oovv(hh.j, hh.p, hh.q, c, pp.spectator)
                            / pair_norm(c, pp.spectator);
                        if v == 0.0 {
                            continue;
                        }
                        let c6 = phase(jc + jd - jh) * hat(big_j) * hat(jh) / hat(jp)
                            * wigner6j(jp, jd, big_j, jh, ji, jc);
                        let val = w_ph * c6 * v;
                        if val != 0.0 {
                            *out.n_map.entry((pp.j, pp.p, pp.q, hh.spectator, c)).or_insert(0.0) +=
                                val;
                        }
                    }

                    // `M[(jh, i, j, e, k)]`: contract `(c, d; jp)` of `P` and `l` of `H` with `V_oovv(jp, k, l, c, d)`.
                    for &k in &cs.core_indices {
                        let jk = cs.orbs[k].j;
                        if !triangle(jh, jd, jk) || !triangle(jp, ji, jk) {
                            continue;
                        }
                        let v = h.ladders.oovv(pp.j, k, hh.spectator, pp.p, pp.q)
                            / pair_norm(k, hh.spectator);
                        if v == 0.0 {
                            continue;
                        }
                        let c6 = -phase(jk + ji - jp) * hat(big_j) * hat(jp) / hat(jh)
                            * wigner6j(jh, ji, big_j, jp, jd, jk);
                        let val = w_ph * c6 * v;
                        if val != 0.0 {
                            *out.m_map.entry((hh.j, hh.p, hh.q, pp.spectator, k)).or_insert(0.0) +=
                                val;
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        {
            t3_basis
                .states
                .par_iter()
                .enumerate()
                .fold(T3InducedVertices::default, |mut acc, (idx, st)| {
                    accum_one(&mut acc, idx, st);
                    acc
                })
                .reduce(T3InducedVertices::default, |mut a, b| {
                    for (k, v) in b.n_map {
                        *a.n_map.entry(k).or_insert(0.0) += v;
                    }
                    for (k, v) in b.m_map {
                        *a.m_map.entry(k).or_insert(0.0) += v;
                    }
                    a
                })
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut out = T3InducedVertices::default();
            for (idx, st) in t3_basis.states.iter().enumerate() {
                accum_one(&mut out, idx, st);
            }
            out
        }
    }

    /// Build a stack-scoped GEMM plan for `R_3^(SD)` (built once per `solve_ccsdt_core_from_ccsd`).
    pub(crate) fn build_core_r3_sd_plan(&self, t3_basis: &CoreT3Basis) -> CoreR3SdPlan {
        if t3_basis.is_empty() {
            return CoreR3SdPlan::default();
        }
        let cs = self.hbar.cs;
        type R3ColKey = (i32, usize, usize, usize, usize);
        struct R3Bld {
            pq_map: HashMap<(usize, usize), u32>,
            pq_list: Vec<(usize, usize)>,
            col_map: HashMap<R3ColKey, u32>,
            col_list: Vec<R3ColKey>,
            peel_entries: Vec<(u32, u32, u32, f64)>,
        }
        let mut vv_bld: HashMap<(usize, usize, usize), R3Bld> = HashMap::default();
        let mut oo_bld: HashMap<(usize, usize, usize), R3Bld> = HashMap::default();
        let mut d_lists: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::default();
        let mut l_lists: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::default();

        for (st_idx, st) in t3_basis.states.iter().enumerate() {
            let p_tr = &t3_basis.particles[st.p_idx];
            let h_tr = &t3_basis.holes[st.h_idx];
            for pp in &p_tr.peel {
                let par_pq = (cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2;
                let jp = pp.j as f64;
                for hh in &h_tr.peel {
                    let par_ij = (cs.orbs[hh.p].l + cs.orbs[hh.q].l) % 2;
                    let jh = hh.j as f64;
                    let w_ph = pp.weight * hh.weight;

                    // `vvov` block keyed by `(pp.j, par_pq, hh.spectator)`
                    let vkey = (pp.j, par_pq, hh.spectator);
                    let d_list = d_lists.entry(vkey).or_insert_with(|| {
                        let lk = cs.orbs[hh.spectator].l;
                        let jk = cs.orbs[hh.spectator].j;
                        cs.virt_indices
                            .iter()
                            .copied()
                            .filter(|&d| {
                                (lk + cs.orbs[d].l) % 2 == par_pq && triangle(jk, cs.orbs[d].j, jp)
                            })
                            .collect()
                    });
                    if !d_list.is_empty() {
                        let bld = vv_bld.entry(vkey).or_insert_with(|| R3Bld {
                            pq_map: HashMap::default(),
                            pq_list: Vec::new(),
                            col_map: HashMap::default(),
                            col_list: Vec::new(),
                            peel_entries: Vec::new(),
                        });
                        let pq_r = *bld.pq_map.entry((pp.p, pp.q)).or_insert_with(|| {
                            let r = bld.pq_list.len() as u32;
                            bld.pq_list.push((pp.p, pp.q));
                            r
                        });
                        let ckey: R3ColKey = (p_tr.j2, pp.spectator, hh.j, hh.p, hh.q);
                        let col = *bld.col_map.entry(ckey).or_insert_with(|| {
                            let c = bld.col_list.len() as u32;
                            bld.col_list.push(ckey);
                            c
                        });
                        bld.peel_entries.push((st_idx as u32, pq_r, col, w_ph));
                    }

                    // `vooo` block keyed by `(hh.j, par_ij, pp.spectator)`
                    let okey = (hh.j, par_ij, pp.spectator);
                    let l_list = l_lists.entry(okey).or_insert_with(|| {
                        let lc = cs.orbs[pp.spectator].l;
                        let jc = cs.orbs[pp.spectator].j;
                        cs.core_indices
                            .iter()
                            .copied()
                            .filter(|&l| {
                                (lc + cs.orbs[l].l) % 2 == par_ij && triangle(jc, cs.orbs[l].j, jh)
                            })
                            .collect()
                    });
                    if !l_list.is_empty() {
                        let bld = oo_bld.entry(okey).or_insert_with(|| R3Bld {
                            pq_map: HashMap::default(),
                            pq_list: Vec::new(),
                            col_map: HashMap::default(),
                            col_list: Vec::new(),
                            peel_entries: Vec::new(),
                        });
                        let ij_r = *bld.pq_map.entry((hh.p, hh.q)).or_insert_with(|| {
                            let r = bld.pq_list.len() as u32;
                            bld.pq_list.push((hh.p, hh.q));
                            r
                        });
                        let ckey: R3ColKey = (p_tr.j2, hh.spectator, pp.j, pp.p, pp.q);
                        let col = *bld.col_map.entry(ckey).or_insert_with(|| {
                            let c = bld.col_list.len() as u32;
                            bld.col_list.push(ckey);
                            c
                        });
                        bld.peel_entries.push((st_idx as u32, ij_r, col, w_ph));
                    }
                }
            }
        }

        let vvov_blocks = vv_bld
            .into_iter()
            .map(|(vkey, bld)| {
                let (jp_i, _par, k_orb) = vkey;
                let jp = jp_i as f64;
                let hjp = hat(jp);
                let jk = cs.orbs[k_orb].j;
                let d_list = d_lists.remove(&vkey).unwrap();
                let n_d = d_list.len();
                let n_c = bld.col_list.len();
                let mut ang_mat = Mat::zeros(n_d, n_c);
                let mut col_list = Vec::with_capacity(n_c);
                for (ci, &(j2, c_orb, jh_i, hp, hq)) in bld.col_list.iter().enumerate() {
                    let big_j = 0.5 * f64::from(j2);
                    let jh = jh_i as f64;
                    let jc = cs.orbs[c_orb].j;
                    let h_pref = hat(big_j) * hjp * hat(jh);
                    for (di, &d) in d_list.iter().enumerate() {
                        let jd = cs.orbs[d].j;
                        if triangle(jh, jc, jd) {
                            ang_mat[(di, ci)] =
                                h_pref * wigner6j(jp, jc, big_j, jh, jk, jd) / pair_norm(c_orb, d);
                        }
                    }
                    col_list.push((c_orb, jh_i, hp, hq));
                }
                CoreR3SubBlock {
                    key_j: jp_i,
                    key_orb: k_orb,
                    pq_list: bld.pq_list,
                    dl_list: d_list,
                    col_list,
                    ang_mat,
                    peel_entries: bld.peel_entries,
                }
            })
            .collect();

        let vooo_blocks = oo_bld
            .into_iter()
            .map(|(okey, bld)| {
                let (jh_i, _par, c_orb) = okey;
                let jh = jh_i as f64;
                let hjh = hat(jh);
                let jc = cs.orbs[c_orb].j;
                let l_list = l_lists.remove(&okey).unwrap();
                let n_l = l_list.len();
                let n_c = bld.col_list.len();
                let mut ang_mat = Mat::zeros(n_l, n_c);
                let mut col_list = Vec::with_capacity(n_c);
                for (ci, &(j2, k_orb, jp_i, pp_p, pp_q)) in bld.col_list.iter().enumerate() {
                    let big_j = 0.5 * f64::from(j2);
                    let jp = jp_i as f64;
                    let jk = cs.orbs[k_orb].j;
                    let h_pref = hat(big_j) * hat(jp) * hjh;
                    for (li, &l) in l_list.iter().enumerate() {
                        let jl = cs.orbs[l].j;
                        if triangle(jp, jk, jl) {
                            ang_mat[(li, ci)] =
                                h_pref * wigner6j(jp, jc, big_j, jh, jk, jl) / pair_norm(k_orb, l);
                        }
                    }
                    col_list.push((k_orb, jp_i, pp_p, pp_q));
                }
                CoreR3SubBlock {
                    key_j: jh_i,
                    key_orb: c_orb,
                    pq_list: bld.pq_list,
                    dl_list: l_list,
                    col_list,
                    ang_mat,
                    peel_entries: bld.peel_entries,
                }
            })
            .collect();

        CoreR3SdPlan { vvov_blocks, vooo_blocks }
    }

    /// Evaluate `R_3^(SD)` using a prebuilt [`CoreR3SdPlan`].
    pub(in crate::dcb::cc) fn eval_r3_from_t2_with_plan(
        &self,
        plan: &CoreR3SdPlan,
        nt3: usize,
        t3_v: Option<&T3InducedVertices>,
    ) -> Vec<f64> {
        let mut out = vec![0.0; nt3];
        if nt3 == 0 {
            return out;
        }
        let h = &self.hbar;
        let cs = h.cs;
        for blk in &plan.vvov_blocks {
            let n_pq = blk.pq_list.len();
            let n_d = blk.dl_list.len();
            let n_c = blk.col_list.len();
            let mut w_mat = Mat::zeros(n_pq, n_d);
            for (r, &(p, q)) in blk.pq_list.iter().enumerate() {
                for (c, &d) in blk.dl_list.iter().enumerate() {
                    let mut w = w_vvov(h, blk.key_j, p, q, blk.key_orb, d);
                    if let Some(tv3) = t3_v {
                        w += tv3.get_n(cs, blk.key_j, p, q, blk.key_orb, d);
                    }
                    w_mat[(r, c)] = w;
                }
            }
            let mut t_mat = Mat::zeros(n_d, n_c);
            for (ci, &(c_orb, jh_i, hp, hq)) in blk.col_list.iter().enumerate() {
                for (di, &d) in blk.dl_list.iter().enumerate() {
                    let a = blk.ang_mat[(di, ci)];
                    if a != 0.0 {
                        t_mat[(di, ci)] = a * h.ladders.t2(jh_i, c_orb, d, hp, hq);
                    }
                }
            }
            let m_mat = matmul(&w_mat, &t_mat);
            for &(st_idx, pq_r, col, w) in &blk.peel_entries {
                out[st_idx as usize] += w * m_mat[(pq_r as usize, col as usize)];
            }
        }
        for blk in &plan.vooo_blocks {
            let n_ij = blk.pq_list.len();
            let n_l = blk.dl_list.len();
            let n_c = blk.col_list.len();
            let mut w_mat = Mat::zeros(n_ij, n_l);
            for (r, &(i, j)) in blk.pq_list.iter().enumerate() {
                for (c, &l) in blk.dl_list.iter().enumerate() {
                    let mut w = w_vooo(h, blk.key_j, i, j, blk.key_orb, l, true);
                    if let Some(tv3) = t3_v {
                        w += tv3.get_m(cs, blk.key_j, i, j, blk.key_orb, l);
                    }
                    w_mat[(r, c)] = w;
                }
            }
            let mut t_mat = Mat::zeros(n_l, n_c);
            for (ci, &(k_orb, jp_i, pp_p, pp_q)) in blk.col_list.iter().enumerate() {
                for (li, &l) in blk.dl_list.iter().enumerate() {
                    let a = blk.ang_mat[(li, ci)];
                    if a != 0.0 {
                        t_mat[(li, ci)] = a * h.ladders.t2(jp_i, pp_p, pp_q, k_orb, l);
                    }
                }
            }
            let m_mat = matmul(&w_mat, &t_mat);
            for &(st_idx, ij_r, col, w) in &blk.peel_entries {
                out[st_idx as usize] -= w * m_mat[(ij_r as usize, col as usize)];
            }
        }
        out
    }

    /// Evaluate the `SD`-driven connected `3p3h` residual
    /// `R_3^{(SD)} = <P, H | (W_vvov * T_2 - W_ovoo * T_2)_C | 0>` in `CoreT3Basis(0, 0)`,
    /// optionally including `T_3`-induced `N * T_2 - M * T_2` terms.
    ///
    /// Strips `f_me * t2` from `W_ovoo` so `F_ov T_2^2` (included inside `W_vvov`) is counted
    /// **exactly once**.
    pub(in crate::dcb::cc) fn eval_r3_from_t2_with(
        &self,
        t3_basis: &CoreT3Basis,
        t3_v: Option<&T3InducedVertices>,
    ) -> Vec<f64> {
        if t3_basis.is_empty() {
            return Vec::new();
        }
        let h = &self.hbar;
        let cs = h.cs;
        let nc = cs.core_indices.len();
        let nv = cs.virt_indices.len();

        // Assign dense IDs to unique `(p, q, j)` and `(i, j, jh)` peels for hash-free lookup.
        let mut pq_map: HashMap<(usize, usize, usize), usize> = HashMap::default();
        let mut pq_list: Vec<(usize, usize, usize)> = Vec::new();
        let mut p_peel_id: Vec<Vec<usize>> = Vec::with_capacity(t3_basis.particles.len());
        for p_tr in &t3_basis.particles {
            let mut ids = Vec::with_capacity(p_tr.peel.len());
            for pp in &p_tr.peel {
                let key = (pp.p, pp.q, pp.j);
                let id = *pq_map.entry(key).or_insert_with(|| {
                    let i = pq_list.len();
                    pq_list.push(key);
                    i
                });
                ids.push(id);
            }
            p_peel_id.push(ids);
        }

        let mut ij_map: HashMap<(usize, usize, usize), usize> = HashMap::default();
        let mut ij_list: Vec<(usize, usize, usize)> = Vec::new();
        let mut h_peel_id: Vec<Vec<usize>> = Vec::with_capacity(t3_basis.holes.len());
        for h_tr in &t3_basis.holes {
            let mut ids = Vec::with_capacity(h_tr.peel.len());
            for hh in &h_tr.peel {
                let key = (hh.p, hh.q, hh.j);
                let id = *ij_map.entry(key).or_insert_with(|| {
                    let i = ij_list.len();
                    ij_list.push(key);
                    i
                });
                ids.push(id);
            }
            h_peel_id.push(ids);
        }

        // Flat `w_vvov_tbl[(pq_id * nc + pos[k]) * nv + pos[d]]`.
        let n_pq = pq_list.len();
        let mut w_vvov_tbl = vec![0.0_f64; n_pq * nc * nv];
        for (pq_id, &(p, q, jp)) in pq_list.iter().enumerate() {
            let base = pq_id * nc * nv;
            for (ki, &k) in cs.core_indices.iter().enumerate() {
                let kbase = base + ki * nv;
                for (di, &d) in cs.virt_indices.iter().enumerate() {
                    let mut w = w_vvov(h, jp, p, q, k, d);
                    if let Some(tv3) = t3_v {
                        w += tv3.get_n(cs, jp, p, q, k, d);
                    }
                    w_vvov_tbl[kbase + di] = w;
                }
            }
        }

        // Flat `w_vooo_tbl[(ij_id * nv + pos[c]) * nc + pos[l]]` (with `strip_f_ov_t2 = true`).
        let n_ij = ij_list.len();
        let mut w_vooo_tbl = vec![0.0_f64; n_ij * nv * nc];
        for (ij_id, &(i, j, jh)) in ij_list.iter().enumerate() {
            let base = ij_id * nv * nc;
            for (ci, &c) in cs.virt_indices.iter().enumerate() {
                let cbase = base + ci * nc;
                for (li, &l) in cs.core_indices.iter().enumerate() {
                    let mut w = w_vooo(h, jh, i, j, c, l, true);
                    if let Some(tv3) = t3_v {
                        w += tv3.get_m(cs, jh, i, j, c, l);
                    }
                    w_vooo_tbl[cbase + li] = w;
                }
            }
        }

        #[cfg(not(target_arch = "wasm32"))]
        let iter = t3_basis.states.par_iter();
        #[cfg(target_arch = "wasm32")]
        let iter = t3_basis.states.iter();
        iter.map(|st| {
            let p_tr = &t3_basis.particles[st.p_idx];
            let h_tr = &t3_basis.holes[st.h_idx];
            let pids = &p_peel_id[st.p_idx];
            let hids = &h_peel_id[st.h_idx];
            let big_j = 0.5 * f64::from(p_tr.j2);
            let hbj = hat(big_j);
            let mut total = 0.0;
            for (pi, pp) in p_tr.peel.iter().enumerate() {
                let jp = pp.j as f64;
                let hjp = hat(jp);
                let jc = cs.orbs[pp.spectator].j;
                let c_pos = h.pos[pp.spectator];
                let pq_base = pids[pi] * nc * nv;
                for (hi, hh) in h_tr.peel.iter().enumerate() {
                    let jh = hh.j as f64;
                    let jk = cs.orbs[hh.spectator].j;
                    let k_pos = h.pos[hh.spectator];
                    let w_ph = pp.weight * hh.weight;
                    let h_pref = hbj * hjp * hat(jh);

                    // Term 1: `W_vvov(jp, (a,b), (k,d)) * T_2(jh, (c,d), (i,j))`
                    let mut t1 = 0.0;
                    let vrow = pq_base + k_pos * nv;
                    for (di, &d) in cs.virt_indices.iter().enumerate() {
                        let w = w_vvov_tbl[vrow + di];
                        if w == 0.0 {
                            continue;
                        }
                        let jd = cs.orbs[d].j;
                        if !triangle(jh, jc, jd) {
                            continue;
                        }
                        let tv = h.ladders.t2(hh.j, pp.spectator, d, hh.p, hh.q)
                            / pair_norm(pp.spectator, d);
                        if tv == 0.0 {
                            continue;
                        }
                        t1 += h_pref * wigner6j(jp, jc, big_j, jh, jk, jd) * w * tv;
                    }

                    // Term 2: `-W_ovoo(jh, (i,j), (c,l)) * T_2(jp, (a,b), (k,l))`
                    let mut t2 = 0.0;
                    let orow = (hids[hi] * nv + c_pos) * nc;
                    for (li, &l) in cs.core_indices.iter().enumerate() {
                        let w = w_vooo_tbl[orow + li];
                        if w == 0.0 {
                            continue;
                        }
                        let jl = cs.orbs[l].j;
                        if !triangle(jp, jk, jl) {
                            continue;
                        }
                        let tv = h.ladders.t2(pp.j, pp.p, pp.q, hh.spectator, l)
                            / pair_norm(hh.spectator, l);
                        if tv == 0.0 {
                            continue;
                        }
                        t2 += h_pref * wigner6j(jp, jc, big_j, jh, jk, jl) * w * tv;
                    }
                    total += w_ph * (t1 - t2);
                }
            }
            total
        })
        .collect()
    }

    /// Exact contraction of an active hole `h_act` between `((jha, jof) big_p)` and `((jha, jhs) big_h)`
    /// coupled to total `jv`, producing `(jof, jhs) jv`.
    #[inline]
    fn ch6_contract_ha(jof: f64, jha: f64, jhs: f64, big_p: f64, big_h: f64, jv: f64) -> f64 {
        -phase(jof + jhs + jv) * hat(big_p) * hat(big_h) * wigner6j(jof, jhs, jv, big_h, big_p, jha)
    }

    /// Evaluate the `EA` `1p + 2p1h <- 3p2h` action (`Hbar_{12,3} * x3`).
    pub(crate) fn apply_12_from_3_ea(
        &self,
        ea_singles: &[usize],
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        x3: &[f64],
    ) -> Vec<f64> {
        let n1 = ea_singles.len();
        let np = ea_pairs.len();
        let mut y = vec![0.0; n1 + np];
        if t3_basis.is_empty() || x3.iter().all(|&v| v == 0.0) {
            return y;
        }
        let h = &self.hbar;
        let cs = h.cs;
        let jv = t3_basis.jv;
        let s_idx: HashMap<usize, usize> =
            ea_singles.iter().enumerate().map(|(i, &o)| (o, i)).collect();
        let p_idx: HashMap<(usize, usize, usize, usize), usize> =
            ea_pairs.iter().enumerate().map(|(k, p)| ((p.i, p.a, p.b, p.jp), k)).collect();

        // `g_ov_vv` via local GEMM-factorized `(jp, par_pq, h_act)` blocks over nonzero `x3` entries.
        let mut x3_nonzero_groups: HashMap<
            (usize, usize, usize),
            (
                HashMap<(usize, usize), usize>,
                Vec<(usize, usize)>,
                HashMap<(i32, usize, usize, usize), usize>,
                Vec<(i32, usize, usize, usize)>,
                Vec<(usize, usize, f64)>,
            ),
        > = HashMap::default();
        for (idx, st) in t3_basis.states.iter().enumerate() {
            let amp = x3[idx];
            if amp == 0.0 {
                continue;
            }
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let n_legs = pair_leg_count(hp.i, hp.j);
            for pp in &p_tr.peel {
                let par_pq = (cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2;
                let w = amp * pp.weight;
                for &(h_act, h_spec, wh) in &legs[..n_legs] {
                    let bkey = (pp.j, par_pq, h_act);
                    let (pq_map, pq_list, col_map, col_list, entries) =
                        x3_nonzero_groups.entry(bkey).or_default();
                    let pq_r = *pq_map.entry((pp.p, pp.q)).or_insert_with(|| {
                        let r = pq_list.len();
                        pq_list.push((pp.p, pp.q));
                        r
                    });
                    let ckey = (p_tr.j2, hp.jh, h_spec, pp.spectator);
                    let col = *col_map.entry(ckey).or_insert_with(|| {
                        let c = col_list.len();
                        col_list.push(ckey);
                        c
                    });
                    entries.push((pq_r, col, w * wh));
                }
            }
        }
        for ((jp, par_pq, h_act), (_, pq_list, _, col_list, entries)) in x3_nonzero_groups {
            let jpf = jp as f64;
            let jha = cs.orbs[h_act].j;
            let lha = cs.orbs[h_act].l;
            let d_list: Vec<usize> = cs
                .virt_indices
                .iter()
                .copied()
                .filter(|&d| (lha + cs.orbs[d].l) % 2 == par_pq && triangle(jha, cs.orbs[d].j, jpf))
                .collect();
            if d_list.is_empty() {
                continue;
            }
            let n_pq = pq_list.len();
            let n_d = d_list.len();
            let n_cols = col_list.len();
            let mut g_mat = Mat::zeros(n_pq, n_d);
            for (r, &(p, q)) in pq_list.iter().enumerate() {
                for (c, &d) in d_list.iter().enumerate() {
                    g_mat[(r, c)] = if jp > cs.k_max {
                        h.ladders.g(jp, h_act, d, p, q)
                    } else {
                        h.mixed.g_ov_vv(jp, h_act, d, p, q)
                    };
                }
            }
            let mut x_mat = Mat::zeros(n_pq, n_cols);
            for (pq_r, col, w) in entries {
                x_mat[(pq_r, col)] += w;
            }
            let b_mat = matmul_tr_a(&g_mat, &x_mat);
            let ea_v_base = -hat(jpf);
            for (col, &(p_j2, hp_jh, h_spec, r_orb)) in col_list.iter().enumerate() {
                let big_p = 0.5 * f64::from(p_j2);
                let big_h = hp_jh as f64;
                let jr = cs.orbs[r_orb].j;
                let jhs = cs.orbs[h_spec].j;
                for (d_i, &d) in d_list.iter().enumerate() {
                    let jd = cs.orbs[d].j;
                    let bv = b_mat[(d_i, col)];
                    if bv == 0.0 {
                        continue;
                    }
                    let lo_j = (jd - jr).abs().max((jv - jhs).abs()).round() as usize;
                    let hi_j = (jd + jr).min(jv + jhs).round() as usize;
                    let ea_v = ea_v_base / hat(jd);
                    for j_out in lo_j..=hi_j {
                        if r_orb == d && !j_out.is_multiple_of(2) {
                            continue;
                        }
                        let jof = j_out as f64;
                        let (lo, hi, pair_w) = if r_orb == d {
                            (d, d, std::f64::consts::SQRT_2)
                        } else if r_orb < d {
                            (r_orb, d, 1.0)
                        } else {
                            (d, r_orb, -phase(jr + jd - jof))
                        };
                        let Some(&pi2) = p_idx.get(&(h_spec, lo, hi, j_out)) else {
                            continue;
                        };
                        let rec_hole = phase(big_p + jha + jhs + jv)
                            * hat(jof)
                            * hat(big_h)
                            * wigner6j(big_p, jha, jof, jhs, jv, big_h);
                        let rec_3p1h = phase(1.0 + jha + jof - big_p)
                            * hat(big_p)
                            * hat(jd)
                            * wigner6j(jr, jpf, big_p, jha, jof, jd);
                        y[n1 + pi2] += bv * rec_hole * rec_3p1h * ea_v * pair_w;
                    }
                }
            }
        }

        // `V_oovv` (`1p <- 3p2h`), `F_ov`, and `g_hh_vo` (`2p1h <- 3p2h`).
        for (idx, st) in t3_basis.states.iter().enumerate() {
            let amp = x3[idx];
            if amp == 0.0 {
                continue;
            }
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let n_legs = pair_leg_count(hp.i, hp.j);

            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                if pp.j == hp.jh {
                    if let Some(&si) = s_idx.get(&pp.spectator) {
                        let v = h.ladders.oovv(pp.j, hp.i, hp.j, pp.p, pp.q);
                        if v != 0.0 {
                            let c1 = hat(big_p) / hat(jv);
                            y[si] -= amp * pp.weight * v * c1;
                        }
                    }
                }
                for &(h_act, h_spec, wh) in &legs[..n_legs] {
                    if cs.orbs[h_act].kappa == cs.orbs[pp.spectator].kappa {
                        let fov = h.f(h_act, pp.spectator);
                        if fov != 0.0 {
                            if let Some(&pi) = p_idx.get(&(h_spec, pp.p, pp.q, pp.j)) {
                                let w6 = Self::ch6_contract_ha(
                                    jp,
                                    cs.orbs[h_act].j,
                                    cs.orbs[h_spec].j,
                                    big_p,
                                    big_h,
                                    jv,
                                );
                                y[n1 + pi] += amp * pp.weight * wh * fov * w6;
                            }
                        }
                    }
                }
                for &l in &cs.core_indices {
                    let g = if hp.jh > cs.k_max {
                        h.ladders.g(hp.jh, hp.i, hp.j, pp.spectator, l)
                    } else {
                        h.mixed.g_hh_vo(hp.jh, hp.i, hp.j, pp.spectator, l)
                    };
                    if g == 0.0 {
                        continue;
                    }
                    if let Some(&pi) = p_idx.get(&(l, pp.p, pp.q, pp.j)) {
                        let jl = cs.orbs[l].j;
                        let ch6 = phase(jp + jv + jl)
                            * hat(big_p)
                            * hat(big_h)
                            * wigner6j(jp, jr, big_p, big_h, jv, jl);
                        y[n1 + pi] += amp * pp.weight * g * ch6;
                    }
                }
            }
        }
        y
    }

    /// Evaluate the exact Euclidean transpose `3p2h <- (1p + 2p1h)` of [`Self::apply_12_from_3_ea`].
    pub(crate) fn apply_12_from_3_ea_transpose(
        &self,
        ea_singles: &[usize],
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        x12: &[f64],
    ) -> Vec<f64> {
        if t3_basis.is_empty() {
            return Vec::new();
        }
        let h = &self.hbar;
        let cs = h.cs;
        let jv = t3_basis.jv;
        let n1 = ea_singles.len();
        let s_idx: HashMap<usize, usize> =
            ea_singles.iter().enumerate().map(|(i, &o)| (o, i)).collect();
        let p_idx: HashMap<(usize, usize, usize, usize), usize> =
            ea_pairs.iter().enumerate().map(|(k, p)| ((p.i, p.a, p.b, p.jp), k)).collect();

        #[cfg(not(target_arch = "wasm32"))]
        let iter = t3_basis.states.par_iter();
        #[cfg(target_arch = "wasm32")]
        let iter = t3_basis.states.iter();
        iter.map(|st| {
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let n_legs = pair_leg_count(hp.i, hp.j);
            let mut acc = 0.0;
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                if pp.j == hp.jh {
                    if let Some(&si) = s_idx.get(&pp.spectator) {
                        let v = h.ladders.oovv(pp.j, hp.i, hp.j, pp.p, pp.q);
                        if v != 0.0 {
                            let c1 = hat(big_p) / hat(jv);
                            acc -= x12[si] * pp.weight * v * c1;
                        }
                    }
                }
                for &(h_act, h_spec, wh) in &legs[..n_legs] {
                    let jha = cs.orbs[h_act].j;
                    let jhs = cs.orbs[h_spec].j;
                    if cs.orbs[h_act].kappa == cs.orbs[pp.spectator].kappa {
                        let fov = h.f(h_act, pp.spectator);
                        if fov != 0.0 {
                            if let Some(&pi) = p_idx.get(&(h_spec, pp.p, pp.q, pp.j)) {
                                let w6 = Self::ch6_contract_ha(jp, jha, jhs, big_p, big_h, jv);
                                acc += x12[n1 + pi] * pp.weight * wh * fov * w6;
                            }
                        }
                    }
                    for &d in &cs.virt_indices {
                        let g = if pp.j > cs.k_max {
                            h.ladders.g(pp.j, h_act, d, pp.p, pp.q)
                        } else {
                            h.mixed.g_ov_vv(pp.j, h_act, d, pp.p, pp.q)
                        };
                        if g == 0.0 {
                            continue;
                        }
                        let jd = cs.orbs[d].j;
                        let lo_j = (jd - jr).abs().max((jv - jhs).abs()).round() as usize;
                        let hi_j = (jd + jr).min(jv + jhs).round() as usize;
                        for j_out in lo_j..=hi_j {
                            if pp.spectator == d && !j_out.is_multiple_of(2) {
                                continue;
                            }
                            let jof = j_out as f64;
                            let (lo, hi, pair_w) = if pp.spectator == d {
                                (d, d, std::f64::consts::SQRT_2)
                            } else if pp.spectator < d {
                                (pp.spectator, d, 1.0)
                            } else {
                                (d, pp.spectator, -phase(jr + jd - jof))
                            };
                            let Some(&pi2) = p_idx.get(&(h_spec, lo, hi, j_out)) else {
                                continue;
                            };
                            let rec_hole = phase(big_p + jha + jhs + jv)
                                * hat(jof)
                                * hat(big_h)
                                * wigner6j(big_p, jha, jof, jhs, jv, big_h);
                            let rec_3p1h = phase(1.0 + jha + jof - big_p)
                                * hat(big_p)
                                * hat(jd)
                                * wigner6j(jr, jp, big_p, jha, jof, jd);
                            let ea_v = -hat(jp) / hat(jd);
                            let coef = pp.weight * wh * rec_hole * rec_3p1h * ea_v * pair_w;
                            acc += x12[n1 + pi2] * coef * g;
                        }
                    }
                }
                for &l in &cs.core_indices {
                    let g = if hp.jh > cs.k_max {
                        h.ladders.g(hp.jh, hp.i, hp.j, pp.spectator, l)
                    } else {
                        h.mixed.g_hh_vo(hp.jh, hp.i, hp.j, pp.spectator, l)
                    };
                    if g == 0.0 {
                        continue;
                    }
                    if let Some(&pi) = p_idx.get(&(l, pp.p, pp.q, pp.j)) {
                        let jl = cs.orbs[l].j;
                        let ch6 = phase(jp + jv + jl)
                            * hat(big_p)
                            * hat(big_h)
                            * wigner6j(jp, jr, big_p, big_h, jv, jl);
                        acc += x12[n1 + pi] * pp.weight * g * ch6;
                    }
                }
            }
            acc
        })
        .collect()
    }

    /// Build a reusable stack-scoped [`EaActionPlan`] bundling `Ea33Plan`, GEMM-factorized
    /// `vvov`/`ovvv` blocks, flat `vooo`/`ghhvo` tables, and Case-2 `T_3` contraction tables.
    pub(crate) fn build_ea_action_plan(
        &self,
        ea_singles: &[usize],
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        t3_v: Option<&T3InducedVertices>,
        core_t3: Option<(&CoreT3Basis, &[f64])>,
    ) -> EaActionPlan {
        let ea33 = self.build_ea_33_plan(t3_basis);
        let h = &self.hbar;
        let cs = h.cs;
        let nv = cs.virt_indices.len();
        let nc = cs.core_indices.len();
        let jv = t3_basis.jv;
        let s_idx: HashMap<usize, usize> =
            ea_singles.iter().enumerate().map(|(i, &o)| (o, i)).collect();
        let p_idx: HashMap<(usize, usize, usize, usize), usize> =
            ea_pairs.iter().enumerate().map(|(k, p)| ((p.i, p.a, p.b, p.jp), k)).collect();

        // Build flat `vooo_tbl` and `ghhvo_tbl` indexed by `(h_idx * nv + pos[r]) * nc + pos[l]`.
        let n_hp = t3_basis.hole_pairs.len();
        let mut vooo_tbl = vec![0.0_f64; n_hp * nv * nc];
        let mut ghhvo_tbl = vec![0.0_f64; n_hp * nv * nc];
        for (hi, &hp) in t3_basis.hole_pairs.iter().enumerate() {
            let hbase = hi * nv * nc;
            for (ri, &r) in cs.virt_indices.iter().enumerate() {
                let rbase = hbase + ri * nc;
                for (li, &l) in cs.core_indices.iter().enumerate() {
                    let mut w = w_vooo(h, hp.jh, hp.i, hp.j, r, l, false);
                    if let Some(tv3) = t3_v {
                        w += tv3.get_m(cs, hp.jh, hp.i, hp.j, r, l);
                    }
                    vooo_tbl[rbase + li] = w;
                    ghhvo_tbl[rbase + li] = if hp.jh > cs.k_max {
                        h.ladders.g(hp.jh, hp.i, hp.j, r, l)
                    } else {
                        h.mixed.g_hh_vo(hp.jh, hp.i, hp.j, r, l)
                    };
                }
            }
        }

        // Build GEMM-factorized `vvov_blocks` keyed by `(jp, par_pq, h_act)`.
        type ColKey = (i32, usize, usize, usize); // (p_tr.j2, hp.jh, h_spec, r)
        struct VvovBuilder {
            pq_map: HashMap<(usize, usize), u32>,
            pq_list: Vec<(usize, usize)>,
            col_map: HashMap<ColKey, u32>,
            peel_entries: Vec<(u32, u32, u32, f64)>,
            ang_entries: Vec<(u32, u32, u32, f64)>,
        }
        let mut builders: HashMap<(usize, usize, usize), VvovBuilder> = HashMap::default();
        let mut d_lists: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::default();
        for (idx, st) in t3_basis.states.iter().enumerate() {
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let n_legs = pair_leg_count(hp.i, hp.j);
            for pp in &p_tr.peel {
                let par_pq = (cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2;
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                for &(h_act, h_spec, wh) in &legs[..n_legs] {
                    let bkey = (pp.j, par_pq, h_act);
                    let d_list = d_lists.entry(bkey).or_insert_with(|| {
                        cs.virt_indices
                            .iter()
                            .copied()
                            .filter(|&d| {
                                (cs.orbs[h_act].l + cs.orbs[d].l) % 2 == par_pq
                                    && triangle(cs.orbs[h_act].j, cs.orbs[d].j, jp)
                            })
                            .collect()
                    });
                    if d_list.is_empty() {
                        continue;
                    }
                    let bld = builders.entry(bkey).or_insert_with(|| VvovBuilder {
                        pq_map: HashMap::default(),
                        pq_list: Vec::new(),
                        col_map: HashMap::default(),
                        peel_entries: Vec::new(),
                        ang_entries: Vec::new(),
                    });
                    let pq_row = *bld.pq_map.entry((pp.p, pp.q)).or_insert_with(|| {
                        let r = bld.pq_list.len() as u32;
                        bld.pq_list.push((pp.p, pp.q));
                        r
                    });
                    let ckey: ColKey = (p_tr.j2, hp.jh, h_spec, pp.spectator);
                    let (col, is_new) = match bld.col_map.get(&ckey) {
                        Some(&c) => (c, false),
                        None => {
                            let c = bld.col_map.len() as u32;
                            bld.col_map.insert(ckey, c);
                            (c, true)
                        }
                    };
                    bld.peel_entries.push((idx as u32, pq_row, col, pp.weight * wh));
                    if is_new {
                        let jha = cs.orbs[h_act].j;
                        let jhs = cs.orbs[h_spec].j;
                        for (d_i, &d) in d_list.iter().enumerate() {
                            let jd = cs.orbs[d].j;
                            let lo_j = (jd - jr).abs().max((jv - jhs).abs()).round() as usize;
                            let hi_j = (jd + jr).min(jv + jhs).round() as usize;
                            for j_in in lo_j..=hi_j {
                                if pp.spectator == d && !j_in.is_multiple_of(2) {
                                    continue;
                                }
                                let jif = j_in as f64;
                                let (lo, hi, pair_w) = if pp.spectator == d {
                                    (d, d, std::f64::consts::SQRT_2)
                                } else if pp.spectator < d {
                                    (pp.spectator, d, 1.0)
                                } else {
                                    (d, pp.spectator, -phase(jr + jd - jif))
                                };
                                let Some(&pi) = p_idx.get(&(h_spec, lo, hi, j_in)) else {
                                    continue;
                                };
                                let rec_hole = phase(big_p + jha + jhs + jv)
                                    * hat(jif)
                                    * hat(big_h)
                                    * wigner6j(big_p, jha, jif, jhs, jv, big_h);
                                let rec_3p1h = phase(1.0 + jha + jif - big_p)
                                    * hat(big_p)
                                    * hat(jd)
                                    * wigner6j(jr, jp, big_p, jha, jif, jd);
                                let ea_v = -hat(jp) / hat(jd);
                                let coef = rec_hole * rec_3p1h * ea_v * pair_w;
                                if coef != 0.0 {
                                    bld.ang_entries.push((pi as u32, d_i as u32, col, coef));
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut vvov_blocks = Vec::with_capacity(builders.len());
        for (bkey, bld) in builders {
            if bld.ang_entries.is_empty() || bld.peel_entries.is_empty() {
                continue;
            }
            let (jp, _par_pq, h_act) = bkey;
            let d_list = &d_lists[&bkey];
            let n_pq = bld.pq_list.len();
            let n_d = d_list.len();
            let mut w_vvov_mat = Mat::zeros(n_pq, n_d);
            let mut g_ovvv_mat = Mat::zeros(n_pq, n_d);
            for (r, &(p, q)) in bld.pq_list.iter().enumerate() {
                for (c, &d) in d_list.iter().enumerate() {
                    let mut w = w_vvov(h, jp, p, q, h_act, d);
                    if let Some(tv3) = t3_v {
                        w += tv3.get_n(cs, jp, p, q, h_act, d);
                    }
                    w_vvov_mat[(r, c)] = w;
                    g_ovvv_mat[(r, c)] = if jp > cs.k_max {
                        h.ladders.g(jp, h_act, d, p, q)
                    } else {
                        h.mixed.g_ov_vv(jp, h_act, d, p, q)
                    };
                }
            }
            vvov_blocks.push(Ea32VvovBlock {
                w_vvov_mat,
                g_ovvv_mat,
                n_cols: bld.col_map.len(),
                peel_entries: bld.peel_entries,
                ang_entries: bld.ang_entries,
            });
        }

        // Precompute flat sparse `f12_1_entries`, `f12_2_entries`, and `f32_vooo_entries`.
        let build_flat_one = |idx: usize,
                              st: &super::basis::Ea3p2hState,
                              f12_1: &mut Vec<(u32, u32, f64)>,
                              f12_2: &mut Vec<(u32, u32, f64)>,
                              f32_v: &mut Vec<(u32, u32, f64)>| {
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let n_legs = pair_leg_count(hp.i, hp.j);
            let hbase = st.h_idx * nv * nc;
            let idx32 = idx as u32;
            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                if pp.j == hp.jh {
                    if let Some(&si) = s_idx.get(&pp.spectator) {
                        let v = h.ladders.oovv(pp.j, hp.i, hp.j, pp.p, pp.q);
                        if v != 0.0 {
                            let c = -pp.weight * v * hat(big_p) / hat(jv);
                            if c != 0.0 {
                                f12_1.push((si as u32, idx32, c));
                            }
                        }
                    }
                }
                for &(h_act, h_spec, wh) in &legs[..n_legs] {
                    if cs.orbs[h_act].kappa == cs.orbs[pp.spectator].kappa {
                        let fov = h.f(h_act, pp.spectator);
                        if fov != 0.0 {
                            if let Some(&pi) = p_idx.get(&(h_spec, pp.p, pp.q, pp.j)) {
                                let w6 = Self::ch6_contract_ha(
                                    jp,
                                    cs.orbs[h_act].j,
                                    cs.orbs[h_spec].j,
                                    big_p,
                                    big_h,
                                    jv,
                                );
                                let c = pp.weight * wh * fov * w6;
                                if c != 0.0 {
                                    f12_2.push((pi as u32, idx32, c));
                                }
                            }
                        }
                    }
                }
                let rbase = hbase + h.pos[pp.spectator] * nc;
                for (li, &l) in cs.core_indices.iter().enumerate() {
                    let Some(&pi) = p_idx.get(&(l, pp.p, pp.q, pp.j)) else {
                        continue;
                    };
                    let g = ghhvo_tbl[rbase + li];
                    let w = vooo_tbl[rbase + li];
                    if g == 0.0 && w == 0.0 {
                        continue;
                    }
                    let jl = cs.orbs[l].j;
                    let ch6 = phase(jp + jv + jl)
                        * hat(big_p)
                        * hat(big_h)
                        * wigner6j(jp, jr, big_p, big_h, jv, jl);
                    if g != 0.0 {
                        let c = pp.weight * g * ch6;
                        if c != 0.0 {
                            f12_2.push((pi as u32, idx32, c));
                        }
                    }
                    if w != 0.0 {
                        let c = pp.weight * w * ch6;
                        if c != 0.0 {
                            f32_v.push((idx32, pi as u32, c));
                        }
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let (f12_1_entries, f12_2_entries, f32_vooo_entries) = t3_basis
            .states
            .par_iter()
            .enumerate()
            .fold(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(mut f1, mut f2, mut fv), (idx, st)| {
                    build_flat_one(idx, st, &mut f1, &mut f2, &mut fv);
                    (f1, f2, fv)
                },
            )
            .reduce(
                || (Vec::new(), Vec::new(), Vec::new()),
                |(mut f1a, mut f2a, mut fva), (mut f1b, mut f2b, mut fvb)| {
                    f1a.append(&mut f1b);
                    f2a.append(&mut f2b);
                    fva.append(&mut fvb);
                    (f1a, f2a, fva)
                },
            );
        #[cfg(target_arch = "wasm32")]
        let (f12_1_entries, f12_2_entries, f32_vooo_entries) = {
            let (mut f1, mut f2, mut fv) = (Vec::new(), Vec::new(), Vec::new());
            for (idx, st) in t3_basis.states.iter().enumerate() {
                build_flat_one(idx, st, &mut f1, &mut f2, &mut fv);
            }
            (f1, f2, fv)
        };

        let proj = self.build_ea_proj_plan(t3_basis);
        let t3_plan = core_t3
            .filter(|(c_basis, t3)| !c_basis.is_empty() && !t3.iter().all(|&v| v == 0.0))
            .map(|(c_basis, t3)| self.build_ea_t3_plan(t3_basis, c_basis, t3));

        EaActionPlan {
            ea33,
            vvov_blocks,
            f12_1_entries,
            f12_2_entries,
            f32_vooo_entries,
            proj,
            t3_plan,
        }
    }

    fn build_ea_proj_plan(&self, t3_basis: &Ea3p2hBasis) -> EaProjPlan {
        let cs = self.hbar.cs;
        let sph = self.sph();
        let jv = t3_basis.jv;
        let nc = cs.core_indices.len();

        struct D3Builder {
            col_map: HashMap<(usize, usize), u32>,
            t_cols: Vec<Vec<f64>>,
            entries: Vec<(u32, u32, u32, f64)>,
        }
        struct D4Builder {
            pq_map: HashMap<(usize, usize), u32>,
            pq_list: Vec<(usize, usize)>,
            ic_list: Vec<usize>,
            col_map: HashMap<(usize, i32, usize), u32>,
            ang_entries: Vec<(u32, u32, u32, f64)>,
            peel_entries: Vec<(u32, u32, u32, f64)>,
        }

        let mut d3_builders: HashMap<(usize, usize, usize, usize), D3Builder> = HashMap::default();
        let mut d4_builders: HashMap<(usize, usize, usize), D4Builder> = HashMap::default();
        let mut ph_map: HashMap<(usize, usize, usize, usize, usize), u32> = HashMap::default();
        let mut ph_keys: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        let mut ic_cache: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::default();

        for (idx, st) in t3_basis.states.iter().enumerate() {
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let j_h = hp.jh;
            let jhf = j_h as f64;
            let ia = sph.core_pos[hp.i];
            let ib = sph.core_pos[hp.j];
            let oa = &cs.orbs[hp.i];
            let ob = &cs.orbs[hp.j];
            let nh_ab = pair_norm(hp.i, hp.j);
            let ab_perms: [(usize, usize, f64); 2] = if ia == ib {
                [(ia, ia, 2.0), (0, 0, 0.0)]
            } else {
                [(ia, ib, 1.0), (ib, ia, -phase(oa.j + ob.j - jhf))]
            };
            let n_ab = if ia == ib { 1 } else { 2 };
            let idx32 = idx as u32;

            for pp in &p_tr.peel {
                let conv = -pp.weight * nh_ab * pair_norm(pp.p, pp.q) * hat(big_p) / hat(jv);
                if conv == 0.0 {
                    continue;
                }
                let (ikm, im) = sph.orb_kap_loc[pp.p];
                let (ikn, in_) = sph.orb_kap_loc[pp.q];
                let (ikr, ir) = sph.orb_kap_loc[pp.spectator];
                let j_p = pp.j;
                let jpf = j_p as f64;
                let jr = cs.orbs[pp.spectator].j;
                let nn = sph.kap_orbs[ikn].len();
                let row = (im * nn + in_) as u32;

                // D3: `i_pp * T_2`
                for (iks, &ks) in sph.kappas.iter().enumerate() {
                    let Some(t_mat) = sph.t2_j.get(ia, ib, j_h, iks, ikr) else { continue };
                    let js = j_from_kappa(ks);
                    let c = c_cyc1(jv, js, jr, jpf, jhf, big_p);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    let ns_k = sph.kap_orbs[iks].len();
                    let bld =
                        d3_builders.entry((j_p, ikm, ikn, iks)).or_insert_with(|| D3Builder {
                            col_map: HashMap::default(),
                            t_cols: Vec::new(),
                            entries: Vec::new(),
                        });
                    let col = *bld.col_map.entry((st.h_idx, pp.spectator)).or_insert_with(|| {
                        let c_i = bld.t_cols.len() as u32;
                        let mut tcol = vec![0.0_f64; ns_k];
                        for (is_, slot) in tcol.iter_mut().enumerate() {
                            *slot = t_mat[(is_, ir)];
                        }
                        bld.t_cols.push(tcol);
                        c_i
                    });
                    bld.entries.push((idx32, row, col, conv * c));
                }

                // D4: `i_ph * T_2`
                let par_pq = (cs.orbs[pp.p].l + cs.orbs[pp.q].l) % 2;
                for &(ih1, ih2, pab) in &ab_perms[..n_ab] {
                    let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                    let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                    let bkey = (ih2, j_p, par_pq);
                    let ic_list = ic_cache.entry(bkey).or_insert_with(|| {
                        (0..nc)
                            .filter(|&ic| {
                                let oc = &cs.orbs[cs.core_indices[ic]];
                                (oc.l + cs.orbs[cs.core_indices[ih2]].l) % 2 == par_pq
                                    && triangle(oc.j, jh2, jpf)
                            })
                            .collect()
                    });
                    if ic_list.is_empty() {
                        continue;
                    }
                    let bld = d4_builders.entry(bkey).or_insert_with(|| D4Builder {
                        pq_map: HashMap::default(),
                        pq_list: Vec::new(),
                        ic_list: ic_list.clone(),
                        col_map: HashMap::default(),
                        ang_entries: Vec::new(),
                        peel_entries: Vec::new(),
                    });
                    let pq_r = *bld.pq_map.entry((pp.p, pp.q)).or_insert_with(|| {
                        let r = bld.pq_list.len() as u32;
                        bld.pq_list.push((pp.p, pp.q));
                        r
                    });
                    let ckey = (st.h_idx, p_tr.j2, pp.spectator);
                    let (col, is_new) = match bld.col_map.get(&ckey) {
                        Some(&c_i) => (c_i, false),
                        None => {
                            let c_i = bld.col_map.len() as u32;
                            bld.col_map.insert(ckey, c_i);
                            (c_i, true)
                        }
                    };
                    bld.peel_entries.push((idx32, pq_r, col, conv));
                    if is_new {
                        let j2_lo = (jv - jh1).abs().round() as usize;
                        let j2_hi = (jv + jh1).round() as usize;
                        for (ic_i, &ic) in ic_list.iter().enumerate() {
                            let jc = cs.orbs[cs.core_indices[ic]].j;
                            let j2_rc_lo = (jr - jc).abs().round() as usize;
                            let j2_rc_hi = (jr + jc).round() as usize;
                            for j2 in j2_lo.max(j2_rc_lo)..=j2_hi.min(j2_rc_hi) {
                                let j2f = j2 as f64;
                                let c = -pab
                                    * c_cyc1(jv, jh1, jh2, j2f, jhf, big_p)
                                    * c_cyc1(jr, jc, jh2, j2f, jpf, big_p);
                                if c.abs() >= 1.0e-18 {
                                    let pkey = (ih1, j2, ikr, ic, ir);
                                    let slot = *ph_map.entry(pkey).or_insert_with(|| {
                                        let s = ph_keys.len() as u32;
                                        ph_keys.push(pkey);
                                        s
                                    });
                                    bld.ang_entries.push((slot, ic_i as u32, col, c));
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut d3_blocks = Vec::with_capacity(d3_builders.len());
        for (key, bld) in d3_builders {
            if bld.entries.is_empty() || bld.t_cols.is_empty() {
                continue;
            }
            let ns = bld.t_cols[0].len();
            let n_cols = bld.t_cols.len();
            let mut t_mat = Mat::zeros(ns, n_cols);
            for (c, col) in bld.t_cols.iter().enumerate() {
                for (r, &v) in col.iter().enumerate() {
                    t_mat[(r, c)] = v;
                }
            }
            d3_blocks.push(EaD3Block { key, t_mat, entries: bld.entries });
        }

        let mut d4_blocks = Vec::with_capacity(d4_builders.len());
        for ((ih2, j_p, _par_pq), bld) in d4_builders {
            if bld.ang_entries.is_empty() || bld.peel_entries.is_empty() {
                continue;
            }
            let n_pq = bld.pq_list.len();
            let n_ic = bld.ic_list.len();
            let mut t_mat = Mat::zeros(n_pq, n_ic);
            for (r, &(p, q)) in bld.pq_list.iter().enumerate() {
                let (ikm, im) = sph.orb_kap_loc[p];
                let (ikn, in_) = sph.orb_kap_loc[q];
                for (c, &ic) in bld.ic_list.iter().enumerate() {
                    if let Some(m) = sph.t2_j.get(ic, ih2, j_p, ikm, ikn) {
                        t_mat[(r, c)] = m[(im, in_)];
                    }
                }
            }
            d4_blocks.push(EaD4Block {
                t_mat,
                n_cols: bld.col_map.len(),
                ang_entries: bld.ang_entries,
                peel_entries: bld.peel_entries,
            });
        }

        EaProjPlan { d3_blocks, d4_blocks, ph_keys }
    }

    fn build_ea_t3_plan(
        &self,
        t3_basis: &Ea3p2hBasis,
        core_t3_basis: &CoreT3Basis,
        t3: &[f64],
    ) -> EaT3Plan {
        let h = &self.hbar;
        let cs = h.cs;
        let jb = t3_basis.jv;
        let max_jv = cs.virt_indices.iter().map(|&v| cs.orbs[v].j).fold(0.0_f64, f64::max);
        let max_kph = (jb + max_jv).floor() as usize;
        let p_bra_map: HashMap<([usize; 3], i32, u32), usize> = t3_basis
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
            .collect();
        let bra_h_map: HashMap<(usize, usize, usize), usize> = t3_basis
            .hole_pairs
            .iter()
            .enumerate()
            .map(|(i, hp)| ((hp.i, hp.j, hp.jh), i))
            .collect();
        let bra_idx_map: HashMap<(usize, usize), usize> =
            t3_basis.states.iter().enumerate().map(|(i, st)| ((st.h_idx, st.p_idx), i)).collect();

        // Active deduped hole pairs `(k, l)` per `jh`.
        let mut active_h_pairs: HashMap<usize, Vec<(usize, usize)>> = HashMap::default();
        for h_core in &core_t3_basis.holes {
            for hh in &h_core.peel {
                active_h_pairs.entry(hh.j).or_default().push((hh.p, hh.q));
            }
        }
        for list in active_h_pairs.values_mut() {
            list.sort_unstable();
            list.dedup();
        }

        // Precompute Case 1, Case 2 `t3_cl`, and Case 5 weights in one pass over `core_t3_basis`.
        let mut case1_acc: HashMap<(usize, usize, usize, usize), HashMap<u32, f64>> =
            HashMap::default();
        let mut case2_acc: HashMap<
            (usize, usize, usize, usize, usize),
            HashMap<(usize, usize), f64>,
        > = HashMap::default();
        let mut case5_acc: Vec<HashMap<u32, f64>> = vec![HashMap::default(); cs.orbs.len()];

        for (t3_idx, st) in core_t3_basis.states.iter().enumerate() {
            let tv = t3[t3_idx];
            if tv == 0.0 {
                continue;
            }
            let p_core = &core_t3_basis.particles[st.p_idx];
            let h_core = &core_t3_basis.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_core.j2);
            let hbj = hat(big_j);
            let bra_pi_opt = p_bra_map.get(&(p_core.shells, p_core.j2, p_core.mult)).copied();

            for hh_c in &h_core.peel {
                let h_spec = hh_c.spectator;
                let jhs = cs.orbs[h_spec].j;
                let jhc = hh_c.j as f64;
                let wh_t = tv * hh_c.weight;

                // Case 1 & Case 5 require `P_bra == P_core`.
                if let Some(bra_pi) = bra_pi_opt {
                    // Case 5
                    if let Some(&bra_hi) = bra_h_map.get(&(hh_c.p, hh_c.q, hh_c.j)) {
                        if let Some(&row) = bra_idx_map.get(&(bra_hi, bra_pi)) {
                            *case5_acc[h_spec].entry(row as u32).or_insert(0.0) += wh_t;
                        }
                    }
                    // Case 1
                    for &i_orb in &cs.core_indices {
                        let ji = cs.orbs[i_orb].j;
                        let (lo, hi) =
                            if i_orb <= h_spec { (i_orb, h_spec) } else { (h_spec, i_orb) };
                        let lo_h = (ji - jhs).abs().max((big_j - jb).abs()).round() as usize;
                        let hi_h = (ji + jhs).min(big_j + jb).round() as usize;
                        let pn = pair_norm(i_orb, h_spec);
                        for j_hb in lo_h..=hi_h {
                            if lo == hi && !j_hb.is_multiple_of(2) {
                                continue;
                            }
                            let Some(&bra_hi) = bra_h_map.get(&(lo, hi, j_hb)) else { continue };
                            let Some(&row) = bra_idx_map.get(&(bra_hi, bra_pi)) else { continue };
                            let hb_f = j_hb as f64;
                            let (_, _, sgn_ih) = canon_pair(cs, i_orb, h_spec, j_hb);
                            let c_y = phase(jhc + jhs + hb_f - jb)
                                * hat(hb_f)
                                * wigner6j(big_j, jhc, jhs, ji, hb_f, jb);
                            let w = wh_t * sgn_ih * c_y / pn;
                            if w != 0.0 {
                                *case1_acc
                                    .entry((hh_c.j, hh_c.p, hh_c.q, i_orb))
                                    .or_default()
                                    .entry(row as u32)
                                    .or_insert(0.0) += w;
                            }
                        }
                    }
                }

                // Case 2 `t3_cl`
                if let Some(&bra_hi) = bra_h_map.get(&(hh_c.p, hh_c.q, hh_c.j)) {
                    for pp_c in &p_core.peel {
                        let c = pp_c.spectator;
                        let jc = cs.orbs[c].j;
                        let jp = pp_c.j as f64;
                        let k_lo = (jc - jhs).abs().max((jp - jhc).abs()).round() as usize;
                        let k_hi = (jc + jhs).min(jp + jhc).round() as usize;
                        let w_ph = wh_t * pp_c.weight * hbj;
                        for kph in k_lo..=k_hi {
                            if kph > max_kph {
                                continue;
                            }
                            let kf = kph as f64;
                            let c_t3 = w_ph
                                * phase(jc + jhc + big_j + kf)
                                * wigner6j(jp, jc, big_j, jhs, jhc, kf);
                            if c_t3 != 0.0 {
                                *case2_acc
                                    .entry((pp_c.p, pp_c.q, pp_c.j, bra_hi, kph))
                                    .or_default()
                                    .entry((c, h_spec))
                                    .or_insert(0.0) += c_t3;
                            }
                        }
                    }
                }
            }
        }

        // Group Case 2 `t3_cl` by `kph` into GEMM-ready `EaT3Case2KBlock`s.
        let mut by_kph: BTreeMap<
            usize,
            Vec<((usize, usize, usize, usize), Vec<(usize, usize, f64)>)>,
        > = BTreeMap::new();
        for ((pp_p, pp_q, pp_j, bra_hi, kph), m) in case2_acc {
            let list: Vec<(usize, usize, f64)> =
                m.into_iter().filter(|&(_, w)| w != 0.0).map(|((c, l), w)| (c, l, w)).collect();
            if !list.is_empty() {
                by_kph.entry(kph).or_default().push(((pp_p, pp_q, pp_j, bra_hi), list));
            }
        }
        let mut bra_by_kph_pqh: HashMap<
            usize,
            HashMap<(usize, usize, usize, usize), Vec<(u32, u32, u16, f64)>>,
        > = HashMap::default();
        for (row, st) in t3_basis.states.iter().enumerate() {
            let p_tr = &t3_basis.particles[st.p_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = t3_basis.hole_pairs[st.h_idx].jh as f64;
            let hbp = hat(big_p);
            let ph_bp = -phase(big_h + jb - big_p) * hbp;
            for pp in &p_tr.peel {
                let a = pp.spectator;
                let a_pos = h.pos[a] as u16;
                let ja = cs.orbs[a].j;
                let jp = pp.j as f64;
                let k_lo = (jp - big_h).abs().max((ja - jb).abs()).round() as usize;
                let k_hi = (jp + big_h).min(ja + jb).round() as usize;
                for kph in k_lo..=k_hi {
                    if !by_kph.contains_key(&kph) {
                        continue;
                    }
                    let kf = kph as f64;
                    let c_bra = ph_bp * hat(kf) * wigner6j(jp, ja, big_p, jb, big_h, kf);
                    if c_bra != 0.0 {
                        bra_by_kph_pqh
                            .entry(kph)
                            .or_default()
                            .entry((pp.p, pp.q, pp.j, st.h_idx))
                            .or_default()
                            .push((row as u32, 0, a_pos, pp.weight * c_bra));
                    }
                }
            }
        }
        let mut case2_blocks = Vec::with_capacity(by_kph.len());
        for (kph, entries) in by_kph {
            let kf = kph as f64;
            let n_pqh = entries.len();
            let mut cl_map: HashMap<(usize, usize), usize> = HashMap::default();
            let mut cl_list: Vec<(usize, usize)> = Vec::new();
            let mut pqh_map: HashMap<(usize, usize, usize, usize), usize> =
                HashMap::with_capacity_and_hasher(n_pqh, Default::default());
            for (pqh_r, (pqh_key, list)) in entries.iter().enumerate() {
                pqh_map.insert(*pqh_key, pqh_r);
                for &(c, l, _) in list {
                    cl_map.entry((c, l)).or_insert_with(|| {
                        let i = cl_list.len();
                        cl_list.push((c, l));
                        i
                    });
                }
            }
            let n_cl = cl_list.len();
            let mut t3_mat = Mat::zeros(n_pqh, n_cl);
            for (pqh_r, (_, list)) in entries.iter().enumerate() {
                for &(c, l, w) in list {
                    t3_mat[(pqh_r, cl_map[&(c, l)])] += w;
                }
            }
            // Build `v_mat (n_cl x n_id)` keeping only `(i, d)` columns with any nonzero entry.
            let mut id_list = Vec::new();
            let mut v_cols: Vec<Vec<f64>> = Vec::new();
            for &i in &cs.core_indices {
                let oi = &cs.orbs[i];
                for &d in &cs.virt_indices {
                    let od = &cs.orbs[d];
                    if !triangle(oi.j, od.j, kf) {
                        continue;
                    }
                    let par_id = (oi.l + od.l) % 2;
                    let ph = -phase(oi.j + od.j + kf);
                    let mut col = vec![0.0_f64; n_cl];
                    let mut any = false;
                    for (cl_i, &(c, l)) in cl_list.iter().enumerate() {
                        let oc = &cs.orbs[c];
                        let ol = &cs.orbs[l];
                        if (oc.l + ol.l) % 2 != par_id || !triangle(ol.j, oc.j, kf) {
                            continue;
                        }
                        let j_lo = (oi.j - ol.j).abs().max((oc.j - od.j).abs()).round() as usize;
                        let j_hi = (oi.j + ol.j).min(oc.j + od.j).round() as usize;
                        let denom = pair_norm(i, l) * pair_norm(c, d);
                        let mut acc = 0.0;
                        for jv in j_lo..=j_hi {
                            if (i == l || c == d) && !jv.is_multiple_of(2) {
                                continue;
                            }
                            let oovv = h.ladders.oovv(jv, i, l, c, d) / denom;
                            if oovv == 0.0 {
                                continue;
                            }
                            let w6 = wigner6j(oi.j, ol.j, jv as f64, oc.j, od.j, kf);
                            if w6 != 0.0 {
                                acc += (2 * jv + 1) as f64 * ph * w6 * oovv;
                            }
                        }
                        if acc != 0.0 {
                            col[cl_i] = acc;
                            any = true;
                        }
                    }
                    if any {
                        id_list.push((i, d));
                        v_cols.push(col);
                    }
                }
            }
            if id_list.is_empty() {
                continue;
            }
            let n_id = id_list.len();
            let mut v_mat = Mat::zeros(n_cl, n_id);
            for (ci, col) in v_cols.iter().enumerate() {
                for (ri, &val) in col.iter().enumerate() {
                    v_mat[(ri, ci)] = val;
                }
            }
            let mut bra_entries = Vec::new();
            if let Some(pqh_bra) = bra_by_kph_pqh.remove(&kph) {
                for (pqh_key, list) in pqh_bra {
                    if let Some(&pqh_r) = pqh_map.get(&pqh_key) {
                        for (row, _, a_pos, w) in list {
                            bra_entries.push((row, pqh_r as u32, a_pos, w));
                        }
                    }
                }
            }
            if !bra_entries.is_empty() {
                case2_blocks.push(EaT3Case2KBlock { kph, t3_mat, id_list, v_mat, bra_entries });
            }
        }

        let case1 = case1_acc
            .into_iter()
            .map(|(k, m)| (k, m.into_iter().filter(|&(_, w)| w != 0.0).collect()))
            .filter(|(_, v): &(_, Vec<_>)| !v.is_empty())
            .collect();
        let case5 = case5_acc
            .into_iter()
            .map(|m| m.into_iter().filter(|&(_, w)| w != 0.0).collect())
            .collect();

        EaT3Plan { active_h_pairs, case1, case2_blocks, case5 }
    }

    pub(crate) fn apply_33_ea_with_action_plan(
        &self,
        plan: &EaActionPlan,
        dim: usize,
        x: &[f64],
        transpose: bool,
    ) -> Vec<f64> {
        self.apply_33_ea_with_plan(&plan.ea33, dim, x, transpose)
    }

    pub(crate) fn apply_12_from_3_ea_with_plan(
        &self,
        plan: &EaActionPlan,
        ea_singles: &[usize],
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        x3: &[f64],
    ) -> Vec<f64> {
        let n1 = ea_singles.len();
        let np = ea_pairs.len();
        let mut y = vec![0.0; n1 + np];
        if t3_basis.is_empty() || x3.iter().all(|&v| v == 0.0) {
            return y;
        }

        // `g_ov_vv` via GEMM-factorized `vvov_blocks` (`x3 -> y2`).
        let y2 = &mut y[n1..];
        for blk in &plan.vvov_blocks {
            let n_pq = blk.g_ovvv_mat.nrows();
            let mut x_mat = Mat::zeros(n_pq, blk.n_cols);
            for &(idx, pq_r, col, w) in &blk.peel_entries {
                x_mat[(pq_r as usize, col as usize)] += w * x3[idx as usize];
            }
            let b_mat = matmul_tr_a(&blk.g_ovvv_mat, &x_mat);
            for &(pi, d_i, col, coef) in &blk.ang_entries {
                y2[pi as usize] += coef * b_mat[(d_i as usize, col as usize)];
            }
        }

        // `V_oovv` (`1p <- 3p2h`), `F_ov`, and `g_hh_vo` (`2p1h <- 3p2h`) via flat sparse lists.
        for &(si, idx, c) in &plan.f12_1_entries {
            y[si as usize] += c * x3[idx as usize];
        }
        for &(pi, idx, c) in &plan.f12_2_entries {
            y[n1 + pi as usize] += c * x3[idx as usize];
        }
        y
    }

    pub(crate) fn apply_12_from_3_ea_transpose_with_plan(
        &self,
        plan: &EaActionPlan,
        ea_singles: &[usize],
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        x12: &[f64],
    ) -> Vec<f64> {
        if t3_basis.is_empty() {
            return Vec::new();
        }
        let n1 = ea_singles.len();
        let _ = ea_pairs;
        let x2 = &x12[n1..];
        let mut out = vec![0.0; t3_basis.len()];
        for &(si, idx, c) in &plan.f12_1_entries {
            out[idx as usize] += c * x12[si as usize];
        }
        for &(pi, idx, c) in &plan.f12_2_entries {
            out[idx as usize] += c * x2[pi as usize];
        }

        // `g_ov_vv^T` via GEMM-factorized `vvov_blocks` (`x2 -> out`).
        for blk in &plan.vvov_blocks {
            let n_d = blk.g_ovvv_mat.ncols();
            let mut a_mat = Mat::zeros(n_d, blk.n_cols);
            for &(pi, d_i, col, coef) in &blk.ang_entries {
                a_mat[(d_i as usize, col as usize)] += coef * x2[pi as usize];
            }
            let y_mat = matmul(&blk.g_ovvv_mat, &a_mat);
            for &(idx, pq_r, col, w) in &blk.peel_entries {
                out[idx as usize] += w * y_mat[(pq_r as usize, col as usize)];
            }
        }
        out
    }

    pub(in crate::dcb::cc) fn apply_3_2_ea_with_plan(
        &self,
        plan: &EaActionPlan,
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        input: &[f64],
        transpose: bool,
        _t3_v: Option<&T3InducedVertices>,
        core_t3: Option<(&CoreT3Basis, &[f64])>,
    ) -> Vec<f64> {
        let out_len = if transpose { ea_pairs.len() } else { t3_basis.len() };
        let mut out = vec![0.0; out_len];
        if t3_basis.is_empty() || ea_pairs.is_empty() || input.iter().all(|&v| v == 0.0) {
            return out;
        }

        // Term 1: `W_vvov` via GEMM-factorized `vvov_blocks`.
        for blk in &plan.vvov_blocks {
            if !transpose {
                let n_d = blk.w_vvov_mat.ncols();
                let mut a_mat = Mat::zeros(n_d, blk.n_cols);
                for &(pi, d_i, col, coef) in &blk.ang_entries {
                    a_mat[(d_i as usize, col as usize)] += coef * input[pi as usize];
                }
                let y_mat = matmul(&blk.w_vvov_mat, &a_mat);
                for &(idx, pq_r, col, w) in &blk.peel_entries {
                    out[idx as usize] += w * y_mat[(pq_r as usize, col as usize)];
                }
            } else {
                let n_pq = blk.w_vvov_mat.nrows();
                let mut x_mat = Mat::zeros(n_pq, blk.n_cols);
                for &(idx, pq_r, col, w) in &blk.peel_entries {
                    x_mat[(pq_r as usize, col as usize)] += w * input[idx as usize];
                }
                let b_mat = matmul_tr_a(&blk.w_vvov_mat, &x_mat);
                for &(pi, d_i, col, coef) in &blk.ang_entries {
                    out[pi as usize] += coef * b_mat[(d_i as usize, col as usize)];
                }
            }
        }

        // Term 2: `W_vooo` via flat sparse list.
        if !transpose {
            for &(idx, pi, c) in &plan.f32_vooo_entries {
                out[idx as usize] += c * input[pi as usize];
            }
        } else {
            for &(idx, pi, c) in &plan.f32_vooo_entries {
                out[pi as usize] += c * input[idx as usize];
            }
        }

        // Term 3: connected 3-body `(down * x2) * T_2` (and its exact transpose).
        self.apply_3_2_t2_ea(ea_pairs, t3_basis, input, &mut out, transpose, Some(&plan.proj));
        // Term 4: direct `(V_oovv * x2) * T_3` terms (Cases 1, 2, 5; Cases 3 & 4 are in `M`/`N`).
        if let Some((c_basis, t3)) = core_t3 {
            if !c_basis.is_empty() && !t3.iter().all(|&v| v == 0.0) {
                self.apply_3_2_t3_cases_ea(
                    ea_pairs,
                    t3_basis,
                    c_basis,
                    t3,
                    input,
                    &mut out,
                    transpose,
                    plan.t3_plan.as_ref(),
                );
            }
        }
        out
    }

    /// Evaluate the `EA` `3p2h <- 2p1h` action (`Hbar_{3,2} * x2`) using `W_vvov`, `W_vooo`,
    /// the connected 3-body `(down * x2) * T_2` term, and optional `T_3`-induced terms.
    /// When `transpose` is true, applies `Hbar_{3,2}^T * x3 -> 2p1h`.
    pub(in crate::dcb::cc) fn apply_3_2_ea(
        &self,
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        input: &[f64],
        transpose: bool,
        t3_v: Option<&T3InducedVertices>,
        core_t3: Option<(&CoreT3Basis, &[f64])>,
    ) -> Vec<f64> {
        let out_len = if transpose { ea_pairs.len() } else { t3_basis.len() };
        let mut out = vec![0.0; out_len];
        if t3_basis.is_empty() || ea_pairs.is_empty() || input.iter().all(|&v| v == 0.0) {
            return out;
        }
        let h = &self.hbar;
        let cs = h.cs;
        let jv = t3_basis.jv;
        let p_idx: HashMap<(usize, usize, usize, usize), usize> =
            ea_pairs.iter().enumerate().map(|(k, p)| ((p.i, p.a, p.b, p.jp), k)).collect();

        for (idx, st) in t3_basis.states.iter().enumerate() {
            if transpose && input[idx] == 0.0 {
                continue;
            }
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let big_h = hp.jh as f64;
            let legs = pair_legs(cs, hp.i, hp.j, hp.jh);
            let n_legs = pair_leg_count(hp.i, hp.j);

            for pp in &p_tr.peel {
                let jp = pp.j as f64;
                let jr = cs.orbs[pp.spectator].j;
                // Term 1: `W_vvov(jp, (p, q), (h_act, d))` from `|(d, r) jp_in, h_spec; jv>`.
                for &(h_act, h_spec, wh) in &legs[..n_legs] {
                    let jha = cs.orbs[h_act].j;
                    let jhs = cs.orbs[h_spec].j;
                    for &d in &cs.virt_indices {
                        let mut w = w_vvov(h, pp.j, pp.p, pp.q, h_act, d);
                        if let Some(tv3) = t3_v {
                            w += tv3.get_n(cs, pp.j, pp.p, pp.q, h_act, d);
                        }
                        if w == 0.0 {
                            continue;
                        }
                        let jd = cs.orbs[d].j;
                        let lo_j = (jd - jr).abs().max((jv - jhs).abs()).round() as usize;
                        let hi_j = (jd + jr).min(jv + jhs).round() as usize;
                        for j_in in lo_j..=hi_j {
                            if pp.spectator == d && !j_in.is_multiple_of(2) {
                                continue;
                            }
                            let jif = j_in as f64;
                            let (lo, hi, pair_w) = if pp.spectator == d {
                                (d, d, std::f64::consts::SQRT_2)
                            } else if pp.spectator < d {
                                (pp.spectator, d, 1.0)
                            } else {
                                (d, pp.spectator, -phase(jr + jd - jif))
                            };
                            let Some(&pi) = p_idx.get(&(h_spec, lo, hi, j_in)) else {
                                continue;
                            };
                            if !transpose && input[pi] == 0.0 {
                                continue;
                            }
                            let rec_hole = phase(big_p + jha + jhs + jv)
                                * hat(jif)
                                * hat(big_h)
                                * wigner6j(big_p, jha, jif, jhs, jv, big_h);
                            let rec_3p1h = phase(1.0 + jha + jif - big_p)
                                * hat(big_p)
                                * hat(jd)
                                * wigner6j(jr, jp, big_p, jha, jif, jd);
                            let ea_v = -hat(jp) / hat(jd);
                            let coef = pp.weight * wh * rec_hole * rec_3p1h * ea_v * pair_w * w;
                            if transpose {
                                out[pi] += coef * input[idx];
                            } else {
                                out[idx] += coef * input[pi];
                            }
                        }
                    }
                }
                // Term 2: `W_vooo(jh, (i, j), (r, l), false)` from `|(p, q) jp, l; jv>`.
                for &l in &cs.core_indices {
                    let Some(&pi) = p_idx.get(&(l, pp.p, pp.q, pp.j)) else {
                        continue;
                    };
                    if !transpose && input[pi] == 0.0 {
                        continue;
                    }
                    let mut w = w_vooo(h, hp.jh, hp.i, hp.j, pp.spectator, l, false);
                    if let Some(tv3) = t3_v {
                        w += tv3.get_m(cs, hp.jh, hp.i, hp.j, pp.spectator, l);
                    }
                    if w == 0.0 {
                        continue;
                    }
                    let jl = cs.orbs[l].j;
                    let ch6 = phase(jp + jv + jl)
                        * hat(big_p)
                        * hat(big_h)
                        * wigner6j(jp, jr, big_p, big_h, jv, jl);
                    let coef = pp.weight * w * ch6;
                    if transpose {
                        out[pi] += coef * input[idx];
                    } else {
                        out[idx] += coef * input[pi];
                    }
                }
            }
        }
        // Term 3: connected 3-body `(down * x2) * T_2` (and its exact transpose).
        self.apply_3_2_t2_ea(ea_pairs, t3_basis, input, &mut out, transpose, None);
        // Term 4: direct `(V_oovv * x2) * T_3` terms (Cases 1, 2, 5; Cases 3 & 4 are in `M`/`N`).
        if let Some((c_basis, t3)) = core_t3 {
            if !c_basis.is_empty() && !t3.iter().all(|&v| v == 0.0) {
                self.apply_3_2_t3_cases_ea(
                    ea_pairs, t3_basis, c_basis, t3, input, &mut out, transpose, None,
                );
            }
        }
        out
    }

    /// Build the `T_3`-induced `2p1h <- 1p` correction `N_{ab, i; v}` (`n2 × n1`).
    pub(in crate::dcb::cc) fn build_ea_2_1_t3_matrix(
        &self,
        ea_singles: &[usize],
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        jv: f64,
        t3_v: &T3InducedVertices,
    ) -> Mat<f64> {
        let mut m = Mat::zeros(ea_pairs.len(), ea_singles.len());
        if t3_v.is_empty() || ea_singles.is_empty() || ea_pairs.is_empty() {
            return m;
        }
        let cs = self.hbar.cs;
        for (r, p) in ea_pairs.iter().enumerate() {
            let factor = -hat(p.jp as f64) / hat(jv);
            for (c, &v) in ea_singles.iter().enumerate() {
                let nval = t3_v.get_n(cs, p.jp, p.a, p.b, p.i, v);
                if nval != 0.0 {
                    m[(r, c)] = factor * nval;
                }
            }
        }
        m
    }

    /// Add `T_3`-induced `(F_ov + g_ov_vv + g_hh_vo) * T_3` contributions into `h31` (`n3 × n1`).
    pub(in crate::dcb::cc) fn add_ea_3_1_t3_matrix(
        &self,
        ea_singles: &[usize],
        t3_basis: &Ea3p2hBasis,
        core_t3_basis: &CoreT3Basis,
        t3: &[f64],
        h31: &mut Mat<f64>,
    ) {
        if t3_basis.is_empty()
            || ea_singles.is_empty()
            || core_t3_basis.is_empty()
            || t3.iter().all(|&v| v == 0.0)
        {
            return;
        }
        let h = &self.hbar;
        let cs = h.cs;
        let jb = t3_basis.jv;
        // Map `(shells, j2, mult)` of `Ea3p2hBasis::particles` -> `CoreT3Basis::particles`.
        let p_core_map: HashMap<([usize; 3], i32, u32), usize> = core_t3_basis
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
            .collect();
        // Index `core_t3_basis` holes by `(p, q, j)`.
        let mut h_core_by_pair: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> =
            HashMap::default();
        for (hi, h_tr) in core_t3_basis.holes.iter().enumerate() {
            for hh in &h_tr.peel {
                h_core_by_pair.entry((hh.p, hh.q, hh.j)).or_default().push((
                    hi,
                    hh.spectator,
                    hh.weight,
                ));
            }
        }
        // Index `bra` `Ea3p2hBasis` states by `(h_idx, p_idx)`.
        let mut bra_by_hp: HashMap<(usize, usize), usize> = HashMap::default();
        for (row, st) in t3_basis.states.iter().enumerate() {
            bra_by_hp.insert((st.h_idx, st.p_idx), row);
        }
        // Index `bra` `hole_pairs` by `(i, j, jh)`.
        let mut bra_h_by_key: HashMap<(usize, usize, usize), usize> = HashMap::default();
        for (hi, hp) in t3_basis.hole_pairs.iter().enumerate() {
            bra_h_by_key.insert((hp.i, hp.j, hp.jh), hi);
        }

        // 1. `F_ov(h_act, v) * T_3`: `P` unchanged, `H_core` peels `(i, j; jh) + h_act`.
        for (row, st) in t3_basis.states.iter().enumerate() {
            let p_tr = &t3_basis.particles[st.p_idx];
            let Some(&p_core_idx) = p_core_map.get(&(p_tr.shells, p_tr.j2, p_tr.mult)) else {
                continue;
            };
            let hp = t3_basis.hole_pairs[st.h_idx];
            let Some(h_list) = h_core_by_pair.get(&(hp.i, hp.j, hp.jh)) else { continue };
            for &(h_core_idx, h_act, wh) in h_list {
                let Some(t3_idx) = core_t3_basis.get_index(p_core_idx, h_core_idx) else {
                    continue;
                };
                let tv = t3[t3_idx];
                if tv == 0.0 {
                    continue;
                }
                for (col, &v_orb) in ea_singles.iter().enumerate() {
                    if cs.orbs[h_act].kappa != t3_basis.kappa {
                        continue;
                    }
                    let fov = h.f(h_act, v_orb);
                    if fov == 0.0 {
                        continue;
                    }
                    let ang = 1.0 / hat(jb);
                    h31[(row, col)] += tv * wh * fov * ang;
                }
            }
        }

        // 2. `g_ov_vv(j_p, h_act, d, p, v) * T_3`: exact 3-stage factorization using
        //    `phase(jpc + jha + big_j + big_p + jpv_f) == phase(jpc + jha + big_j - 0.5) * phase(jpv_f) * phase(big_p + 0.5)`.
        {
            let mut t3_j0: HashMap<
                (usize, usize, usize, usize, usize),
                HashMap<(usize, usize), f64>,
            > = HashMap::default();
            for (t3_idx, st) in core_t3_basis.states.iter().enumerate() {
                let tv = t3[t3_idx];
                if tv == 0.0 {
                    continue;
                }
                let p_core = &core_t3_basis.particles[st.p_idx];
                let h_core = &core_t3_basis.holes[st.h_idx];
                let big_j = 0.5 * f64::from(p_core.j2);
                let hbj = hat(big_j);
                for hh_c in &h_core.peel {
                    let Some(&bra_hi) = bra_h_by_key.get(&(hh_c.p, hh_c.q, hh_c.j)) else {
                        continue;
                    };
                    let h_act = hh_c.spectator;
                    let jha = cs.orbs[h_act].j;
                    let big_h = hh_c.j as f64;
                    let w_h = tv * hh_c.weight * hbj;
                    for pp_c in &p_core.peel {
                        let jp = pp_c.j as f64;
                        let p_c = pp_c.spectator;
                        let jpc = cs.orbs[p_c].j;
                        let j0_lo = (jp - big_h).abs().max((jpc - jha).abs()).round() as usize;
                        let j0_hi = (jp + big_h).min(jpc + jha).round() as usize;
                        let w_ph = w_h * pp_c.weight * phase(jpc + jha + big_j - 0.5);
                        for j0 in j0_lo..=j0_hi {
                            let w1 = w_ph * wigner6j(jp, jpc, big_j, jha, big_h, j0 as f64);
                            if w1 != 0.0 {
                                *t3_j0
                                    .entry((pp_c.p, pp_c.q, pp_c.j, bra_hi, j0))
                                    .or_default()
                                    .entry((p_c, h_act))
                                    .or_insert(0.0) += w1;
                            }
                        }
                    }
                }
            }
            let n1 = ea_singles.len();
            let inv_hjb = 1.0 / hat(jb);
            let mut g_j0_cache: HashMap<(usize, usize, usize), Vec<(usize, usize, f64)>> =
                HashMap::default();
            let mut mid: HashMap<(usize, usize, usize, usize, usize, usize), Vec<f64>> =
                HashMap::default();
            for (&(pp_p, pp_q, pp_j, bra_hi, j0), pc_ha_map) in &t3_j0 {
                let j0f = j0 as f64;
                let w_j0 = ((2 * j0 + 1) as f64) * inv_hjb;
                for (&(p_c, h_act), &w1) in pc_ha_map {
                    if w1 == 0.0 {
                        continue;
                    }
                    let entries = g_j0_cache.entry((j0, p_c, h_act)).or_insert_with(|| {
                        let jpc = cs.orbs[p_c].j;
                        let jha = cs.orbs[h_act].j;
                        let mut out = Vec::new();
                        for &d in &cs.virt_indices {
                            let jd = cs.orbs[d].j;
                            if !triangle(j0f, jd, jb) {
                                continue;
                            }
                            let lo_j = (jpc - jb).abs().max((jha - jd).abs()).round() as usize;
                            let hi_j = (jpc + jb).min(jha + jd).round() as usize;
                            for (col, &v_orb) in ea_singles.iter().enumerate() {
                                let pnpv = pair_norm(p_c, v_orb);
                                let mut sum = 0.0;
                                for jpv in lo_j..=hi_j {
                                    if p_c == v_orb && !jpv.is_multiple_of(2) {
                                        continue;
                                    }
                                    let (lo, hi, sgn) = canon_pair(cs, p_c, v_orb, jpv);
                                    let g = if jpv > cs.k_max {
                                        h.ladders.g(jpv, h_act, d, lo, hi)
                                    } else {
                                        h.mixed.g_ov_vv(jpv, h_act, d, lo, hi)
                                    };
                                    if g == 0.0 {
                                        continue;
                                    }
                                    let jpv_f = jpv as f64;
                                    sum += (sgn * g / pnpv)
                                        * phase(jpv_f)
                                        * ((2 * jpv + 1) as f64)
                                        * wigner6j(jpc, jb, jpv_f, jd, jha, j0f);
                                }
                                let val = sum * w_j0;
                                if val != 0.0 {
                                    out.push((d, col, val));
                                }
                            }
                        }
                        out
                    });
                    for &(d, col, val) in entries.iter() {
                        mid.entry((pp_p, pp_q, pp_j, bra_hi, j0, d))
                            .or_insert_with(|| vec![0.0; n1])[col] += w1 * val;
                    }
                }
            }
            if !mid.is_empty() {
                for (row, st) in t3_basis.states.iter().enumerate() {
                    let p_tr = &t3_basis.particles[st.p_idx];
                    let big_p = 0.5 * f64::from(p_tr.j2);
                    let big_h = t3_basis.hole_pairs[st.h_idx].jh as f64;
                    let ph_hbp = phase(big_p + 0.5) * hat(big_p);
                    for pp_b in &p_tr.peel {
                        let jp = pp_b.j as f64;
                        let jd = cs.orbs[pp_b.spectator].j;
                        let j0_lo = (jp - big_h).abs().max((jd - jb).abs()).round() as usize;
                        let j0_hi = (jp + big_h).min(jd + jb).round() as usize;
                        let w_b = pp_b.weight * ph_hbp;
                        for j0 in j0_lo..=j0_hi {
                            let Some(mv) =
                                mid.get(&(pp_b.p, pp_b.q, pp_b.j, st.h_idx, j0, pp_b.spectator))
                            else {
                                continue;
                            };
                            let c_bra = w_b * wigner6j(jp, jd, big_p, jb, big_h, j0 as f64);
                            if c_bra != 0.0 {
                                for (col, &val) in mv.iter().enumerate() {
                                    h31[(row, col)] += c_bra * val;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. `g_hh_vo(j_h, i, j, v, l) * T_3`:
        //    `P` unchanged (`P_bra == P_core`), `H_core = ((i, j)_jh, h_spec)_J` ->
        //    `H_bra = (l, h_spec)_Hb`.
        let p_bra_map: HashMap<([usize; 3], i32, u32), usize> = t3_basis
            .particles
            .iter()
            .enumerate()
            .map(|(i, p)| ((p.shells, p.j2, p.mult), i))
            .collect();
        for (t3_idx, st) in core_t3_basis.states.iter().enumerate() {
            let tv = t3[t3_idx];
            if tv == 0.0 {
                continue;
            }
            let p_core = &core_t3_basis.particles[st.p_idx];
            let h_core = &core_t3_basis.holes[st.h_idx];
            let big_j = 0.5 * f64::from(p_core.j2);
            let Some(&bra_pi) = p_bra_map.get(&(p_core.shells, p_core.j2, p_core.mult)) else {
                continue;
            };
            for hh_c in &h_core.peel {
                let jhc = hh_c.j as f64;
                let h_spec = hh_c.spectator;
                let jhs = cs.orbs[h_spec].j;
                for &l in &cs.core_indices {
                    let jl = cs.orbs[l].j;
                    let (lo, hi) = if l <= h_spec { (l, h_spec) } else { (h_spec, l) };
                    let lo_h = (jl - jhs).abs().max((big_j - jb).abs()).round() as usize;
                    let hi_h = (jl + jhs).min(big_j + jb).round() as usize;
                    for j_hb in lo_h..=hi_h {
                        if lo == hi && !j_hb.is_multiple_of(2) {
                            continue;
                        }
                        let Some(&bra_hi) = bra_h_by_key.get(&(lo, hi, j_hb)) else { continue };
                        let Some(&row) = bra_by_hp.get(&(bra_hi, bra_pi)) else { continue };
                        let hb_f = j_hb as f64;
                        let (_, _, sgn_lh) = canon_pair(cs, l, h_spec, j_hb);
                        for (col, &v_orb) in ea_singles.iter().enumerate() {
                            let g = if hh_c.j > cs.k_max {
                                h.ladders.g(hh_c.j, hh_c.p, hh_c.q, v_orb, l)
                            } else {
                                h.mixed.g_hh_vo(hh_c.j, hh_c.p, hh_c.q, v_orb, l)
                            };
                            if g == 0.0 {
                                continue;
                            }
                            let c_lh = phase(jl + jhs + hb_f)
                                * hat(hb_f)
                                * (hat(jhc) / hat(jb))
                                * wigner6j(big_j, jhc, jhs, jl, hb_f, jb);
                            h31[(row, col)] +=
                                tv * hh_c.weight * sgn_lh * g * c_lh / pair_norm(l, h_spec);
                        }
                    }
                }
            }
        }
    }

    /// Direct `(V_oovv * x2) * T_3` terms in `Hbar_{3p2h, 2p1h}` (Cases 1, 2, 5; Cases 3 & 4 are
    /// carried by `M` and `N`).
    #[allow(clippy::too_many_arguments)]
    fn apply_3_2_t3_cases_ea(
        &self,
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        core_t3_basis: &CoreT3Basis,
        t3: &[f64],
        input: &[f64],
        out: &mut [f64],
        transpose: bool,
        t3_plan: Option<&EaT3Plan>,
    ) {
        let h = &self.hbar;
        let cs = h.cs;
        let jb = t3_basis.jv;
        let owned_plan;
        let tp = match t3_plan {
            Some(p) => p,
            None => {
                owned_plan = self.build_ea_t3_plan(t3_basis, core_t3_basis, t3);
                &owned_plan
            }
        };

        // Case 1: `Y_{kl; i} * T_3` using precomputed `tp.case1`.
        if !transpose {
            let mut y_kl_i: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for (col, p) in ea_pairs.iter().enumerate() {
                let rv = input[col];
                if rv == 0.0 {
                    continue;
                }
                let Some(kl_list) = tp.active_h_pairs.get(&p.jp) else { continue };
                for &(k, l) in kl_list {
                    let oovv = h.ladders.oovv(p.jp, k, l, p.a, p.b);
                    if oovv != 0.0 {
                        *y_kl_i.entry((p.jp, k, l, p.i)).or_insert(0.0) += oovv * rv;
                    }
                }
            }
            for (key, &yv) in &y_kl_i {
                if let Some(rows) = tp.case1.get(key) {
                    for &(row, w) in rows {
                        out[row as usize] += w * yv;
                    }
                }
            }
        } else {
            let mut y_kl_i_bar: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for (&key, rows) in &tp.case1 {
                let mut acc = 0.0;
                for &(row, w) in rows {
                    acc += w * input[row as usize];
                }
                if acc != 0.0 {
                    y_kl_i_bar.insert(key, acc);
                }
            }
            if !y_kl_i_bar.is_empty() {
                for (col, p) in ea_pairs.iter().enumerate() {
                    let Some(kl_list) = tp.active_h_pairs.get(&p.jp) else { continue };
                    let mut acc = 0.0;
                    for &(k, l) in kl_list {
                        if let Some(&yb) = y_kl_i_bar.get(&(p.jp, k, l, p.i)) {
                            let oovv = h.ladders.oovv(p.jp, k, l, p.a, p.b);
                            if oovv != 0.0 {
                                acc += oovv * yb;
                            }
                        }
                    }
                    out[col] += acc;
                }
            }
        }

        // Case 2: per-`kph` GEMM via `tp.case2_blocks`.
        let nv = cs.virt_indices.len();
        if !transpose {
            let mut r2_ph_by_kid: HashMap<(usize, usize, usize), Vec<(usize, f64)>> =
                HashMap::default();
            for (pi, p) in ea_pairs.iter().enumerate() {
                let rv = input[pi];
                if rv == 0.0 {
                    continue;
                }
                let ji = cs.orbs[p.i].j;
                let jpf = p.jp as f64;
                let legs = pair_legs(cs, p.a, p.b, p.jp);
                let n_legs = pair_leg_count(p.a, p.b);
                for &(a, d, wa) in &legs[..n_legs] {
                    let ja = cs.orbs[a].j;
                    let jd = cs.orbs[d].j;
                    let a_pos = h.pos[a];
                    let k_lo = (jd - ji).abs().max((ja - jb).abs()).round() as usize;
                    let k_hi = (jd + ji).min(ja + jb).round() as usize;
                    for kph in k_lo..=k_hi {
                        let kf = kph as f64;
                        let c6 = phase(ja + jd + ji + jb)
                            * hat(jpf)
                            * hat(kf)
                            * wigner6j(ja, jd, jpf, ji, jb, kf);
                        if c6 != 0.0 {
                            r2_ph_by_kid
                                .entry((kph, p.i, d))
                                .or_default()
                                .push((a_pos, rv * wa * c6));
                        }
                    }
                }
            }
            for kblk in &tp.case2_blocks {
                let n_id = kblk.id_list.len();
                let mut r2_mat = Mat::zeros(n_id, nv);
                let mut any = false;
                for (id_i, &(i, d)) in kblk.id_list.iter().enumerate() {
                    if let Some(list) = r2_ph_by_kid.get(&(kblk.kph, i, d)) {
                        for &(a_pos, v) in list {
                            r2_mat[(id_i, a_pos)] += v;
                            any = true;
                        }
                    }
                }
                if !any {
                    continue;
                }
                let x_mat = matmul(&kblk.v_mat, &r2_mat);
                let z_mat = matmul(&kblk.t3_mat, &x_mat);
                for &(row, pqh_r, a_pos, w) in &kblk.bra_entries {
                    out[row as usize] += w * z_mat[(pqh_r as usize, a_pos as usize)];
                }
            }
        } else {
            let mut r2_ph_bar: HashMap<(usize, usize, usize, usize), f64> = HashMap::default();
            for kblk in &tp.case2_blocks {
                let n_pqh = kblk.t3_mat.nrows();
                let mut z_bar = Mat::zeros(n_pqh, nv);
                let mut any = false;
                for &(row, pqh_r, a_pos, w) in &kblk.bra_entries {
                    let iv = input[row as usize];
                    if iv != 0.0 {
                        z_bar[(pqh_r as usize, a_pos as usize)] += w * iv;
                        any = true;
                    }
                }
                if !any {
                    continue;
                }
                let x_bar = matmul_tr_a(&kblk.t3_mat, &z_bar);
                let r2_bar = matmul_tr_a(&kblk.v_mat, &x_bar);
                for (id_i, &(i, d)) in kblk.id_list.iter().enumerate() {
                    for (a_pos, &a_orb) in cs.virt_indices.iter().enumerate() {
                        let v = r2_bar[(id_i, a_pos)];
                        if v != 0.0 {
                            *r2_ph_bar.entry((kblk.kph, a_orb, i, d)).or_insert(0.0) += v;
                        }
                    }
                }
            }
            if !r2_ph_bar.is_empty() {
                for (pi, p) in ea_pairs.iter().enumerate() {
                    let ji = cs.orbs[p.i].j;
                    let jpf = p.jp as f64;
                    let legs = pair_legs(cs, p.a, p.b, p.jp);
                    let n_legs = pair_leg_count(p.a, p.b);
                    let mut acc = 0.0;
                    for &(a, d, wa) in &legs[..n_legs] {
                        let ja = cs.orbs[a].j;
                        let jd = cs.orbs[d].j;
                        let k_lo = (jd - ji).abs().max((ja - jb).abs()).round() as usize;
                        let k_hi = (jd + ji).min(ja + jb).round() as usize;
                        for kph in k_lo..=k_hi {
                            if let Some(&rbar) = r2_ph_bar.get(&(kph, a, p.i, d)) {
                                let kf = kph as f64;
                                let c6 = phase(ja + jd + ji + jb)
                                    * hat(jpf)
                                    * hat(kf)
                                    * wigner6j(ja, jd, jpf, ji, jb, kf);
                                acc += wa * c6 * rbar;
                            }
                        }
                    }
                    out[pi] += acc;
                }
            }
        }

        // Case 5: `f_t3[l] * T_3` using precomputed `tp.case5`.
        let inv_2jb1 = 1.0 / (2.0 * jb + 1.0);
        if !transpose {
            let mut f_t3 = vec![0.0_f64; cs.orbs.len()];
            for (pi, p) in ea_pairs.iter().enumerate() {
                let rv = input[pi];
                if rv == 0.0 {
                    continue;
                }
                let ji = cs.orbs[p.i].j;
                let hjp = hat(p.jp as f64);
                for &l in &cs.core_indices {
                    if cs.orbs[l].kappa != t3_basis.kappa {
                        continue;
                    }
                    let oovv = h.ladders.oovv(p.jp, l, p.i, p.a, p.b) / pair_norm(l, p.i);
                    if oovv != 0.0 {
                        f_t3[l] += phase(p.jp as f64 + ji - jb) * oovv * hjp * inv_2jb1 * rv;
                    }
                }
            }
            for &l in &cs.core_indices {
                let fv = f_t3[l];
                if fv == 0.0 {
                    continue;
                }
                for &(row, w) in &tp.case5[l] {
                    out[row as usize] -= w * fv;
                }
            }
        } else {
            let mut f_t3_bar = vec![0.0_f64; cs.orbs.len()];
            for &l in &cs.core_indices {
                let rows = &tp.case5[l];
                if rows.is_empty() {
                    continue;
                }
                let mut acc = 0.0;
                for &(row, w) in rows {
                    acc += w * input[row as usize];
                }
                f_t3_bar[l] = acc;
            }
            for (pi, p) in ea_pairs.iter().enumerate() {
                let ji = cs.orbs[p.i].j;
                let hjp = hat(p.jp as f64);
                let mut acc = 0.0;
                for &l in &cs.core_indices {
                    let fb = f_t3_bar[l];
                    if fb == 0.0 || cs.orbs[l].kappa != t3_basis.kappa {
                        continue;
                    }
                    let oovv = h.ladders.oovv(p.jp, l, p.i, p.a, p.b) / pair_norm(l, p.i);
                    if oovv != 0.0 {
                        acc += phase(p.jp as f64 + ji - jb) * oovv * hjp * inv_2jb1 * fb;
                    }
                }
                out[pi] -= acc;
            }
        }
    }

    fn project_ea_i_pp_ph_to_3p2h_with_plan(
        &self,
        proj: &EaProjPlan,
        i_pp: &VppMap,
        i_ph: &ValHcVecMap,
        out: &mut [f64],
    ) {
        if !i_pp.is_empty() {
            for blk in &proj.d3_blocks {
                let Some(v_mat) = i_pp.get(&blk.key) else { continue };
                let y_mat = matmul(v_mat, &blk.t_mat);
                for &(idx, row, col, w) in &blk.entries {
                    out[idx as usize] += w * y_mat[(row as usize, col as usize)];
                }
            }
        }
        if !i_ph.is_empty() && !proj.ph_keys.is_empty() {
            let mut i_ph_flat = vec![0.0_f64; proj.ph_keys.len()];
            let mut any = false;
            for (slot, &(ih1, j2, ikr, ic, ir)) in proj.ph_keys.iter().enumerate() {
                if let Some(v) = i_ph.get(&(ih1, j2, ikr, ic)) {
                    let val = v[ir];
                    if val != 0.0 {
                        i_ph_flat[slot] = val;
                        any = true;
                    }
                }
            }
            if any {
                for blk in &proj.d4_blocks {
                    let n_ic = blk.t_mat.ncols();
                    let mut a_mat = Mat::zeros(n_ic, blk.n_cols);
                    let mut blk_any = false;
                    for &(slot, ic_i, col, coef) in &blk.ang_entries {
                        let pv = i_ph_flat[slot as usize];
                        if pv != 0.0 {
                            a_mat[(ic_i as usize, col as usize)] += coef * pv;
                            blk_any = true;
                        }
                    }
                    if !blk_any {
                        continue;
                    }
                    let y_mat = matmul(&blk.t_mat, &a_mat);
                    for &(idx, pq_r, col, conv) in &blk.peel_entries {
                        out[idx as usize] += conv * y_mat[(pq_r as usize, col as usize)];
                    }
                }
            }
        }
    }

    fn project_ea_3p2h_to_i_pp_ph_with_plan(
        &self,
        proj: &EaProjPlan,
        x3: &[f64],
    ) -> (VppMap, ValHcVecMap) {
        let sph = self.sph();
        let mut i_pp_bar = VppMap::new();
        for blk in &proj.d3_blocks {
            let (_, ikm, ikn, _) = blk.key;
            let nrows = sph.kap_orbs[ikm].len() * sph.kap_orbs[ikn].len();
            let n_cols = blk.t_mat.ncols();
            let mut y_bar = Mat::zeros(nrows, n_cols);
            let mut any = false;
            for &(idx, row, col, w) in &blk.entries {
                let xv = x3[idx as usize];
                if xv != 0.0 {
                    y_bar[(row as usize, col as usize)] += w * xv;
                    any = true;
                }
            }
            if !any {
                continue;
            }
            let mut v_bar = Mat::zeros(nrows, blk.t_mat.nrows());
            crate::linalg::matmul_tr_b_add(&mut v_bar, 1.0, &y_bar, &blk.t_mat);
            i_pp_bar.insert(blk.key, v_bar);
        }

        let mut i_ph_bar = ValHcVecMap::new();
        if !proj.ph_keys.is_empty() {
            let mut i_ph_bar_flat = vec![0.0_f64; proj.ph_keys.len()];
            for blk in &proj.d4_blocks {
                let n_pq = blk.t_mat.nrows();
                let mut y_bar = Mat::zeros(n_pq, blk.n_cols);
                let mut any = false;
                for &(idx, pq_r, col, conv) in &blk.peel_entries {
                    let xv = x3[idx as usize];
                    if xv != 0.0 {
                        y_bar[(pq_r as usize, col as usize)] += conv * xv;
                        any = true;
                    }
                }
                if !any {
                    continue;
                }
                let a_bar = matmul_tr_a(&blk.t_mat, &y_bar);
                for &(slot, ic_i, col, coef) in &blk.ang_entries {
                    let av = a_bar[(ic_i as usize, col as usize)];
                    if av != 0.0 {
                        i_ph_bar_flat[slot as usize] += coef * av;
                    }
                }
            }
            for (slot, &val) in i_ph_bar_flat.iter().enumerate() {
                if val != 0.0 {
                    let (ih1, j2, ikr, ic, ir) = proj.ph_keys[slot];
                    let nr = sph.kap_orbs[ikr].len();
                    let dst = i_ph_bar.entry((ih1, j2, ikr, ic)).or_insert_with(|| vec![0.0; nr]);
                    dst[ir] += val;
                }
            }
        }
        (i_pp_bar, i_ph_bar)
    }

    /// Project `(i_pp, i_ph)` (matching `triples/ea_spherical.rs` `D3` and `D4`) into `Ea3p2hBasis`.
    fn project_ea_i_pp_ph_to_3p2h(
        &self,
        t3_basis: &Ea3p2hBasis,
        i_pp: &VppMap,
        i_ph: &ValHcVecMap,
        out: &mut [f64],
    ) {
        if i_pp.is_empty() && i_ph.is_empty() {
            return;
        }
        let cs = self.hbar.cs;
        let sph = self.sph();
        let n_kap = sph.kappas.len();
        let jv = t3_basis.jv;
        let nc = cs.core_indices.len();

        #[cfg(not(target_arch = "wasm32"))]
        let iter = t3_basis.states.par_iter().zip(out.par_iter_mut());
        #[cfg(target_arch = "wasm32")]
        let iter = t3_basis.states.iter().zip(out.iter_mut());
        iter.for_each(|(st, dst)| {
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let j_h = hp.jh;
            let jhf = j_h as f64;
            let ia = sph.core_pos[hp.i];
            let ib = sph.core_pos[hp.j];
            let oa = &cs.orbs[hp.i];
            let ob = &cs.orbs[hp.j];
            let nh_ab = pair_norm(hp.i, hp.j);
            let ab_perms: [(usize, usize, f64); 2] = if ia == ib {
                [(ia, ia, 2.0), (0, 0, 0.0)]
            } else {
                [(ia, ib, 1.0), (ib, ia, -phase(oa.j + ob.j - jhf))]
            };
            let n_ab = if ia == ib { 1 } else { 2 };
            let mut sum = 0.0;
            for pp in &p_tr.peel {
                let conv = -pp.weight * nh_ab * pair_norm(pp.p, pp.q) * hat(big_p) / hat(jv);
                let (ikm, im) = sph.orb_kap_loc[pp.p];
                let (ikn, in_) = sph.orb_kap_loc[pp.q];
                let (ikr, ir) = sph.orb_kap_loc[pp.spectator];
                let j_p = pp.j;
                let jpf = j_p as f64;
                let jr = cs.orbs[pp.spectator].j;
                let nn = sph.kap_orbs[ikn].len();
                let mut u_val = 0.0;
                // D3: `i_pp * T_2`
                for (iks, &ks) in sph.kappas.iter().enumerate() {
                    let Some(v_mat) = i_pp.get(&(j_p, ikm, ikn, iks)) else { continue };
                    let Some(t_mat) = sph.t2_j.get(ia, ib, j_h, iks, ikr) else { continue };
                    let js = j_from_kappa(ks);
                    let c = c_cyc1(jv, js, jr, jpf, jhf, big_p);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    let row = im * nn + in_;
                    let mut dot = 0.0;
                    for is_ in 0..v_mat.ncols() {
                        dot += v_mat[(row, is_)] * t_mat[(is_, ir)];
                    }
                    u_val += c * dot;
                }
                // D4: `i_ph * T_2`
                for &(ih1, ih2, pab) in &ab_perms[..n_ab] {
                    let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                    let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                    let j2_lo = (jv - jh1).abs().round() as usize;
                    let j2_hi = (jv + jh1).round() as usize;
                    for ic in 0..nc {
                        let Some(t_mat) = sph.t2_j.get(ic, ih2, j_p, ikm, ikn) else { continue };
                        let tv = t_mat[(im, in_)];
                        if tv == 0.0 {
                            continue;
                        }
                        let jc = cs.orbs[cs.core_indices[ic]].j;
                        for j2 in j2_lo..=j2_hi {
                            let Some(v_vec) = i_ph.get(&(ih1, j2, ikr, ic)) else { continue };
                            let j2f = j2 as f64;
                            let c = -pab
                                * c_cyc1(jv, jh1, jh2, j2f, jhf, big_p)
                                * c_cyc1(jr, jc, jh2, j2f, jpf, big_p);
                            if c.abs() >= 1.0e-18 {
                                u_val += c * tv * v_vec[ir];
                            }
                        }
                    }
                }
                let _ = n_kap;
                sum += conv * u_val;
            }
            *dst += sum;
        });
    }

    /// Exact Euclidean transpose of [`Self::project_ea_i_pp_ph_to_3p2h`].
    fn project_ea_3p2h_to_i_pp_ph(
        &self,
        t3_basis: &Ea3p2hBasis,
        x3: &[f64],
    ) -> (VppMap, ValHcVecMap) {
        let cs = self.hbar.cs;
        let sph = self.sph();
        let jv = t3_basis.jv;
        let nc = cs.core_indices.len();

        let accum_one = |i_pp_bar: &mut VppMap,
                         i_ph_bar: &mut ValHcVecMap,
                         idx: usize,
                         st: &super::basis::Ea3p2hState| {
            let amp = x3[idx];
            if amp == 0.0 {
                return;
            }
            let p_tr = &t3_basis.particles[st.p_idx];
            let hp = t3_basis.hole_pairs[st.h_idx];
            let big_p = 0.5 * f64::from(p_tr.j2);
            let j_h = hp.jh;
            let jhf = j_h as f64;
            let ia = sph.core_pos[hp.i];
            let ib = sph.core_pos[hp.j];
            let oa = &cs.orbs[hp.i];
            let ob = &cs.orbs[hp.j];
            let nh_ab = pair_norm(hp.i, hp.j);
            let ab_perms: [(usize, usize, f64); 2] = if ia == ib {
                [(ia, ia, 2.0), (0, 0, 0.0)]
            } else {
                [(ia, ib, 1.0), (ib, ia, -phase(oa.j + ob.j - jhf))]
            };
            let n_ab = if ia == ib { 1 } else { 2 };

            for pp in &p_tr.peel {
                let conv =
                    amp * (-pp.weight * nh_ab * pair_norm(pp.p, pp.q) * hat(big_p) / hat(jv));
                if conv == 0.0 {
                    continue;
                }
                let (ikm, im) = sph.orb_kap_loc[pp.p];
                let (ikn, in_) = sph.orb_kap_loc[pp.q];
                let (ikr, ir) = sph.orb_kap_loc[pp.spectator];
                let j_p = pp.j;
                let jpf = j_p as f64;
                let jr = cs.orbs[pp.spectator].j;
                let nm = sph.kap_orbs[ikm].len();
                let nn = sph.kap_orbs[ikn].len();
                let nr = sph.kap_orbs[ikr].len();
                let row = im * nn + in_;

                // D3^T
                for (iks, &ks) in sph.kappas.iter().enumerate() {
                    let Some(t_mat) = sph.t2_j.get(ia, ib, j_h, iks, ikr) else { continue };
                    let js = j_from_kappa(ks);
                    let c = c_cyc1(jv, js, jr, jpf, jhf, big_p);
                    if c.abs() < 1.0e-18 {
                        continue;
                    }
                    let ns_k = sph.kap_orbs[iks].len();
                    let dst = i_pp_bar
                        .entry((j_p, ikm, ikn, iks))
                        .or_insert_with(|| Mat::zeros(nm * nn, ns_k));
                    let w = conv * c;
                    for is_ in 0..ns_k {
                        dst[(row, is_)] += w * t_mat[(is_, ir)];
                    }
                }
                // D4^T
                for &(ih1, ih2, pab) in &ab_perms[..n_ab] {
                    let jh1 = cs.orbs[cs.core_indices[ih1]].j;
                    let jh2 = cs.orbs[cs.core_indices[ih2]].j;
                    let j2_lo = (jv - jh1).abs().round() as usize;
                    let j2_hi = (jv + jh1).round() as usize;
                    for ic in 0..nc {
                        let Some(t_mat) = sph.t2_j.get(ic, ih2, j_p, ikm, ikn) else { continue };
                        let tv = t_mat[(im, in_)];
                        if tv == 0.0 {
                            continue;
                        }
                        let jc = cs.orbs[cs.core_indices[ic]].j;
                        for j2 in j2_lo..=j2_hi {
                            if j2 < (jr - jc).abs().round() as usize
                                || j2 > (jr + jc).round() as usize
                            {
                                continue;
                            }
                            let j2f = j2 as f64;
                            let c = -pab
                                * c_cyc1(jv, jh1, jh2, j2f, jhf, big_p)
                                * c_cyc1(jr, jc, jh2, j2f, jpf, big_p);
                            if c.abs() >= 1.0e-18 {
                                let dst = i_ph_bar
                                    .entry((ih1, j2, ikr, ic))
                                    .or_insert_with(|| vec![0.0; nr]);
                                dst[ir] += conv * c * tv;
                            }
                        }
                    }
                }
            }
        };

        #[cfg(not(target_arch = "wasm32"))]
        {
            t3_basis
                .states
                .par_iter()
                .enumerate()
                .fold(
                    || (VppMap::new(), ValHcVecMap::new()),
                    |(mut pp, mut ph), (idx, st)| {
                        accum_one(&mut pp, &mut ph, idx, st);
                        (pp, ph)
                    },
                )
                .reduce(
                    || (VppMap::new(), ValHcVecMap::new()),
                    |(mut pp_a, mut ph_a), (pp_b, ph_b)| {
                        for (k, mat_b) in pp_b {
                            pp_a.entry(k)
                                .and_modify(|mat_a| {
                                    for c in 0..mat_b.ncols() {
                                        for r in 0..mat_b.nrows() {
                                            mat_a[(r, c)] += mat_b[(r, c)];
                                        }
                                    }
                                })
                                .or_insert(mat_b);
                        }
                        for (k, vec_b) in ph_b {
                            ph_a.entry(k)
                                .and_modify(|vec_a| {
                                    for (u, v) in vec_a.iter_mut().zip(&vec_b) {
                                        *u += *v;
                                    }
                                })
                                .or_insert(vec_b);
                        }
                        (pp_a, ph_a)
                    },
                )
        }
        #[cfg(target_arch = "wasm32")]
        {
            let mut i_pp_bar = VppMap::new();
            let mut i_ph_bar = ValHcVecMap::new();
            for (idx, st) in t3_basis.states.iter().enumerate() {
                accum_one(&mut i_pp_bar, &mut i_ph_bar, idx, st);
            }
            (i_pp_bar, i_ph_bar)
        }
    }

    /// Precompute the exact connected `Hbar_{3p2h, 1p}` matrix (`n3 × n1`) for an `EA` sector.
    pub(crate) fn build_ea_3_1_matrix(
        &self,
        ea_singles: &[usize],
        t3_basis: &Ea3p2hBasis,
    ) -> Mat<f64> {
        let n3 = t3_basis.len();
        let n1 = ea_singles.len();
        let mut h31 = Mat::zeros(n3, n1);
        if n3 == 0 || n1 == 0 {
            return h31;
        }
        let h = &self.hbar;
        let cs = h.cs;
        let sph = self.sph();
        let nc = cs.core_indices.len();
        let n_kap = sph.kappas.len();
        let jv = t3_basis.jv;
        let lv = l_from_kappa(t3_basis.kappa);

        for (col, &v_orb) in ea_singles.iter().enumerate() {
            // Step 1: `W_vv_vv^{pure} * e_v`
            let mut i_pp = build_v_pp_linear_comb_gemm(
                cs,
                Some(&h.core.hbar.t1_coul),
                &sph.kappas,
                &sph.b_vv_t1,
                sph.j_pair_max,
                &[(v_orb, 1.0)],
                true,
            );
            // Step 2: `(G_oovv * e_v) * T_2`
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let oa = &cs.orbs[a];
                for ib in ia..nc {
                    let b = cs.core_indices[ib];
                    let ob = &cs.orbs[b];
                    let sym = if ia == ib { 0.5 } else { 1.0 };
                    let j_lo = (oa.j - ob.j).abs().round() as usize;
                    let j_hi = (oa.j + ob.j).round() as usize;
                    for j_p in j_lo..=j_hi {
                        if ia == ib && !j_p.is_multiple_of(2) {
                            continue;
                        }
                        let jf = j_p as f64;
                        let mut gr1: Vec<Option<Vec<f64>>> = vec![None; n_kap];
                        let mut any_gr1 = false;
                        for (iks, &ks) in sph.kappas.iter().enumerate() {
                            let js = j_from_kappa(ks);
                            let ls = l_from_kappa(ks);
                            if (lv + ls) % 2 != (oa.l + ob.l) % 2
                                || jf < (jv - js).abs() - 1.0e-9
                                || jf > jv + js + 1.0e-9
                            {
                                continue;
                            }
                            let vs = &sph.kap_orbs[iks];
                            let mut vec = vec![0.0; vs.len()];
                            let mut nz = false;
                            for (is_, &s_id) in vs.iter().enumerate() {
                                let acc = unnorm_oovv(h, j_p, a, b, v_orb, s_id);
                                if acc.abs() > 1.0e-18 {
                                    vec[is_] = sym * acc;
                                    nz = true;
                                }
                            }
                            if nz {
                                gr1[iks] = Some(vec);
                                any_gr1 = true;
                            }
                        }
                        if !any_gr1 {
                            continue;
                        }
                        for ikm in 0..n_kap {
                            let nm = sph.kap_orbs[ikm].len();
                            for ikn in 0..n_kap {
                                let Some(t_mat) = sph.t2_j.get(ia, ib, j_p, ikm, ikn) else {
                                    continue;
                                };
                                let nn = sph.kap_orbs[ikn].len();
                                for (iks, vec_opt) in gr1.iter().enumerate() {
                                    let Some(vec) = vec_opt else { continue };
                                    let dst = i_pp
                                        .entry((j_p, ikm, ikn, iks))
                                        .or_insert_with(|| Mat::zeros(nm * nn, vec.len()));
                                    for im in 0..nm {
                                        for in_ in 0..nn {
                                            let tv = t_mat[(im, in_)];
                                            if tv != 0.0 {
                                                let row = im * nn + in_;
                                                for (is_, &gv) in vec.iter().enumerate() {
                                                    dst[(row, is_)] += tv * gv;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Step 4a: `W_ov_ov * e_v`
            let mut i_ph = ValHcVecMap::new();
            let mut add_ph = |ia: usize, j2: usize, ikm: usize, ic: usize, im: usize, val: f64| {
                if val.abs() > 1.0e-18 {
                    let v = i_ph
                        .entry((ia, j2, ikm, ic))
                        .or_insert_with(|| vec![0.0; sph.kap_orbs[ikm].len()]);
                    v[im] += val;
                }
            };
            for ia in 0..nc {
                let a = cs.core_indices[ia];
                let oa = &cs.orbs[a];
                let par_va = (lv + oa.l) % 2;
                let j_lo = (jv - oa.j).abs().round() as usize;
                let j_hi = (jv + oa.j).round() as usize;
                for j2 in j_lo..=j_hi {
                    let jf = j2 as f64;
                    for ic in 0..nc {
                        let c = cs.core_indices[ic];
                        let oc = &cs.orbs[c];
                        for (ikm, &km) in sph.kappas.iter().enumerate() {
                            let (lm, jm) = (l_from_kappa(km), j_from_kappa(km));
                            if (lm + oc.l) % 2 != par_va
                                || jf < (jm - oc.j).abs() - 1.0e-9
                                || jf > jm + oc.j + 1.0e-9
                            {
                                continue;
                            }
                            for (im, &m_id) in sph.kap_orbs[ikm].iter().enumerate() {
                                let acc = unnorm_g(h, j2, m_id, c, v_orb, a);
                                add_ph(ia, j2, ikm, ic, im, acc);
                            }
                        }
                    }
                }
            }
            // Step 4d: `(G_oovv * e_v) * T_2`
            let mut gr1_ph: BTreeMap<(usize, usize, usize, usize), Vec<f64>> = BTreeMap::new();
            for ic in 0..nc {
                let jc = cs.orbs[cs.core_indices[ic]].j;
                for ih in 0..nc {
                    let jh = cs.orbs[cs.core_indices[ih]].j;
                    let j_lo = (jc - jh).abs().round() as usize;
                    let j_hi = (jc + jh).round() as usize;
                    for j_p in j_lo..=j_hi {
                        if ic == ih && !j_p.is_multiple_of(2) {
                            continue;
                        }
                        let jpf = j_p as f64;
                        for (ikb, &kb) in sph.kappas.iter().enumerate() {
                            let jb = j_from_kappa(kb);
                            let nb = sph.kap_orbs[ikb].len();
                            let k_lo = ((jc - jv).abs().max((jh - jb).abs())).round() as usize;
                            let k_hi = ((jc + jv).min(jh + jb)).round() as usize;
                            let mut gr1_j = vec![0.0; nb];
                            let mut any = false;
                            for (ib_l, &b_id) in sph.kap_orbs[ikb].iter().enumerate() {
                                let acc = unnorm_oovv(
                                    h,
                                    j_p,
                                    cs.core_indices[ic],
                                    cs.core_indices[ih],
                                    v_orb,
                                    b_id,
                                );
                                if acc.abs() > 1.0e-18 {
                                    gr1_j[ib_l] = acc;
                                    any = true;
                                }
                            }
                            if !any {
                                continue;
                            }
                            for k in k_lo..=k_hi {
                                let w6 = wigner6j(jc, jh, jpf, jb, jv, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = (2 * j_p + 1) as f64
                                    * phase(jh + jv + jpf + k as f64)
                                    * phase(jb - jh)
                                    * w6;
                                let dst =
                                    gr1_ph.entry((k, ikb, ih, ic)).or_insert_with(|| vec![0.0; nb]);
                                for (ib_l, &g) in gr1_j.iter().enumerate() {
                                    dst[ib_l] += wt * g;
                                }
                            }
                        }
                    }
                }
            }
            for (&(k, ikb, ih, ic), gv) in &gr1_ph {
                let jc = cs.orbs[cs.core_indices[ic]].j;
                let fac_k = (2 * k + 1) as f64;
                for ia in 0..nc {
                    let ja = cs.orbs[cs.core_indices[ia]].j;
                    for ikm in 0..n_kap {
                        let Some(tm) = sph.t2_ph.get(&(k, ikm, ia, ikb, ih)) else { continue };
                        let jm = j_from_kappa(sph.kappas[ikm]);
                        let nm = tm.nrows();
                        let mut m_k = vec![0.0_f64; nm];
                        for im in 0..nm {
                            let mut dot = 0.0;
                            for (ib_l, &g) in gv.iter().enumerate() {
                                dot += g * tm[(im, ib_l)];
                            }
                            m_k[im] = fac_k * dot;
                        }
                        let j2_lo = (jm - jc).abs().max((jv - ja).abs()).round() as usize;
                        let j2_hi = (jm + jc).min(jv + ja).round() as usize;
                        for j2 in j2_lo..=j2_hi {
                            let j2f = j2 as f64;
                            let w6 = wigner6j(jc, jm, j2f, ja, jv, k as f64);
                            if w6 == 0.0 {
                                continue;
                            }
                            let wt =
                                phase(jm + ja) * phase(jm + jc - j2f) * phase(jv + ja - j2f) * w6;
                            for (im, &val) in m_k.iter().enumerate() {
                                add_ph(ia, j2, ikm, ic, im, wt * val);
                            }
                        }
                    }
                }
            }

            let mut col_vec = vec![0.0; n3];
            self.project_ea_i_pp_ph_to_3p2h(t3_basis, &i_pp, &i_ph, &mut col_vec);
            for r in 0..n3 {
                h31[(r, col)] = col_vec[r];
            }
        }
        h31
    }

    /// Apply the connected 3-body `(down * x2) * T_2` contribution to `Hbar_{3p2h, 2p1h}`
    /// (forward when `transpose == false`, exact Euclidean transpose when `transpose == true`).
    fn apply_3_2_t2_ea(
        &self,
        ea_pairs: &[crate::dcb::cc::ea::hamiltonian::EaPair],
        t3_basis: &Ea3p2hBasis,
        input: &[f64],
        out: &mut [f64],
        transpose: bool,
        proj: Option<&EaProjPlan>,
    ) {
        let cs = self.hbar.cs;
        let sph = self.sph();
        let nc = cs.core_indices.len();
        let n_kap = sph.kappas.len();
        let jv = t3_basis.jv;
        let hat_jv = hat(jv);
        let k_max = ((jv + sph.kappas.iter().map(|&k| j_from_kappa(k)).fold(0.0_f64, f64::max))
            .round() as usize)
            .max(sph.j_pair_max);
        let g_ph = &sph.g_ph;
        let ghh_ph = &sph.ghh_ph;

        if !transpose {
            // Unpack `ea_pairs` -> `r2_j` (matching `ea_spherical::unpack_ea_doubles`).
            let mut r2_j: ValPairMap = BTreeMap::new();
            for (p, &val) in ea_pairs.iter().zip(input) {
                if val == 0.0 {
                    continue;
                }
                let ib = sph.core_pos[p.i];
                let j_pair = p.jp;
                let ji = cs.orbs[p.i].j;
                let fac = phase(j_pair as f64 + ji - jv + 1.0) * hat_jv
                    / (hat(j_pair as f64) * pair_norm(p.a, p.b));
                let u = fac * val;
                let (iks, is_) = sph.orb_kap_loc[p.a];
                let (ikr, ir) = sph.orb_kap_loc[p.b];
                let ns = sph.kap_orbs[iks].len();
                let nr = sph.kap_orbs[ikr].len();
                r2_j.entry((ib, j_pair, iks, ikr)).or_insert_with(|| Mat::zeros(ns, nr))
                    [(is_, ir)] = u;
                if p.a != p.b {
                    let ex = -phase(cs.orbs[p.a].j + cs.orbs[p.b].j - j_pair as f64);
                    r2_j.entry((ib, j_pair, ikr, iks)).or_insert_with(|| Mat::zeros(nr, ns))
                        [(ir, is_)] = ex * u;
                }
            }
            let _ = unpack_ea_doubles;

            // `r2_j` -> `r2_ph`
            let mut r2_ph: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = BTreeMap::new();
            for (&(ia_c, j2, ikn, ika), r_mat) in &r2_j {
                let ji = cs.orbs[cs.core_indices[ia_c]].j;
                let jn = j_from_kappa(sph.kappas[ikn]);
                let ja = j_from_kappa(sph.kappas[ika]);
                let j2f = j2 as f64;
                let (nn, na) = (r_mat.nrows(), r_mat.ncols());
                let k_lo = ((jn - jv).abs().max((ji - ja).abs())).round() as usize;
                let k_hi = ((jn + jv).min(ji + ja)).round() as usize;
                for k in k_lo..=k_hi {
                    let w6 = wigner6j(jn, ja, j2f, ji, jv, k as f64);
                    if w6 == 0.0 {
                        continue;
                    }
                    let wt = phase(jv + ja + j2f + k as f64) * (2 * j2 + 1) as f64 * w6;
                    let dst =
                        r2_ph.entry((k, ikn, ika, ia_c)).or_insert_with(|| Mat::zeros(nn, na));
                    for c in 0..na {
                        for r in 0..nn {
                            dst[(r, c)] += wt * r_mat[(r, c)];
                        }
                    }
                }
            }

            // Step 3: `i_pp` from `g_ph * r2_ph`.
            let mut i_pp: VppMap = VppMap::new();
            for k in 0..=k_max {
                let fac_k = (2 * k + 1) as f64;
                for iks in 0..n_kap {
                    let ns = sph.kap_orbs[iks].len();
                    let js = j_from_kappa(sph.kappas[iks]);
                    for ikm in 0..n_kap {
                        let nm = sph.kap_orbs[ikm].len();
                        let jm = j_from_kappa(sph.kappas[ikm]);
                        for ikn in 0..n_kap {
                            let nn = sph.kap_orbs[ikn].len();
                            let jn = j_from_kappa(sph.kappas[ikn]);
                            let mut m_k: Option<Mat<f64>> = None;
                            for ia_c in 0..nc {
                                for ika in 0..n_kap {
                                    let Some(gm) = g_ph.get(&(k, iks, ikm, ika, ia_c)) else {
                                        continue;
                                    };
                                    let Some(rm) = r2_ph.get(&(k, ikn, ika, ia_c)) else {
                                        continue;
                                    };
                                    let dst = m_k.get_or_insert_with(|| Mat::zeros(ns * nm, nn));
                                    crate::linalg::matmul_tr_b_add(dst, fac_k, gm, rm);
                                }
                            }
                            let Some(m_k) = m_k else {
                                continue;
                            };
                            let jp_lo = (js - jn).abs().round() as usize;
                            let jp_hi = (js + jn).round() as usize;
                            for j_p in jp_lo..=jp_hi {
                                let jpf = j_p as f64;
                                if jpf < (jm - jv).abs() - 1.0e-9 || jpf > jm + jv + 1.0e-9 {
                                    continue;
                                }
                                let w6 = wigner6j(js, jn, jpf, jv, jm, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = -phase(jn + jv) * w6;
                                let ex = -phase(js + jn - jpf);
                                {
                                    let d1 = i_pp
                                        .entry((j_p, iks, ikn, ikm))
                                        .or_insert_with(|| Mat::zeros(ns * nn, nm));
                                    for is_ in 0..ns {
                                        for im in 0..nm {
                                            let r_sm = is_ * nm + im;
                                            for in_ in 0..nn {
                                                d1[(is_ * nn + in_, im)] += wt * m_k[(r_sm, in_)];
                                            }
                                        }
                                    }
                                }
                                {
                                    let d2 = i_pp
                                        .entry((j_p, ikn, iks, ikm))
                                        .or_insert_with(|| Mat::zeros(nn * ns, nm));
                                    for is_ in 0..ns {
                                        for im in 0..nm {
                                            let r_sm = is_ * nm + im;
                                            for in_ in 0..nn {
                                                d2[(in_ * ns + is_, im)] +=
                                                    ex * wt * m_k[(r_sm, in_)];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Step 4b & 4c: `i_ph`.
            let mut i_ph: ValHcVecMap = ValHcVecMap::new();
            let mut add_ph = |ia: usize, j2: usize, ikm: usize, ic: usize, im: usize, val: f64| {
                if val.abs() > 1.0e-18 {
                    let v = i_ph
                        .entry((ia, j2, ikm, ic))
                        .or_insert_with(|| vec![0.0; sph.kap_orbs[ikm].len()]);
                    v[im] += val;
                }
            };
            for (&(ia, j_p, ika, ikb), r_mat) in &r2_j {
                let (na, nb) = (r_mat.nrows(), r_mat.ncols());
                for ic in 0..nc {
                    for ikm in 0..n_kap {
                        let Some(g_mat) = sph.down_pp_a[ic].get(j_p, ika, ikb, ikm) else {
                            continue;
                        };
                        let nm = sph.kap_orbs[ikm].len();
                        for im in 0..nm {
                            let mut acc = 0.0;
                            for ia_l in 0..na {
                                for ib_l in 0..nb {
                                    acc += r_mat[(ia_l, ib_l)] * g_mat[(ia_l * nb + ib_l, im)];
                                }
                            }
                            add_ph(ia, j_p, ikm, ic, im, 0.5 * acc);
                        }
                    }
                }
            }
            for k in 0..=k_max {
                let fac_k = (2 * k + 1) as f64;
                for ic in 0..nc {
                    let jc = cs.orbs[cs.core_indices[ic]].j;
                    for ia in 0..nc {
                        let ja = cs.orbs[cs.core_indices[ia]].j;
                        for ikm in 0..n_kap {
                            let jm = j_from_kappa(sph.kappas[ikm]);
                            let nm = sph.kap_orbs[ikm].len();
                            let mut m_k = vec![0.0_f64; nm];
                            let mut any = false;
                            for ih in 0..nc {
                                for ikb in 0..n_kap {
                                    let Some(gv) = ghh_ph.get(&(k, ic, ia, ikb, ih)) else {
                                        continue;
                                    };
                                    let Some(rm) = r2_ph.get(&(k, ikm, ikb, ih)) else {
                                        continue;
                                    };
                                    for im in 0..nm {
                                        let mut dot = 0.0;
                                        for (ib_l, &g) in gv.iter().enumerate() {
                                            dot += g * rm[(im, ib_l)];
                                        }
                                        m_k[im] += fac_k * dot;
                                    }
                                    any = true;
                                }
                            }
                            if !any {
                                continue;
                            }
                            let j2_lo = (jm - jc).abs().max((jv - ja).abs()).round() as usize;
                            let j2_hi = (jm + jc).min(jv + ja).round() as usize;
                            for j2 in j2_lo..=j2_hi {
                                let j2f = j2 as f64;
                                let w6 = wigner6j(jc, jm, j2f, jv, ja, k as f64);
                                if w6 == 0.0 {
                                    continue;
                                }
                                let wt = phase(jm + jv) * phase(jm + jc - j2f) * w6;
                                for (im, &val) in m_k.iter().enumerate() {
                                    add_ph(ia, j2, ikm, ic, im, wt * val);
                                }
                            }
                        }
                    }
                }
            }

            match proj {
                Some(p) => self.project_ea_i_pp_ph_to_3p2h_with_plan(p, &i_pp, &i_ph, out),
                None => self.project_ea_i_pp_ph_to_3p2h(t3_basis, &i_pp, &i_ph, out),
            }
        } else {
            // Exact Euclidean transpose: `x3` -> `(i_pp_bar, i_ph_bar)` -> `(r2_ph_bar, r2_j_bar)` -> `out`.
            let (i_pp_bar, i_ph_bar) = match proj {
                Some(p) => self.project_ea_3p2h_to_i_pp_ph_with_plan(p, input),
                None => self.project_ea_3p2h_to_i_pp_ph(t3_basis, input),
            };
            let mut r2_j_bar: ValPairMap = BTreeMap::new();
            let mut r2_ph_bar: BTreeMap<(usize, usize, usize, usize), Mat<f64>> = BTreeMap::new();

            // Reverse step 3: `i_pp_bar` -> `m_k_bar` -> `r2_ph_bar`.
            if !i_pp_bar.is_empty() {
                for k in 0..=k_max {
                    let fac_k = (2 * k + 1) as f64;
                    for iks in 0..n_kap {
                        let ns = sph.kap_orbs[iks].len();
                        let js = j_from_kappa(sph.kappas[iks]);
                        for ikm in 0..n_kap {
                            let nm = sph.kap_orbs[ikm].len();
                            let jm = j_from_kappa(sph.kappas[ikm]);
                            for ikn in 0..n_kap {
                                let nn = sph.kap_orbs[ikn].len();
                                let jn = j_from_kappa(sph.kappas[ikn]);
                                let jp_lo = (js - jn).abs().round() as usize;
                                let jp_hi = (js + jn).round() as usize;
                                let mut m_k_bar: Option<Mat<f64>> = None;
                                for j_p in jp_lo..=jp_hi {
                                    let jpf = j_p as f64;
                                    if jpf < (jm - jv).abs() - 1.0e-9 || jpf > jm + jv + 1.0e-9 {
                                        continue;
                                    }
                                    let w6 = wigner6j(js, jn, jpf, jv, jm, k as f64);
                                    if w6 == 0.0 {
                                        continue;
                                    }
                                    let wt = -phase(jn + jv) * w6;
                                    let ex = -phase(js + jn - jpf);
                                    if let Some(d1) = i_pp_bar.get(&(j_p, iks, ikn, ikm)) {
                                        let dst =
                                            m_k_bar.get_or_insert_with(|| Mat::zeros(ns * nm, nn));
                                        for is_ in 0..ns {
                                            for im in 0..nm {
                                                let r_sm = is_ * nm + im;
                                                for in_ in 0..nn {
                                                    dst[(r_sm, in_)] +=
                                                        wt * d1[(is_ * nn + in_, im)];
                                                }
                                            }
                                        }
                                    }
                                    if let Some(d2) = i_pp_bar.get(&(j_p, ikn, iks, ikm)) {
                                        let dst =
                                            m_k_bar.get_or_insert_with(|| Mat::zeros(ns * nm, nn));
                                        for is_ in 0..ns {
                                            for im in 0..nm {
                                                let r_sm = is_ * nm + im;
                                                for in_ in 0..nn {
                                                    dst[(r_sm, in_)] +=
                                                        ex * wt * d2[(in_ * ns + is_, im)];
                                                }
                                            }
                                        }
                                    }
                                }
                                let Some(m_k_bar) = m_k_bar else {
                                    continue;
                                };
                                for ia_c in 0..nc {
                                    for ika in 0..n_kap {
                                        let Some(gm) = g_ph.get(&(k, iks, ikm, ika, ia_c)) else {
                                            continue;
                                        };
                                        let na = gm.ncols();
                                        let dst = r2_ph_bar
                                            .entry((k, ikn, ika, ia_c))
                                            .or_insert_with(|| Mat::zeros(nn, na));
                                        // `m_k += fac_k * gm * rm^T` => `rm^T += fac_k * gm^T * m_k_bar`
                                        // => `rm += fac_k * m_k_bar^T * gm`
                                        crate::linalg::matmul_tr_a_add(dst, fac_k, &m_k_bar, gm);
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Reverse step 4b: `i_ph_bar` -> `r2_j_bar`.
            for (&(ia, j_p, ikm, ic), v_bar) in &i_ph_bar {
                for ika in 0..n_kap {
                    let na = sph.kap_orbs[ika].len();
                    for ikb in 0..n_kap {
                        let Some(g_mat) = sph.down_pp_a[ic].get(j_p, ika, ikb, ikm) else {
                            continue;
                        };
                        let nb = sph.kap_orbs[ikb].len();
                        let dst = r2_j_bar
                            .entry((ia, j_p, ika, ikb))
                            .or_insert_with(|| Mat::zeros(na, nb));
                        for (im, &vb) in v_bar.iter().enumerate() {
                            if vb == 0.0 {
                                continue;
                            }
                            let w = 0.5 * vb;
                            for ia_l in 0..na {
                                for ib_l in 0..nb {
                                    dst[(ia_l, ib_l)] += w * g_mat[(ia_l * nb + ib_l, im)];
                                }
                            }
                        }
                    }
                }
            }

            // Reverse step 4c: `i_ph_bar` -> `r2_ph_bar`.
            if !i_ph_bar.is_empty() {
                for k in 0..=k_max {
                    let fac_k = (2 * k + 1) as f64;
                    for ic in 0..nc {
                        let jc = cs.orbs[cs.core_indices[ic]].j;
                        for ia in 0..nc {
                            let ja = cs.orbs[cs.core_indices[ia]].j;
                            for ikm in 0..n_kap {
                                let jm = j_from_kappa(sph.kappas[ikm]);
                                let nm = sph.kap_orbs[ikm].len();
                                let mut m_k_bar = vec![0.0_f64; nm];
                                let mut any = false;
                                let j2_lo = (jm - jc).abs().max((jv - ja).abs()).round() as usize;
                                let j2_hi = (jm + jc).min(jv + ja).round() as usize;
                                for j2 in j2_lo..=j2_hi {
                                    let Some(v_bar) = i_ph_bar.get(&(ia, j2, ikm, ic)) else {
                                        continue;
                                    };
                                    let j2f = j2 as f64;
                                    let w6 = wigner6j(jc, jm, j2f, jv, ja, k as f64);
                                    if w6 == 0.0 {
                                        continue;
                                    }
                                    let wt = phase(jm + jv) * phase(jm + jc - j2f) * w6;
                                    for (im, &vb) in v_bar.iter().enumerate() {
                                        if vb != 0.0 {
                                            m_k_bar[im] += wt * vb;
                                            any = true;
                                        }
                                    }
                                }
                                if !any {
                                    continue;
                                }
                                for ih in 0..nc {
                                    for ikb in 0..n_kap {
                                        let Some(gv) = ghh_ph.get(&(k, ic, ia, ikb, ih)) else {
                                            continue;
                                        };
                                        let nb = gv.len();
                                        let dst = r2_ph_bar
                                            .entry((k, ikm, ikb, ih))
                                            .or_insert_with(|| Mat::zeros(nm, nb));
                                        for im in 0..nm {
                                            let mb = fac_k * m_k_bar[im];
                                            if mb != 0.0 {
                                                for (ib_l, &g) in gv.iter().enumerate() {
                                                    dst[(im, ib_l)] += mb * g;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Reverse `r2_j` -> `r2_ph`.
            for (&(k, ikn, ika, ia_c), rm_bar) in &r2_ph_bar {
                let ji = cs.orbs[cs.core_indices[ia_c]].j;
                let jn = j_from_kappa(sph.kappas[ikn]);
                let ja = j_from_kappa(sph.kappas[ika]);
                let (nn, na) = (rm_bar.nrows(), rm_bar.ncols());
                let j2_lo = ((jn - ja).abs().max((ji - jv).abs())).round() as usize;
                let j2_hi = ((jn + ja).min(ji + jv)).round() as usize;
                for j2 in j2_lo..=j2_hi {
                    let j2f = j2 as f64;
                    let w6 = wigner6j(jn, ja, j2f, ji, jv, k as f64);
                    if w6 == 0.0 {
                        continue;
                    }
                    let wt = phase(jv + ja + j2f + k as f64) * (2 * j2 + 1) as f64 * w6;
                    let dst =
                        r2_j_bar.entry((ia_c, j2, ikn, ika)).or_insert_with(|| Mat::zeros(nn, na));
                    for c in 0..na {
                        for r in 0..nn {
                            dst[(r, c)] += wt * rm_bar[(r, c)];
                        }
                    }
                }
            }

            // Exact transpose of `unpack_ea_doubles`.
            for (pi, p) in ea_pairs.iter().enumerate() {
                let ib = sph.core_pos[p.i];
                let j_pair = p.jp;
                let ji = cs.orbs[p.i].j;
                let fac = phase(j_pair as f64 + ji - jv + 1.0) * hat_jv
                    / (hat(j_pair as f64) * pair_norm(p.a, p.b));
                let (iks, is_) = sph.orb_kap_loc[p.a];
                let (ikr, ir) = sph.orb_kap_loc[p.b];
                let mut acc = 0.0;
                if let Some(m) = r2_j_bar.get(&(ib, j_pair, iks, ikr)) {
                    acc += m[(is_, ir)];
                }
                if p.a != p.b {
                    if let Some(m) = r2_j_bar.get(&(ib, j_pair, ikr, iks)) {
                        let ex = -phase(cs.orbs[p.a].j + cs.orbs[p.b].j - j_pair as f64);
                        acc += ex * m[(ir, is_)];
                    }
                }
                out[pi] += fac * acc;
            }
        }
    }
}
